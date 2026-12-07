"""Score the model outputs on the frozen benchmark (benchmark_test_v1, 878 pairs).

The models translate all 995 test candidates (notebook §5; M4, the LoRA model, in §7); scores
are reported only on the benchmark pairs, joined on pair_id. Every model with a run manifest
under runs/ is scored, so M4 is picked up as soon as its run exists; the paired tests cover
every pair of models (M2 vs M4 gives the effect of LoRA as M4 - M2). Outputs are scored as
they are: nothing is cleaned or repaired.

Two steps read the same inputs, predictions/<key>.parquet and runs/*.json:

  neural  COMET (Unbabel/wmt22-comet-da, fp16, in its own environment, see comet_runner.py)
          and multilingual-e5 cosine similarity. Needs a GPU; the notebook runs it when
          RUN_NEURAL_METRICS is on.
  run     Everything else, on CPU: sacreBLEU BLEU / chrF++ / TER with signatures, paired
          bootstrap for every pair of models, exact McNemar test of the critical error rate
          for every pair of models, term accuracy and consistency, the critical
          error check (also on source-reference pairs), category breakdown and the report
          tables. COMET and e5 scores are merged in when they were computed for the same
          predictions and pairs.

Two side tables (comparison/) for the punctuation ablation (M2norm, M4norm), next to the main
table, which they do not change:
  robustness.csv   BLEU / chrF++ / TER with hypothesis AND reference passed through the same
                   punctuation map (config `punctuation.map`), in memory; the frozen test file
                   is not touched.
  punctuation.csv  possessive retention (references with ’s / 's whose output keeps one),
                   'Turkeys' count, and en/em-dash digit ranges glued into one number.

Output folder:
  <key>/metrics.json, segments.csv, manifest.json   one folder per model
  reference/                                        checks of the references themselves
  comparison/                                       cross-model tables
  neural/                                           COMET and e5 segment scores

Usage:
  python -m defence_mt.evaluate run --data data/upload/gold --results <outputs> --out <dir>
  python -m defence_mt.evaluate neural --data ... --results ... --out ... --comet-python ...
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from defence_mt import critical, punctuation
from defence_mt.clean import detect_language
from defence_mt.terms import contains_english

ROOT = Path(__file__).resolve().parents[2]
SACREBLEU_METRICS = ('BLEU', 'chrF2++', 'TER')
SIGNIFICANCE_METRICS = ('BLEU', 'chrF2++')
PACKAGES = (
    'sacrebleu',
    'lingua-language-detector',
    'numpy',
    'pandas',
    'pyarrow',
    'sentence-transformers',
    'torch',
    'transformers',
)


# ---------------------------------------------------------------- inputs and provenance


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(lines):
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()


def package_versions():
    versions = {'python': sys.version.split()[0]}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def code_version():
    """Git commit of the code, or the CODE_VERSION file of an exported archive."""
    try:
        commit = subprocess.run(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ['git', '-C', str(ROOT), 'status', '--porcelain', '--', 'src', 'configs'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return {'commit': commit, 'uncommitted_changes': bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        path = ROOT / 'CODE_VERSION'
        commit = path.read_text().strip() if path.exists() else None
        return {'commit': commit, 'uncommitted_changes': None}


# The code this process imported. A notebook that unpacks a newer archive over the old one
# changes CODE_VERSION on disk while the old modules stay loaded (the 21:16 run recorded
# 08cee67 but ran older code), so manifests record this, not what is on disk now.
LOADED_CODE = code_version()


def run_code_version():
    """Commit of the loaded code, and whether the code on disk is still the same commit."""
    on_disk = code_version()
    return {**LOADED_CODE, 'matches_disk': on_disk['commit'] == LOADED_CODE['commit']}


def load_config(path=None):
    path = Path(path) if path else ROOT / 'configs' / 'default.yaml'
    return yaml.safe_load(open(path, encoding='utf-8'))


def load_inputs(data_dir, config):
    """Benchmark (checked against its manifest), annotated test terms and glossary variants."""
    data_dir = Path(data_dir)
    name = config['evaluate']['benchmark']
    manifest_path = data_dir / f'{name}.json'
    if not manifest_path.exists():
        manifest_path = ROOT / 'benchmarks' / f'{name}.json'
    manifest = json.loads(manifest_path.read_text())
    benchmark_path = data_dir / manifest['file']
    if file_sha256(benchmark_path) != manifest['file_sha256']:
        raise ValueError(f'{benchmark_path} does not match {manifest_path}')
    benchmark = pd.read_parquet(benchmark_path).sort_values('pair_id').reset_index(drop=True)
    if len(benchmark) != manifest['pairs']:
        raise ValueError('benchmark size differs from its manifest')
    test_terms = pd.read_parquet(data_dir / 'test_terms.parquet')
    missing_columns = {'generic', 'gold', 'frequency_band'} - set(test_terms.columns)
    if missing_columns:
        raise ValueError(f'test_terms.parquet is not annotated: {sorted(missing_columns)}')
    glossary = pd.read_parquet(data_dir / 'glossary.parquet')
    variants = {k: list(v) for k, v in zip(glossary.tr_key, glossary.en_variants, strict=True)}
    files = {
        f: file_sha256(data_dir / f)
        for f in (manifest['file'], 'test_terms.parquet', 'glossary.parquet')
    }
    return {
        'benchmark': benchmark,
        'manifest': manifest,
        'test_terms': test_terms,
        'variants': variants,
        'files': files,
    }


def load_runs(results_dir, manifest):
    """Latest run of each model with its predictions, both checked against the run manifest."""
    results_dir = Path(results_dir)
    runs = {}
    for path in sorted((results_dir / 'runs').glob('*.json')):
        run = json.loads(path.read_text())
        runs[run['model_key']] = run  # run_ids sort by time: later runs win
    loaded = {}
    for key, run in sorted(runs.items()):
        path = results_dir / 'predictions' / f'{key}.parquet'
        digest = file_sha256(path)
        if digest != run['predictions_file_sha256']:
            raise ValueError(f'{key}: predictions do not match run {run["run_id"]}')
        if run['data']['test_content_sha256'] != manifest['content_sha256']:
            raise ValueError(f'{key}: run {run["run_id"]} used another test set')
        loaded[key] = {'run': run, 'predictions': pd.read_parquet(path), 'sha256': digest}
    if not loaded:
        raise FileNotFoundError(f'no runs under {results_dir / "runs"}')
    return loaded


def select_pairs(benchmark, sample=None, seed=42):
    """All benchmark pairs, or a reproducible random subset for smoke tests."""
    if not sample:
        return benchmark
    return benchmark.sample(n=sample, random_state=seed).sort_values('pair_id')


def join_outputs(pairs, predictions):
    """Benchmark pairs with the model output of each; every pair must have exactly one."""
    if predictions.pair_id.duplicated().any():
        raise ValueError('predictions repeat a pair_id')
    joined = pairs.merge(
        predictions[['pair_id', 'hyp']], on='pair_id', how='left', validate='one_to_one'
    )
    missing = joined.pair_id[joined.hyp.isna() & ~joined.pair_id.isin(predictions.pair_id)]
    if len(missing):
        raise ValueError(
            f'{len(missing)} benchmark pairs have no prediction, e.g. {missing.iloc[0]}'
        )
    # A missing output (None) counts as empty; the text itself is never changed.
    return joined.assign(hyp=joined.hyp.fillna('')).reset_index(drop=True)


def write_manifest(folder, kind, inputs, extra=None):
    folder = Path(folder)
    outputs = {
        p.name: file_sha256(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != 'manifest.json'
    }
    manifest = {
        'kind': kind,
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'code': run_code_version(),
        'packages': package_versions(),
        'inputs': inputs,
        **(extra or {}),
        'outputs': outputs,
    }
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default))


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(f'not JSON serialisable: {type(value)}')


# ---------------------------------------------------------------- language and characters


def language_flags(texts, languages, min_words):
    """Empty and wrong-language outputs; short outputs are not judged."""
    rows = []
    for text in texts:
        empty = not text.strip()
        lang = None if empty else detect_language(text, tuple(languages))['lang']
        wrong = not empty and len(text.split()) >= min_words and lang != 'en'
        rows.append({'lang': lang, 'empty_output': empty, 'wrong_language': wrong})
    return pd.DataFrame(rows)


def unexpected_characters(hyp, source, reference):
    """Non-ASCII characters of the output that appear in neither source nor reference."""
    seen = set(source) | set(reference)
    return ''.join(sorted({c for c in hyp if ord(c) > 127 and c not in seen}))


# ---------------------------------------------------------------- sacreBLEU


def _sacrebleu_metric(name):
    from sacrebleu.metrics import BLEU, CHRF, TER

    return {'BLEU': BLEU, 'chrF2++': lambda: CHRF(word_order=2), 'TER': TER}[name]()


def corpus_scores(hyps, refs):
    scores = {}
    for name in SACREBLEU_METRICS:
        metric = _sacrebleu_metric(name)
        result = metric.corpus_score(list(hyps), [list(refs)])
        scores[name] = {'score': round(result.score, 4), 'signature': str(metric.get_signature())}
    return scores


def sentence_chrf(hyps, refs):
    metric = _sacrebleu_metric('chrF2++')
    return [round(metric.sentence_score(h, [r]).score, 4) for h, r in zip(hyps, refs, strict=True)]


def percentile_ci(samples):
    """95% interval with sacreBLEU's convention (1/40 of the sorted samples on each side)."""
    ordered = np.sort(np.asarray(samples, dtype='float64'))
    cut = len(ordered) // 40
    return [float(ordered[cut]), float(ordered[len(ordered) - cut - 1])]


def _resampled_scores(metric, hyps, refs, idxs):
    stats = np.array(metric._extract_corpus_statistics(hyps, [refs]), dtype='float32')
    return np.array([metric._compute_score_from_stats(s.sum(0)).score for s in stats[idxs]])


def _interval(result):
    """sacreBLEU reports mean ± half-width (numpy floats); as [low, high] plain floats."""
    mean, half = float(result.mean), float(result.ci)
    return [round(mean - half, 4), round(mean + half, 4)]


def paired_bootstrap(systems, refs, samples, seed):
    """sacreBLEU paired bootstrap for every pair of systems (the first of a pair is the
    baseline). p-values and per-system intervals come from sacreBLEU; the interval of the
    difference is computed on the same resamples (same seed, same indices)."""
    from sacrebleu.significance import PairedTest

    os.environ['SACREBLEU_SEED'] = str(seed)
    refs = list(refs)
    idxs = np.random.default_rng(seed).choice(len(refs), size=(samples, len(refs)), replace=True)
    rows = []
    for a, b in combinations(sorted(systems), 2):
        metrics = {name: _sacrebleu_metric(name) for name in SIGNIFICANCE_METRICS}
        test = PairedTest(
            [(a, list(systems[a])), (b, list(systems[b]))],
            metrics,
            references=[refs],
            test_type='bs',
            n_samples=samples,
        )
        signatures, scores = test()
        for name, metric in test.metrics.items():
            base, other = scores[name]
            delta = _resampled_scores(metric, list(systems[b]), refs, idxs) - _resampled_scores(
                metric, list(systems[a]), refs, idxs
            )
            rows.append(
                {
                    'metric': name,
                    'system_a': a,
                    'system_b': b,
                    'score_a': round(base.score, 4),
                    'score_b': round(other.score, 4),
                    'ci95_a': _interval(base),
                    'ci95_b': _interval(other),
                    'delta_b_minus_a': round(other.score - base.score, 4),
                    'delta_ci95': [round(v, 4) for v in percentile_ci(delta)],
                    'p_value': round(float(other.p_value), 4),
                    'test': 'sacreBLEU paired bootstrap',
                    'samples': samples,
                    'signature': str(signatures[name]),
                }
            )
    return rows


# ---------------------------------------------------------------- terms


def term_occurrences(test_terms, hyps, variants):
    """Verified term occurrences of the scored pairs with hits in the output.

    `hit`: the EN variant of the reference occurs in the output (the reported accuracy).
    `hit_any_variant`: any EN variant of the glossary entry occurs.
    """
    occurrences = test_terms[test_terms.pair_id.isin(hyps.index)].reset_index(drop=True)
    texts = [hyps[p] for p in occurrences.pair_id]
    return occurrences.assign(
        hit=[contains_english(t, en) for t, en in zip(texts, occurrences.en, strict=True)],
        hit_any_variant=[
            any(contains_english(t, v) for v in variants[k])
            for t, k in zip(texts, occurrences.tr_key, strict=True)
        ],
    )


def _accuracy(frame):
    return {
        'occurrences': len(frame),
        'terms': int(frame.tr_key.nunique()),
        'test_pairs': int(frame.pair_id.nunique()),
        'accuracy': round(float(frame.hit.mean()), 4) if len(frame) else None,
        'any_variant_accuracy': round(float(frame.hit_any_variant.mean()), 4)
        if len(frame)
        else None,
    }


def term_accuracy(occurrences):
    """Both term sets, generic words excluded: all verified terms and the gold list."""
    used = occurrences[~occurrences.generic]
    gold = used[used.gold]
    return {
        'all_verified': {
            **_accuracy(used),
            'excluded_generic_occurrences': int(occurrences.generic.sum()),
        },
        'gold': {
            **_accuracy(gold),
            'by_band': {band: _accuracy(f) for band, f in gold.groupby('frequency_band')},
        },
    }


def longest_variant(text, variants):
    found = [v for v in variants if contains_english(text, v)]
    return max(found, key=len).casefold() if found else None


def term_consistency(occurrences, texts, variants):
    """Is the same TR term rendered with the same EN variant across the test set?

    For every term verified in at least two pairs, the glossary variant found in each text is
    recorded (the longest one if several match). Consistency of a term is the share of its
    matched occurrences that use its most common variant; terms with fewer than two matched
    occurrences are not scored.
    """
    rows = []
    for tr_key, group in occurrences.groupby('tr_key'):
        if len(group) < 2:
            continue
        used = [longest_variant(texts[p], variants[tr_key]) for p in group.pair_id]
        counts = Counter(v for v in used if v)
        matched = sum(counts.values())
        rows.append(
            {
                'tr_key': tr_key,
                'occurrences': len(group),
                'matched': matched,
                'variants_used': len(counts),
                'modal_count': max(counts.values()) if counts else 0,
            }
        )
    table = pd.DataFrame(
        rows, columns=['tr_key', 'occurrences', 'matched', 'variants_used', 'modal_count']
    )
    scored = table[table.matched >= 2]
    return {
        'terms_with_2_plus_occurrences': len(table),
        'terms_scored': len(scored),
        'mean_consistency': round(float((scored.modal_count / scored.matched).mean()), 4)
        if len(scored)
        else None,
        'occurrence_consistency': round(float(scored.modal_count.sum() / scored.matched.sum()), 4)
        if len(scored)
        else None,
        'fully_consistent_terms': round(float((scored.variants_used == 1).mean()), 4)
        if len(scored)
        else None,
        'unmatched_occurrences': round(float(1 - table.matched.sum() / table.occurrences.sum()), 4)
        if len(table)
        else None,
    }


def consistency_sets(occurrences, texts, variants):
    used = occurrences[~occurrences.generic]
    return {
        'all_verified': term_consistency(used, texts, variants),
        'gold': term_consistency(used[used.gold], texts, variants),
    }


# ---------------------------------------------------------------- critical errors


def critical_check(pairs, outputs, settings):
    """Source items missing from the reference and from each output, one row per pair.

    `confirmed` keeps only items that the reference does contain, so reference noise (a
    number the human translator dropped or changed) is not counted against the model.
    """
    acronyms = settings.get('acronyms', {})
    ignore = tuple(settings.get('ignore_acronyms', ()))
    rows = {name: [] for name in ['reference', *outputs]}
    for i, pair in enumerate(pairs.itertuples()):
        targets = {'reference': pair.en, **{k: v[i] for k, v in outputs.items()}}
        items, present = critical.check_against(pair.tr, targets, acronyms, ignore)
        for name in rows:
            missing = [it for j, it in enumerate(items) if j not in present[name]]
            confirmed = [
                it
                for j, it in enumerate(items)
                if j not in present[name] and j in present['reference']
            ]
            rows[name].append(
                {
                    'pair_id': pair.pair_id,
                    'critical_items': len(items),
                    'critical_missing': _describe(missing),
                    'critical_error': bool(missing),
                    'critical_missing_confirmed': _describe(confirmed),
                    'critical_error_confirmed': bool(confirmed),
                    **{f'missing_{k}': sum(it.kind == k for it in missing) for k in critical.KINDS},
                }
            )
    return {name: pd.DataFrame(r) for name, r in rows.items()}


def _describe(items):
    return '; '.join(f'{it.kind}: {it.text}' for it in items)


def critical_summary(table, confirmed=True):
    summary = {
        'pairs': len(table),
        'pairs_with_items': int((table.critical_items > 0).sum()),
        'error_rate': round(float(table.critical_error.mean()), 4),
        'errors': int(table.critical_error.sum()),
        'by_kind': {
            k: {
                'pairs': int((table[f'missing_{k}'] > 0).sum()),
                'rate': round(float((table[f'missing_{k}'] > 0).mean()), 4),
            }
            for k in critical.KINDS
        },
    }
    if confirmed:
        summary['confirmed_error_rate'] = round(float(table.critical_error_confirmed.mean()), 4)
        summary['confirmed_errors'] = int(table.critical_error_confirmed.sum())
    return summary


# ---------------------------------------------------------------- neural metrics (GPU)


def e5_scores(sources, references, outputs, settings, device):
    """Cosine similarity of multilingual-e5 embeddings, "query: " prefix on both sides."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(settings['model'], revision=settings['revision'], device=device)
    if device == 'cuda':
        model.half()

    def encode(texts):
        return model.encode(
            [settings['prefix'] + t for t in texts],
            batch_size=settings['batch_size'],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    reference_vectors, source_vectors = encode(references), encode(sources)
    scores = {}
    for key, hyps in outputs.items():
        vectors = encode(hyps)
        scores[key] = {
            'e5_ref': (vectors * reference_vectors).sum(axis=1),
            'e5_src': (vectors * source_vectors).sum(axis=1),
        }
    return scores


def comet_scores(payload, comet_python):
    """Run comet_runner in the COMET environment and return its result."""
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / 'input.json', Path(tmp) / 'output.json'
        source.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src')}
        subprocess.run(
            [str(comet_python), '-m', 'defence_mt.comet_runner', str(source), str(target)],
            check=True,
            env=env,
        )
        return json.loads(target.read_text(encoding='utf-8'))


def run_neural(
    data_dir,
    results_dir,
    out_dir,
    config,
    comet_python=None,
    sample=None,
    allow_cpu=False,
    skip_comet=False,
    skip_e5=False,
):
    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu' and not allow_cpu:
        raise RuntimeError('COMET and e5 need a GPU (pass allow_cpu for a small local test)')
    settings = config['evaluate']
    inputs = load_inputs(data_dir, config)
    runs = load_runs(results_dir, inputs['manifest'])
    pairs = select_pairs(inputs['benchmark'], sample)
    joined = {k: join_outputs(pairs, r['predictions']) for k, r in runs.items()}
    outputs = {k: j.hyp.tolist() for k, j in joined.items()}
    sources, references = pairs.tr.tolist(), pairs.en.tolist()

    folder = Path(out_dir) / 'neural'
    folder.mkdir(parents=True, exist_ok=True)
    segments = pd.concat(
        [j[['pair_id']].assign(model=k) for k, j in joined.items()], ignore_index=True
    )
    flags = {
        k: language_flags(v, config['clean']['languages'], settings['language']['min_words'])
        for k, v in outputs.items()
    }
    segments['zeroed'] = pd.concat(
        [f.empty_output | f.wrong_language for f in flags.values()], ignore_index=True
    )

    if not skip_comet:
        comet = settings['comet']
        payload = {
            'model': comet['model'],
            'revision': comet['revision'],
            'batch_size': comet['batch_size'],
            'num_splits': comet['num_splits'],
            'sample_ratio': comet['sample_ratio'],
            'seed': comet['seed'],
            'pair_ids': pairs.pair_id.tolist(),
            'sources': sources,
            'references': references,
            'systems': outputs,
            'zero': {k: (f.empty_output | f.wrong_language).tolist() for k, f in flags.items()},
        }
        result = comet_scores(payload, comet_python or sys.executable)
        segments['comet_raw'] = np.concatenate([result['raw'][k] for k in outputs])
        segments['comet'] = np.concatenate([result['zeroed'][k] for k in outputs])
        write_json(
            folder / 'comet.json', {k: v for k, v in result.items() if k not in ('raw', 'zeroed')}
        )
    if not skip_e5:
        scores = e5_scores(sources, references, outputs, settings['e5'], device)
        for column in ('e5_ref', 'e5_src'):
            segments[column] = np.concatenate([scores[k][column] for k in outputs]).astype(float)
    segments.round(6).to_csv(folder / 'segments.csv', index=False)
    write_manifest(
        folder,
        'neural',
        {
            'benchmark_content_sha256': inputs['manifest']['content_sha256'],
            'pair_ids_sha256': text_sha256(pairs.pair_id),
            'pairs': len(pairs),
            'predictions_sha256': {k: r['sha256'] for k, r in runs.items()},
            'run_ids': {k: r['run']['run_id'] for k, r in runs.items()},
        },
        {
            'device': torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
            'e5': None if skip_e5 else settings['e5'],
            'comet': None
            if skip_comet
            else {**settings['comet'], 'zero_rule': 'empty or wrong language'},
        },
    )
    return segments


def load_neural(out_dir, runs, pairs):
    """Neural segment scores if they belong to these predictions and pairs, else None."""
    folder = Path(out_dir) / 'neural'
    if not (folder / 'manifest.json').exists():
        return None, None, 'not computed'
    manifest = json.loads((folder / 'manifest.json').read_text())
    expected = {k: r['sha256'] for k, r in runs.items()}
    if manifest['inputs']['predictions_sha256'] != expected:
        return None, None, 'computed for other predictions'
    if manifest['inputs']['pair_ids_sha256'] != text_sha256(pairs.pair_id):
        return None, None, 'computed for other pairs'
    segments = pd.read_csv(folder / 'segments.csv', dtype={'pair_id': str})
    comet = folder / 'comet.json'
    return segments, json.loads(comet.read_text()) if comet.exists() else None, 'ok'


# ---------------------------------------------------------------- per-model scoring


def score_block(frame, occurrences):
    """Corpus scores of one slice (overall or a category)."""
    block = {'pairs': len(frame), **corpus_scores(frame.hyp, frame.en)}
    for column in ('comet', 'e5_ref', 'e5_src'):
        if column in frame and frame[column].notna().all():
            block[column] = round(float(frame[column].mean()), 4)
    terms = term_accuracy(occurrences[occurrences.pair_id.isin(frame.pair_id)])
    block['term_accuracy_all'] = terms['all_verified']['accuracy']
    block['term_accuracy_gold'] = terms['gold']['accuracy']
    block['critical_error_rate'] = round(float(frame.critical_error.mean()), 4)
    block['critical_error_rate_confirmed'] = round(float(frame.critical_error_confirmed.mean()), 4)
    return block


def score_model(key, run, frame, occurrences, consistency, critical_table, settings, comet_info):
    categories = settings['report_categories']
    metrics = {
        'model_key': key,
        'model_id': run['model_id'],
        'run_id': run['run_id'],
        'overall': score_block(frame, occurrences),
        'by_category': {
            c: score_block(frame[frame.category == c], occurrences)
            for c in categories
            if (frame.category == c).any()
        },
        'terms': term_accuracy(occurrences),
        'term_consistency': consistency,
        'critical': critical_summary(critical_table),
        'language': {
            'empty': int(frame.empty_output.sum()),
            'wrong_language': int(frame.wrong_language.sum()),
            'detected': {str(k): int(v) for k, v in frame.lang.value_counts(dropna=False).items()},
        },
        'characters': {
            'sources_with_em_dash': int(frame.em_dash_in_source.sum()),
            'em_dash_kept': int((frame.em_dash_in_source & frame.em_dash_kept).sum()),
            'outputs_with_unexpected_characters': int((frame.unexpected_chars != '').sum()),
            'unexpected_characters': dict(Counter(''.join(frame.unexpected_chars)).most_common(20)),
        },
    }
    if comet_info:
        metrics['overall']['comet_ci95'] = comet_info['systems'][key]['ci95']
        metrics['comet'] = {
            k: comet_info[k]
            for k in ('model', 'revision', 'fp16', 'device', 'packages', 'statistics')
        }
        metrics['comet']['zeroed_segments'] = int(frame.zeroed.sum())
    return metrics


SEGMENT_COLUMNS = [
    'pair_id',
    'article_id',
    'category',
    'similarity',
    'tr',
    'en',
    'hyp',
    'empty_output',
    'lang',
    'wrong_language',
    'chrf_pp',
    'comet',
    'comet_raw',
    'zeroed',
    'e5_ref',
    'e5_src',
    'terms_verified',
    'terms_hit',
    'gold_terms',
    'gold_terms_hit',
    'critical_items',
    'critical_error',
    'critical_missing',
    'critical_error_confirmed',
    'critical_missing_confirmed',
    'em_dash_in_source',
    'em_dash_kept',
    'unexpected_chars',
]


def segment_table(joined, flags, chrf, occurrences, critical_table, neural, dash):
    frame = pd.concat([joined, flags], axis=1).assign(chrf_pp=chrf)
    used = occurrences[~occurrences.generic]
    per_pair = used.groupby('pair_id').agg(terms_verified=('hit', 'size'), terms_hit=('hit', 'sum'))
    gold = (
        used[used.gold]
        .groupby('pair_id')
        .agg(gold_terms=('hit', 'size'), gold_terms_hit=('hit', 'sum'))
    )
    frame = frame.merge(per_pair, on='pair_id', how='left').merge(gold, on='pair_id', how='left')
    for column in ('terms_verified', 'terms_hit', 'gold_terms', 'gold_terms_hit'):
        frame[column] = frame[column].fillna(0).astype(int)
    frame = frame.merge(
        critical_table.drop(columns=[c for c in critical_table if c.startswith('missing_')]),
        on='pair_id',
        validate='one_to_one',
    )
    if neural is not None:
        frame = frame.merge(neural, on='pair_id', how='left', validate='one_to_one')
    frame['em_dash_in_source'] = frame.tr.str.contains(dash, regex=False)
    frame['em_dash_kept'] = frame.hyp.str.contains(dash, regex=False)
    frame['unexpected_chars'] = [
        unexpected_characters(h, s, r)
        for h, s, r in zip(frame.hyp, frame.tr, frame.en, strict=True)
    ]
    for column in SEGMENT_COLUMNS:
        if column not in frame:
            frame[column] = np.nan
    return frame


# ---------------------------------------------------------------- report tables


def summary_row(key, metrics, consistency_key='all_verified'):
    overall = metrics['overall']
    terms = metrics['terms']
    gold_bands = terms['gold']['by_band']
    return {
        'model': key,
        'model_id': metrics['model_id'],
        'pairs': overall['pairs'],
        'BLEU': overall['BLEU']['score'],
        'chrF++': overall['chrF2++']['score'],
        'TER': overall['TER']['score'],
        'COMET': overall.get('comet'),
        'e5_ref': overall.get('e5_ref'),
        'e5_src': overall.get('e5_src'),
        'term_acc_all': terms['all_verified']['accuracy'],
        'term_acc_gold': terms['gold']['accuracy'],
        'term_acc_gold_frequent': gold_bands.get('frequent', {}).get('accuracy'),
        'term_acc_gold_rare': gold_bands.get('rare', {}).get('accuracy'),
        'term_consistency': metrics['term_consistency']['model'][consistency_key][
            'occurrence_consistency'
        ],
        'critical_error_rate': metrics['critical']['error_rate'],
        'critical_error_rate_confirmed': metrics['critical']['confirmed_error_rate'],
        'empty': metrics['language']['empty'],
        'wrong_language': metrics['language']['wrong_language'],
    }


def category_rows(key, metrics):
    rows = []
    for name, block in [('overall', metrics['overall']), *metrics['by_category'].items()]:
        rows.append(
            {
                'model': key,
                'category': name,
                'pairs': block['pairs'],
                'BLEU': block['BLEU']['score'],
                'chrF++': block['chrF2++']['score'],
                'TER': block['TER']['score'],
                'COMET': block.get('comet'),
                'e5_ref': block.get('e5_ref'),
                'term_acc_all': block['term_accuracy_all'],
                'term_acc_gold': block['term_accuracy_gold'],
                'critical_error_rate': block['critical_error_rate'],
                'critical_error_rate_confirmed': block['critical_error_rate_confirmed'],
            }
        )
    return rows


MCNEMAR_METRICS = {
    'critical_error_rate': 'critical_error',
    'critical_error_rate_confirmed': 'critical_error_confirmed',
}


def mcnemar_rows(frames):
    """Exact two-sided McNemar test of the critical error rate for every pair of models.

    Pairs are matched on pair_id. Only discordant pairs count: b = errors of system B where A
    is correct, c = errors of A where B is correct; p = two-sided binomial test of b against
    Binomial(b + c, 0.5) (p = 1 when there is no discordant pair).
    """
    from scipy.stats import binomtest

    rows = []
    for a, b in combinations(sorted(frames), 2):
        joined = frames[a].merge(frames[b], on='pair_id', suffixes=('_a', '_b'), validate='1:1')
        for metric, column in MCNEMAR_METRICS.items():
            err_a, err_b = joined[f'{column}_a'].astype(bool), joined[f'{column}_b'].astype(bool)
            only_a, only_b = int((err_a & ~err_b).sum()), int((err_b & ~err_a).sum())
            n = only_a + only_b
            p_value = binomtest(only_b, n, 0.5, alternative='two-sided').pvalue if n else 1.0
            rows.append(
                {
                    'metric': metric,
                    'system_a': a,
                    'system_b': b,
                    'score_a': round(float(err_a.mean()), 4),
                    'score_b': round(float(err_b.mean()), 4),
                    'delta_b_minus_a': round(float(err_b.mean() - err_a.mean()), 4),
                    'p_value': round(float(p_value), 4),
                    'test': 'exact McNemar (two-sided)',
                    'samples': len(joined),
                    'errors_only_a': only_a,
                    'errors_only_b': only_b,
                }
            )
    return rows


def comet_significance_rows(comet_info, samples):
    rows = []
    for pair in comet_info['pairs']:
        a, b = pair['x_name'], pair['y_name']
        rows.append(
            {
                'metric': 'COMET',
                'system_a': a,
                'system_b': b,
                'score_a': round(comet_info['systems'][a]['score'], 4),
                'score_b': round(comet_info['systems'][b]['score'], 4),
                'ci95_a': [round(v, 4) for v in comet_info['systems'][a]['ci95']],
                'ci95_b': [round(v, 4) for v in comet_info['systems'][b]['ci95']],
                'delta_b_minus_a': round(pair['delta_y_minus_x'], 4),
                'delta_ci95': [round(v, 4) for v in pair['delta_ci95']],
                'p_value': round(pair['paired_t-test']['p_value'], 4),
                'test': 'comet-compare paired t-test',
                'samples': samples,
                'bootstrap_wins_b': pair['bootstrap_resampling']['y_wins (%)'],
                'bootstrap_ties': pair['bootstrap_resampling']['ties (%)'],
            }
        )
    return rows


def speed_memory_table(runs):
    rows = []
    for key, entry in sorted(runs.items()):
        run = entry['run']
        rows.append(
            {
                'model': key,
                'model_id': run['model_id'],
                'gpu': run['gpu'],
                'dtype': run['dtype'],
                'batch_size': run['generation']['batch_size'],
                'num_beams': run['generation']['num_beams'],
                'sentences': run['data']['sentences'],
                'load_seconds': run['speed']['load_seconds'],
                'translate_seconds': run['speed']['translate_seconds'],
                'sentences_per_second': run['speed']['sentences_per_second'],
                'weights_gpu_mb': run['gpu_memory_mb']['weights'],
                'peak_gpu_mb': run['gpu_memory_mb']['peak'],
                'truncated_inputs': run['truncated_inputs'],
                'capped_outputs': run['capped_outputs'],
                'run_id': run['run_id'],
            }
        )
    return pd.DataFrame(rows)


def worst_segments(frames, n):
    rows = []
    for key, frame in frames.items():
        if frame.comet.isna().all():
            continue
        worst = frame.sort_values(['comet', 'pair_id']).head(n)
        rows.append(worst.assign(model=key, rank=range(1, len(worst) + 1)))
    if not rows:
        return pd.DataFrame()
    columns = [
        'model',
        'rank',
        'pair_id',
        'category',
        'comet',
        'comet_raw',
        'zeroed',
        'empty_output',
        'wrong_language',
        'lang',
        'chrf_pp',
        'critical_error',
        'critical_missing',
        'critical_error_confirmed',
        'unexpected_chars',
        'tr',
        'en',
        'hyp',
    ]
    return pd.concat(rows, ignore_index=True)[columns]


def dash_examples(frames, dash):
    keys = sorted(frames)
    base = frames[keys[0]]
    rows = base[base.tr.str.contains(dash, regex=False)][['pair_id', 'category', 'tr', 'en']]
    for key in keys:
        frame = frames[key].set_index('pair_id')
        rows[f'{key}_hyp'] = rows.pair_id.map(frame.hyp)
        rows[f'{key}_dash_kept'] = rows.pair_id.map(frame.em_dash_kept)
        rows[f'{key}_unexpected_chars'] = rows.pair_id.map(frame.unexpected_chars)
    return rows.reset_index(drop=True)


def critical_examples(frames, n, seed):
    rows = []
    for key, frame in sorted(frames.items()):
        flagged = frame[frame.critical_error_confirmed]
        chosen = flagged.sample(n=min(n, len(flagged)), random_state=seed).sort_values('pair_id')
        rows.append(
            chosen.assign(model=key)[
                ['model', 'pair_id', 'category', 'critical_missing_confirmed', 'tr', 'en', 'hyp']
            ]
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def robustness_table(frames, mapping):
    """Corpus scores as reported and with hypothesis and reference punctuation-normalised."""
    rows = []
    for key, frame in sorted(frames.items()):
        raw = corpus_scores(frame.hyp, frame.en)
        normalised = corpus_scores(
            [punctuation.normalise_text(h, mapping) for h in frame.hyp],
            [punctuation.normalise_text(r, mapping) for r in frame.en],
        )
        row = {'model': key, 'pairs': len(frame)}
        for name, label in (('BLEU', 'BLEU'), ('chrF2++', 'chrF++'), ('TER', 'TER')):
            row[label] = raw[name]['score']
            row[f'{label}_norm'] = normalised[name]['score']
            row[f'{label}_delta'] = round(normalised[name]['score'] - raw[name]['score'], 4)
        rows.append(row)
    return pd.DataFrame(rows)


def punctuation_table(frames):
    return punctuation.output_table(
        next(iter(frames.values())).tr.tolist(),
        next(iter(frames.values())).en.tolist(),
        {k: f.hyp.tolist() for k, f in frames.items()},
    )


def licence_table(settings):
    return pd.DataFrame(settings['licences'])


def _csv_ready(frame):
    """Lists (intervals) as 'lo–hi' text so that the CSV stays one value per cell."""
    frame = frame.copy()
    for column in frame:
        if frame[column].map(lambda v: isinstance(v, list)).any():
            frame[column] = frame[column].map(
                lambda v: f'{v[0]}–{v[1]}' if isinstance(v, list) else v
            )
    return frame


# ---------------------------------------------------------------- main step


def run_all(data_dir, results_dir, out_dir, config, sample=None):
    settings = config['evaluate']
    out_dir = Path(out_dir)
    inputs = load_inputs(data_dir, config)
    runs = load_runs(results_dir, inputs['manifest'])
    pairs = select_pairs(inputs['benchmark'], sample)
    joined = {k: join_outputs(pairs, r['predictions']) for k, r in runs.items()}
    hyps = {k: j.hyp.tolist() for k, j in joined.items()}
    neural, comet_info, neural_status = load_neural(out_dir, runs, pairs)
    base_inputs = {
        'benchmark': inputs['manifest']['name'],
        'benchmark_content_sha256': inputs['manifest']['content_sha256'],
        'data_files_sha256': inputs['files'],
        'pairs': len(pairs),
        'pair_ids_sha256': text_sha256(pairs.pair_id),
        'sample': sample,
        'neural_scores': neural_status,
        'config_evaluate_sha256': text_sha256(
            [json.dumps(settings, sort_keys=True, ensure_ascii=False)]
        ),
    }

    critical_tables = critical_check(pairs.reset_index(drop=True), hyps, settings['critical'])
    reference_texts = pairs.set_index('pair_id').en
    reference_consistency = consistency_sets(
        inputs['test_terms'][inputs['test_terms'].pair_id.isin(pairs.pair_id)],
        reference_texts,
        inputs['variants'],
    )
    languages = config['clean']['languages']
    min_words = settings['language']['min_words']
    dash = settings['error_analysis']['dash']

    frames, all_metrics = {}, {}
    for key, frame in joined.items():
        hyp_series = frame.set_index('pair_id').hyp
        occurrences = term_occurrences(inputs['test_terms'], hyp_series, inputs['variants'])
        occurrences = occurrences.merge(frame[['pair_id', 'category']], on='pair_id')
        flags = language_flags(frame.hyp, languages, min_words)
        model_neural = None
        if neural is not None:
            model_neural = neural[neural.model == key].drop(columns='model')
        segments = segment_table(
            frame,
            flags,
            sentence_chrf(frame.hyp, frame.en),
            occurrences,
            critical_tables[key],
            model_neural,
            dash,
        )
        consistency = {
            'model': consistency_sets(occurrences, hyp_series, inputs['variants']),
            'reference': reference_consistency,
        }
        metrics = score_model(
            key,
            runs[key]['run'],
            segments,
            occurrences,
            consistency,
            critical_tables[key],
            settings,
            comet_info,
        )
        metrics['critical_examples'] = (
            critical_examples({key: segments}, settings['critical']['examples_per_model'], 42)
            .drop(columns='model')
            .to_dict('records')
        )
        folder = out_dir / key
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / 'metrics.json', metrics)
        segments[SEGMENT_COLUMNS].to_csv(folder / 'segments.csv', index=False)
        write_manifest(
            folder,
            'model',
            {
                **base_inputs,
                'model_key': key,
                'run_id': runs[key]['run']['run_id'],
                'predictions_sha256': runs[key]['sha256'],
            },
        )
        frames[key], all_metrics[key] = segments, metrics

    # References: how often the human translation itself loses a source item.
    folder = out_dir / 'reference'
    folder.mkdir(parents=True, exist_ok=True)
    reference_table = critical_tables['reference'].merge(
        pairs[['pair_id', 'category', 'tr', 'en']], on='pair_id'
    )
    reference_flags = language_flags(pairs.en.tolist(), languages, min_words)
    reference_metrics = {
        'critical': critical_summary(critical_tables['reference'], confirmed=False),
        'critical_by_category': {
            c: critical_summary(
                critical_tables['reference'][pairs.category.to_numpy() == c], confirmed=False
            )
            for c in settings['report_categories']
        },
        'wrong_language_references': int(reference_flags.wrong_language.sum()),
        'term_consistency': reference_consistency,
    }
    write_json(folder / 'metrics.json', reference_metrics)
    reference_table[
        ['pair_id', 'category', 'critical_items', 'critical_error', 'critical_missing', 'tr', 'en']
    ].to_csv(folder / 'segments.csv', index=False)
    write_manifest(folder, 'reference', base_inputs)

    # Cross-model tables.
    folder = out_dir / 'comparison'
    folder.mkdir(parents=True, exist_ok=True)
    samples, seed = settings['bootstrap']['samples'], settings['bootstrap']['seed']
    significance = paired_bootstrap(
        {k: f.hyp.tolist() for k, f in frames.items()}, pairs.en.tolist(), samples, seed
    )
    if comet_info:
        significance += comet_significance_rows(comet_info, settings['comet']['num_splits'])
    significance += mcnemar_rows(
        {k: f[['pair_id', *MCNEMAR_METRICS.values()]] for k, f in frames.items()}
    )
    tables = {
        'summary': pd.DataFrame([summary_row(k, m) for k, m in all_metrics.items()]),
        'by_category': pd.DataFrame(
            [r for k, m in all_metrics.items() for r in category_rows(k, m)]
        ),
        'significance': pd.DataFrame(significance),
        'speed_memory': speed_memory_table(runs),
        'licences': licence_table(settings),
        'worst_comet': worst_segments(frames, settings['error_analysis']['worst_n']),
        'dash_examples': dash_examples(frames, dash),
        'critical_examples': critical_examples(
            frames, settings['critical']['examples_per_model'], 42
        ),
        'punctuation': punctuation_table(frames),
    }
    mapping = config.get('punctuation', {}).get('map')
    if mapping:
        tables['robustness'] = robustness_table(frames, mapping)
    for name, table in tables.items():
        _csv_ready(table).to_csv(folder / f'{name}.csv', index=False)
    write_json(
        folder / 'comparison.json',
        {
            'summary': tables['summary'].to_dict('records'),
            'by_category': tables['by_category'].to_dict('records'),
            'significance': significance,
            'robustness': tables['robustness'].to_dict('records') if mapping else None,
            'punctuation': tables['punctuation'].to_dict('records'),
            'reference': reference_metrics,
            'neural_scores': neural_status,
        },
    )
    write_manifest(
        folder,
        'comparison',
        {
            **base_inputs,
            'run_ids': {k: r['run']['run_id'] for k, r in runs.items()},
            'predictions_sha256': {k: r['sha256'] for k, r in runs.items()},
            'punctuation_map': mapping,
        },
    )
    return {'metrics': all_metrics, 'segments': frames, 'reference': reference_metrics, **tables}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=['run', 'neural'])
    parser.add_argument('--data', required=True, help='folder with the benchmark and term files')
    parser.add_argument('--results', required=True, help='folder with predictions/ and runs/')
    parser.add_argument('--out', required=True)
    parser.add_argument('--config', default=None)
    parser.add_argument('--sample', type=int, default=None, help='score N random pairs only')
    parser.add_argument('--comet-python', default=None, help='Python of the COMET environment')
    parser.add_argument('--allow-cpu', action='store_true')
    parser.add_argument('--skip-comet', action='store_true')
    parser.add_argument('--skip-e5', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.step == 'neural':
        run_neural(
            args.data,
            args.results,
            args.out,
            config,
            args.comet_python,
            args.sample,
            args.allow_cpu,
            args.skip_comet,
            args.skip_e5,
        )
        return
    result = run_all(args.data, args.results, args.out, config, args.sample)
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(result['summary'].to_string(index=False))
        print(
            result['significance'][
                ['metric', 'system_a', 'system_b', 'delta_b_minus_a', 'p_value']
            ].to_string(index=False)
        )


if __name__ == '__main__':
    main()
