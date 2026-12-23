"""A second look at the punctuation fix (M2 against M2norm), away from the test set.

The fix was found on test outputs, so the test set cannot confirm it. Two other sources can:

  validation  1,022 pairs; the notebook saved the outputs of all four NLLB variants. The LoRA
              checkpoints were picked on these pairs, so only M2 against M2norm is a clean
              comparison here.
  training    M2 is the published model and was not fine-tuned on these pairs. Whether they were in
              its original training data is not known. LoRA models must not be scored on them.

On the training pairs only `affected` sentences are translated: the source changes under the
punctuation map, and it has a number, percentage, unit or acronym that the reference keeps. For
every other sentence M2 and M2norm get the same input, or no confirmed error is possible.

Usage:
  python -m defence_mt.punctuation_check translate --pairs <gold>/sentence_pairs.parquet
  python -m defence_mt.punctuation_check score --pairs ... --outputs <notebook outputs>
"""

import argparse
from pathlib import Path

import pandas as pd

from defence_mt import critical
from defence_mt.evaluate import critical_check, load_config, mcnemar_rows
from defence_mt.punctuation import normalise_text
from defence_mt.report import CRITICAL_METRICS, article_level

ROOT = Path(__file__).resolve().parents[2]
LONG_DASH = '[–—]'
COMPARISONS = [('M2', 'M2norm'), ('M4', 'M4norm'), ('M2', 'M4'), ('M2norm', 'M4norm')]


def affected(pairs, config):
    """Pairs whose source the map changes and where a confirmed error is possible."""
    settings, mapping = config['evaluate']['critical'], config['punctuation']['map']

    def possible(source, reference):
        _, present = critical.check_against(
            source,
            {'reference': reference},
            settings['acronyms'],
            tuple(settings['ignore_acronyms']),
        )
        return bool(present['reference'])

    keep = [
        normalise_text(tr, mapping) != tr and possible(tr, en)
        for tr, en in zip(pairs.tr, pairs.en, strict=True)
    ]
    return pairs[keep].reset_index(drop=True)


def compare(pairs, outputs, comparisons, config, name):
    """One row per comparison and error definition: counts, exact McNemar test and the interval
    from resampling whole articles. outputs maps a system to its texts, in the order of pairs."""
    flags = critical_check(pairs, outputs, config['evaluate']['critical'])
    segments = {
        k: flags[k].assign(article_id=pairs.article_id.to_numpy(), en=pairs.en.to_numpy(), hyp=hyps)
        for k, hyps in outputs.items()
    }
    intervals = article_level(segments, comparisons).set_index(['baseline', 'system', 'metric'])
    rows = []
    for a, b in comparisons:
        tests = {r['metric']: r for r in mcnemar_rows({'a': segments[a], 'b': segments[b]})}
        for metric in CRITICAL_METRICS:
            column, interval = metric.replace('_rate', ''), intervals.loc[(a, b, metric)]
            rows.append(
                {
                    'set': name,
                    'baseline': a,
                    'system': b,
                    'errors': 'confirmed' if metric.endswith('confirmed') else 'all',
                    'pairs': len(pairs),
                    'articles': pairs.article_id.nunique(),
                    'errors_baseline': int(segments[a][column].sum()),
                    'errors_system': int(segments[b][column].sum()),
                    'fixed': tests[metric]['errors_only_a'],
                    'new': tests[metric]['errors_only_b'],
                    'p_mcnemar': tests[metric]['p_value'],
                    'change_pp': interval.change,
                    'ci95_low': interval.ci95_low,
                    'ci95_high': interval.ci95_high,
                }
            )
    return pd.DataFrame(rows)


def load_hypotheses(folder, systems, pairs):
    outputs = {}
    for system in systems:
        table = pd.read_parquet(Path(folder) / f'{system}.parquet').astype({'pair_id': str})
        found = table.set_index('pair_id').hyp.reindex(pairs.pair_id)
        if found.isna().any():
            raise ValueError(f'{system}: no output for {int(found.isna().sum())} pairs')
        outputs[system] = found.tolist()
    return outputs


def by_dash(rows, outputs, config, name):
    """M2 against M2norm, split by whether the source has a long dash."""
    dash = rows.tr.str.contains(LONG_DASH).to_numpy()
    parts = []
    for label, mask in (('long dash', dash), ('no long dash', ~dash)):
        texts = {
            k: [h for h, m in zip(outputs[k], mask, strict=True) if m] for k in ('M2', 'M2norm')
        }
        part = rows[mask].reset_index(drop=True)
        parts.append(compare(part, texts, [('M2', 'M2norm')], config, f'{name}, {label}'))
    return parts


def score(pairs, outputs_dir, training, config):
    """outputs_dir: notebook outputs with predictions/ (test) and validation/, or None.
    training: folder with the translations of this module, or None."""
    parts = []
    systems = ('M2', 'M2norm', 'M4', 'M4norm')
    for split, folder in (('test', 'predictions'), ('validation', 'validation')):
        if outputs_dir:
            rows = pairs[pairs.split == split].reset_index(drop=True)
            outputs = load_hypotheses(Path(outputs_dir) / folder, systems, rows)
            parts.append(compare(rows, outputs, COMPARISONS, config, split))
            if split == 'test':
                parts += by_dash(rows, outputs, config, split)
    if training:
        rows = affected(pairs[pairs.split == 'train'], config)
        outputs = load_hypotheses(training, ('M2', 'M2norm'), rows)
        name = 'training, affected'
        parts.append(compare(rows, outputs, [('M2', 'M2norm')], config, name))
        parts += by_dash(rows, outputs, config, 'training')
    return pd.concat(parts, ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=['translate', 'score'])
    parser.add_argument('--pairs', type=Path, required=True, help='sentence_pairs.parquet')
    parser.add_argument('--work', type=Path, default=ROOT / 'data' / 'punctuation_check')
    parser.add_argument('--outputs', type=Path, help='notebook outputs')
    parser.add_argument('--ctranslate2', type=Path, help='converted model, faster on a CPU')
    parser.add_argument('--report', type=Path, help='write the score table to this folder')
    args = parser.parse_args(argv)
    config = load_config()
    pairs = pd.read_parquet(args.pairs).astype({'pair_id': str, 'article_id': str})

    if args.step == 'translate':
        from defence_mt.safety_set import MODELS, translate_ctranslate2, translate_seq2seq

        rows = affected(pairs[pairs.split == 'train'], config)
        args.work.mkdir(parents=True, exist_ok=True)
        sources = {
            'M2': rows.tr.tolist(),
            'M2norm': [normalise_text(t, config['punctuation']['map']) for t in rows.tr],
        }
        for system, texts in sources.items():
            if args.ctranslate2:
                hyps = translate_ctranslate2(texts, MODELS['M2'], args.ctranslate2)
            else:
                hyps = translate_seq2seq(texts, MODELS['M2'])
            table = pd.DataFrame({'pair_id': rows.pair_id, 'hyp': hyps})
            table.to_parquet(args.work / f'{system}.parquet', index=False)
            print(f'{system}: {len(table)} sentences', flush=True)
        return
    training = args.work if (args.work / 'M2norm.parquet').exists() else None
    if not (args.outputs or training):
        parser.error('nothing to score: give --outputs or run translate first')
    table = score(pairs, args.outputs, training, config)
    print(table.to_string(index=False))
    if args.report:
        table.to_csv(args.report / 'punctuation_check.csv', index=False)


if __name__ == '__main__':
    main()
