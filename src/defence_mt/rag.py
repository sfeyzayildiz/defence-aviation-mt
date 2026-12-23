"""Do translation examples help a local LLM? Three ways to translate the same sentences:

  plain    the sentence alone
  random   with k random training pairs in front, to see what examples do on their own
  rag      with the k most similar training pairs in front (LaBSE vectors, FAISS index)

Examples come from training articles only, and never from the article of the sentence itself. They
are given as earlier turns of the chat, so each turn keeps the prompt format of TranslateGemma.

The sentences are the frozen test set and the safety/security set (safety_set.py). The LLM was
not fine-tuned here. The full contrast set is used only for within-TranslateGemma comparisons.

Fixed before the first run with examples: rag helps if fewer outputs of the safety/security set
are confused than with plain (exact McNemar test, p < 0.05) and chrF++ on the test set shows no
significant drop (the 95% interval of the difference is not entirely below zero).

Usage, in this order (embed and examples are apart because PyTorch and FAISS can clash on macOS):
  python -m defence_mt.rag embed --gold <gold>
  python -m defence_mt.rag examples --gold <gold>
  python -m defence_mt.rag translate --gold <gold> --mode plain|random|rag    can be resumed
  python -m defence_mt.rag score --gold <gold>
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from defence_mt.gate import ROOT
from defence_mt.safety_set import OLLAMA, SET_PATH, TRANSLATEGEMMA_PROMPT, outcome, score

MODES = ('plain', 'random', 'rag')
SEED = 42
# LLM against the best LoRA model on the frozen test set. Exploratory: added after the RAG results.
SYSTEM_COMPARISONS = [('M4norm', 'plain'), ('M4norm', 'rag'), ('M2norm', 'plain')]


def load_pairs(gold):
    pairs = pd.read_parquet(Path(gold) / 'sentence_pairs.parquet')
    return pairs.astype({'pair_id': str, 'article_id': str})


def load_contrast():
    return pd.read_csv(SET_PATH, dtype={'pair_id': str, 'article_id': str})


def split_pairs(pairs, contrast):
    """(training pairs to take examples from, sentences to translate)."""
    if not pairs.pair_id.is_unique or not contrast.pair_id.is_unique:
        raise ValueError('duplicate pair IDs')
    if not contrast.pair_id.isin(pairs.pair_id).all():
        raise ValueError('contrast set IDs missing from corpus')
    if pairs.article_id.isna().any():
        raise ValueError('missing article ID')
    wanted = (pairs.split == 'test') | pairs.pair_id.isin(contrast.pair_id)
    train = pairs[pairs.split == 'train']
    if 'test_overlap' in train:
        # Same rule as for LoRA: no training pair that nearly repeats a test sentence (align.py).
        train = train[~train.test_overlap.astype(bool)]
    return train.reset_index(drop=True), pairs[wanted].reset_index(drop=True)


# ---------------------------------------------------------------- examples


def random_rows(query_articles, train_articles, k, seed=SEED):
    """k random rows for each query, none from its own article."""
    rng = np.random.default_rng(seed)
    train_articles = np.asarray(train_articles)
    return [
        rng.choice(np.flatnonzero(train_articles != article), size=k, replace=False).tolist()
        for article in query_articles
    ]


def similar_rows(train_vectors, query_vectors, query_articles, train_articles, k):
    import faiss

    from defence_mt.retrieval import retrieve

    # Exact search. The vectors have length 1, so the inner product is the cosine similarity.
    index = faiss.IndexFlatIP(train_vectors.shape[1])
    index.add(train_vectors.astype('float32'))
    return retrieve(index, query_vectors.astype('float32'), query_articles, train_articles, k)


def example_table(rows, queries, train):
    """Pair ids of the examples, one row per sentence, nearest first. Checks for leaks."""
    article = train.article_id.tolist()
    for own, found in zip(queries.article_id, rows, strict=True):
        if (
            not len(found)
            or len(set(found)) != len(found)
            or min(found) < 0
            or max(found) >= len(train)
        ):
            raise ValueError('invalid example rows')
        if own in {article[r] for r in found}:
            raise ValueError(f'example from the own article {own}')
    ids = train.pair_id.tolist()
    return pd.DataFrame(
        {'pair_id': queries.pair_id, 'examples': [[ids[r] for r in found] for found in rows]}
    )


# ---------------------------------------------------------------- translation


def messages(text, examples=()):
    """Chat turns for one sentence. examples: (tr, en) pairs, nearest first; the nearest is put
    last, next to the sentence."""
    turns = []
    for source, target in reversed(examples):
        turns.append({'role': 'user', 'content': TRANSLATEGEMMA_PROMPT.format(text=source)})
        turns.append({'role': 'assistant', 'content': target})
    return [*turns, {'role': 'user', 'content': TRANSLATEGEMMA_PROMPT.format(text=text)}]


def ask(turns, model, url=OLLAMA):
    options = {'temperature': 0, 'seed': SEED, 'num_predict': 400, 'num_ctx': 8192}
    body = {'model': model, 'messages': turns, 'stream': False, 'options': options}
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {'Content-Type': 'application/json'}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)['message']['content'].strip()


def translate(queries, examples, train, path, model, answer=ask):
    """Append one JSON line per sentence to path. Sentences already in the file are skipped, but
    only if they were translated with the same model and examples."""
    path = Path(path)
    texts = train.set_index('pair_id')[['tr', 'en']]
    done = {r['pair_id']: r for r in read_lines(path)} if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as file:
        for number, query in enumerate(queries.itertuples(), 1):
            ids = examples.get(query.pair_id, [])
            if query.pair_id in done:
                if (done[query.pair_id]['model'], done[query.pair_id]['examples']) != (model, ids):
                    raise ValueError(f'{path} has other settings; move it away and start again')
                continue
            shown = [tuple(texts.loc[i]) for i in ids]
            row = {
                'pair_id': query.pair_id,
                'model': model,
                'examples': ids,
                'hyp': answer(messages(query.tr, shown), model),
            }
            file.write(json.dumps(row, ensure_ascii=False) + '\n')
            file.flush()
            if number % 20 == 0:
                print(f'{number}/{len(queries)}', flush=True)


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


# ---------------------------------------------------------------- scores


def compare_confusion(contrast, baseline, other):
    """Paired comparison on the safety/security set: sentences that only one side confuses."""
    from scipy.stats import binomtest

    def confused(hyps):
        texts = hyps[contrast.pair_id]
        return np.array(
            [outcome(g, h) == 'confused' for g, h in zip(contrast.group, texts, strict=True)]
        )

    a, b = confused(baseline), confused(other)
    fixed, broken = a & ~b, b & ~a
    n = int(fixed.sum() + broken.sum())
    # Sensitivity analysis: keep the sentences of each article together when resampling.
    grouped = (
        pd.DataFrame(
            {'article': contrast.article_id.to_numpy(), 'delta': b.astype(int) - a.astype(int)}
        )
        .groupby('article')
        .delta.agg(['sum', 'size'])
        .to_numpy()
    )
    draws = np.random.default_rng(SEED).integers(len(grouped), size=(5000, len(grouped)))
    totals = grouped[draws].sum(axis=1)
    low, high = np.percentile(100 * totals[:, 0] / totals[:, 1], [2.5, 97.5])
    return {
        'confused_baseline': int(a.sum()),
        'confused': int(b.sum()),
        'fixed': int(fixed.sum()),
        'broken': int(broken.sum()),
        'articles_fixed': contrast.article_id[fixed].nunique(),
        'articles_broken': contrast.article_id[broken].nunique(),
        'p_mcnemar': float(binomtest(int(fixed.sum()), n).pvalue) if n else 1.0,
        'change_pp': round(100 * (b.mean() - a.mean()), 3),
        'article_ci_low_pp': round(float(low), 3),
        'article_ci_high_pp': round(float(high), 3),
    }


def benchmark_scores(test, terms, outputs):
    """Quality, terms and critical errors on the frozen test set, and chrF++ against plain."""
    from defence_mt import evaluate

    config = evaluate.load_config()['evaluate']
    texts = {mode: hyp[test.pair_id].tolist() for mode, hyp in outputs.items()}
    critical = evaluate.critical_check(test, texts, config['critical'])
    variants = terms.groupby('tr_key').en.unique().to_dict()
    rows = []
    for mode, hyps in texts.items():
        occurrences = evaluate.term_occurrences(terms, outputs[mode], variants)
        row = {
            'mode': mode,
            'pairs': len(test),
            **{name: s['score'] for name, s in evaluate.corpus_scores(hyps, test.en).items()},
            'term_accuracy': evaluate.term_accuracy(occurrences)['all_verified']['accuracy'],
            'confirmed_count': int(critical[mode].critical_error_confirmed.sum()),
            'critical_errors': round(critical[mode].critical_error.mean(), 4),
            'critical_errors_confirmed': round(critical[mode].critical_error_confirmed.mean(), 4),
        }
        if mode != 'plain':
            systems = {'plain': texts['plain'], mode: hyps}
            tests = evaluate.paired_bootstrap(systems, test.en, **config['bootstrap'])
            chrf = next(t for t in tests if t['metric'] == 'chrF2++')
            row |= {
                'chrf_change': chrf['delta_b_minus_a'],
                'chrf_ci_low': chrf['delta_ci95'][0],
                'chrf_ci_high': chrf['delta_ci95'][1],
            }
        rows.append(row)
    return pd.DataFrame(rows)


def quality_tests(test, outputs):
    """sacreBLEU paired bootstrap between every two modes on the frozen test set."""
    from defence_mt import evaluate

    systems = {mode: hyp[test.pair_id].tolist() for mode, hyp in outputs.items()}
    bootstrap = evaluate.load_config()['evaluate']['bootstrap']
    table = pd.DataFrame(evaluate.paired_bootstrap(systems, test.en, **bootstrap))
    for column in ('ci95_a', 'ci95_b', 'delta_ci95'):
        table[column] = [f'{low} to {high}' for low, high in table[column]]
    return table


def unseen_scores(contrast, pairs, outputs):
    """The contrast sentences outside the training split, the only ones on which the fine-tuned
    model can be compared with the others."""
    from defence_mt import evaluate

    unseen = contrast[contrast.split != 'train'].reset_index(drop=True)
    references = pairs.set_index('pair_id').en.loc[unseen.pair_id].tolist()
    rows = []
    for system, hyp in outputs.items():
        texts = hyp[unseen.pair_id].tolist()
        results = [outcome(g, h) for g, h in zip(unseen.group, texts, strict=True)]
        confused = unseen.group[[r == 'confused' for r in results]].value_counts()
        rows.append(
            {
                'system': system,
                'sentences': len(unseen),
                'emniyet_confused': int(confused.get('emniyet', 0)),
                'guvenlik_confused': int(confused.get('guvenlik', 0)),
                'confused': int(confused.sum()),
                'chrF2++': evaluate.corpus_scores(texts, references)['chrF2++']['score'],
                'p_vs_plain': compare_confusion(unseen, outputs['plain'], hyp)['p_mcnemar'],
            }
        )
    return pd.DataFrame(rows)


def compare_systems(test, terms, outputs, comparisons):
    """Scores of all systems on the frozen test set, and paired tests for some of them.

    BLEU and chrF++ use the sacreBLEU paired bootstrap, critical errors the exact McNemar test.
    The intervals resample whole articles, as in docs/results/article_level.csv."""
    from defence_mt import evaluate
    from defence_mt.report import article_level

    settings = evaluate.load_config()['evaluate']
    texts = {name: hyp[test.pair_id].tolist() for name, hyp in outputs.items()}
    flags = evaluate.critical_check(test, texts, settings['critical'])
    variants = terms.groupby('tr_key').en.unique().to_dict()
    scores = []
    for name, hyps in texts.items():
        occurrences = evaluate.term_occurrences(terms, outputs[name], variants)
        scores.append(
            {
                'system': name,
                'pairs': len(test),
                **{m: s['score'] for m, s in evaluate.corpus_scores(hyps, test.en).items()},
                'term_accuracy': evaluate.term_accuracy(occurrences)['all_verified']['accuracy'],
                'critical_errors': int(flags[name].critical_error.sum()),
                'critical_errors_confirmed': int(flags[name].critical_error_confirmed.sum()),
            }
        )
    segments = {
        k: flags[k].assign(article_id=test.article_id.to_numpy(), en=test.en.to_numpy(), hyp=hyps)
        for k, hyps in texts.items()
    }
    tests = article_level(segments, comparisons)
    p_values = []
    for a, b in comparisons:
        rows = evaluate.paired_bootstrap(
            {a: texts[a], b: texts[b]}, test.en, **settings['bootstrap']
        )
        rows += evaluate.mcnemar_rows({'a': segments[a], 'b': segments[b]})
        found = {r['metric']: r['p_value'] for r in rows}
        p_values += [found[m] for m in tests[(tests.baseline == a) & (tests.system == b)].metric]
    return pd.DataFrame(scores), tests.assign(p_value=p_values)


def load_nllb(results):
    """M2norm and M4norm outputs of the notebook on validation and test sentences."""
    outputs = {}
    for key in ('M2norm', 'M4norm'):
        parts = [
            pd.read_parquet(Path(results) / folder / f'{key}.parquet')
            for folder in ('predictions', 'validation')
        ]
        table = pd.concat(parts).astype({'pair_id': str})
        outputs[key] = table.set_index('pair_id').hyp
    return outputs


def load_examples(folder, mode, queries, train, k):
    if mode == 'plain':
        return {}
    table = pd.read_parquet(Path(folder) / f'{mode}_examples.parquet')
    if not table.pair_id.is_unique or set(table.pair_id) != set(queries.pair_id):
        raise ValueError(f'{mode}: example IDs do not match query IDs')
    table = table.set_index('pair_id').loc[queries.pair_id]
    if any(len(ids) != k for ids in table.examples):
        raise ValueError(f'{mode}: expected {k} examples per query')
    # Recheck the saved IDs against the current split, including on resume.
    positions = pd.Index(train.pair_id).get_indexer(np.concatenate(table.examples.tolist()))
    example_table(positions.reshape(len(queries), k), queries, train)
    return {key: list(ids) for key, ids in table.examples.items()}


def load_outputs(folder, queries, *, train=None, k=3, model=None):
    """Reject partial or inconsistent runs before computing any results."""
    outputs = {}
    for mode in MODES:
        path = Path(folder) / f'{mode}.jsonl'
        if not path.exists() or not path.stat().st_size:
            raise ValueError(f'no translations in {path}')
        rows = pd.DataFrame(read_lines(path)).set_index('pair_id')
        missing = len(set(queries.pair_id) - set(rows.index))
        if missing:
            raise ValueError(f'{path}: {missing} sentences are not translated yet')
        if not rows.index.is_unique or len(rows) != len(queries):
            raise ValueError(f'{path}: duplicate or extra IDs')
        if model is None:
            model = rows.model.iloc[0]
        if not rows.model.eq(model).all():
            raise ValueError(f'{path}: unexpected model')
        if train is not None:
            examples = load_examples(folder, mode, queries, train, k)
            if any(ids != examples.get(p, []) for p, ids in rows.examples.items()):
                raise ValueError(f'{path}: unexpected examples')
        outputs[mode] = rows.hyp
    return outputs


def confusion_table(contrast, outputs):
    comparisons = [('plain', 'rag'), ('plain', 'random'), ('random', 'rag')]
    return pd.DataFrame(
        [
            {'baseline': a, 'mode': b, **compare_confusion(contrast, outputs[a], outputs[b])}
            for a, b in comparisons
        ]
    )


# ---------------------------------------------------------------- command line


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=['embed', 'examples', 'translate', 'score'])
    parser.add_argument('--gold', type=Path, required=True, help='folder with the gold tables')
    parser.add_argument('--work', type=Path, default=ROOT / 'data' / 'rag')
    parser.add_argument('--mode', choices=MODES)
    parser.add_argument('--model', default='translategemma:4b')
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--limit', type=int, help='translate only the first N sentences')
    parser.add_argument('--nllb', type=Path, help='notebook results, adds M2norm and M4norm')
    parser.add_argument('--report', type=Path, help='write aggregate score tables here')
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error('k must be positive')

    contrast = load_contrast()
    train, queries = split_pairs(load_pairs(args.gold), contrast)
    args.work.mkdir(parents=True, exist_ok=True)

    if args.step == 'embed':
        from defence_mt.align import embed
        from defence_mt.evaluate import load_config

        config = load_config()['align']
        for name, table in (('train', train), ('queries', queries)):
            np.save(args.work / f'{name}.npy', embed(table.tr.tolist(), config))
    elif args.step == 'examples':
        vectors = [np.load(args.work / f'{name}.npy') for name in ('train', 'queries')]
        articles = queries.article_id.tolist(), train.article_id.tolist()
        rows = {
            'rag': similar_rows(*vectors, *articles, args.k),
            'random': random_rows(*articles, args.k),
        }
        for mode, found in rows.items():
            example_table(found, queries, train).to_parquet(args.work / f'{mode}_examples.parquet')
        print(f'{args.k} examples for {len(queries)} sentences written to {args.work}')
    elif args.step == 'translate':
        if not args.mode:
            parser.error('translate needs --mode')
        examples = load_examples(args.work, args.mode, queries, train, args.k)
        path = args.work / f'{args.mode}.jsonl'
        translate(queries.head(args.limit or len(queries)), examples, train, path, args.model)
        print(f'finished: {path}')
    else:
        outputs = load_outputs(args.work, queries, train=train, k=args.k, model=args.model)
        terms = pd.read_parquet(args.gold / 'test_terms.parquet').astype({'pair_id': str})
        test = queries[queries.split == 'test']
        tables = {
            'groups': score(contrast, outputs),
            'comparisons': confusion_table(contrast, outputs),
            'scores': benchmark_scores(test, terms, outputs),
            'quality_tests': quality_tests(test, outputs),
        }
        systems = {**outputs, **(load_nllb(args.nllb) if args.nllb else {})}
        tables['unseen'] = unseen_scores(contrast, queries, systems)
        if args.nllb:
            tables['systems'], tables['system_tests'] = compare_systems(
                test, terms, systems, SYSTEM_COMPARISONS
            )
        for name, table in tables.items():
            print(table.to_string(index=False), '\n')
            if args.report:
                args.report.mkdir(parents=True, exist_ok=True)
                table.to_csv(args.report / f'rag_{name}.csv', index=False)


if __name__ == '__main__':
    main()
