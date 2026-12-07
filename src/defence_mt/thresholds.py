"""Choose and check the alignment and glossary similarity thresholds from the hand labels.

Threshold samples are stratified over similarity bins, so a labelled pair stands for every
candidate in its bin (weight = candidates in the bin / labelled pairs in the bin) when precision
and recall are estimated. The threshold is the grid value with the highest weighted F1; when
several grid values tie, the middle of the widest tied run is taken so that the cut does not sit
on a single labelled pair. The glossary sample is too small for that (see glossary_report). The
alignment evaluation sample is uniform and is scored unweighted.
Recall is relative to the candidate set (mutual nearest neighbours that pass the length filter).
"""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

GRID = np.round(np.arange(0.0, 1.0, 0.01), 2)


def read_labels(gold_dir, name):
    """`{name}_labels.csv` joined with its key file; every row must carry a 0/1 label."""
    gold_dir = Path(gold_dir)
    labels = pd.read_csv(
        gold_dir / f'{name}_labels.csv', encoding='utf-8-sig', dtype={'label': str}
    )
    key = pd.read_csv(gold_dir / f'{name}_labels_key.csv', encoding='utf-8-sig')
    missing = ~labels.label.str.strip().isin(['0', '1'])
    if missing.any():
        raise ValueError(f'{name}: {int(missing.sum())} rows without a 0/1 label')
    merged = labels.merge(key, on='id', validate='one_to_one')
    if not len(merged) == len(labels) == len(key):
        raise ValueError(f'{name}: labels and key do not share the same ids')
    return merged.assign(label=merged.label.str.strip().astype(int))


def bin_weights(sample, population, bins):
    """Candidates in each labelled pair's bin divided by the labelled pairs in that bin."""
    population_bins = pd.cut(population, bins=bins, right=False).astype(str).value_counts()
    labelled_bins = sample['bin'].value_counts()
    weights = sample['bin'].map(population_bins / labelled_bins)
    if weights.isna().any():
        raise ValueError('a labelled bin does not occur in the population')
    return weights.to_numpy(dtype=float)


def scores(labels, accepted, weights=None):
    """Confusion counts, precision, recall and F1 (optionally weighted)."""
    y = np.asarray(labels, dtype=bool)
    a = np.asarray(accepted, dtype=bool)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    tp, fp = w[y & a].sum(), w[~y & a].sum()
    fn, tn = w[y & ~a].sum(), w[~y & ~a].sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        'tp': float(tp),
        'fp': float(fp),
        'fn': float(fn),
        'tn': float(tn),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
    }


def threshold_sweep(sample, weights, grid=GRID):
    rows = [
        {'threshold': float(t), **scores(sample.label, sample.similarity >= t, weights)}
        for t in grid
    ]
    return pd.DataFrame(rows)


def choose_threshold(sweep):
    """Middle grid value of the widest run of thresholds that reach the maximum F1."""
    best = np.isclose(sweep.f1.to_numpy(), sweep.f1.max())
    runs, start = [], None
    for i, is_best in enumerate([*best, False]):
        if is_best and start is None:
            start = i
        elif not is_best and start is not None:
            runs.append((start, i))
            start = None
    start, stop = max(runs, key=lambda run: run[1] - run[0])
    return float(sweep.threshold.iloc[(start + stop) // 2])


def bootstrap_intervals(labels, accepted, n_resamples=2000, seed=42):
    """Percentile 95% intervals for precision, recall and F1 over resampled labelled pairs."""
    y, a = np.asarray(labels, dtype=bool), np.asarray(accepted, dtype=bool)
    rng = np.random.default_rng(seed)
    draws = [scores(y[i], a[i]) for i in rng.integers(0, len(y), (n_resamples, len(y)))]
    frame = pd.DataFrame(draws)
    return {
        metric: [float(frame[metric].quantile(0.025)), float(frame[metric].quantile(0.975))]
        for metric in ('precision', 'recall', 'f1')
    }


def bin_table(sample):
    table = sample.groupby('bin').label.agg(labelled='size', correct='sum').reset_index()
    return table.assign(share_correct=(table.correct / table.labelled).round(3))


def alignment_report(config, con):
    """Threshold chosen on train/validation articles only; evaluated on the uniform sample.

    Labels and bin populations from test (2026) articles are left out of the choice. The
    uniform evaluation sample is kept as drawn; its scores without test articles are added.
    """
    align_config = config['align']
    labelled = read_labels(config['paths']['gold_dir'], 'alignment')
    splits = con.execute('SELECT article_id, split FROM gold_article_splits').df()
    labelled = labelled.merge(splits, on='article_id', how='left', validate='many_to_one')
    if labelled.split.isna().any():
        raise ValueError('labelled pairs from articles without a split')
    candidates = con.execute(
        'SELECT c.similarity, s.split FROM gold_alignment_candidates AS c '
        'JOIN gold_article_splits AS s USING (article_id) '
        'WHERE c.length_ratio BETWEEN $low AND $high',
        {'low': align_config['min_length_ratio'], 'high': align_config['max_length_ratio']},
    ).df()
    population = candidates.loc[candidates.split != 'test', 'similarity']

    in_threshold_sample = labelled['sample'] == 'threshold'
    selection = labelled[in_threshold_sample & (labelled.split != 'test')]
    sweep = threshold_sweep(
        selection, bin_weights(selection, population, align_config['label_bins'])
    )
    threshold = choose_threshold(sweep)

    evaluation = labelled[labelled['sample'] == 'evaluation']
    accepted = evaluation.similarity >= threshold
    result = scores(evaluation.label, accepted)
    without_test = evaluation.split != 'test'
    result_without_test = scores(evaluation.label[without_test], accepted[without_test])
    return {
        'threshold': threshold,
        'configured_threshold': align_config['similarity_threshold'],
        'selection': {
            'splits': ['train', 'validation'],
            'labelled': len(selection),
            'test_labels_left_out': int((in_threshold_sample & (labelled.split == 'test')).sum()),
            'bins': bin_table(selection).to_dict(orient='records'),
            'weighted_at_threshold': sweep[sweep.threshold == threshold].iloc[0].to_dict(),
        },
        'evaluation': {
            'labelled': len(evaluation),
            'confusion_matrix': {k: int(result[k]) for k in ('tp', 'fp', 'fn', 'tn')},
            **{k: round(result[k], 4) for k in ('precision', 'recall', 'f1')},
            'accuracy': round(float((accepted == evaluation.label.astype(bool)).mean()), 4),
            'ci95': bootstrap_intervals(evaluation.label, accepted, seed=align_config['seed']),
            'bins': bin_table(evaluation).to_dict(orient='records'),
            'without_test_articles': {
                'labelled': int(without_test.sum()),
                'confusion_matrix': {
                    k: int(result_without_test[k]) for k in ('tp', 'fp', 'fn', 'tn')
                },
                **{k: round(result_without_test[k], 4) for k in ('precision', 'recall', 'f1')},
            },
        },
        'candidates_train_validation': len(population),
        'candidates_train_validation_accepted': int((population >= threshold).sum()),
        'candidates_all': len(candidates),
        'candidates_all_accepted': int((candidates.similarity >= threshold).sum()),
    }, sweep


def glossary_report(config, con):
    """Bin-level check of the glossary threshold.

    With five labels per bin a single label can weigh several hundred pairs, so the sweep is
    read at the bin edges only and the threshold is not picked automatically.
    """
    glossary_config = config['glossary']
    configured = glossary_config['similarity_threshold']
    labelled = read_labels(config['paths']['gold_dir'], 'glossary')
    # Same pool the check sample was drawn from: matches in articles with equal term counts.
    population = con.execute(
        "SELECT similarity FROM gold_keyword_pairs WHERE status <> 'count_mismatch'"
    ).df()['similarity']
    weights = bin_weights(labelled, population, glossary_config['check_bins'])
    edges = [edge for edge in glossary_config['check_bins'] if edge < 1]
    sweep = threshold_sweep(labelled, weights, grid=edges)
    sweep['candidates_accepted'] = [int((population >= t).sum()) for t in edges]
    grid_sweep = threshold_sweep(labelled, weights)
    below = labelled[labelled.similarity < configured].label
    above = labelled[labelled.similarity >= configured].label
    return {
        'configured_threshold': configured,
        'labelled': len(labelled),
        'bins': bin_table(labelled).to_dict(orient='records'),
        'correct_below_configured': f'{int(below.sum())}/{len(below)}',
        'correct_above_configured': f'{int(above.sum())}/{len(above)}',
        'max_weight_of_one_label': round(float(weights.max()), 1),
        'fine_grid_best_threshold': choose_threshold(grid_sweep),
        'candidates': len(population),
    }, sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=['alignment', 'glossary'])
    parser.add_argument('--config', default='configs/default.yaml')
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config, encoding='utf-8'))

    con = duckdb.connect(config['paths']['database'], read_only=True)
    build = alignment_report if args.target == 'alignment' else glossary_report
    report, sweep = build(config, con)

    out_dir = Path(config['paths']['gold_dir']) / 'reports'
    out_dir.mkdir(exist_ok=True)
    sweep.round(4).to_csv(out_dir / f'{args.target}_threshold_sweep.csv', index=False)
    (out_dir / f'{args.target}_threshold.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.target == 'glossary':
        print(sweep.round(3).to_string(index=False))
    elif not np.isclose(report['threshold'], report['configured_threshold']):
        print(
            f'\nChosen threshold {report["threshold"]} differs from the configured '
            f'{report["configured_threshold"]}; update configs/default.yaml and rebuild.'
        )


if __name__ == '__main__':
    main()
