"""Hand check of the critical error detector: how many flags are right, and what does it miss?

`sample` writes a file to label. It mixes flagged and unflagged translations of several systems in
random order, one system per sentence, and shows neither the system nor the flag. Only sentences
whose source has something to check (a number, percentage, unit or acronym) are drawn. The question
for every row:

  Does the translation keep every number, percentage, unit and acronym of the Turkish sentence?
  y  yes, all of them, also when written another way (İHA -> UAV, 15 -> fifteen)
  n  no: something is missing, changed, or translated into a wrong acronym
  ?  cannot say

`score` joins the labels with the key and gives, for flagged and unflagged translations apart, the
share with a real error. Precision is the share among the flagged. Recall weights both groups by
their size in the test set, so it is an estimate with a wide interval, not a count.

The label file holds corpus text and stays in the data folder.

Usage:
  python -m defence_mt.audit sample --benchmark <gold>/benchmark_test_v1.parquet \\
      --outputs M2norm=<file> M4norm=<file> rag=<file>
  python -m defence_mt.audit score [--report docs/results]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from defence_mt.evaluate import critical_check, load_config

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / 'data' / 'audit'
FLAGGED, UNFLAGGED = 20, 30  # rows per system
SEED = 42
LABELS = ('y', 'n', '?')


def read_outputs(path):
    """pair_id -> text from a Parquet table or from the JSON lines of rag.py."""
    path = Path(path)
    if path.suffix == '.jsonl':
        lines = path.read_text(encoding='utf-8').splitlines()
        table = pd.DataFrame([json.loads(line) for line in lines])
    else:
        table = pd.read_parquet(path)
    return table.astype({'pair_id': str}).set_index('pair_id').hyp


def draw(pairs, outputs, config, flagged=FLAGGED, unflagged=UNFLAGGED, seed=SEED):
    """The rows to label (no system, no flag) and their key with the group sizes."""
    texts = {k: v.loc[pairs.pair_id].fillna('').tolist() for k, v in outputs.items()}
    checks = critical_check(pairs, texts, config['evaluate']['critical'])
    rng = np.random.default_rng(seed)
    used, parts = set(), []
    for wanted, size in ((True, flagged), (False, unflagged)):
        for system in outputs:
            table = checks[system].assign(tr=pairs.tr, en=pairs.en, translation=texts[system])
            table = table[(table.critical_items > 0) & (table.critical_error == wanted)]
            free = table[~table.pair_id.isin(used)]
            chosen = free.sample(n=min(size, len(free)), random_state=rng)
            used |= set(chosen.pair_id)
            chosen = chosen.rename(columns={'critical_error_confirmed': 'confirmed'})
            parts.append(chosen.assign(system=system, flagged=wanted, group_size=len(table)))
    rows = pd.concat(parts).sample(frac=1, random_state=rng).reset_index(drop=True)
    rows.insert(0, 'row', rows.index + 1)
    labels = rows[['row', 'tr', 'en', 'translation']].assign(keeps_all='', note='')
    return labels, rows[['row', 'pair_id', 'system', 'flagged', 'confirmed', 'group_size']]


def _estimate(table):
    """Precision and recall of the flags for one system or for all of them together."""
    groups = table.groupby(['system', 'flagged']).agg(
        error=('error', 'mean'), size=('group_size', 'first')
    )
    errors = groups.error * groups['size']
    found = errors[errors.index.get_level_values('flagged')].sum()
    flagged = groups['size'][groups.index.get_level_values('flagged')].sum()
    return found / flagged, found / errors.sum() if errors.sum() else np.nan


def score(labels, key, samples=2000, seed=SEED):
    labels = labels.assign(
        keeps_all=labels.keeps_all.fillna('').astype(str).str.strip().str.lower()
    )
    wrong = sorted(set(labels.keeps_all) - {*LABELS, ''})
    if wrong:
        raise ValueError(f'labels must be y, n or ?; found {wrong}')
    # The rows are in random order, so the ones labelled so far are a random part of the sample.
    table = key.merge(labels.loc[labels.keeps_all != '', ['row', 'keeps_all']], on='row')
    if table.empty:
        raise ValueError('no row is labelled')
    unsure = int((table.keeps_all == '?').sum())
    table = table[table.keeps_all != '?'].assign(error=lambda d: d.keeps_all == 'n')
    rng = np.random.default_rng(seed)
    rows = []
    for name, part in [('all', table), *table.groupby('system')]:
        draws = [
            _estimate(
                part.groupby(['system', 'flagged']).sample(frac=1, replace=True, random_state=rng)
            )
            for _ in range(samples)
        ]
        low, high = np.nanpercentile(np.array(draws, dtype=float), [2.5, 97.5], axis=0)
        precision, recall = _estimate(part)
        flagged = part[part.flagged]
        rows.append(
            {
                'system': name,
                'flagged_checked': len(flagged),
                'flagged_errors': int(flagged.error.sum()),
                'confirmed_checked': int(flagged.confirmed.sum()),
                'confirmed_errors': int(flagged.error[flagged.confirmed].sum()),
                'unflagged_checked': int((~part.flagged).sum()),
                'unflagged_errors': int(part.error[~part.flagged].sum()),
                'precision': round(precision, 3),
                'precision_low': round(low[0], 3),
                'precision_high': round(high[0], 3),
                'recall': round(recall, 3),
                'recall_low': round(low[1], 3),
                'recall_high': round(high[1], 3),
            }
        )
    return pd.DataFrame(rows), unsure


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=['sample', 'score'])
    parser.add_argument('--benchmark', type=Path)
    parser.add_argument('--outputs', nargs='+', help='SYSTEM=FILE, Parquet or JSON lines')
    parser.add_argument('--folder', type=Path, default=FOLDER)
    parser.add_argument('--report', type=Path, help='write detector_audit.csv to this folder')
    args = parser.parse_args(argv)
    labels_path, key_path = args.folder / 'labels.csv', args.folder / 'key.csv'

    if args.step == 'sample':
        if not (args.benchmark and args.outputs):
            parser.error('sample needs --benchmark and --outputs')
        if labels_path.exists():
            parser.error(f'{labels_path} exists; move it away first so that no label is lost')
        pairs = pd.read_parquet(args.benchmark).astype({'pair_id': str}).reset_index(drop=True)
        outputs = {k: read_outputs(p) for k, p in (o.split('=', 1) for o in args.outputs)}
        labels, key = draw(pairs, outputs, load_config())
        args.folder.mkdir(parents=True, exist_ok=True)
        labels.to_csv(labels_path, index=False, encoding='utf-8-sig')
        key.to_csv(key_path, index=False)
        print(f'{len(labels)} rows to label in {labels_path}')
        return
    labels = pd.read_csv(labels_path, encoding='utf-8-sig', sep=None, engine='python')
    key = pd.read_csv(key_path)
    table, unsure = score(labels, key)
    print(table.to_string(index=False))
    print(f'{unsure} rows left out as unsure')
    if args.report:
        table.to_csv(args.report / 'detector_audit.csv', index=False)
        answers = labels[['row', 'keeps_all']].merge(key, on='row').drop(columns='row')
        answers.to_csv(args.report / 'detector_audit_labels.csv', index=False)


if __name__ == '__main__':
    main()
