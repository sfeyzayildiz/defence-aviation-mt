"""Ids and text hashes of the corpus, so that a new harvest can be checked against it.

The abstracts cannot be published here, so benchmarks/corpus_ids_v1.csv lists every sentence pair
by article, position and split, with a short SHA-256 of each side. pair_id is
<article>-<Turkish sentence>-<English sentence>.

`verify` compares a rebuilt sentence_pairs.parquet with that list and can write the pairs whose
text is still the same, with the published split. DergiPark records can change or disappear, so
fewer than 100% is normal; the numbers say how close the rebuilt corpus is.

Usage:
  python -m defence_mt.corpus_ids write --pairs <gold>/sentence_pairs.parquet
  python -m defence_mt.corpus_ids verify --pairs <new gold>/sentence_pairs.parquet [--out FILE]
      [--report docs/results]
"""

import argparse
import hashlib
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IDS = ROOT / 'benchmarks' / 'corpus_ids_v1.csv'
COLUMNS = ['pair_id', 'journal', 'category', 'split', 'tr_sha256', 'en_sha256']


def short_hash(text):
    text = ' '.join(unicodedata.normalize('NFC', text).split())
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def id_table(pairs):
    hashes = {f'{side}_sha256': pairs[side].map(short_hash) for side in ('tr', 'en')}
    table = pairs.assign(**hashes)[COLUMNS]
    return table.sort_values('pair_id').reset_index(drop=True)


def compare(published, pairs):
    """Counts per split, and the rebuilt pairs whose two sides are unchanged."""
    new = id_table(pairs.astype({'pair_id': str}))
    joined = published.merge(
        new[['pair_id', 'tr_sha256', 'en_sha256']],
        on='pair_id',
        how='left',
        suffixes=('', '_new'),
        validate='1:1',
    )
    found = joined.tr_sha256_new.notna()
    same = (joined.tr_sha256 == joined.tr_sha256_new) & (joined.en_sha256 == joined.en_sha256_new)
    counts = (
        joined.assign(found=found, same=same)
        .groupby('split')
        .agg(published=('pair_id', 'size'), same=('same', 'sum'), found=('found', 'sum'))
    )
    counts.loc['all'] = counts.sum()
    counts['changed'] = counts.found - counts.same
    counts['missing'] = counts.published - counts.found
    counts['same_share'] = (counts.same / counts.published).round(4)
    kept = pairs.astype({'pair_id': str}).drop(columns='split', errors='ignore')
    kept = kept.merge(joined.loc[same, ['pair_id', 'split']], on='pair_id')
    extra = len(set(new.pair_id) - set(published.pair_id))
    return counts[['published', 'same', 'changed', 'missing', 'same_share']], extra, kept


def summary(counts, extra):
    """One row for docs/results/. `matches` is true when the rebuilt pairs are exactly the published
    ones: same ids and same text on both sides. The split is not compared."""
    total = counts.loc['all']
    row = {
        'rebuilt_pairs': int(total.same + total.changed) + extra,
        'published_pairs': int(total.published),
        'same': int(total.same),
        'changed': int(total.changed),
        'missing': int(total.missing),
        'new': extra,
    }
    row['matches'] = row['rebuilt_pairs'] == row['published_pairs'] == row['same']
    return pd.DataFrame([row])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('step', choices=['write', 'verify'])
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--out', type=Path, help='verify: write the unchanged pairs here')
    parser.add_argument('--report', type=Path, help='verify: write rebuild_check.csv here')
    args = parser.parse_args(argv)
    pairs = pd.read_parquet(args.pairs)
    if args.step == 'write':
        table = id_table(pairs)
        table.to_csv(IDS, index=False)
        print(f'{len(table)} ids written to {IDS}')
        return
    counts, extra, kept = compare(pd.read_csv(IDS, dtype=str), pairs)
    print(counts.to_string())
    print(f'{extra} new pairs are not in the published list')
    if args.out:
        kept.to_parquet(args.out, index=False)
        print(f'{len(kept)} unchanged pairs written to {args.out}')
    if args.report:
        summary(counts, extra).to_csv(args.report / 'rebuild_check.csv', index=False)


if __name__ == '__main__':
    main()
