"""Find glossary terms in the frozen test references and draw the gold term list.

A glossary pair (TR term, EN variant) is *verified* in a test pair when the TR term occurs in
the source sentence and that EN variant occurs in the reference. Term accuracy is reported on
all verified occurrences and on the hand-checked gold list (most frequent verified pairs, only
those labelled correct; rare/frequent breakdown there). Generic words listed in
configs/generic_terms.yaml are flagged and left out of both.

Matching is on lower-cased text. Turkish words may carry suffixes, and a final k/p/t/ç may
soften before a vowel (güvenlik -> güvenliği). English words may carry a plural or possessive
ending. Words of a term may be separated by spaces or hyphens.
"""

import argparse
import json
import re
from functools import cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from defence_mt.clean import turkish_lower

SOFTENING = {'k': '[kğg]', 'p': '[pb]', 't': '[td]', 'ç': '[çc]'}
APOSTROPHE_SUFFIX = r"(?:['’]\w+)?"


def _turkish_word(surface, is_last):
    word = turkish_lower(surface)
    if len(word) <= 3 or (surface.isupper() and len(surface) > 1):
        # Short words and acronyms: whole word, optionally with an apostrophe suffix (NATO'nun).
        return re.escape(word) + APOSTROPHE_SUFFIX + r'(?!\w)'
    stem = re.escape(word[:-1]) + SOFTENING.get(word[-1], re.escape(word[-1]))
    return stem + r"[\w'’]*" if is_last else stem + r'\w*'


@cache
def turkish_pattern(term):
    """`term` keeps its surface casing so that acronyms (all capitals) match whole words."""
    words = term.split()
    parts = [_turkish_word(w, i == len(words) - 1) for i, w in enumerate(words)]
    return re.compile(r'(?<!\w)' + r'[\s-]+'.join(parts))


@cache
def english_pattern(term):
    words = [re.escape(w) for w in term.casefold().replace('-', ' ').split()]
    return re.compile(r'(?<!\w)' + r'[\s-]+'.join(words) + r"(?:s|es|['’]s)?(?!\w)")


def contains_turkish(text, term):
    return turkish_pattern(term).search(turkish_lower(text)) is not None


def contains_english(text, term):
    return english_pattern(term).search(text.casefold()) is not None


def verified_terms(pairs, glossary):
    """Rows (pair_id, tr_key, en): glossary pairs found in source and reference of a pair.

    For a TR term with several EN variants, the first variant (most frequent in the glossary)
    that occurs in the reference is taken.
    """
    rows = []
    sources = [turkish_lower(t) for t in pairs.tr]
    references = [t.casefold() for t in pairs.en]
    for entry in glossary.itertuples():
        tr_regex = turkish_pattern(entry.tr_term)
        en_regexes = [(v, english_pattern(v)) for v in entry.en_variants]
        for pair_id, source, reference in zip(pairs.pair_id, sources, references, strict=True):
            if not tr_regex.search(source):
                continue
            for variant, en_regex in en_regexes:
                if en_regex.search(reference):
                    rows.append({'pair_id': pair_id, 'tr_key': entry.tr_key, 'en': variant})
                    break
    return pd.DataFrame(rows, columns=['pair_id', 'tr_key', 'en'])


def gold_term_sample(test_terms, train_terms, glossary, size, seed):
    """The `size` most frequent verified test pairs as a blind labelling file and a key.

    Frequency band (rare/frequent) is set by how often the pair is verified in the training
    sentence pairs, split at the median of the gold list.
    """
    counts = (
        test_terms.merge(glossary[['tr_key', 'tr_term']], on='tr_key')
        .assign(article_id=lambda d: d.pair_id.str.split('-').str[0])
        .groupby(['tr_key', 'tr_term', 'en'])
        .agg(test_pairs=('pair_id', 'nunique'), test_articles=('article_id', 'nunique'))
        .reset_index()
        .sort_values(['test_pairs', 'test_articles', 'tr_key', 'en'], ascending=[0, 0, 1, 1])
        .head(size)
    )
    train_counts = train_terms.groupby(['tr_key', 'en']).pair_id.nunique().rename('train_pairs')
    gold = counts.merge(train_counts, on=['tr_key', 'en'], how='left').fillna({'train_pairs': 0})
    gold = gold.merge(
        glossary[['tr_key', 'n_articles', 'mean_similarity', 'identical_in_both']], on='tr_key'
    )
    gold['train_pairs'] = gold.train_pairs.astype(int)
    median = gold.train_pairs.median()
    gold['frequency_band'] = np.where(gold.train_pairs >= median, 'frequent', 'rare')

    gold = gold.sample(frac=1, random_state=np.random.default_rng(seed)).reset_index(drop=True)
    gold.insert(0, 'id', range(1, len(gold) + 1))
    labels = gold[['id', 'tr_term', 'en']].rename(columns={'tr_term': 'tr'}).assign(label='')
    key = gold[
        [
            'id',
            'tr_key',
            'en',
            'test_pairs',
            'test_articles',
            'train_pairs',
            'frequency_band',
            'n_articles',
            'mean_similarity',
            'identical_in_both',
        ]
    ].rename(columns={'n_articles': 'glossary_articles'})
    return labels, key


def build(config, force=False):
    paths, terms_config = config['paths'], config['terms']
    gold_dir = Path(paths['gold_dir'])
    labels_path = gold_dir / 'gold_terms_labels.csv'
    if labels_path.exists() and not force:
        existing = pd.read_csv(labels_path, dtype=str, encoding='utf-8-sig')
        if existing['label'].notna().any():
            raise SystemExit(f'{labels_path} already has labels; use --force to overwrite.')

    con = duckdb.connect(paths['database'], read_only=True)
    glossary = con.execute('SELECT * FROM gold_glossary ORDER BY tr_key').df()
    test = pd.read_parquet(gold_dir / 'benchmark_test_v1.parquet')
    train = con.execute(
        "SELECT pair_id, tr, en FROM gold_sentence_pairs WHERE split = 'train' ORDER BY pair_id"
    ).df()

    test_terms = verified_terms(test, glossary)
    train_terms = verified_terms(train, glossary)
    test_terms.to_parquet(gold_dir / 'test_terms.parquet', index=False)

    labels, key = gold_term_sample(
        test_terms, train_terms, glossary, terms_config['gold_size'], terms_config['seed']
    )
    labels.to_csv(labels_path, index=False, encoding='utf-8-sig')
    key.to_csv(gold_dir / 'gold_terms_key.csv', index=False)
    return test_terms, key


def load_generic_terms(path):
    """All tr_key values of configs/generic_terms.yaml, whatever their group."""
    groups = yaml.safe_load(open(path, encoding='utf-8'))
    return {' '.join(turkish_lower(term).split()) for terms in groups.values() for term in terms}


def read_gold_terms(gold_dir):
    """Labelled gold list joined with its key; every row must carry a 0/1 label."""
    gold_dir = Path(gold_dir)
    labels = pd.read_csv(
        gold_dir / 'gold_terms_labels.csv', encoding='utf-8-sig', dtype={'label': str}
    )
    key = pd.read_csv(gold_dir / 'gold_terms_key.csv', encoding='utf-8-sig')
    if not labels.label.str.strip().isin(['0', '1']).all():
        raise ValueError('gold_terms_labels.csv has rows without a 0/1 label')
    gold = labels.drop(columns='en').merge(key, on='id', validate='one_to_one')
    if not len(gold) == len(labels) == len(key):
        raise ValueError('gold term labels and key do not share the same ids')
    return gold.assign(label=gold.label.str.strip().astype(int))


ANNOTATION_COLUMNS = ['generic', 'gold', 'frequency_band']


def gold_bands(gold, generic):
    """Correct, non-generic gold pairs with a rare/frequent band split at their median.

    The band in the key file was set before generic words were removed; most of those words
    are frequent, so the band is recomputed on the pairs that are actually scored.
    """
    used = gold[(gold.label == 1) & ~gold.tr_key.isin(generic)]
    median = used.train_pairs.median()
    return used.assign(
        frequency_band=np.where(used.train_pairs >= median, 'frequent', 'rare'),
        band_median_train_pairs=median,
    )


def annotate_test_terms(test_terms, gold, generic):
    """Flag generic terms and occurrences of correct, non-generic gold pairs with their band."""
    correct = gold_bands(gold, generic)[['tr_key', 'en', 'frequency_band']].assign(gold=True)
    annotated = test_terms.drop(columns=ANNOTATION_COLUMNS, errors='ignore').merge(
        correct, on=['tr_key', 'en'], how='left', validate='many_to_one'
    )
    return annotated.assign(
        generic=annotated.tr_key.isin(generic),
        gold=annotated.gold.fillna(False).astype(bool),
    )[['pair_id', 'tr_key', 'en', *ANNOTATION_COLUMNS]]


def term_set_summary(annotated, gold, generic, glossary_keys):
    """Sizes of the two term-accuracy sets and what the generic word list removes."""

    def size(frame):
        return {
            'occurrences': len(frame),
            'terms': int(frame.tr_key.nunique()),
            'test_pairs': int(frame.pair_id.nunique()),
        }

    kept = annotated[~annotated.generic]
    correct = gold[gold.label == 1]
    gold_kept = kept[kept.gold]
    return {
        'generic_list': {
            'entries': len(generic),
            'not_in_glossary': sorted(generic - set(glossary_keys)),
        },
        'all_verified': {
            'before': size(annotated),
            'removed_generic': size(annotated[annotated.generic]),
            'used': size(kept),
        },
        'gold': {
            'labelled_pairs': len(gold),
            'correct_pairs': len(correct),
            'wrong_pairs': gold.loc[gold.label == 0, ['tr_key', 'en']].values.tolist(),
            'correct_pairs_removed_generic': int(correct.tr_key.isin(generic).sum()),
            'used_pairs': int((~correct.tr_key.isin(generic)).sum()),
            'band_median_train_pairs': float(gold_bands(gold, generic).train_pairs.median()),
            'used': size(gold_kept),
            'used_by_band': {
                band: {
                    **size(frame),
                    'pairs': int(frame[['tr_key', 'en']].drop_duplicates().shape[0]),
                }
                for band, frame in gold_kept.groupby('frequency_band')
            },
        },
    }


def annotate(config):
    paths = config['paths']
    gold_dir = Path(paths['gold_dir'])
    generic = load_generic_terms(config['terms']['generic_terms'])
    gold = read_gold_terms(gold_dir)
    test_terms = pd.read_parquet(gold_dir / 'test_terms.parquet')
    annotated = annotate_test_terms(test_terms, gold, generic)
    annotated.to_parquet(gold_dir / 'test_terms.parquet', index=False)

    con = duckdb.connect(paths['database'], read_only=True)
    glossary_keys = [row[0] for row in con.execute('SELECT tr_key FROM gold_glossary').fetchall()]
    summary = term_set_summary(annotated, gold, generic, glossary_keys)
    reports = gold_dir / 'reports'
    reports.mkdir(exist_ok=True)
    (reports / 'term_sets.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['sample', 'annotate'])
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--force', action='store_true', help='overwrite a labelled gold list')
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config, encoding='utf-8'))
    if args.command == 'annotate':
        print(json.dumps(annotate(config), indent=2, ensure_ascii=False))
        return
    test_terms, key = build(config, args.force)
    print(
        f'verified occurrences: {len(test_terms)} in {test_terms.pair_id.nunique()} test pairs, '
        f'{test_terms.tr_key.nunique()} terms'
    )
    print(key.sort_values('test_pairs', ascending=False).to_string(index=False))


if __name__ == '__main__':
    main()
