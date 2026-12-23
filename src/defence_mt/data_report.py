"""Data report: what is in the corpus, what was lost on the way and what is wrong with it.

Reads the silver and gold tables and writes docs/data_report.md. The corpus cannot be published, so
the report holds counts only: no sentence, title or abstract is written to it.

Usage:
  python -m defence_mt.data_report [--data data] [--out docs/data_report.md]
"""

import argparse
import json
import textwrap
from pathlib import Path

import pandas as pd

from defence_mt.gate import EMNIYET, ROOT
from defence_mt.safety_set import GUVENLIK, wording

NO_LICENCE = 'none shown'
PROBLEMS = {
    'missing_tr': 'No Turkish abstract',
    'missing_en': 'No English abstract',
    'identical_abstracts': 'Same text in both languages',
}
SPLITS = ['train', 'validation', 'test']


def load(data):
    data = Path(data)
    tables = {
        'quality': data / 'silver' / 'quality.parquet',
        'articles': data / 'silver' / 'articles.parquet',
        'journals': data / 'silver' / 'journals.parquet',
        'candidates': data / 'gold' / 'alignment_candidates.parquet',
        'pairs': data / 'gold' / 'sentence_pairs.parquet',
    }
    loaded = {name: pd.read_parquet(path) for name, path in tables.items()}
    report = data / 'gold' / 'reports' / 'alignment_threshold.json'
    loaded['alignment'] = json.loads(report.read_text())
    return loaded


# ---------------------------------------------------------------- tables


def funnel(quality, candidates, pairs):
    steps = quality.set_index('step').articles
    return pd.DataFrame(
        [
            ('Harvested records', steps['bronze_records']),
            ('Records in the selected journals', steps['in_selected_journals']),
            ('Records with a Turkish and an English abstract', steps['has_tr_and_en']),
            ('Valid articles', steps['valid_articles']),
            ('Articles with at least one aligned pair', pairs.article_id.nunique()),
            ('Candidate sentence pairs', len(candidates)),
            ('Sentence pairs kept', len(pairs)),
        ],
        columns=['Step', 'Count'],
    ).astype({'Count': int})


def journal_yield(articles, journals, pairs):
    """One row per journal, largest first. A record can have more than one problem."""
    grouped = articles.groupby('journal')
    table = grouped.agg(
        records=('article_id', 'size'),
        valid=('is_valid', 'sum'),
        **{p: (p, 'sum') for p in PROBLEMS},
    )
    table['pairs'] = pairs.groupby('journal').size()
    table = journals.set_index('journal')[['category', 'licence']].join(table)
    table['licence'] = table.licence.fillna(NO_LICENCE)
    counts = ['records', 'valid', *PROBLEMS, 'pairs']
    table[counts] = table[counts].fillna(0).astype(int)
    return table.sort_values(['pairs', 'records'], ascending=False).reset_index()


def licence_table(yields):
    grouped = yields.groupby('licence').agg(journals=('journal', 'size'), pairs=('pairs', 'sum'))
    grouped['share'] = grouped.pairs / grouped.pairs.sum()
    return grouped.reset_index()


def split_table(pairs):
    table = pairs.groupby(['category', 'split']).size().unstack(fill_value=0)
    table = table.reindex(columns=SPLITS, fill_value=0)
    table.loc['all'] = table.sum()
    return table.reset_index()


def spelling_by_year(pairs):
    """How the reference writes the country name when the source has "Türkiye"."""
    part = pairs[pairs.tr.str.contains(r'\bTürkiye')]
    table = pd.DataFrame(
        {
            'year': part.year.astype('Int64'),
            'sentences': 1,
            'Türkiye': part.en.str.contains(r'\bTürkiye').astype(int),
            'Turkey': part.en.str.contains(r'\bTurkey\b').astype(int),
        }
    )
    return table.groupby('year').sum().reset_index()


def reference_wording(pairs):
    """Safety and security words of the human translators in the aviation part."""
    aviation = pairs[pairs.category == 'aviation']
    emniyet, guvenlik = (aviation.tr.str.contains(p) for p in (EMNIYET, GUVENLIK))
    rows = []
    for word, mask in (('emniyet', emniyet & ~guvenlik), ('güvenlik', guvenlik & ~emniyet)):
        counts = aviation.en[mask].map(wording).value_counts()
        rows.append(
            {
                'source word': word,
                'sentences': int(mask.sum()),
                **{k: int(counts.get(k, 0)) for k in ('safety', 'security', 'both', 'neither')},
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- text


def markdown(table):
    def cell(value):
        if isinstance(value, float):
            return f'{value:.1%}'
        return str(value) if isinstance(value, str) else f'{value:,}'

    numeric = [pd.api.types.is_numeric_dtype(table[c]) for c in table.columns]
    lines = [
        '| ' + ' | '.join(map(str, table.columns)) + ' |',
        '|' + '|'.join('---:' if n else '---' for n in numeric) + '|',
    ]
    for row in table.astype(object).itertuples(index=False):
        lines.append('| ' + ' | '.join(cell(v) for v in row) + ' |')
    return '\n'.join(lines)


def wrap(text, width=100):
    """Refill the paragraphs, whose length depends on the numbers in them."""
    blocks = text.strip().split('\n\n')
    kept = ('|', '#', '- ')
    return '\n\n'.join(b if b.startswith(kept) else textwrap.fill(b, width) for b in blocks) + '\n'


def render(tables):
    articles, pairs = tables['articles'], tables['pairs']
    yields = journal_yield(articles, tables['journals'], pairs)
    licences = licence_table(yields)
    unlicensed = licences[licences.licence == NO_LICENCE].iloc[0]
    unlicensed_with_pairs = int(((yields.licence == NO_LICENCE) & (yields.pairs > 0)).sum())
    years = spelling_by_year(pairs)
    years = years.assign(year=years.year.astype(str))
    words = reference_wording(pairs)
    guvenlik = words.set_index('source word').loc['güvenlik']
    check = tables['alignment']['evaluation']
    matrix, ci = check['confusion_matrix'], check['ci95']
    lost = len(articles) - int(articles.is_valid.sum())
    worst = yields[yields.records >= 100].assign(rate=lambda t: t.valid / t.records)
    worst = worst.sort_values('rate').iloc[0]
    length = {side: pairs[side].str.split().str.len().median() for side in ('tr', 'en')}
    checked = tables['journals'].licence_verified.sum()

    yield_columns = {
        'journal': 'Journal',
        'category': 'Sub-domain',
        'records': 'Records',
        'valid': 'Valid',
        **PROBLEMS,
        'pairs': 'Pairs',
        'licence': 'Licence',
    }
    licence_columns = {'licence': 'Licence', 'journals': 'Journals', 'pairs': 'Pairs'}
    return wrap(f"""# Data report

Written by `python -m defence_mt.data_report` from the silver and gold tables. Counts only: the
corpus text is not published (see [Licences](#licences)).

## From records to sentence pairs

{markdown(funnel(tables['quality'], tables['candidates'], pairs))}

The median sentence has {length['tr']:.0f} words in Turkish and {length['en']:.0f} in English.

## Where records are lost

{lost:,} of {len(articles):,} records are not usable. Most have no abstract in one of the two
languages. The loss is uneven: `{worst.journal}` keeps {worst.valid} of {worst.records} records, so
the corpus says less about this journal than its size suggests. I did not check whether the missing
abstracts exist on the article pages; only the OAI-PMH records were read.

A record can have more than one problem.

{markdown(yields[list(yield_columns)].rename(columns=yield_columns))}

## Splits

Sentence pairs per sub-domain. Splits are made by article. The test set holds only articles
published in 2026, and it was frozen before any model was run.

{markdown(split_table(pairs).rename(columns={'category': 'Sub-domain'}))}

## Alignment quality

Checked on {check['labelled']} randomly drawn candidate pairs that I labelled without seeing the
score: {matrix['tp']} correct pairs kept, {matrix['fp']} wrong pairs kept, {matrix['fn']} correct
pairs dropped, {matrix['tn']} wrong pairs dropped. Precision is {check['precision']:.2f} (95% CI
{ci['precision'][0]:.2f} to {ci['precision'][1]:.2f}) and recall {check['recall']:.2f}
({ci['recall'][0]:.2f} to {ci['recall'][1]:.2f}).

So roughly one kept pair in {1 / (1 - check['precision']):.0f} may be wrong, also in the test
set. The sample is small and the interval is wide.

## The references are not consistent

This limits what any score on this corpus can mean.

**Safety and security.** In Turkish aviation terms `emniyet` is safety and `güvenlik` is security.
The table counts the words in the human translation of aviation sentences that have only one of the
two. `güvenlik` becomes "safety" in {guvenlik.safety} of {guvenlik.sentences} sentences. The counts
do not show whether the author or the translator used the word loosely.

{markdown(words.rename(columns={'source word': 'Source word', 'sentences': 'Sentences'}))}

**Türkiye or Turkey.** Sentences with "Türkiye" in the source, by year of publication. The
references moved to the new spelling after 2021, so a model trained on older text is marked down
for writing "Turkey".

{markdown(years.rename(columns={'year': 'Year', 'sentences': 'Sentences'}))}

## Licences

{markdown(licences.assign(Share=licences.share).drop(columns='share').rename(columns=licence_columns))}

{unlicensed.journals} of {len(yields)} journals show no licence on their DergiPark page.
{unlicensed_with_pairs} of them contribute {unlicensed.pairs:,} pairs. The other
{len(yields) - unlicensed.journals} have CC BY-NC type licences, some of which do not allow
derivatives. This is why the repository has the code, the ids and the checksums, but not the text.
The licences were read from the journal pages by a script; {checked} of {len(yields)} were checked
by hand.

## Known problems

- **One annotator.** One person labelled the alignment sample. There is no second
  annotator and no agreement score.
- **Journals were chosen by hand** from the harvested list, so the corpus is not a random sample of
  Turkish defence and aviation writing.
- **Abstracts only.** Manuals, reports and spoken language are not covered.
- **Direction is unknown.** The records do not say which abstract was written first, or whether the
  English one was itself machine translated.
""")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--out', type=Path, default=ROOT / 'docs' / 'data_report.md')
    args = parser.parse_args(argv)
    text = render(load(args.data))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f'written to {args.out}')


if __name__ == '__main__':
    main()
