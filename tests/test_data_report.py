import pandas as pd

from defence_mt.data_report import (
    NO_LICENCE,
    funnel,
    journal_yield,
    licence_table,
    markdown,
    reference_wording,
    render,
    spelling_by_year,
    split_table,
)

SECRET = 'kuyruk'  # a word of the corpus text that must not reach the report


def tables():
    articles = pd.DataFrame(
        {
            'article_id': ['1', '2', '3', '4'],
            'journal': ['jav', 'jav', 'gbd', 'gbd'],
            'is_valid': [True, False, True, False],
            'missing_tr': [False, True, False, False],
            'missing_en': [False, False, False, True],
            'identical_abstracts': [False, False, False, False],
        }
    )
    journals = pd.DataFrame(
        {
            'journal': ['jav', 'gbd', 'ram'],
            'category': ['aviation', 'defence_security', 'aviation'],
            'licence': ['CC BY-NC 4.0', None, None],
            'licence_verified': [False, False, False],
        }
    )
    pairs = pd.DataFrame(
        [
            ('1', 'jav', 'aviation', 'train', 2020, f'Uçuş emniyeti {SECRET}', 'Flight safety'),
            ('1', 'jav', 'aviation', 'train', 2020, 'Uçak güvenliği', 'Aircraft safety'),
            (
                '1',
                'jav',
                'aviation',
                'test',
                2026,
                'Emniyet ve güvenlik',
                'Safe and secure flights',
            ),
            ('3', 'gbd', 'defence_security', 'test', 2026, "Türkiye'nin yeri", 'Türkiye today'),
            ('3', 'gbd', 'defence_security', 'train', 2020, 'Türkiye', 'Turkey then'),
        ],
        columns=['article_id', 'journal', 'category', 'split', 'year', 'tr', 'en'],
    )
    quality = pd.DataFrame(
        {
            'step': ['bronze_records', 'in_selected_journals', 'has_tr_and_en', 'valid_articles'],
            'articles': [9.0, 4.0, 2.0, 2.0],
        }
    )
    evaluation = {
        'labelled': 10,
        'confusion_matrix': {'tp': 6, 'fp': 2, 'fn': 1, 'tn': 1},
        'precision': 0.75,
        'recall': 0.857,
        'ci95': {'precision': [0.5, 1.0], 'recall': [0.6, 1.0]},
    }
    return {
        'quality': quality,
        'articles': pd.concat([articles] * 50),
        'journals': journals,
        'candidates': pairs,
        'pairs': pairs,
        'alignment': {'evaluation': evaluation},
    }


def test_funnel_counts_articles_and_pairs():
    data = tables()
    steps = funnel(data['quality'], data['candidates'], data['pairs']).set_index('Step').Count
    assert steps['Harvested records'] == 9
    assert steps['Articles with at least one aligned pair'] == 2
    assert steps['Sentence pairs kept'] == 5


def test_journal_without_records_is_kept_with_zeros():
    data = tables()
    table = journal_yield(data['articles'], data['journals'], data['pairs']).set_index('journal')
    assert table.loc['ram', ['records', 'valid', 'pairs']].tolist() == [0, 0, 0]
    assert table.loc['jav', ['records', 'valid', 'missing_tr', 'pairs']].tolist() == [
        100,
        50,
        50,
        3,
    ]


def test_missing_licence_is_reported_not_dropped():
    data = tables()
    table = licence_table(journal_yield(data['articles'], data['journals'], data['pairs']))
    table = table.set_index('licence')
    assert table.loc[NO_LICENCE, ['journals', 'pairs']].tolist() == [2, 2]
    assert table.pairs.sum() == len(data['pairs'])


def test_split_totals():
    table = split_table(tables()['pairs']).set_index('category')
    assert table.loc['all'].tolist() == [3, 0, 2]


def test_spelling_by_year():
    table = spelling_by_year(tables()['pairs']).set_index('year')
    assert table.loc[2020, ['Türkiye', 'Turkey']].tolist() == [0, 1]
    assert table.loc[2026, ['Türkiye', 'Turkey']].tolist() == [1, 0]


def test_reference_wording_skips_sentences_with_both_source_words():
    table = reference_wording(tables()['pairs']).set_index('source word')
    assert table.loc['emniyet', ['sentences', 'safety']].tolist() == [1, 1]
    assert table.loc['güvenlik', ['sentences', 'safety', 'security']].tolist() == [1, 1, 0]


def test_markdown_formats_shares_and_thousands():
    text = markdown(pd.DataFrame({'name': ['a'], 'n': [1234], 'share': [0.5]}))
    assert text.splitlines() == ['| name | n | share |', '|---|---:|---:|', '| a | 1,234 | 50.0% |']


def test_report_holds_no_corpus_text():
    data = tables()
    text = render(data)
    assert SECRET not in text
    assert not any(sentence in text for sentence in data['pairs'].en)
