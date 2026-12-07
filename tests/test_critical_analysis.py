import pandas as pd

from defence_mt.critical_analysis import (
    acronym_rendering,
    acronym_summary,
    acronym_table,
    discordant_examples,
    item_table,
    kind_breakdown,
)

PAIRS = pd.DataFrame(
    {
        'pair_id': ['p1', 'p2', 'p3'],
        'category': ['aviation', 'defence_security', 'aviation'],
        'tr': [
            'KÖİ modeli 2020 yılında %15 büyüdü.',
            'Bu çalışmada nitel yöntem kullanılmıştır.',
            'Sistem 12 km menzile sahiptir.',
        ],
        'en': [
            'The PPP model grew by 15% in 2020.',
            'A qualitative method was used in this study.',
            'The system has a range of 12 km.',
        ],
    }
)
OUTPUTS = {
    'M2': [
        'The KÖİ model grew 15% in 2020.',
        'A qualitative method was used.',
        'The system has a range of 12.',
    ],
    'M4': [
        'The PPP model grew 15% in 2019.',
        'A qualitative method was used.',
        'The system has a range of 12 km.',
    ],
}
SETTINGS = {'acronyms': {}, 'ignore_acronyms': []}


def run_parts():
    items = item_table(PAIRS, OUTPUTS, SETTINGS)
    acronyms = acronym_table(items, PAIRS, OUTPUTS)
    return items, acronyms


def test_items_mark_missing_and_confirmed():
    items, _ = run_parts()
    m4 = items[(items.model == 'M4') & items.missing].set_index('item')
    assert set(m4.index) == {'KÖİ', '2020'}
    assert m4.missing_confirmed.to_dict() == {'KÖİ': False, '2020': True}
    m2 = items[(items.model == 'M2') & items.missing]
    assert m2[['pair_id', 'kind']].values.tolist() == [['p3', 'unit']]


def test_breakdown_groups_number_acronym_other():
    items, _ = run_parts()
    table = kind_breakdown(items, len(PAIRS), ['M2', 'M4']).set_index(['model', 'scope', 'group'])
    assert table.loc[('M4', 'all', 'number'), 'pairs_with_error'] == 1
    assert table.loc[('M4', 'all', 'acronym'), 'pairs_with_error'] == 1
    assert table.loc[('M4', 'confirmed', 'acronym'), 'pairs_with_error'] == 0
    assert table.loc[('M4', 'all', 'any'), 'missing_items'] == 2
    assert table.loc[('M2', 'all', 'other'), 'pairs_with_error'] == 1
    assert table.loc[('M2', 'confirmed', 'other'), 'error_rate'] == round(1 / 3, 4)


def test_acronym_rendering_labels():
    source, reference = PAIRS.tr[0], PAIRS.en[0]
    assert acronym_rendering(source, reference, 'The PPP model') == ('reference_acronym', ['PPP'])
    assert acronym_rendering(source, reference, 'The PPA model') == ('other_acronym', ['PPA'])
    assert acronym_rendering(source, reference, 'The model') == ('not_found', [])
    # the source acronym itself (even without Turkish letters) is not a new acronym
    assert acronym_rendering(source, reference, 'The KOI model') == ('not_found', [])


def test_discordant_examples_and_summary():
    items, acronyms = run_parts()
    examples, n_only = discordant_examples(items, acronyms, PAIRS, OUTPUTS, 'M2', 'M4', 20, 42)
    assert n_only == 1
    row = examples.iloc[0]
    assert row.pair_id == 'p1'
    assert row.flagged_items == 'number: 2020; acronym: KÖİ'
    assert row.flagged_confirmed == 'number: 2020'
    assert row.acronym_rendering == 'KÖİ -> PPP (reference_acronym)'
    assert row.M2_hyp == OUTPUTS['M2'][0] and row.M4_hyp == OUTPUTS['M4'][0]
    summary = acronym_summary(acronyms, {'p1'}, 'M4').set_index(['model', 'pairs'])
    assert summary.loc[('M4', 'only_b'), 'reference_acronym'] == 1
