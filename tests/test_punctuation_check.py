import pandas as pd
import pytest

from defence_mt.evaluate import load_config
from defence_mt.punctuation_check import affected, compare, load_hypotheses

CONFIG = load_config()


def pairs():
    return pd.DataFrame(
        {
            'pair_id': ['1-0-0', '1-1-1', '2-0-0', '2-1-1'],
            'article_id': ['1', '1', '2', '2'],
            'tr': [
                'Hız 10–20 km arttı.',
                'Hız 10-20 km arttı.',
                'Türkiye’nin rolü incelendi.',
                'NATO’nun 3 üyesi seçildi.',
            ],
            'en': [
                'The speed rose by 10–20 km.',
                'The speed rose by 10-20 km.',
                'The role of Türkiye was studied.',
                'Three members of NATO were chosen.',
            ],
        }
    )


def test_affected_needs_a_changed_source_and_an_item_in_the_reference():
    assert affected(pairs(), CONFIG).pair_id.tolist() == ['1-0-0', '2-1-1']


def test_compare_counts_fixed_and_new_errors():
    rows = affected(pairs(), CONFIG)
    outputs = {
        'M2': ['The speed rose by 1020 km.', 'Three NATO members were chosen.'],
        'M2norm': ['The speed rose by 10-20 km.', 'Members of NATO were chosen.'],
    }
    table = compare(rows, outputs, [('M2', 'M2norm')], CONFIG, 'toy')
    row = table[table.errors == 'confirmed'].iloc[0]
    assert (row.errors_baseline, row.errors_system, row.fixed, row.new) == (1, 1, 1, 1)
    assert row.p_mcnemar == 1.0
    assert row.articles == 2


def test_load_hypotheses_stops_on_a_missing_pair(tmp_path):
    pd.DataFrame({'pair_id': ['1-0-0'], 'hyp': ['x']}).to_parquet(tmp_path / 'M2.parquet')
    with pytest.raises(ValueError, match='no output for 3 pairs'):
        load_hypotheses(tmp_path, ['M2'], pairs())
