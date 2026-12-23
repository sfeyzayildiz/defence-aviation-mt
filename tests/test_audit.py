import pandas as pd
import pytest

from defence_mt.audit import draw, score
from defence_mt.evaluate import load_config


def pairs(n=12):
    return pd.DataFrame(
        {
            'pair_id': [f'{i}-0-0' for i in range(n)],
            'tr': [f'Hız {i + 60} km arttı.' for i in range(n)],
            'en': [f'The speed rose by {i + 60} km.' for i in range(n)],
        }
    )


def test_labels_do_not_show_the_system_or_the_flag():
    table = pairs()
    good = pd.Series(table.en.tolist(), table.pair_id)
    bad = pd.Series(['The speed rose.'] * 6 + table.en.tolist()[6:], table.pair_id)
    labels, key = draw(table, {'a': good, 'b': bad}, load_config(), flagged=3, unflagged=2)
    assert list(labels.columns) == ['row', 'tr', 'en', 'translation', 'keeps_all', 'note']
    assert key.pair_id.is_unique
    counts = key.groupby(['system', 'flagged']).size().to_dict()
    assert counts == {('a', False): 2, ('b', False): 2, ('b', True): 3}
    assert key[(key.system == 'b') & key.flagged].group_size.unique().tolist() == [6]


def key():
    return pd.DataFrame(
        {
            'row': range(1, 9),
            'pair_id': [str(i) for i in range(8)],
            'system': 'a',
            'flagged': [True] * 4 + [False] * 4,
            'group_size': [10] * 4 + [40] * 4,
        }
    )


def test_recall_weights_the_groups_by_their_size():
    labels = pd.DataFrame(
        {'row': range(1, 9), 'keeps_all': ['n', 'n', 'N ', 'y', 'n', 'y', 'y', 'y']}
    )
    table, unsure = score(labels, key(), samples=50)
    row = table.iloc[0]
    assert unsure == 0
    assert row.precision == 0.75  # 3 of 4 flags
    assert row.recall == pytest.approx(7.5 / 17.5, abs=0.001)  # 7.5 found, 10 missed


def test_empty_labels_are_refused():
    labels = pd.DataFrame({'row': range(1, 9), 'keeps_all': [None] * 8})
    with pytest.raises(ValueError, match='must be y, n'):
        score(labels, key())
