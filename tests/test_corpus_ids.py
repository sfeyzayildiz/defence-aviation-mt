import pandas as pd

from defence_mt.corpus_ids import IDS, compare, id_table, short_hash


def pairs():
    return pd.DataFrame(
        {
            'pair_id': ['1-0-0', '1-1-1', '2-0-0'],
            'journal': 'jar',
            'category': 'aviation',
            'split': ['train', 'train', 'test'],
            'tr': ['Bir.', 'İki.', 'Üç.'],
            'en': ['One.', 'Two.', 'Three.'],
        }
    )


def test_hash_ignores_spacing_and_unicode_form():
    assert short_hash('Uçuş  emniyeti') == short_hash('Uc\u0327us\u0327 emniyeti ')


def test_changed_and_missing_pairs_are_counted_and_left_out():
    published = id_table(pairs())
    rebuilt = pairs().iloc[[0, 1]].assign(en=['One.', 'Too.'], split='validation')
    counts, extra, kept = compare(published, rebuilt)
    assert counts.loc['all', ['same', 'changed', 'missing']].tolist() == [1, 1, 1]
    assert extra == 0
    assert kept.pair_id.tolist() == ['1-0-0']
    assert kept.split.tolist() == ['train']  # the published split, not the new one


def test_published_list_has_the_documented_sizes_and_no_text():
    table = pd.read_csv(IDS, dtype=str)
    assert table.pair_id.is_unique
    assert table.split.value_counts().to_dict() == {'train': 7611, 'validation': 1022, 'test': 878}
    assert list(table.columns) == [
        'pair_id',
        'journal',
        'category',
        'split',
        'tr_sha256',
        'en_sha256',
    ]
