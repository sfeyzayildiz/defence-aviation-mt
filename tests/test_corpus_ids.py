import pandas as pd

from defence_mt import corpus_ids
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


def test_verify_saves_whether_the_rebuild_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus_ids, 'IDS', tmp_path / 'ids.csv')
    id_table(pairs()).to_csv(corpus_ids.IDS, index=False)

    def saved(rebuilt):
        rebuilt.to_parquet(tmp_path / 'pairs.parquet', index=False)
        corpus_ids.main(
            ['verify', '--pairs', str(tmp_path / 'pairs.parquet'), '--report', str(tmp_path)]
        )
        return pd.read_csv(tmp_path / 'rebuild_check.csv').iloc[0].tolist()

    # rebuilt, published, same, changed, missing, new, matches
    assert saved(pairs()) == [3, 3, 3, 0, 0, 0, True]
    # One text differs, one pair is gone and one is new: the same number of pairs is not a match.
    other = pairs().assign(pair_id=['1-0-0', '1-1-1', '9-0-0'], en=['One.', 'Too.', 'Three.'])
    assert saved(other) == [3, 3, 1, 1, 1, 1, False]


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
