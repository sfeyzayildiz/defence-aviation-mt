import numpy as np
import pandas as pd

from defence_mt.align import (
    align_candidates,
    labelling_sample,
    mutual_nearest_neighbours,
    near_duplicates,
    sentence_status,
)

CONFIG = {'min_sentence_words': 4, 'wrong_language_share': 0.6, 'mixed_min_lowercase_words': 6}


def test_mutual_nearest_neighbours_on_clear_diagonal():
    similarity = np.array([[0.9, 0.1, 0.2], [0.2, 0.8, 0.1], [0.1, 0.3, 0.7]])
    assert mutual_nearest_neighbours(similarity) == [(0, 0), (1, 1), (2, 2)]


def test_mutual_nearest_neighbours_keeps_one_side_of_a_split_sentence():
    # TR sentence 0 was translated as two EN sentences; only its best half survives.
    similarity = np.array([[0.80, 0.75], [0.20, 0.30]])
    assert mutual_nearest_neighbours(similarity) == [(0, 0)]


def test_mutual_nearest_neighbours_on_empty_and_non_square_input():
    assert mutual_nearest_neighbours(np.zeros((0, 3))) == []
    assert mutual_nearest_neighbours(np.array([[0.1, 0.9, 0.2]])) == [(0, 1)]


def test_align_candidates_skips_articles_with_one_language():
    sentences = pd.DataFrame(
        {
            'article_id': [1, 1, 2],
            'side': ['tr', 'en', 'tr'],
            'position': [0, 0, 0],
            'text': ['Radar menzili arttı.', 'Radar range increased.', 'Sadece Türkçe cümle.'],
        }
    )
    embeddings = np.eye(3)
    embeddings[1] = embeddings[0]
    candidates = align_candidates(sentences, embeddings)
    assert candidates.article_id.tolist() == [1]
    assert candidates.similarity.tolist() == [1.0]


def test_sentence_status():
    assert sentence_status('Çok kısa.', 'tr', CONFIG) == 'short'
    glued = (
        'In the experiments, it has been seen that the proposed method outperforms the others '
        'in that particular dataset.sınıflandırması sağlayan ve literatürde son zamanlarda.'
    )
    assert sentence_status(glued, 'tr', CONFIG) in {'mixed', 'wrong_language'}
    names = 'The research was applied to high school students in İstanbul, İzmir and Bursa.'
    assert sentence_status(names, 'en', CONFIG) == 'ok'
    turkish = 'Bu çalışmada insansız hava araçlarının sınır güvenliğindeki rolü incelenmiştir.'
    assert sentence_status(turkish, 'en', CONFIG) == 'wrong_language'


def test_labelling_sample_is_blind_and_uses_distinct_articles():
    rng = np.random.default_rng(0)
    candidates = pd.DataFrame(
        {
            'article_id': np.repeat(np.arange(300), 3),
            'tr_position': np.tile(np.arange(3), 300),
            'en_position': np.tile(np.arange(3), 300),
            'tr': [f'tr {i}' for i in range(900)],
            'en': [f'en {i}' for i in range(900)],
            'similarity': rng.uniform(0.3, 1.0, 900).round(4),
            'length_ratio': 1.0,
        }
    )
    config = {
        'seed': 42,
        'label_sample_size': 120,
        'label_bins': [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01],
    }
    labels, key = labelling_sample(candidates, config)

    assert list(labels.columns) == ['id', 'tr', 'en', 'label']
    assert labels.id.tolist() == list(range(1, 121))
    assert key.article_id.is_unique
    assert key['sample'].value_counts().to_dict() == {'threshold': 60, 'evaluation': 60}
    assert not key.similarity.is_monotonic_increasing
    assert not key.similarity.is_monotonic_decreasing


def test_near_duplicates():
    references = ['Radar sistemleri hava savunmasında kritik rol oynar.']
    queries = [
        'Radar sistemleri hava savunmasında kritik bir rol oynar.',
        'Lojistik planlama deniz kuvvetleri için incelenmiştir.',
    ]
    assert near_duplicates(queries, references, threshold=0.8).tolist() == [0]


def tiny_gold(tmp_path):
    """Four articles: two test (2026), two train; article 4 has only a weak candidate."""
    import duckdb

    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE silver_articles AS SELECT * FROM (VALUES
            (1, 'oai:1', NULL, 'j', 'aviation', 2026, true),
            (2, 'oai:2', NULL, 'j', 'aviation', 2026, true),
            (3, 'oai:3', NULL, 'j', 'defence_security', 2020, true),
            (4, 'oai:4', NULL, 'j', 'defence_security', 2020, true),
            (5, 'oai:5', NULL, 'j', 'defence_security', 2020, false)
        ) AS t(article_id, oai_id, doi, journal, category, year, is_valid);
        CREATE TABLE gold_sentences AS SELECT * FROM (VALUES
            (1, 'tr', 0, 'a', 'ok'), (1, 'en', 0, 'a', 'ok'),
            (2, 'tr', 0, 'b', 'ok'), (2, 'en', 0, 'b', 'ok'),
            (3, 'tr', 0, 'c', 'ok'), (3, 'en', 0, 'c', 'ok'),
            (4, 'tr', 0, 'd', 'ok'), (4, 'en', 0, 'd', 'ok')
        ) AS t(article_id, side, position, text, status);
        CREATE TABLE gold_alignment_candidates AS SELECT * FROM (VALUES
            (1, 0, 0, 'Radar menzili artırıldı.', 'Radar range was increased.', 0.91, 0.95),
            (2, 0, 0, 'Motor test edildi.', 'The engine was tested.', 0.88, 0.8),
            (3, 0, 0, 'Lojistik ağ incelendi.', 'The logistics network was examined.', 0.85, 0.6),
            (4, 0, 0, 'Bu kısa.', 'This one is about something else.', 0.55, 0.3)
        ) AS t(article_id, tr_position, en_position, tr, en, similarity, length_ratio);
        CREATE TABLE gold_title_candidates AS
            SELECT article_id, tr, en, similarity, length_ratio FROM gold_alignment_candidates;
        """
    )
    config = {
        'paths': {'gold_dir': str(tmp_path)},
        'align': {
            'min_length_ratio': 0.4,
            'max_length_ratio': 2.5,
            'similarity_threshold': 0.78,
            'labse_model': 'labse',
        },
        'split': {
            'test_years': [2026],
            'validation_fraction': 0.0,
            'seed': 42,
            'near_duplicate_threshold': 0.9,
        },
    }
    return con, config


def test_funnel_explains_articles_without_pairs(tmp_path):
    from defence_mt.align import build_gold

    con, config = tiny_gold(tmp_path)
    build_gold(config, con)
    funnel = dict(con.execute('SELECT step, n FROM gold_alignment_funnel').fetchall())
    assert funnel['articles_valid'] == 4
    assert funnel['articles_no_length_ok_candidate'] == 1
    assert funnel['articles_all_below_threshold'] == 0
    assert funnel['articles_with_pairs'] == 3
    assert funnel['above_threshold'] == 3


def frozen_tiny_gold(tmp_path, monkeypatch):
    from defence_mt import align

    monkeypatch.setattr(align, 'BENCHMARK_DIR', tmp_path)
    con, config = tiny_gold(tmp_path)
    align.build_gold(config, con)
    return con, config, align.freeze_benchmark(config, con)


def test_freeze_benchmark_records_build_settings_and_is_stable(tmp_path, monkeypatch):
    from defence_mt import align

    con, config, first = frozen_tiny_gold(tmp_path, monkeypatch)
    assert (first['pairs'], first['articles']) == (2, 2)
    assert first['file_sha256'] == align.file_sha256(tmp_path / 'benchmark_test_v1.parquet')
    assert first['selection'] == {
        'test_years': [2026],
        'similarity_threshold': 0.78,
        'length_ratio': [0.4, 2.5],
        'labse_model': 'labse',
    }
    # A changed config does not change what the manifest says the build used.
    config['align']['similarity_threshold'] = 0.5
    assert align.freeze_benchmark(config, con) == first

    (tmp_path / 'benchmark_test_v1.parquet').unlink()
    assert align.freeze_benchmark(config, con) == first
    assert align.file_sha256(tmp_path / 'benchmark_test_v1.parquet') == first['file_sha256']


def test_freeze_benchmark_refuses_new_content_and_leaves_everything_unchanged(
    tmp_path, monkeypatch
):
    import json

    import pytest

    from defence_mt import align
    from defence_mt.clean import table_sha256

    con, config, first = frozen_tiny_gold(tmp_path, monkeypatch)
    table_before = table_sha256(con, 'gold_benchmark_test_v1')
    file_before = align.file_sha256(tmp_path / 'benchmark_test_v1.parquet')

    con.execute("UPDATE gold_sentence_pairs SET en = 'changed' WHERE article_id = 1")
    with pytest.raises(SystemExit, match='frozen with different content'):
        align.freeze_benchmark(config, con)

    assert table_sha256(con, 'gold_benchmark_test_v1') == table_before
    assert align.file_sha256(tmp_path / 'benchmark_test_v1.parquet') == file_before
    assert json.loads((tmp_path / 'benchmark_test_v1.json').read_text()) == first
    assert not con.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name LIKE 'staged_%'"
    ).fetchall()[0][0]


def test_freeze_benchmark_rejects_a_corrupted_file(tmp_path, monkeypatch):
    import pytest

    from defence_mt import align
    from defence_mt.clean import table_sha256

    con, config, _ = frozen_tiny_gold(tmp_path, monkeypatch)
    table_before = table_sha256(con, 'gold_benchmark_test_v1')
    path = tmp_path / 'benchmark_test_v1.parquet'
    path.write_bytes(path.read_bytes() + b'tampered')

    with pytest.raises(SystemExit, match='does not match the file_sha256'):
        align.freeze_benchmark(config, con)
    assert path.read_bytes().endswith(b'tampered')
    assert table_sha256(con, 'gold_benchmark_test_v1') == table_before
