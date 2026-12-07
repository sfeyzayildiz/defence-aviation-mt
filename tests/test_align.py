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
