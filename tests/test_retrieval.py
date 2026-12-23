import numpy as np
import pytest

from defence_mt.retrieval import retrieve

faiss = pytest.importorskip('faiss')

VECTORS = np.array([[1.0, 0.0], [0.9, 0.1], [0.5, 0.5], [0.0, 1.0]], dtype='float32')
ARTICLES = ['a', 'b', 'b', 'c']


@pytest.fixture
def index():
    index = faiss.IndexFlatIP(2)
    index.add(VECTORS)
    return index


def test_nearest_first(index):
    assert retrieve(index, VECTORS[:1], ['x'], ARTICLES, k=2) == [[0, 1]]


def test_own_article_is_skipped(index):
    assert retrieve(index, VECTORS[:1], ['b'], ARTICLES, k=2) == [[0, 3]]


def test_one_list_per_query(index):
    assert retrieve(index, VECTORS[[0, 3]], ['a', 'c'], ARTICLES, k=1) == [[1], [2]]


def test_empty_batch(index):
    assert retrieve(index, VECTORS[:0], [], ARTICLES) == []


@pytest.mark.parametrize('k', [0, -1, 3])
def test_impossible_k(index, k):
    with pytest.raises(ValueError, match='k'):
        retrieve(index, VECTORS[:1], ['b'], ARTICLES, k=k)


@pytest.mark.parametrize('queries, train', [([], ARTICLES), (['x'], ARTICLES[:-1])])
def test_article_id_count_must_match_vectors(index, queries, train):
    with pytest.raises(ValueError, match='article ID'):
        retrieve(index, VECTORS[:1], queries, train, k=1)


def test_matches_exhaustive_search_after_article_filter():
    rng = np.random.default_rng(17)
    train = rng.normal(size=(100, 8)).astype('float32')
    queries = rng.normal(size=(12, 8)).astype('float32')
    articles = np.arange(100) % 10
    index = faiss.IndexFlatIP(8)
    index.add(train)
    scores = queries @ train.T
    scores[np.arange(12)[:, None] == articles] = -np.inf
    expected = np.argsort(-scores, axis=1)[:, :3].tolist()
    assert retrieve(index, queries, np.arange(12), articles) == expected
