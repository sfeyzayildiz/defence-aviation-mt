"""Exact nearest neighbours for translation examples, excluding the query article."""

from collections import Counter


def retrieve(index, query_vectors, query_articles, train_articles, k=3):
    """Return k row numbers per query, best match first, from a flat FAISS index.

    Both vector matrices must be unit-normalised for inner product to equal cosine
    similarity. Article IDs follow the same order as the corresponding vector rows.
    """
    if k < 1:
        raise ValueError('k must be positive')
    if len(train_articles) != index.ntotal or len(query_articles) != len(query_vectors):
        raise ValueError('expected one article ID per vector')
    if not len(query_articles):
        return []

    counts = Counter(train_articles)
    # At worst all rows from the query article precede the first eligible neighbour.
    width = k + max(counts[article] for article in query_articles)
    if width > index.ntotal:
        raise ValueError('fewer than k examples outside the query article')

    _, neighbours = index.search(query_vectors, width)
    result = []
    for own, rows in zip(query_articles, neighbours.tolist(), strict=True):
        eligible = [r for r in rows if 0 <= r < index.ntotal and train_articles[r] != own]
        if len(eligible) < k:
            raise ValueError('index returned too few valid neighbours')
        result.append(eligible[:k])
    return result
