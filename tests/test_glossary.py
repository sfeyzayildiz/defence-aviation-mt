import numpy as np

from defence_mt.glossary import keyword_pairs, match_terms, term_key


def test_match_terms_ignores_list_order():
    # EN list is alphabetical, TR list is not: positional pairing would be wrong.
    similarity = np.array([[0.1, 0.9, 0.2], [0.8, 0.2, 0.1], [0.2, 0.1, 0.7]])
    assert match_terms(similarity) == [(0, 1), (1, 0), (2, 2)]


def test_term_key_uses_turkish_casing_only_for_turkish():
    assert term_key('İSTİHBARAT  Analizi', 'tr') == 'istihbarat analizi'
    assert term_key('Intelligence', 'en') == 'intelligence'


def test_keyword_pairs_statuses():
    class Article:
        def __init__(self, article_id, tr, en):
            self.article_id, self.category = article_id, 'aviation'
            self.keywords_tr, self.keywords_en = tr, en

    vectors = {
        'İHA': np.array([1.0, 0.0]),
        'UAV': np.array([1.0, 0.0]),
        'Radar': np.array([0.6, 0.8]),
        'Logistics': np.array([0.0, 1.0]),
        'Füze': np.array([0.0, 1.0]),
    }

    class Frame:
        def itertuples(self):
            return iter(
                [
                    Article(1, ['İHA', 'Radar'], ['UAV', 'Logistics']),
                    Article(2, ['Füze'], ['UAV', 'Logistics']),
                ]
            )

    pairs = keyword_pairs(Frame(), vectors, threshold=0.65)
    status = dict(zip(pairs.tr, pairs.status, strict=True))
    assert status == {'İHA': 'accepted', 'Radar': 'accepted', 'Füze': 'count_mismatch'}
    assert pairs.loc[pairs.tr == 'Radar', 'similarity'].item() == 0.8
