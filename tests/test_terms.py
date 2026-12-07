import pandas as pd
import pytest

from defence_mt.clean import turkish_lower
from defence_mt.terms import contains_english, contains_turkish, gold_term_sample, verified_terms


def test_turkish_matching_handles_suffixes_softening_and_acronyms():
    assert contains_turkish('Siber güvenliğin önemi artmıştır.', 'siber güvenlik')
    assert contains_turkish('İnsansız hava araçlarının kullanımı', 'insansız hava araçları')
    assert contains_turkish("NATO'nun genişlemesi", 'NATO')
    assert not contains_turkish('Natolia bölgesi', 'NATO')
    assert contains_turkish('Uzayda kullanılan uçağın gövdesi', 'Uçak')
    assert contains_turkish('Türkiye’nin dış politikası', 'türkiye')


def test_english_matching_allows_plural_and_hyphen():
    assert contains_english(
        'Several unmanned aerial vehicles were tested.', 'Unmanned Aerial Vehicle'
    )
    assert contains_english('A decision-making model', 'Decision Making')
    assert not contains_english('The securitization debate', 'Security')


def test_verified_terms_needs_both_sides_and_takes_first_variant():
    pairs = pd.DataFrame(
        {
            'pair_id': ['1-0-0', '2-0-0'],
            'tr': ['Havacılık güvenliği incelendi.', 'Havacılık sektörü büyüdü.'],
            'en': ['Aviation safety was examined.', 'The sector grew.'],
        }
    )
    glossary = pd.DataFrame(
        {
            'tr_key': ['güvenlik', 'havacılık'],
            'tr_term': ['Güvenlik', 'Havacılık'],
            'en_variants': [['Security', 'Safety'], ['Aviation']],
        }
    )
    found = verified_terms(pairs, glossary)
    assert found.values.tolist() == [
        ['1-0-0', 'güvenlik', 'Safety'],
        ['1-0-0', 'havacılık', 'Aviation'],
    ]


def test_gold_term_sample_is_blind_and_ranked_by_test_frequency():
    test_terms = pd.DataFrame(
        {
            'pair_id': ['1-0-0', '1-1-1', '2-0-0', '3-0-0'],
            'tr_key': ['a', 'a', 'a', 'b'],
            'en': ['A', 'A', 'A', 'B'],
        }
    )
    train_terms = pd.DataFrame({'pair_id': ['9-0-0'], 'tr_key': ['b'], 'en': ['B']})
    glossary = pd.DataFrame(
        {
            'tr_key': ['a', 'b', 'c'],
            'tr_term': ['A', 'B', 'C'],
            'n_articles': [1, 2, 3],
            'mean_similarity': [0.9, 0.8, 0.7],
            'identical_in_both': [False, False, False],
        }
    )
    labels, key = gold_term_sample(test_terms, train_terms, glossary, size=1, seed=0)
    assert list(labels.columns) == ['id', 'tr', 'en', 'label']
    assert key[['tr_key', 'test_pairs', 'test_articles', 'train_pairs']].values.tolist() == [
        ['a', 3, 2, 0]
    ]


def gold_list():
    return pd.DataFrame(
        {
            'id': [1, 2, 3, 4],
            'tr': ['Güvenlik', 'Radar', 'Füze', 'Deniz'],
            'label': [1, 1, 1, 0],
            'tr_key': ['güvenlik', 'radar', 'füze', 'deniz'],
            'en': ['Security', 'Radar', 'Missile', 'Marine'],
            'train_pairs': [500, 40, 5, 9],
        }
    )


def test_load_generic_terms_flattens_groups(tmp_path):
    from defence_mt.terms import load_generic_terms

    path = tmp_path / 'generic.yaml'
    path.write_text(
        'general:\n  - Analiz\nplaces:\n  - Türkiye\n  - amerika  birleşik devletleri\n'
    )
    assert load_generic_terms(path) == {'analiz', 'türkiye', 'amerika birleşik devletleri'}


def test_annotate_flags_generic_and_correct_gold_with_recomputed_bands():
    from defence_mt.terms import annotate_test_terms, term_set_summary

    test_terms = pd.DataFrame(
        {
            'pair_id': ['1-0-0', '1-0-0', '2-0-0', '3-0-0', '4-0-0'],
            'tr_key': ['güvenlik', 'radar', 'füze', 'deniz', 'uydu'],
            'en': ['Security', 'Radar', 'Missile', 'Marine', 'Satellite'],
        }
    )
    generic = {'güvenlik'}
    annotated = annotate_test_terms(test_terms, gold_list(), generic)
    assert annotated.generic.tolist() == [True, False, False, False, False]
    # Wrong (deniz) and generic (güvenlik) pairs are not gold; bands split radar/füze at median.
    assert annotated.gold.tolist() == [False, True, True, False, False]
    assert annotated.frequency_band.tolist()[1:3] == ['frequent', 'rare']

    summary = term_set_summary(annotated, gold_list(), generic, ['güvenlik', 'radar'])
    assert summary['all_verified']['removed_generic']['occurrences'] == 1
    assert summary['all_verified']['used']['terms'] == 4
    assert summary['gold']['used_pairs'] == 2
    assert summary['gold']['wrong_pairs'] == [['deniz', 'Marine']]


@pytest.mark.parametrize(
    ('surface', 'lowered'),
    [('İstanbul', 'istanbul'), ('İklim', 'iklim'), ('İletişim', 'iletişim'), ('IŞIK', 'ışık')],
)
def test_turkish_lower_dotted_and_dotless_i(surface, lowered):
    assert turkish_lower(surface) == lowered


def test_turkish_lower_normalises_decomposed_dotted_capital_i():
    decomposed = 'İstanbul'  # 'I' + combining dot above, as some PDFs export 'İ'
    assert turkish_lower(decomposed) == 'istanbul'


@pytest.mark.parametrize('surface', ['İstanbul', 'İklim', 'İletişim', 'IŞIK'])
def test_capitalised_terms_match_their_lower_case_key(surface):
    key = turkish_lower(surface)
    assert contains_turkish(f'Bu çalışma {surface} üzerinedir.', key)
    assert contains_turkish(f'bu çalışma {key} üzerinedir.', surface)
