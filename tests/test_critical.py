import pytest

from defence_mt.critical import (
    check,
    check_against,
    find_acronyms,
    parse_number,
    source_items,
    target_profile,
)

ACRONYMS = {'İHA': ['UAV', 'unmanned aerial vehicle'], 'ABD': ['US', 'USA', 'United States']}


def values(text):
    return target_profile(text).values


# ---------------------------------------------------------------- number normalisation


@pytest.mark.parametrize(
    ('turkish', 'english'),
    [
        ('1.200,5', '1,200.5'),
        ('2,5', '2.5'),
        ('1.234.567', '1,234,567'),
        ('0,875', '0.875'),
        ('12.345,67', '12,345.67'),
    ],
)
def test_turkish_and_english_formats_give_the_same_value(turkish, english):
    assert parse_number(turkish) & parse_number(english)


def test_unambiguous_formats_have_one_value():
    assert parse_number('1.200,5') == {'1200.5'}
    assert parse_number('1,200.5') == {'1200.5'}
    assert parse_number('15,3') == {'15.3'}
    assert parse_number('2026') == {'2026'}


def test_three_digit_group_keeps_both_readings():
    assert parse_number('1.200') == {'1200', '1.2'}
    assert parse_number('1,200') == {'1200', '1.2'}


def test_leading_zero_is_always_decimal():
    assert parse_number('0.875') == {'0.875'}
    assert parse_number('0,500') == {'0.5'}


def test_section_numbers_are_kept_literally():
    assert parse_number('3.5.2') == {'3.5.2'}


def test_no_break_space_groups_thousands():
    assert values('35 000 feet') >= {'35000'}


def test_scale_words_give_the_full_value():
    assert values('2,5 milyar') >= {'2500000000'}
    assert values('2.5 billion') >= {'2500000000'}
    assert values('5 bin kişi') >= {'5000'}


def test_bina_is_not_a_thousand():
    assert '5000' not in values('5 bina yıkıldı')


def test_english_number_words_count_in_the_target():
    assert values('three aircraft in the second phase') >= {'3', '2'}


# ---------------------------------------------------------------- percentages


@pytest.mark.parametrize('turkish', ['%15', '% 15', 'yüzde 15'])
@pytest.mark.parametrize('english', ['15%', '15 %', '15 percent', '15 per cent'])
def test_percent_forms_are_the_same(turkish, english):
    assert check(f'Oran {turkish} arttı.', f'The rate rose by {english}.')['percent'] == []


def test_percent_needs_a_percent_in_the_target():
    assert check('Oran %15 arttı.', 'The rate rose by 15 points.')['percent'] == ['15']


def test_percent_with_decimal_comma():
    assert check('Başarı %87,5 oldu.', 'Success was 87.5%.') == {
        'number': [],
        'percent': [],
        'unit': [],
        'acronym': [],
    }


@pytest.mark.parametrize('english', ['10-15%', '10 to 15 percent', '10%–15%'])
def test_percent_range(english):
    items = {(i.kind, i.text) for i in source_items('Oran %10-15 arasında.')}
    assert items == {('percent', '10'), ('percent', '15')}
    assert check('Oran %10-15 arasında.', f'The rate is {english}.')['percent'] == []


# ---------------------------------------------------------------- units


def test_unit_after_number_is_checked():
    items = source_items('Uçak 450 knot hızla 35.000 fit irtifada uçtu.')
    assert {i.text for i in items if i.kind == 'unit'} == {'knot', 'ft'}
    assert check('Menzil 10 km oldu.', 'The range was 10 km.')['unit'] == []
    assert check('Menzil 10 km oldu.', 'The range was 10 miles.')['unit'] == ['km']


def test_turkish_unit_word_with_suffix():
    assert check('100 metrelik pist', 'a 100-metre runway')['unit'] == []
    assert check('24 saatlik görev', 'a 24-hour mission')['unit'] == []


def test_unit_words_inside_other_words_are_not_units():
    kinds = {i.kind for i in source_items('3 milletvekili ve 5 mi?')}
    assert 'unit' not in kinds


def test_currency_on_either_side():
    source = "Maliyet 1.200,5 milyon TL'dir."
    assert check(source, 'The cost is TL 1,200.5 million.') == check(
        source, 'The cost is 1,200.5 million TL.'
    )
    assert check(source, 'The cost is TL 1,200.5 million.')['unit'] == []
    assert check('2 milyar dolar', '$2 billion')['unit'] == []


def test_wrong_scale_is_a_missing_number():
    assert check('2,5 milyar dolar', '2.5 million dollars')['number'] == ['2,5']


def test_mach_is_checked_anywhere():
    assert check('Mach 0,8 hızla', 'at Mach 0.8')['unit'] == []
    assert check('Mach 0,8 hızla', 'at 0.8 times the speed of sound')['unit'] == ['Mach']


# ---------------------------------------------------------------- acronyms


def test_acronym_tokens():
    text = "XGBoost ve YOLOv8 ile NATO'nun İHA‘ları, COVID-19, CO2, B0, II. Dünya, ÖZET"
    assert find_acronyms(text, ('ÖZET',)) == ['NATO', 'İHA', 'COVID', 'CO2']


def test_unit_symbols_are_not_acronyms():
    assert find_acronyms('Bütçe 5 milyon TL ve 3 GB') == []


def test_acronym_equivalents_and_ascii_folding():
    assert check('İHA kullanımı', 'UAV use', ACRONYMS)['acronym'] == []
    assert check('İHA kullanımı', 'the use of unmanned aerial vehicles', ACRONYMS)['acronym'] == []
    assert check('İHA kullanımı', 'IHA use', ACRONYMS)['acronym'] == []
    assert check('İHA kullanımı', 'drone use', ACRONYMS)['acronym'] == ['İHA']


def test_acronyms_are_case_sensitive():
    assert check('ABD politikası', 'the policy of us', ACRONYMS)['acronym'] == ['ABD']
    assert check("NATO'nun rolü", "NATO's role")['acronym'] == []


# ---------------------------------------------------------------- whole check


def test_check_reports_every_missing_kind():
    source = 'ABD 2025 yılında %15 artışla 3 km menzilli 450 İHA aldı.'
    target = 'The country bought drones.'
    missing = check(source, target, ACRONYMS)
    assert missing == {
        'number': ['2025', '3', '450'],
        'percent': ['15'],
        'unit': ['km'],
        'acronym': ['ABD', 'İHA'],
    }


def test_check_against_marks_items_present_per_target():
    items, present = check_against(
        'Bütçe %15 arttı ve 2025 yılında 3 İHA alındı.',
        {'reference': 'The budget rose 15% and 3 UAVs were bought in 2025.', 'M1': 'It rose 15%.'},
        ACRONYMS,
    )
    texts = [i.text for i in items]
    assert texts == ['15', '2025', '3', 'İHA']
    assert present['reference'] == {0, 1, 2, 3}
    assert present['M1'] == {0}


@pytest.mark.parametrize(
    ('source', 'translation'),
    [
        ('5 BİN ASKER', '5,000 soldiers'),
        ('2 MİLYON DOLAR', '2 MILLION dollars'),
        ('3 MİLYAR TL', '3 billion TL'),
        ('1 TRİLYON', '1 trillion'),
    ],
)
def test_scale_words_in_turkish_capitals(source, translation):
    assert check(source, translation, ACRONYMS)['number'] == []
