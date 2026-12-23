import json

import pytest

from defence_mt.clean import (
    build_silver,
    clean_abstract,
    clean_text,
    detect_language,
    split_by_language,
    split_keywords,
    split_sentences,
    table_sha256,
)

LANGUAGES = ('turkish', 'english', 'german', 'french', 'spanish', 'arabic', 'russian')

# Written for the tests, not taken from an article.
TR_ABSTRACT = (
    'Bu çalışmada insansız hava araçlarının sınır güvenliğindeki rolü incelenmektedir. '
    'Türkiye’nin son on yılda geliştirdiği yerli sistemler, operasyonel etkinlik ve maliyet '
    'açısından değerlendirilmiştir. Bulgular, yerli üretimin savunma sanayisinde dışa '
    'bağımlılığı önemli ölçüde azalttığını ve bölgesel caydırıcılığı artırdığını göstermektedir.'
)
EN_ABSTRACT = (
    'This study examines the role of unmanned aerial vehicles in border security. The '
    'domestic systems developed by Türkiye over the last decade are evaluated in terms of '
    'operational effectiveness and cost. The findings show that domestic production has '
    'considerably reduced foreign dependency in the defence industry and increased regional '
    'deterrence.'
)


def test_clean_text_unescapes_until_stable():
    assert clean_text('&amp;amp;quot;savunma&amp;amp;quot;  sanayi') == '"savunma" sanayi'


def test_clean_text_repairs_broken_dash_but_keeps_circumflex():
    assert clean_text('1826 â&quot; 1918 kâr') == '1826 – 1918 kâr'


def test_clean_abstract_strips_label_and_keyword_section():
    text = 'ÖZ Bu çalışma radar sistemlerini ele alır. Anahtar Kelimeler: radar, sinyal'
    assert clean_abstract(text) == 'Bu çalışma radar sistemlerini ele alır.'
    assert clean_abstract('Abstract thinking is studied.') == 'Abstract thinking is studied.'


def test_split_sentences_handles_turkish_ordinals_and_abbreviations():
    text = (
        '21. yüzyılda savaş değişti. Prof. Dr. A. Yılmaz bunu vb. örneklerle açıkladı. '
        'Sistem 2019. Yeni dönem başladı. Sonuç (Şekil 3). Bitti.'
    )
    assert split_sentences(text) == [
        '21. yüzyılda savaş değişti.',
        'Prof. Dr. A. Yılmaz bunu vb. örneklerle açıkladı.',
        'Sistem 2019.',
        'Yeni dönem başladı.',
        'Sonuç (Şekil 3).',
        'Bitti.',
    ]


def test_split_sentences_keeps_decimals_and_us():
    text = 'The U.S. Army improved accuracy by 3.5 percent. Range doubled.'
    assert split_sentences(text) == [
        'The U.S. Army improved accuracy by 3.5 percent.',
        'Range doubled.',
    ]


@pytest.mark.parametrize('text, lang', [(TR_ABSTRACT, 'tr'), (EN_ABSTRACT, 'en')])
def test_detect_language(text, lang):
    assert detect_language(text, LANGUAGES)['lang'] == lang


def test_split_by_language_separates_concatenated_abstracts():
    parts = split_by_language(f'{EN_ABSTRACT} {TR_ABSTRACT}', min_words=30)
    assert parts == [EN_ABSTRACT, TR_ABSTRACT]


def test_split_by_language_leaves_single_language_text():
    text = EN_ABSTRACT + ' It was written at Malatya Turgut Özal Üniversitesi.'
    assert split_by_language(text, min_words=30) == [text]


def test_split_keywords_drops_repeats_and_empty_terms():
    assert split_keywords('İHA, Radar,, İHA ,Füze.') == ['İHA', 'Radar', 'Füze']


def record(oai_number, journal, abstracts, year='2025-01-01'):
    return {
        'dergi': journal,
        'oai_id': f'oai:dergipark.org.tr:article/{oai_number}',
        'basliklar': ['Sınır güvenliğinde İHA kullanımı', 'Use of UAVs in border security'],
        'ozetler': abstracts,
        'konular': ['Savunma', 'Defence', 'İHA,Sınır güvenliği', 'UAV,Border security'],
        'dil': ['tr'],
        'tarih': [year],
        'link': [f'https://doi.org/10.1/x.{oai_number}'],
    }


@pytest.fixture
def tiny_corpus(tmp_path):
    bronze, silver = tmp_path / 'bronze', tmp_path / 'silver'
    bronze.mkdir()
    silver.mkdir()
    rows = [
        record(1, 'jav', [TR_ABSTRACT, EN_ABSTRACT]),
        record(2, 'jav', [EN_ABSTRACT]),
        record(3, 'jav', [TR_ABSTRACT, EN_ABSTRACT]),
        record(4, 'other', [TR_ABSTRACT, EN_ABSTRACT]),
        record(5, 'jav', [EN_ABSTRACT, TR_ABSTRACT], year='1899-01-01'),
    ]
    rows[4]['ozetler'] = [
        EN_ABSTRACT.replace('border', 'maritime'),
        TR_ABSTRACT.replace('sınır', 'deniz'),
    ]
    harvest = bronze / 'harvest.jsonl'
    harvest.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows), encoding='utf-8')
    (bronze / 'journal_licences.jsonl').write_text(
        json.dumps(
            {
                'journal': 'jav',
                'page_url': None,
                'licence': 'CC BY-NC 4.0',
                'licence_url': None,
                'fetched_at': '2026-12-07',
            }
        ),
        encoding='utf-8',
    )
    return {
        'paths': {
            'bronze_dir': str(bronze),
            'silver_dir': str(silver),
            'database': str(tmp_path / 'corpus.duckdb'),
            'harvest_files': [str(harvest)],
        },
        'journals': {'jav': 'aviation'},
        'clean': {
            'languages': list(LANGUAGES),
            'min_language_confidence': 0.5,
            'min_abstract_words': 30,
            'min_valid_year': 1950,
        },
    }


def silver_rows(config):
    con = build_silver(config)
    return con.sql(
        'SELECT article_id, is_valid, missing_tr, duplicate_abstract, year, abstract_tr '
        'FROM silver_articles ORDER BY article_id'
    ).fetchall()


def test_build_silver_filters_and_flags(tiny_corpus):
    rows = {row[0]: row for row in silver_rows(tiny_corpus)}
    assert set(rows) == {1, 2, 3, 5}
    assert rows[1][1] is True
    assert rows[2][2] is True and rows[2][1] is False
    assert rows[3][3] is True and rows[3][1] is False
    assert rows[5][1] is True and rows[5][4] is None


def silver_hashes(config):
    con = build_silver(config)
    return {
        t: table_sha256(con, t) for t in ('silver_articles', 'silver_journals', 'silver_quality')
    }


def test_build_silver_is_idempotent(tiny_corpus):
    first = silver_hashes(tiny_corpus)
    assert first == silver_hashes(tiny_corpus)
    assert all(value is not None for value in first.values())
