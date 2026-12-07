"""Build the bronze tables from the raw harvest files and the silver article table.

Text cleaning and language detection are Python functions registered in DuckDB; the
transformations themselves are in sql/silver.sql.
"""

import argparse
import html
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import duckdb
import pandas as pd
import yaml
from lingua import Language, LanguageDetectorBuilder

SQL_DIR = Path(__file__).resolve().parents[2] / 'sql'

TAG = re.compile(r'<[a-zA-Z/][^>]*>')
INVISIBLE = {
    0x00A0: ' ',  # no-break space
    0x00AD: None,  # soft hyphen
    0x200B: None,  # zero-width space
    0x200C: None,
    0x200D: None,
    0xFEFF: None,  # byte order mark
}
ABSTRACT_LABEL = re.compile(
    r'^(?:Öz|ÖZ|Özet|ÖZET|Abstract|ABSTRACT|Summary|SUMMARY)(?:\s*[:.\-–]\s*|\s+(?=[A-ZÇĞİÖŞÜ]))'
)
KEYWORD_SECTION = re.compile(
    r'\s*\b(anahtar kelimeler|anahtar sözcükler|keywords|key words)\s*:.*$', re.I | re.S
)
# An en dash (UTF-8 e2 80 93) read as cp1252 and then HTML-escaped arrives as 'â"' or 'â€"'.
# 'â' alone is valid Turkish (kâr, hâlâ), so only the quote form is repaired.
BROKEN_DASH = re.compile('â€?["“”]')
MOJIBAKE = re.compile(
    r'Ã[\x80-\xbf]|Ä[±°Ÿž]|Å[Ÿž]|â[€"]|\N{REPLACEMENT CHARACTER}|[\x00-\x08\x0b\x0c\x0e-\x1f]'
)
NON_WORD = re.compile(r'\W+')

SENTENCE_END = re.compile(r'[.!?…]+["\'”’)\]]*\s+(?=["\'“‘(\[]*[A-ZÇĞİÖŞÜ0-9])')
# Lower-cased tokens that end with a dot without ending the sentence (Turkish academic and
# military ranks, citation shorthand, common English abbreviations).
ABBREVIATIONS = set(
    'a.g.e akt al alb arş bkz bnb co çev der doç dr e.g ed eds etc fig gör haz i.e inc jr korg '
    'ltd mr mrs ms no nr öğr org örn pp prof sn st tğm tuğg tümg u.s üniv ütğm vb vd vol vs '
    'yrd yy yzb'.split()
)


def turkish_lower(text):
    """Turkish lower case: NFC first, then İ -> i and I -> ı, then str.lower.

    str.lower alone maps 'I' to 'i' and 'İ' to 'i' + combining dot. NFC comes first so that a
    decomposed 'I' + U+0307 becomes 'İ' (-> 'i') instead of 'ı' + a stray dot. This is the
    single helper for the Turkish side (glossary tr_key, term matching, generic word list);
    English text is lower-cased with str.casefold.
    """
    text = unicodedata.normalize('NFC', text)
    return text.replace('İ', 'i').replace('I', 'ı').lower()


def clean_text(text):
    """Unescape HTML entities, drop tags and invisible characters, apply NFC, squeeze spaces.

    Some records are escaped several times ('&amp;amp;quot;'), so unescape until stable.
    """
    for _ in range(5):
        unescaped = html.unescape(text)
        if unescaped == text:
            break
        text = unescaped
    text = TAG.sub(' ', text)
    text = BROKEN_DASH.sub('–', text)
    text = unicodedata.normalize('NFC', text).translate(INVISIBLE)
    return ' '.join(text.split())


def clean_abstract(text):
    text = clean_text(text)
    text = ABSTRACT_LABEL.sub('', text)
    return KEYWORD_SECTION.sub('', text).strip()


def is_sentence_end(text, position):
    """Decide whether the punctuation that ends at `position` closes a sentence.

    Turkish writes ordinals as '21. yüzyıl' and '1. Dünya Savaşı', so a dot right after a one-
    to three-digit number is not a boundary; a four-digit year ('2019.') is.
    """
    before = text[:position].rstrip('"\'”’)]')
    if not before.endswith('.'):
        return True
    words = before[:-1].split()
    if not words:
        return False
    token = words[-1]
    if token[-1] in ')]"\'”’':
        return True
    token = token.lstrip('("\'“‘[')
    if token.casefold() in ABBREVIATIONS or len(token) == 1:
        return False
    return not (token.isdigit() and len(token) <= 3)


def split_sentences(text):
    sentences, start = [], 0
    for match in SENTENCE_END.finditer(text):
        punctuation_end = len(text[: match.end()].rstrip())
        if is_sentence_end(text, punctuation_end):
            sentences.append(text[start:punctuation_end].strip())
            start = match.end()
    sentences.append(text[start:].strip())
    return [s for s in sentences if s]


def language_purity(sentences, labels, lang):
    words = [len(sentence.split()) for sentence in sentences]
    return sum(w for w, label in zip(words, labels, strict=True) if label == lang) / sum(words)


def split_by_language(text, min_words, min_purity=0.8):
    """Split a field that holds a Turkish and an English abstract one after the other.

    Each sentence gets a TR/EN label and the single change point with the purest two halves
    (share of words in the expected language) is chosen. The field is split only if both
    halves reach `min_purity` and `min_words`; otherwise it is returned unchanged.
    """
    sentences = split_sentences(text)
    labels = ['tr' if turkish_score(sentence) >= 0.5 else 'en' for sentence in sentences]
    best_score, best_parts = 0.0, None
    for k in range(1, len(sentences)):
        for first, second in (('tr', 'en'), ('en', 'tr')):
            score = min(
                language_purity(sentences[:k], labels[:k], first),
                language_purity(sentences[k:], labels[k:], second),
            )
            if score > best_score:
                best_score, best_parts = score, (sentences[:k], sentences[k:])
    if best_parts is None or best_score < min_purity:
        return [text]
    parts = [ABSTRACT_LABEL.sub('', ' '.join(half)) for half in best_parts]
    if min(len(part.split()) for part in parts) < min_words:
        return [text]
    return parts


def split_keywords(text):
    """Split a DergiPark keyword list on commas, dropping empty and repeated terms."""
    terms = []
    for term in clean_text(text).split(','):
        term = term.strip(' .;')
        if term and term not in terms:
            terms.append(term)
    return terms


def has_encoding_issue(text):
    return bool(MOJIBAKE.search(text))


def dedup_key(text):
    return NON_WORD.sub('', text.casefold())


@lru_cache(maxsize=4)
def build_detector(language_names):
    languages = [getattr(Language, name.upper()) for name in language_names]
    return LanguageDetectorBuilder.from_languages(*languages).build()


def detect_language(text, language_names):
    """Return the most likely ISO 639-1 code and its confidence among the configured languages.

    Confidences are rounded because lingua's last digits vary between runs, which would make
    ties, and therefore the silver tables, non-deterministic.
    """
    values = build_detector(language_names).compute_language_confidence_values(text)
    if not values:
        return {'lang': None, 'confidence': 0.0}
    top = values[0]
    return {'lang': top.language.iso_code_639_1.name.lower(), 'confidence': round(top.value, 4)}


def turkish_score(text):
    """Confidence that a text is Turkish rather than English; used for short keyword lists."""
    detector = build_detector(('turkish', 'english'))
    return round(detector.compute_language_confidence(text, Language.TURKISH), 4)


def table_sha256(con, table):
    """SHA-256 of a table's content, independent of row order and storage format."""
    query = (
        f'SELECT sha256(string_agg(CAST(t AS VARCHAR), chr(10) ORDER BY CAST(t AS VARCHAR))) '
        f'FROM {table} AS t'
    )
    return con.execute(query).fetchall()[0][0]


def register_functions(con, language_names, min_words):
    names = tuple(language_names)
    con.create_function(
        'split_by_language',
        lambda text: split_by_language(text, min_words),
        ['VARCHAR'],
        'VARCHAR[]',
    )
    con.create_function('clean_text', clean_text, ['VARCHAR'], 'VARCHAR')
    con.create_function('clean_abstract', clean_abstract, ['VARCHAR'], 'VARCHAR')
    con.create_function('split_keywords', split_keywords, ['VARCHAR'], 'VARCHAR[]')
    con.create_function('has_encoding_issue', has_encoding_issue, ['VARCHAR'], 'BOOLEAN')
    con.create_function('dedup_key', dedup_key, ['VARCHAR'], 'VARCHAR')
    con.create_function('turkish_score', turkish_score, ['VARCHAR'], 'DOUBLE')
    con.create_function(
        'detect_language',
        lambda text: detect_language(text, names),
        ['VARCHAR'],
        'STRUCT(lang VARCHAR, confidence DOUBLE)',
    )


def load_bronze(con, harvest_files, licence_file):
    columns = {
        'dergi': 'VARCHAR',
        'oai_id': 'VARCHAR',
        'basliklar': 'VARCHAR[]',
        'ozetler': 'VARCHAR[]',
        'konular': 'VARCHAR[]',
        'dil': 'VARCHAR[]',
        'tarih': 'VARCHAR[]',
        'link': 'VARCHAR[]',
    }
    con.execute(
        """
        CREATE OR REPLACE TABLE bronze_records AS
        SELECT *, row_number() OVER () AS source_row
        FROM read_json(
            $files, columns = $columns, format = 'newline_delimited', filename = 'source_file'
        )
        """,
        {'files': harvest_files, 'columns': columns},
    )
    con.execute(
        'CREATE OR REPLACE TABLE bronze_journal_licences AS SELECT * FROM read_json($file)',
        {'file': licence_file},
    )


def build_silver(config):
    paths = config['paths']
    clean_config = config['clean']
    con = duckdb.connect(paths['database'])
    register_functions(con, clean_config['languages'], clean_config['min_abstract_words'])
    load_bronze(con, paths['harvest_files'], f'{paths["bronze_dir"]}/journal_licences.jsonl')

    journal_config = pd.DataFrame(list(config['journals'].items()), columns=['journal', 'category'])
    con.register('journal_config', journal_config)
    for name in ('min_language_confidence', 'min_abstract_words', 'min_valid_year'):
        con.execute(f'SET VARIABLE {name} = {clean_config[name]}')
    con.execute((SQL_DIR / 'silver.sql').read_text(encoding='utf-8'))

    exports = {
        'bronze_records': f'{paths["bronze_dir"]}/records.parquet',
        'bronze_journal_licences': f'{paths["bronze_dir"]}/journal_licences.parquet',
        'silver_articles': f'{paths["silver_dir"]}/articles.parquet',
        'silver_journals': f'{paths["silver_dir"]}/journals.parquet',
        'silver_quality': f'{paths["silver_dir"]}/quality.parquet',
    }
    for table, path in exports.items():
        con.execute(f"COPY {table} TO '{path}' (FORMAT parquet)")
    return con


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/default.yaml')
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config, encoding='utf-8'))
    con = build_silver(config)
    print(con.sql('SELECT * FROM silver_quality ORDER BY step_order'))
    print(
        con.sql(
            'SELECT category, count(*) AS articles FROM silver_articles WHERE is_valid GROUP BY 1'
        )
    )


if __name__ == '__main__':
    main()
