-- Silver layer: one row per article with cleaned Turkish/English title, abstract and keywords
-- plus quality flags. Inputs: bronze_records, bronze_journal_licences, journal_config and the
-- Python functions registered in clean.py.

CREATE OR REPLACE TABLE silver_journals AS
SELECT
    c.journal,
    c.category,
    l.licence,
    l.licence_url,
    l.page_url AS licence_page,
    'auto_extracted' AS licence_source,
    false AS licence_verified,
    l.fetched_at AS licence_checked_at
FROM journal_config AS c
LEFT JOIN bronze_journal_licences AS l USING (journal);

-- Configured journals only; an OAI id harvested twice is kept once.
CREATE OR REPLACE TEMP TABLE records AS
SELECT b.*, c.category
FROM bronze_records AS b
JOIN journal_config AS c ON b.dergi = c.journal
QUALIFY row_number() OVER (PARTITION BY b.oai_id ORDER BY b.source_file, b.source_row) = 1;

CREATE OR REPLACE TEMP TABLE texts AS
WITH raw AS (
    SELECT oai_id, 'title' AS field, unnest(basliklar) AS raw_text,
           generate_subscripts(basliklar, 1) AS slot
    FROM records
    UNION ALL
    SELECT oai_id, 'abstract' AS field, unnest(ozetler) AS raw_text,
           generate_subscripts(ozetler, 1) AS slot
    FROM records
),
-- Some older records hold the Turkish and English abstract in one field; split_by_language
-- separates them and leaves every other field as a single segment.
segmented AS (
    SELECT
        *,
        CASE field
            WHEN 'abstract' THEN split_by_language(clean_abstract(raw_text))
            ELSE [clean_text(raw_text)]
        END AS segments
    FROM raw
),
cleaned AS (
    SELECT oai_id, field, slot, raw_text, len(segments) > 1 AS split_field, unnest(segments) AS text
    FROM segmented
)
SELECT *, detect_language(text) AS detected
FROM cleaned
WHERE text <> '';

-- Pick the most confident Turkish and English text per field; the slot order in the record is
-- not reliable. Ties are broken by slot so that reruns give the same choice.
CREATE OR REPLACE TEMP TABLE picked AS
SELECT
    oai_id,
    first(text ORDER BY detected.confidence DESC, slot, text)
        FILTER (field = 'title' AND detected.lang = 'tr') AS title_tr,
    first(text ORDER BY detected.confidence DESC, slot, text)
        FILTER (field = 'title' AND detected.lang = 'en') AS title_en,
    first(text ORDER BY detected.confidence DESC, slot, text)
        FILTER (field = 'abstract' AND detected.lang = 'tr') AS abstract_tr,
    first(text ORDER BY detected.confidence DESC, slot, text)
        FILTER (field = 'abstract' AND detected.lang = 'en') AS abstract_en,
    max(detected.confidence) FILTER (field = 'abstract' AND detected.lang = 'tr') AS abstract_tr_confidence,
    max(detected.confidence) FILTER (field = 'abstract' AND detected.lang = 'en') AS abstract_en_confidence,
    count(DISTINCT slot) FILTER (field = 'abstract') AS n_abstracts,
    count(DISTINCT raw_text) FILTER (field = 'abstract') AS n_distinct_abstracts,
    bool_or(split_field) AS mixed_language_field,
    bool_or(field = 'abstract' AND detected.lang NOT IN ('tr', 'en')) AS other_language_abstract,
    bool_or(regexp_matches(raw_text, '&#?\w+;')) AS raw_html_entities,
    bool_or(regexp_matches(text, '<[a-zA-Z/][^>]*>|&#?\w+;')) AS html_remnant,
    bool_or(has_encoding_issue(text)) AS encoding_issue
FROM texts
GROUP BY oai_id;

-- dc:subject holds DergiPark subject categories (EN, TR pairs) followed by the two keyword
-- lists. With an odd number of items only one keyword list exists and no pair can be formed.
CREATE OR REPLACE TEMP TABLE keyword_lists AS
WITH items AS (
    SELECT oai_id, konular, len(konular) AS n FROM records
),
lists AS (
    SELECT
        oai_id,
        CASE WHEN n % 2 = 0 THEN konular[1:n - 2] ELSE konular[1:n - 1] END AS subject_categories,
        CASE WHEN n >= 2 AND n % 2 = 0 THEN konular[n - 1] END AS list_a,
        CASE WHEN n >= 2 AND n % 2 = 0 THEN konular[n] END AS list_b
    FROM items
),
scored AS (
    SELECT *, turkish_score(list_a) AS score_a, turkish_score(list_b) AS score_b FROM lists
)
SELECT
    oai_id,
    list_transform(subject_categories, lambda x: clean_text(x)) AS subject_categories,
    split_keywords(CASE WHEN score_a >= score_b THEN list_a ELSE list_b END) AS keywords_tr,
    split_keywords(CASE WHEN score_a >= score_b THEN list_b ELSE list_a END) AS keywords_en,
    list_a IS NOT NULL AND (score_a >= 0.5) = (score_b >= 0.5) AS keyword_language_unclear
FROM scored;

CREATE OR REPLACE TABLE silver_articles AS
WITH base AS (
    SELECT
        CAST(regexp_extract(r.oai_id, '(\d+)$', 1) AS BIGINT) AS article_id,
        r.oai_id,
        lower(regexp_replace(list_filter(r.link, lambda x: x LIKE 'https://doi.org/%')[1],
                             '^https://doi.org/', '')) AS doi,
        list_filter(r.link, lambda x: x LIKE 'https://dergipark.org.tr/%')[1] AS url,
        r.dergi AS journal,
        r.category,
        TRY_CAST(left(r.tarih[1], 4) AS INTEGER) AS raw_year,
        p.* EXCLUDE (oai_id),
        k.* EXCLUDE (oai_id)
    FROM records AS r
    LEFT JOIN picked AS p USING (oai_id)
    LEFT JOIN keyword_lists AS k USING (oai_id)
),
flagged AS (
    SELECT
        * EXCLUDE (raw_year),
        CASE WHEN raw_year >= getvariable('min_valid_year') THEN raw_year END AS year,
        abstract_tr IS NULL AS missing_tr,
        abstract_en IS NULL AS missing_en,
        n_abstracts >= 2 AND n_distinct_abstracts = 1 AS identical_abstracts,
        len(string_split(abstract_tr, ' ')) < getvariable('min_abstract_words') AS short_tr,
        len(string_split(abstract_en, ' ')) < getvariable('min_abstract_words') AS short_en,
        least(abstract_tr_confidence, abstract_en_confidence)
            < getvariable('min_language_confidence') AS low_language_confidence
    FROM base
),
candidates AS (
    SELECT
        *,
        coalesce(missing_tr OR missing_en OR short_tr OR short_en OR low_language_confidence
                 OR encoding_issue OR html_remnant, true) AS blocked
    FROM flagged
),
-- Among otherwise usable articles, the same abstract under a second OAI id is a duplicate;
-- the lowest article_id is kept.
deduplicated AS (
    SELECT
        *,
        NOT blocked AND (
            row_number() OVER (PARTITION BY blocked, dedup_key(abstract_tr) ORDER BY article_id) > 1
            OR row_number() OVER (PARTITION BY blocked, dedup_key(abstract_en) ORDER BY article_id) > 1
        ) AS duplicate_abstract
    FROM candidates
)
SELECT
    * EXCLUDE (blocked),
    year IS NULL AS missing_year,
    NOT (blocked OR duplicate_abstract) AS is_valid
FROM deduplicated
ORDER BY article_id;

CREATE OR REPLACE TABLE silver_quality AS
WITH steps AS (
    SELECT 1 AS step_order, 'bronze_records' AS step, count(*) AS articles FROM bronze_records
    UNION ALL
    SELECT 2, 'in_selected_journals', count(*)
    FROM bronze_records WHERE dergi IN (SELECT journal FROM journal_config)
    UNION ALL
    SELECT 3, 'unique_oai_id', count(*) FROM records
),
checks AS (
    UNPIVOT (
        SELECT
            count_if(raw_html_entities) AS raw_html_entities,
            count_if(html_remnant) AS html_remnant_after_cleaning,
            count_if(encoding_issue) AS encoding_issue,
            count_if(other_language_abstract) AS other_language_abstract,
            count_if(identical_abstracts) AS identical_abstracts,
            count_if(mixed_language_field) AS mixed_language_field_split,
            count_if(NOT missing_tr AND NOT missing_en) AS has_tr_and_en,
            count_if(missing_tr) AS missing_tr,
            count_if(missing_en) AS missing_en,
            count_if(short_tr) AS short_tr,
            count_if(short_en) AS short_en,
            count_if(low_language_confidence) AS low_language_confidence,
            count_if(duplicate_abstract) AS duplicate_abstract,
            count_if(missing_year) AS missing_year,
            count_if(keyword_language_unclear) AS keyword_language_unclear,
            count_if(title_tr IS NULL OR title_en IS NULL) AS missing_title_pair,
            count_if(is_valid) AS valid_articles
        FROM silver_articles
    ) ON COLUMNS(*) INTO NAME step VALUE articles
)
SELECT * FROM steps
UNION ALL
SELECT 3 + row_number() OVER (), step, articles FROM checks;
