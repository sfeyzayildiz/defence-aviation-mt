-- Gold layer: article splits, accepted sentence and title pairs with lineage, and the
-- alignment funnel. Inputs: gold_sentences, gold_alignment_candidates and
-- gold_title_candidates (align.py), silver_articles.

-- Settings this build used; align freeze records them in the benchmark manifest.
CREATE OR REPLACE TABLE gold_build_settings AS
SELECT
    CAST(getvariable('similarity_threshold') AS DOUBLE) AS similarity_threshold,
    CAST(getvariable('min_length_ratio') AS DOUBLE) AS min_length_ratio,
    CAST(getvariable('max_length_ratio') AS DOUBLE) AS max_length_ratio,
    CAST(getvariable('test_years') AS INTEGER[]) AS test_years,
    CAST(getvariable('labse_model') AS VARCHAR) AS labse_model;

-- Article-level split. Test = configured publication years. Validation = a fixed share of the
-- remaining articles per category, chosen by an md5 order so that it does not change between
-- runs. Undated articles can never be test articles.
CREATE OR REPLACE TABLE gold_article_splits AS
WITH articles AS (
    SELECT
        article_id,
        category,
        year,
        coalesce(list_contains(getvariable('test_years'), year), false) AS is_test
    FROM silver_articles
    WHERE is_valid
),
ranked AS (
    SELECT
        *,
        row_number() OVER (
            PARTITION BY category ORDER BY md5(concat(article_id, '-', getvariable('split_seed')))
        ) AS rank_in_category,
        count(*) OVER (PARTITION BY category) AS articles_in_category
    FROM articles
    WHERE NOT is_test
)
SELECT article_id, category, year, 'test' AS split FROM articles WHERE is_test
UNION ALL
SELECT
    article_id,
    category,
    year,
    CASE
        WHEN rank_in_category <= round(articles_in_category * getvariable('validation_fraction'))
        THEN 'validation'
        ELSE 'train'
    END AS split
FROM ranked;

-- test_overlap is set by align.py for train/validation pairs that repeat a test sentence.
CREATE OR REPLACE TABLE gold_sentence_pairs AS
SELECT
    concat_ws('-', c.article_id, c.tr_position, c.en_position) AS pair_id,
    'abstract' AS pair_type,
    s.split,
    c.article_id,
    a.oai_id,
    a.doi,
    a.journal,
    a.category,
    a.year,
    c.tr_position,
    c.en_position,
    c.tr,
    c.en,
    c.similarity,
    c.length_ratio,
    false AS test_overlap
FROM gold_alignment_candidates AS c
JOIN silver_articles AS a USING (article_id)
JOIN gold_article_splits AS s USING (article_id)
WHERE c.length_ratio BETWEEN getvariable('min_length_ratio') AND getvariable('max_length_ratio')
  AND c.similarity >= getvariable('similarity_threshold')
ORDER BY c.article_id, c.tr_position;

-- Title pairs pass the same filters. Only train titles are used for fine-tuning.
CREATE OR REPLACE TABLE gold_title_pairs AS
SELECT
    concat(t.article_id, '-title') AS pair_id,
    'title' AS pair_type,
    s.split,
    t.article_id,
    a.oai_id,
    a.doi,
    a.journal,
    a.category,
    a.year,
    t.tr,
    t.en,
    t.similarity,
    t.length_ratio
FROM gold_title_candidates AS t
JOIN silver_articles AS a USING (article_id)
JOIN gold_article_splits AS s USING (article_id)
WHERE t.length_ratio BETWEEN getvariable('min_length_ratio') AND getvariable('max_length_ratio')
  AND t.similarity >= getvariable('similarity_threshold')
ORDER BY t.article_id;

CREATE OR REPLACE TABLE gold_alignment_funnel AS
WITH sentence_counts AS (
    SELECT
        side,
        count(*) AS sentences,
        count_if(status = 'short') AS short,
        count_if(status = 'wrong_language') AS wrong_language,
        count_if(status = 'mixed') AS mixed,
        count_if(status = 'ok') AS kept
    FROM gold_sentences
    GROUP BY side
),
per_article AS (
    SELECT article_id, least(count_if(side = 'tr'), count_if(side = 'en')) AS max_pairs
    FROM gold_sentences
    WHERE status = 'ok'
    GROUP BY article_id
),
length_checked AS (
    SELECT
        *,
        length_ratio BETWEEN getvariable('min_length_ratio') AND getvariable('max_length_ratio')
            AS length_ok
    FROM gold_alignment_candidates
),
-- Why a valid article yields no sentence pair. Mutual nearest neighbours always give at least
-- one candidate when both sides keep a sentence, so the reasons are exhaustive.
article_status AS (
    SELECT
        s.article_id,
        CASE
            WHEN c.article_id IS NULL THEN 'no_sentences_after_filter'
            WHEN NOT c.any_length_ok THEN 'no_length_ok_candidate'
            WHEN p.article_id IS NULL THEN 'all_below_threshold'
            ELSE 'with_pairs'
        END AS status
    FROM gold_article_splits AS s
    LEFT JOIN (
        SELECT article_id, bool_or(length_ok) AS any_length_ok FROM length_checked GROUP BY 1
    ) AS c USING (article_id)
    LEFT JOIN (SELECT DISTINCT article_id FROM gold_sentence_pairs) AS p USING (article_id)
)
SELECT 1 AS step_order, 'sentences_tr' AS step, sentences AS n FROM sentence_counts WHERE side = 'tr'
UNION ALL SELECT 2, 'sentences_en', sentences FROM sentence_counts WHERE side = 'en'
UNION ALL SELECT 3, 'dropped_short_tr', short FROM sentence_counts WHERE side = 'tr'
UNION ALL SELECT 4, 'dropped_short_en', short FROM sentence_counts WHERE side = 'en'
UNION ALL SELECT 5, 'dropped_wrong_language_tr', wrong_language FROM sentence_counts WHERE side = 'tr'
UNION ALL SELECT 6, 'dropped_wrong_language_en', wrong_language FROM sentence_counts WHERE side = 'en'
UNION ALL SELECT 7, 'dropped_mixed_tr', mixed FROM sentence_counts WHERE side = 'tr'
UNION ALL SELECT 8, 'dropped_mixed_en', mixed FROM sentence_counts WHERE side = 'en'
UNION ALL SELECT 9, 'kept_tr', kept FROM sentence_counts WHERE side = 'tr'
UNION ALL SELECT 10, 'kept_en', kept FROM sentence_counts WHERE side = 'en'
UNION ALL SELECT 11, 'pair_upper_bound', sum(max_pairs) FROM per_article
UNION ALL SELECT 12, 'mutual_nn_candidates', count(*) FROM length_checked
UNION ALL SELECT 13, 'length_ratio_ok', count_if(length_ok) FROM length_checked
UNION ALL SELECT 14, 'above_threshold', count(*) FROM gold_sentence_pairs
UNION ALL SELECT 15, 'articles_valid', count(*) FROM article_status
UNION ALL SELECT 16, 'articles_no_sentences_after_filter', count_if(status = 'no_sentences_after_filter') FROM article_status
UNION ALL SELECT 17, 'articles_no_length_ok_candidate', count_if(status = 'no_length_ok_candidate') FROM article_status
UNION ALL SELECT 18, 'articles_all_below_threshold', count_if(status = 'all_below_threshold') FROM article_status
UNION ALL SELECT 19, 'articles_with_pairs', count_if(status = 'with_pairs') FROM article_status;
