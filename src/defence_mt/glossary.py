"""Build a TR->EN term glossary from the author keywords of training articles.

Keyword lists are not in the same order in both languages (some are sorted alphabetically per
language), so terms are matched inside each article by LaBSE similarity with the Hungarian
algorithm instead of by position.
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

from defence_mt.align import draw_from_distinct_articles, embed
from defence_mt.clean import turkish_lower


def term_key(term, lang):
    """Lower-cased, space-normalised term; Turkish uses dotted/dotless i rules."""
    lowered = turkish_lower(term) if lang == 'tr' else term.casefold()
    return ' '.join(lowered.split())


def match_terms(similarity):
    """One-to-one term matching that maximises the total similarity."""
    rows, cols = linear_sum_assignment(similarity, maximize=True)
    return list(zip(rows.tolist(), cols.tolist(), strict=True))


def keyword_articles(con):
    return con.execute(
        """
        SELECT a.article_id, a.category, a.keywords_tr, a.keywords_en
        FROM silver_articles AS a
        JOIN gold_article_splits AS s USING (article_id)
        WHERE s.split = 'train'
          AND NOT coalesce(a.keyword_language_unclear, false)
          AND len(a.keywords_tr) > 0
          AND len(a.keywords_en) > 0
        ORDER BY a.article_id
        """
    ).df()


def keyword_pairs(articles, vectors, threshold):
    """All Hungarian matches with a status: accepted, count_mismatch or below_threshold."""
    rows = []
    for article in articles.itertuples():
        tr_terms, en_terms = list(article.keywords_tr), list(article.keywords_en)
        similarity = (
            np.array([vectors[t] for t in tr_terms]) @ np.array([vectors[t] for t in en_terms]).T
        )
        counts_equal = len(tr_terms) == len(en_terms)
        for i, j in match_terms(similarity):
            score = round(float(similarity[i, j]), 4)
            if not counts_equal:
                status = 'count_mismatch'
            elif score < threshold:
                status = 'below_threshold'
            else:
                status = 'accepted'
            rows.append(
                {
                    'article_id': article.article_id,
                    'category': article.category,
                    'tr': tr_terms[i],
                    'en': en_terms[j],
                    'tr_key': term_key(tr_terms[i], 'tr'),
                    'en_key': term_key(en_terms[j], 'en'),
                    'identical': tr_terms[i].casefold() == en_terms[j].casefold(),
                    'similarity': score,
                    'same_position': i == j,
                    'status': status,
                }
            )
    return pd.DataFrame(rows)


# Most frequent surface forms win; ties are broken alphabetically so reruns give the same table.
GLOSSARY_SQL = """
CREATE OR REPLACE TABLE gold_glossary AS
WITH accepted AS (
    SELECT * FROM gold_keyword_pairs WHERE status = 'accepted'
),
tr_forms AS (
    SELECT tr_key, tr, count(*) AS n FROM accepted GROUP BY ALL
),
en_forms AS (
    SELECT tr_key, en_key, en, count(*) AS n FROM accepted GROUP BY ALL
),
variants AS (
    SELECT tr_key, en_key, first(en ORDER BY n DESC, en) AS en, sum(n) AS n
    FROM en_forms
    GROUP BY ALL
),
categories AS (
    SELECT tr_key, category, count(*) AS n FROM accepted GROUP BY ALL
),
stats AS (
    SELECT
        tr_key,
        count(DISTINCT article_id) AS n_articles,
        round(avg(similarity), 4) AS mean_similarity,
        bool_and(identical) AS identical_in_both
    FROM accepted
    GROUP BY tr_key
)
SELECT
    tr_key,
    t.tr_term,
    v.en_variants,
    s.n_articles,
    s.mean_similarity,
    c.category,
    s.identical_in_both
FROM stats AS s
JOIN (SELECT tr_key, first(tr ORDER BY n DESC, tr) AS tr_term FROM tr_forms GROUP BY tr_key) AS t
    USING (tr_key)
JOIN (SELECT tr_key, list(en ORDER BY n DESC, en) AS en_variants FROM variants GROUP BY tr_key) AS v
    USING (tr_key)
JOIN (
    SELECT tr_key, first(category ORDER BY n DESC, category) AS category
    FROM categories
    GROUP BY tr_key
) AS c USING (tr_key)
ORDER BY s.n_articles DESC, tr_key;

CREATE OR REPLACE TABLE gold_glossary_quarantine AS
SELECT * FROM gold_keyword_pairs WHERE status <> 'accepted' ORDER BY article_id, tr;
"""


def build_glossary(config):
    paths, glossary_config = config['paths'], config['glossary']
    con = duckdb.connect(paths['database'])
    articles = keyword_articles(con)
    terms = sorted(
        {t for column in ('keywords_tr', 'keywords_en') for ts in articles[column] for t in ts}
    )
    vectors = dict(zip(terms, embed(terms, config['align']), strict=True))
    pairs = keyword_pairs(articles, vectors, glossary_config['similarity_threshold'])

    con.register('pairs_df', pairs)
    con.execute('CREATE OR REPLACE TABLE gold_keyword_pairs AS SELECT * FROM pairs_df')
    con.unregister('pairs_df')
    con.execute(GLOSSARY_SQL)
    for table in ('gold_keyword_pairs', 'gold_glossary', 'gold_glossary_quarantine'):
        name = table.removeprefix('gold_')
        con.execute(f"COPY {table} TO '{paths['gold_dir']}/{name}.parquet' (FORMAT parquet)")
    return con


def check_sample(pairs, config):
    """Pairs from equal-count articles, stratified over similarity bins, one per article."""
    rng = np.random.default_rng(config['seed'])
    bins = config['check_bins']
    pool = pairs[pairs.status != 'count_mismatch']
    pool = pool.assign(bin=pd.cut(pool.similarity, bins=bins, right=False).astype(str))
    per_bin = config['check_sample_size'] // (len(bins) - 1)
    used = set()
    sample = pd.concat(
        [draw_from_distinct_articles(g, per_bin, used, rng) for _, g in pool.groupby('bin')]
    )
    sample = sample.sample(frac=1, random_state=rng).reset_index(drop=True)
    sample.insert(0, 'id', range(1, len(sample) + 1))
    labels = sample[['id', 'tr', 'en']].assign(label='')
    key = sample[['id', 'bin', 'similarity', 'same_position', 'article_id']]
    return labels, key


def write_check_files(config, con, force=False):
    gold_dir = Path(config['paths']['gold_dir'])
    labels_path = gold_dir / 'glossary_labels.csv'
    if labels_path.exists() and not force:
        existing = pd.read_csv(labels_path, dtype=str, encoding='utf-8-sig')
        if existing['label'].notna().any():
            raise SystemExit(f'{labels_path} already has labels; use --force to overwrite.')
    pairs = con.execute('SELECT * FROM gold_keyword_pairs ORDER BY article_id, tr').df()
    labels, key = check_sample(pairs, config['glossary'])
    labels.to_csv(labels_path, index=False, encoding='utf-8-sig')
    key.to_csv(gold_dir / 'glossary_labels_key.csv', index=False)
    return labels, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'sample'])
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--force', action='store_true', help='overwrite a labelled sample')
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config, encoding='utf-8'))

    if args.command == 'build':
        con = build_glossary(config)
        print(con.sql('SELECT status, count(*) AS pairs FROM gold_keyword_pairs GROUP BY status'))
        print(
            con.sql(
                'SELECT count(*) AS terms, sum(len(en_variants)) AS en_variants FROM gold_glossary'
            )
        )
        return
    con = duckdb.connect(config['paths']['database'])
    _, key = write_check_files(config, con, args.force)
    print(key.groupby('bin').size())


if __name__ == '__main__':
    main()
