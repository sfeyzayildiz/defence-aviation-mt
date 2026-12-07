"""Align Turkish and English abstract sentences inside each article.

Steps: split sentences, drop short / wrong-language / mixed sentences, embed with LaBSE, keep
mutual nearest neighbours. Length-ratio and similarity filters are applied in sql/gold.sql so
that a new threshold does not require re-embedding.
"""

import argparse
import datetime
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml
from lingua import Language

from defence_mt.clean import SQL_DIR, build_detector, split_sentences, table_sha256

OTHER_LANGUAGE = {'tr': Language.ENGLISH, 'en': Language.TURKISH}
# Manifests of frozen benchmarks are tracked in git; the Parquet files live under data/.
BENCHMARK_DIR = SQL_DIR.parent / 'benchmarks'


def sentence_status(sentence, side, config):
    """Return 'ok', 'short', 'wrong_language' or 'mixed' for a sentence on the given side."""
    if len(sentence.split()) < config['min_sentence_words']:
        return 'short'
    detector = build_detector(('turkish', 'english'))
    segments = [
        sentence[s.start_index : s.end_index]
        for s in detector.detect_multiple_languages_of(sentence)
        if s.language == OTHER_LANGUAGE[side]
    ]
    if sum(len(segment) for segment in segments) / len(sentence) >= config['wrong_language_share']:
        return 'wrong_language'
    lowercase_run = max(
        (sum(word[0].islower() for word in segment.split()) for segment in segments), default=0
    )
    if lowercase_run >= config['mixed_min_lowercase_words']:
        return 'mixed'
    return 'ok'


def article_sentences(articles, config):
    rows = []
    for article in articles.itertuples():
        for side, text in (('tr', article.abstract_tr), ('en', article.abstract_en)):
            for position, sentence in enumerate(split_sentences(text)):
                rows.append(
                    {
                        'article_id': article.article_id,
                        'side': side,
                        'position': position,
                        'text': sentence,
                        'status': sentence_status(sentence, side, config),
                    }
                )
    return pd.DataFrame(rows)


def mutual_nearest_neighbours(similarity):
    """Index pairs (i, j) where j is i's best match and i is j's best match."""
    if similarity.size == 0:
        return []
    best_en = similarity.argmax(axis=1)
    best_tr = similarity.argmax(axis=0)
    return [(i, int(j)) for i, j in enumerate(best_en) if best_tr[j] == i]


def embed(texts, config):
    import torch
    from sentence_transformers import SentenceTransformer

    device = (
        'mps'
        if torch.backends.mps.is_available()
        else 'cuda'
        if torch.cuda.is_available()
        else 'cpu'
    )
    model = SentenceTransformer(config['labse_model'], device=device)
    return model.encode(
        texts,
        batch_size=config['batch_size'],
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )


def align_candidates(sentences, embeddings):
    """Mutual nearest neighbour pairs per article; `embeddings` rows follow `sentences` rows."""
    rows = []
    for article_id, group in sentences.groupby('article_id', sort=True):
        tr = group[group.side == 'tr']
        en = group[group.side == 'en']
        similarity = embeddings[tr.index] @ embeddings[en.index].T
        for i, j in mutual_nearest_neighbours(similarity):
            tr_row, en_row = tr.iloc[i], en.iloc[j]
            rows.append(
                {
                    'article_id': article_id,
                    'tr_position': tr_row.position,
                    'en_position': en_row.position,
                    'tr': tr_row.text,
                    'en': en_row.text,
                    # Rounded so that small device-dependent float differences do not change hashes.
                    'similarity': round(float(similarity[i, j]), 4),
                    'length_ratio': round(len(tr_row.text) / len(en_row.text), 4),
                }
            )
    return pd.DataFrame(rows)


def title_candidates(articles, config):
    """Score each article's TR/EN title pair with the same model and length rule as sentences."""
    titles = articles.dropna(subset=['title_tr', 'title_en']).reset_index(drop=True)
    tr = embed(titles.title_tr.tolist(), config)
    en = embed(titles.title_en.tolist(), config)
    return pd.DataFrame(
        {
            'article_id': titles.article_id,
            'tr': titles.title_tr,
            'en': titles.title_en,
            'similarity': np.round((tr * en).sum(axis=1).astype(float), 4),
            'length_ratio': np.round(titles.title_tr.str.len() / titles.title_en.str.len(), 4),
        }
    )


def build_candidates(config):
    paths, align_config = config['paths'], config['align']
    con = duckdb.connect(paths['database'])
    articles = con.execute(
        'SELECT article_id, title_tr, title_en, abstract_tr, abstract_en '
        'FROM silver_articles WHERE is_valid ORDER BY article_id'
    ).df()
    sentences = article_sentences(articles, align_config)
    kept = sentences[sentences.status == 'ok'].reset_index(drop=True)
    candidates = align_candidates(kept, embed(kept.text.tolist(), align_config))
    titles = title_candidates(articles, align_config)

    for table, frame in (
        ('gold_sentences', sentences),
        ('gold_alignment_candidates', candidates),
        ('gold_title_candidates', titles),
    ):
        con.register('frame', frame)
        con.execute(f'CREATE OR REPLACE TABLE {table} AS SELECT * FROM frame')
        con.unregister('frame')
    return con


def near_duplicates(queries, references, threshold):
    """Indices of `queries` with a character n-gram TF-IDF cosine >= threshold to a reference."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), lowercase=True)
    vectorizer.fit(list(queries) + list(references))
    similarity = vectorizer.transform(queries) @ vectorizer.transform(references).T
    best = similarity.max(axis=1).toarray().ravel()
    return np.flatnonzero(best >= threshold)


def mark_test_overlaps(con, threshold):
    """Flag train/validation pairs whose TR or EN side (nearly) repeats a test sentence."""
    pairs = con.execute(
        'SELECT pair_id, split, tr, en FROM gold_sentence_pairs ORDER BY pair_id'
    ).df()
    test = pairs[pairs.split == 'test']
    other = pairs[pairs.split != 'test'].reset_index(drop=True)
    if test.empty or other.empty:
        return 0
    flagged = set()
    for side in ('tr', 'en'):
        hits = near_duplicates(other[side].tolist(), test[side].tolist(), threshold)
        flagged.update(other.pair_id.iloc[hits])
    con.execute(
        'UPDATE gold_sentence_pairs SET test_overlap = list_contains($ids, pair_id)',
        {'ids': sorted(flagged)},
    )
    return len(flagged)


def build_gold(config, con=None):
    paths, align_config, split_config = config['paths'], config['align'], config['split']
    con = con or duckdb.connect(paths['database'])
    for name in ('min_length_ratio', 'max_length_ratio', 'similarity_threshold'):
        con.execute(f'SET VARIABLE {name} = {align_config[name]}')
    con.execute(f'SET VARIABLE test_years = {split_config["test_years"]}')
    con.execute(f'SET VARIABLE validation_fraction = {split_config["validation_fraction"]}')
    con.execute(f'SET VARIABLE split_seed = {split_config["seed"]}')
    con.execute(f"SET VARIABLE labse_model = '{align_config['labse_model']}'")
    con.execute((SQL_DIR / 'gold.sql').read_text(encoding='utf-8'))
    mark_test_overlaps(con, split_config['near_duplicate_threshold'])

    tables = (
        'gold_sentences',
        'gold_alignment_candidates',
        'gold_title_candidates',
        'gold_article_splits',
        'gold_sentence_pairs',
        'gold_title_pairs',
    )
    for table in tables:
        name = table.removeprefix('gold_')
        con.execute(f"COPY {table} TO '{paths['gold_dir']}/{name}.parquet' (FORMAT parquet)")
    return con


BENCHMARK_COLUMNS = (
    'pair_id, article_id, oai_id, doi, journal, category, year, tr_position, en_position, '
    'tr, en, similarity, length_ratio'
)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_benchmark(config, con, name='benchmark_test_v1'):
    """Write the test pairs once, with a tracked manifest holding their SHA-256 hashes.

    `content_sha256` (table_sha256) is the reference: it does not depend on row order or on
    the Parquet writer. `file_sha256` lets a downloaded copy be checked without DuckDB.

    An existing manifest is checked first: if the current test pairs or the Parquet file do not
    match it, nothing is written. Selection settings come from gold_build_settings, the values
    gold.sql was built with, not from the config file.
    """
    manifest_path = BENCHMARK_DIR / f'{name}.json'
    parquet_path = Path(config['paths']['gold_dir']) / f'{name}.parquet'
    staged = f'staged_{name}'
    con.execute(
        f'CREATE OR REPLACE TEMP TABLE {staged} AS SELECT {BENCHMARK_COLUMNS} '
        "FROM gold_sentence_pairs WHERE split = 'test' ORDER BY article_id, tr_position"
    )
    try:
        content_hash = table_sha256(con, staged)
        frozen = None
        if manifest_path.exists():
            frozen = json.loads(manifest_path.read_text(encoding='utf-8'))
            if frozen['content_sha256'] != content_hash:
                raise SystemExit(
                    f'{name} is frozen with different content ({frozen["content_sha256"][:12]}…, '
                    f'now {content_hash[:12]}…); make a new version instead of overwriting it.'
                )
            if parquet_path.exists() and file_sha256(parquet_path) != frozen['file_sha256']:
                raise SystemExit(
                    f'{parquet_path} does not match the file_sha256 in {manifest_path}; '
                    'restore the frozen file instead of rewriting it.'
                )
        selection = benchmark_selection(con, staged)

        con.execute(f'CREATE OR REPLACE TABLE gold_{name} AS SELECT * FROM {staged}')
        if frozen is not None and parquet_path.exists():
            return frozen
        con.execute(f"COPY gold_{name} TO '{parquet_path}' (FORMAT parquet)")
    finally:
        con.execute(f'DROP TABLE IF EXISTS {staged}')

    if frozen is not None:
        if file_sha256(parquet_path) != frozen['file_sha256']:
            raise SystemExit(
                f'{parquet_path} was rewritten with the frozen content but different bytes '
                '(Parquet writer changed); content_sha256 still matches the manifest.'
            )
        return frozen

    counts = con.execute(
        f'SELECT category, count(DISTINCT article_id), count(*) FROM gold_{name} '
        'GROUP BY category ORDER BY category'
    ).fetchall()
    manifest = {
        'name': name,
        'content_sha256': content_hash,
        'file_sha256': file_sha256(parquet_path),
        'file': parquet_path.name,
        'pairs': sum(n for _, _, n in counts),
        'articles': sum(n for _, n, _ in counts),
        'by_category': {c: {'articles': a, 'pairs': n} for c, a, n in counts},
        'selection': selection,
        'frozen_on': datetime.date.today().isoformat(),
    }
    manifest_path.parent.mkdir(exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def benchmark_selection(con, table):
    """Settings gold.sql was built with, checked against the pairs in `table`."""
    threshold, low, high, test_years, labse_model = con.execute(
        'SELECT similarity_threshold, min_length_ratio, max_length_ratio, test_years, '
        'labse_model FROM gold_build_settings'
    ).fetchall()[0]
    min_similarity, min_ratio, max_ratio, years = con.execute(
        f'SELECT min(similarity), min(length_ratio), max(length_ratio), list(DISTINCT year) '
        f'FROM {table}'
    ).fetchall()[0]
    if min_similarity < threshold or min_ratio < low or max_ratio > high:
        raise SystemExit(f'{table} does not match gold_build_settings; rerun `align gold`.')
    if not set(years) <= set(test_years):
        raise SystemExit(f'{table} has years {sorted(years)} outside test_years {test_years}.')
    return {
        'test_years': list(test_years),
        'similarity_threshold': threshold,
        'length_ratio': [low, high],
        'labse_model': labse_model,
    }


def draw_from_distinct_articles(pool, n, used_articles, rng):
    """Draw up to n pairs uniformly from `pool`, at most one per article and none from used ones."""
    picked = []
    for row in pool.sample(frac=1, random_state=rng).itertuples():
        if row.article_id not in used_articles:
            picked.append(row.Index)
            used_articles.add(row.article_id)
            if len(picked) == n:
                break
    return pool.loc[picked]


def labelling_sample(candidates, config):
    """Half stratified over similarity bins (threshold choice), half uniform (final evaluation).

    Every pair comes from a different article. Rows are shuffled and numbered afterwards, so
    neither the order nor the id reveals the similarity.
    """
    rng = np.random.default_rng(config['seed'])
    half = config['label_sample_size'] // 2
    bins = config['label_bins']
    pool = candidates.assign(
        bin=pd.cut(candidates.similarity, bins=bins, right=False).astype(str)
    ).reset_index(drop=True)

    used = set()
    per_bin = half // (len(bins) - 1)
    stratified = [
        draw_from_distinct_articles(g, per_bin, used, rng) for _, g in pool.groupby('bin')
    ]
    threshold_part = pd.concat(stratified)
    shortfall = half - len(threshold_part)
    if shortfall > 0:
        rest = pool.drop(threshold_part.index)
        threshold_part = pd.concat(
            [threshold_part, draw_from_distinct_articles(rest, shortfall, used, rng)]
        )
    evaluation_part = draw_from_distinct_articles(pool.drop(threshold_part.index), half, used, rng)

    sample = pd.concat(
        [threshold_part.assign(sample='threshold'), evaluation_part.assign(sample='evaluation')]
    )
    sample = sample.sample(frac=1, random_state=rng).reset_index(drop=True)
    sample.insert(0, 'id', range(1, len(sample) + 1))
    labels = sample[['id', 'tr', 'en']].assign(label='')
    key = sample[
        [
            'id',
            'sample',
            'bin',
            'similarity',
            'length_ratio',
            'article_id',
            'tr_position',
            'en_position',
        ]
    ]
    return labels, key


def write_labelling_files(config, con, force=False):
    gold_dir = Path(config['paths']['gold_dir'])
    labels_path = gold_dir / 'alignment_labels.csv'
    if labels_path.exists() and not force:
        existing = pd.read_csv(labels_path, dtype=str, encoding='utf-8-sig')
        if existing['label'].notna().any():
            raise SystemExit(f'{labels_path} already has labels; use --force to overwrite.')
    align_config = config['align']
    # Test (2026) articles stay out of the labelled samples.
    candidates = con.execute(
        'SELECT c.* FROM gold_alignment_candidates AS c '
        'JOIN gold_article_splits AS s USING (article_id) '
        "WHERE s.split <> 'test' AND c.length_ratio BETWEEN $low AND $high "
        'ORDER BY c.article_id, c.tr_position',
        {'low': align_config['min_length_ratio'], 'high': align_config['max_length_ratio']},
    ).df()
    labels, key = labelling_sample(candidates, align_config)
    labels.to_csv(labels_path, index=False, encoding='utf-8-sig')
    key.to_csv(gold_dir / 'alignment_labels_key.csv', index=False)
    return labels, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['candidates', 'gold', 'sample', 'freeze'])
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--force', action='store_true', help='overwrite a labelled sample')
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config, encoding='utf-8'))

    if args.command == 'sample':
        con = duckdb.connect(config['paths']['database'])
        _, key = write_labelling_files(config, con, args.force)
        print(key.groupby(['sample', 'bin']).size())
        return
    if args.command == 'freeze':
        con = duckdb.connect(config['paths']['database'])
        print(json.dumps(freeze_benchmark(config, con), indent=2))
        return
    con = build_candidates(config) if args.command == 'candidates' else None
    con = build_gold(config, con)
    print(con.sql('SELECT * FROM gold_alignment_funnel ORDER BY step_order'))
    print(
        con.sql(
            'SELECT split, count(DISTINCT article_id) AS articles, count(*) AS pairs, '
            'count_if(test_overlap) AS test_overlap FROM gold_sentence_pairs GROUP BY split'
        )
    )


if __name__ == '__main__':
    main()
