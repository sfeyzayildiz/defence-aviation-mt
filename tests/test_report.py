from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from defence_mt import report

ROOT = Path(__file__).resolve().parents[1]
REAL_RESULTS = ROOT / 'data' / 'drive_outputs'


def test_tr_number_uses_turkish_separators():
    assert report.tr_number(12430) == '12.430'
    assert report.tr_number(37.6604, 2) == '37,66'
    assert report.tr_percent(0.0513) == '%5,1'
    assert report.tr_p(0.00001) == '< 0,0001'


def test_holm_matches_hand_computation():
    # sorted: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 -> max(0.06, 0.04) = 0.06
    adjusted = report.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06, 0.02])


def test_holm_is_capped_at_one():
    assert report.holm([0.6, 0.7]).max() == 1.0


def _mcnemar_row(metric, a, b, only_a, only_b):
    n = only_a + only_b
    return {
        'metric': metric,
        'system_a': a,
        'system_b': b,
        'score_a': 0.05,
        'score_b': 0.04,
        'p_value': round(binomtest(only_b, n, 0.5).pvalue, 4),
        'errors_only_a': only_a,
        'errors_only_b': only_b,
    }


def test_mcnemar_holm_orients_pairs_and_flags_lost_significance():
    # Same discordant counts as the real family: only M2–M4norm (confirmed), p 0.020,
    # crosses 0.05 after correction (0.020 * 3 = 0.060).
    rows = [
        _mcnemar_row('critical_error_rate', 'M2', 'M4', 4, 20),
        _mcnemar_row('critical_error_rate_confirmed', 'M2', 'M4', 6, 15),
        _mcnemar_row('critical_error_rate', 'M2', 'M4norm', 20, 15),
        _mcnemar_row('critical_error_rate_confirmed', 'M2', 'M4norm', 23, 9),
    ]
    table = report.mcnemar_holm(pd.DataFrame(rows), pairs=[('M4', 'M2'), ('M2', 'M4norm')])
    flipped = table[table['karşılaştırma'] == 'M4–M2'].iloc[0]
    assert (flipped['yalnız_a'], flipped['yalnız_b']) == (20, 4)
    assert table.p_holm.ge(table.p).all()
    lost = table[table['anlamlılığını_kaybetti']]
    assert set(lost['karşılaştırma']) == {'M2–M4norm'}


def test_mcnemar_holm_rejects_counts_that_do_not_match_stored_p():
    row = _mcnemar_row('critical_error_rate', 'M2', 'M4', 4, 20)
    row['p_value'] = 0.5
    rows = [row, _mcnemar_row('critical_error_rate_confirmed', 'M2', 'M4', 6, 15)]
    with pytest.raises(ValueError, match='recomputed p'):
        report.mcnemar_holm(pd.DataFrame(rows), pairs=[('M2', 'M4')])


def test_speed_markdown_footnotes_the_odd_gpu():
    speed = pd.DataFrame(
        {
            'model': ['M2', 'M4'],
            'gpu': ['Tesla T4', 'NVIDIA L4'],
            'load_seconds': [41.0, 4.8],
            'translate_seconds': [72.3, 49.7],
            'sentences_per_second': [13.8, 20.0],
            'weights_gpu_mb': [1185.3, 1190.0],
            'peak_gpu_mb': [2891.6, 2900.0],
            'sentences': [995, 995],
            'num_beams': [4, 4],
            'batch_size': [32, 32],
            'dtype': ['float16', 'float16'],
        }
    )
    # Two rows tie for the mode; add a third T4 so the majority is unambiguous.
    speed = pd.concat([speed, speed.iloc[[0]].assign(model='M1')], ignore_index=True)
    text = report.speed_markdown(speed)
    assert '| M4* | NVIDIA L4 |' in text
    assert '| M2 | Tesla T4 |' in text
    assert 'M4 NVIDIA L4 üzerinde ölçüldü; diğer modeller Tesla T4 üzerinde' in text


def _segments(rows):
    columns = ['pair_id', 'tr', 'en', 'hyp', 'critical_missing_confirmed']
    return pd.DataFrame(rows, columns=columns)


def test_error_candidates_follow_the_rules():
    base = [
        ('a', 'YZ sistemi', 'AI system', None),
        ('n', 'Oran %86,22 oldu', 'Rate was 86.22%', None),
        ('p', 'Türkiye’nin gücü', 'Türkiye’s power', None),
        ('r', '2015–2025 yılları', 'the years 2015–2025', None),
        ('d', 'Üç model — A ve B — test edildi', 'Three models — A and B — were tested', None),
    ]
    m2 = _segments(
        [
            ('a', *base[0][1:3], 'AI system', None),
            ('n', *base[1][1:3], 'Rate was 86.22%', None),
            ('p', *base[2][1:3], "Turkey's power", None),
            ('r', *base[3][1:3], 'the years 20152025', 'number: 2015; number: 2025'),
            ('d', *base[4][1:3], 'Three models  A and B  were tested', None),
        ]
    )
    m4 = _segments(
        [
            ('a', *base[0][1:3], 'UAV system', 'acronym: YZ'),
            ('n', *base[1][1:3], 'Rate was 86.22', 'percent: 86,22'),
            ('p', *base[2][1:3], 'Turkeys power', None),
            ('r', *base[3][1:3], 'the years 20152025', 'number: 2015; number: 2025'),
            ('d', *base[4][1:3], 'Three models - A and B - were tested', None),
        ]
    )
    m4norm = _segments([(pid, tr, en, en, None) for pid, tr, en, _ in base])
    found = report.error_candidates({'M2': m2, 'M4': m4, 'M4norm': m4norm})
    assert {k: list(v) for k, v in found.items()} == {
        'acronym': ['a'],
        'number': ['n'],
        'possessive': ['p'],
        'range': ['r'],
        'dash': ['d'],
    }
    table = report.error_examples({'M2': m2, 'M4': m4, 'M4norm': m4norm})
    assert list(table['tür']) == list(report.ERROR_KINDS.values())
    assert list(table.columns) == ['tür', 'pair_id', 'kaynak', 'referans', 'M2', 'M4', 'M4norm']
    table.loc[0, 'M2'] = 'a | b'
    assert 'a \\| b' in report.examples_markdown(table)


def _summary():
    return pd.DataFrame(
        {
            'model': report.MODELS,
            'pairs': [878] * 6,
            'BLEU': [28.3, 37.7, 37.6, 30.6, 40.0, 40.1],
            'chrF++': [57.0, 64.2, 64.3, 60.0, 66.1, 66.4],
            'COMET': [0.854, 0.882, 0.883, 0.864, 0.884, 0.886],
            'critical_error_rate_confirmed': [0.063, 0.041, 0.021, 0.033, 0.051, 0.025],
        }
    )


def _significance(summary):
    rows = []
    for metric, column in (('BLEU', 'BLEU'), ('chrF2++', 'chrF++'), ('COMET', 'COMET')):
        values = summary.set_index('model')[column]
        width = 0.01 if column == 'COMET' else 1.0
        for a, b in zip(report.MODELS, report.MODELS[1:], strict=False):
            rows.append(
                {
                    'metric': metric,
                    'system_a': a,
                    'system_b': b,
                    'ci95_a': f'{values[a] - width}–{values[a] + width}',
                    'ci95_b': f'{values[b] - width}–{values[b] + width}',
                }
            )
    return pd.DataFrame(rows)


def test_system_intervals_parse_en_dash_ranges():
    summary = _summary()
    intervals = report.system_intervals(_significance(summary), 'BLEU')
    assert intervals['M4'] == pytest.approx((39.0, 41.0))
    assert set(intervals) == set(report.MODELS)


def test_figures_write_png(tmp_path):
    pytest.importorskip('matplotlib')
    summary = _summary()
    paths = [
        report.figure_models(summary, _significance(summary), tmp_path),
        report.figure_ablation(summary, _significance(summary), tmp_path),
    ]
    punct = pd.DataFrame(
        {
            'model': report.ABLATION,
            'references_with_possessive': [76] * 4,
            'possessive_kept': [49, 50, 10, 47],
            'possessive_rate': [0.6447, 0.6579, 0.1316, 0.6184],
        }
    )
    paths.append(report.figure_possessive(punct, punct, tmp_path))
    log = pd.DataFrame(
        {
            'step': [0, 1, 2, 2],
            'kind': ['validation', 'train', 'train', 'validation'],
            'loss': [1.2, 1.3, 1.1, 1.0],
        }
    )
    paths.append(report.figure_loss({'M4': log, 'M4norm': log}, tmp_path))
    for path in paths:
        assert path.exists() and path.stat().st_size > 1000


def test_readme_files_are_in_english(tmp_path):
    pytest.importorskip('matplotlib')
    comparison = tmp_path / 'eval' / 'comparison'
    comparison.mkdir(parents=True)
    summary = _summary()
    rows = [
        _mcnemar_row(m, a, b, 4, 9) for a, b in report.HOLM_PAIRS for m in report.CRITICAL_METRICS
    ]
    significance = pd.concat([_significance(summary), pd.DataFrame(rows)])
    summary.to_csv(comparison / 'summary.csv', index=False)
    summary.to_csv(comparison / 'by_category.csv', index=False)
    significance.to_csv(comparison / 'significance.csv', index=False)
    for system in report.ABLATION:
        folder = tmp_path / 'eval' / system
        folder.mkdir()
        _article_table(['a b c d e'] * 4, [False] * 4).to_csv(folder / 'segments.csv', index=False)
    paths = report.build_readme(tmp_path, tmp_path / 'docs')
    assert all(p.exists() for p in paths)
    assert paths[-1].name == 'ablation.png'
    holm = pd.read_csv(tmp_path / 'docs' / 'results' / 'critical_errors_holm.csv')
    assert ' '.join(holm.columns).isascii()
    assert set(holm.critical_errors) == {'all', 'confirmed'}


def _article_table(hyps, errors):
    return pd.DataFrame(
        {
            'pair_id': ['1', '2', '3', '4'],
            'article_id': ['a', 'a', 'a', 'b'],
            'en': ['the flight was safe today'] * 4,
            'hyp': hyps,
            'critical_error': errors,
            'critical_error_confirmed': errors,
        }
    )


def test_article_level_resamples_whole_articles():
    good, bad = 'the flight was safe today', 'one two three four five'
    segments = {
        'x': _article_table([bad] * 4, [True, True, True, False]),
        'y': _article_table([good] * 4, [False] * 4),
    }
    table = report.article_level(segments, pairs=[('x', 'y')], samples=200).set_index('metric')
    assert table.loc['BLEU', 'change'] == pytest.approx(100, abs=0.01)
    errors = table.loc['critical_error_rate']
    # Article a has all the errors: drawn twice the change is -100, drawn never it is 0.
    assert (errors.change, errors.ci95_low, errors.ci95_high) == (-75, -100, 0)
    assert errors.articles == 2


def test_article_level_needs_the_same_sentences():
    one, two = _article_table(['a'] * 4, [False] * 4), _article_table(['a'] * 4, [False] * 4)
    two['pair_id'] = ['1', '2', '3', '5']
    with pytest.raises(ValueError, match='other sentences'):
        report.article_level({'x': one, 'y': two}, pairs=[('x', 'y')], samples=10)


def test_ablation_texts_cover_the_same_labels():
    assert report.ABLATION_TEXT['tr'].keys() == report.ABLATION_TEXT['en'].keys()


@pytest.mark.skipif(
    not (REAL_RESULTS / 'eval' / 'comparison' / 'significance.csv').exists(),
    reason='real evaluation outputs not present',
)
def test_real_holm_family():
    significance = pd.read_csv(REAL_RESULTS / 'eval' / 'comparison' / 'significance.csv')
    if not {'M2norm', 'M4norm'} <= set(significance.system_a) | set(significance.system_b):
        pytest.skip('ablation rows not present')
    table = report.mcnemar_holm(significance)
    assert len(table) == 8
    lost = table[table['anlamlılığını_kaybetti']]
    assert list(lost['karşılaştırma'] + ' ' + lost['kritik hata']) == ['M2–M4norm doğrulanmış']


def test_gold_connection_counts_funnel_from_parquet(tmp_path):
    pd.DataFrame(
        {
            'article_id': [1, 1, 1, 1, 2, 2, 2],
            'side': ['tr', 'tr', 'en', 'en', 'tr', 'en', 'en'],
            'status': ['ok', 'ok', 'ok', 'short', 'ok', 'ok', 'ok'],
        }
    ).to_parquet(tmp_path / 'sentences.parquet')
    pd.DataFrame({'length_ratio': [0.3, 1.0, 2.5, 2.6]}).to_parquet(
        tmp_path / 'alignment_candidates.parquet'
    )
    pd.DataFrame({'pair_id': ['a', 'b']}).to_parquet(tmp_path / 'sentence_pairs.parquet')
    pd.DataFrame(
        {
            'tr_key': ['x'],
            'tr_term': ['X'],
            'en_variants': [['Y']],
            'n_articles': [1],
            'category': ['aviation'],
            'identical_in_both': [False],
        }
    ).to_parquet(tmp_path / 'glossary.parquet')
    con = report.gold_connection(tmp_path)
    funnel = dict(con.execute('SELECT step, n FROM gold_alignment_funnel').fetchall())
    # article 1: min(2 tr, 1 en) = 1; article 2: min(1, 2) = 1
    assert funnel == {
        'kept_tr': 3,
        'kept_en': 3,
        'pair_upper_bound': 2,
        'mutual_nn_candidates': 4,
        'length_ratio_ok': 2,
        'above_threshold': 2,
    }
    assert con.execute('SELECT en_variants[1] FROM gold_glossary').fetchone() == ('Y',)


def test_wilson_interval_matches_known_values():
    # 36 / 878 (M2, confirmed critical errors): Wilson 95% interval by hand.
    low, high = report.wilson_interval(36, 878)
    assert (round(low, 4), round(high, 4)) == (0.0298, 0.0562)
    low, high = report.wilson_interval(0, 50)
    assert low == 0 and 0 < high < 0.08


def test_tsne_unlabelled_has_generic_words_and_names():
    keys = report.tsne_unlabelled(ROOT / 'configs' / 'generic_terms.yaml')
    assert {'türkiye', 'strateji', 'abd', 'güvenlik'} <= keys
    assert not {'terörizm', 'istihbarat', 'siber güvenlik'} & keys


def test_place_labels_avoid_markers_labels_and_each_other():
    pytest.importorskip('matplotlib')
    plt = report._plt()
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 10, size=(60, 2))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(xy[:, 0], xy[:, 1], s=20)
    ax.set_xlim(-1, 11)
    ax.set_ylim(-1, 11)
    items = [(f'term number {i}', x, y) for i, (x, y) in enumerate(xy[:25])]
    placed = report.place_labels(ax, items, xy, limit=12)
    assert 0 < len(placed) <= 12
    markers = ax.transData.transform(xy)
    pad = 3.5 * fig.dpi / 72
    boxes = [box for _, _, box in placed]
    for i, box in enumerate(boxes):
        assert not report._in_box(markers, box, pad)
        assert not any(box.overlaps(other) for other in boxes[i + 1 :])
    plt.close(fig)
