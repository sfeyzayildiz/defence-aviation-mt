import sys
import types

import numpy as np
import pandas as pd
import pytest

from defence_mt import comet_runner
from defence_mt.evaluate import (
    critical_check,
    join_outputs,
    language_flags,
    load_config,
    longest_variant,
    mcnemar_rows,
    paired_bootstrap,
    percentile_ci,
    term_accuracy,
    term_consistency,
    term_occurrences,
    unexpected_characters,
)

VARIANTS = {
    'insansız hava aracı': ['Unmanned aerial vehicle', 'UAV'],
    'güvenlik': ['Security', 'Safety'],
    'terörizm': ['Terrorism'],
}


def make_terms(rows):
    return pd.DataFrame(
        rows, columns=['pair_id', 'tr_key', 'en', 'generic', 'gold', 'frequency_band']
    )


# ---------------------------------------------------------------- term matching


@pytest.mark.parametrize(
    'hyp',
    [
        'Unmanned aerial vehicles are used.',
        'the unmanned-aerial vehicle',
        "the Unmanned Aerial Vehicle's range",
    ],
)
def test_term_hit_ignores_case_hyphens_and_plural(hyp):
    terms = make_terms(
        [('p1', 'insansız hava aracı', 'Unmanned aerial vehicle', False, True, 'rare')]
    )
    occurrences = term_occurrences(terms, pd.Series({'p1': hyp}), VARIANTS)
    assert occurrences.hit.tolist() == [True]


def test_term_hit_needs_the_reference_variant_but_any_variant_is_recorded():
    terms = make_terms(
        [('p1', 'insansız hava aracı', 'Unmanned aerial vehicle', False, True, 'rare')]
    )
    occurrences = term_occurrences(terms, pd.Series({'p1': 'A UAV flew.'}), VARIANTS)
    assert occurrences.hit.tolist() == [False]
    assert occurrences.hit_any_variant.tolist() == [True]


def test_term_hit_does_not_match_inside_words():
    terms = make_terms([('p1', 'terörizm', 'Terrorism', False, False, None)])
    occurrences = term_occurrences(terms, pd.Series({'p1': 'counterterrorismo'}), VARIANTS)
    assert occurrences.hit.tolist() == [False]


def test_term_accuracy_excludes_generic_words_and_splits_gold_bands():
    terms = make_terms(
        [
            ('p1', 'insansız hava aracı', 'Unmanned aerial vehicle', False, True, 'rare'),
            ('p2', 'terörizm', 'Terrorism', False, True, 'frequent'),
            ('p3', 'terörizm', 'Terrorism', False, False, None),
            ('p1', 'güvenlik', 'Security', True, False, None),
        ]
    )
    hyps = pd.Series(
        {'p1': 'Unmanned aerial vehicles and security.', 'p2': 'Terror.', 'p3': 'Terrorism.'}
    )
    result = term_accuracy(term_occurrences(terms, hyps, VARIANTS))
    assert result['all_verified']['occurrences'] == 3
    assert result['all_verified']['accuracy'] == round(2 / 3, 4)
    assert result['all_verified']['excluded_generic_occurrences'] == 1
    assert result['gold']['occurrences'] == 2
    assert result['gold']['by_band']['rare']['accuracy'] == 1.0
    assert result['gold']['by_band']['frequent']['accuracy'] == 0.0


def test_term_occurrences_only_for_scored_pairs():
    terms = make_terms([('p9', 'terörizm', 'Terrorism', False, False, None)])
    assert term_occurrences(terms, pd.Series({'p1': 'x'}), VARIANTS).empty


# ---------------------------------------------------------------- term consistency


def test_longest_matching_variant_is_used():
    assert longest_variant('public safety rules', ['Safety', 'Public safety']) == 'public safety'
    assert longest_variant('nothing here', ['Safety']) is None


def test_term_consistency():
    occurrences = make_terms(
        [
            ('p1', 'güvenlik', 'Security', False, False, None),
            ('p2', 'güvenlik', 'Security', False, False, None),
            ('p3', 'güvenlik', 'Security', False, False, None),
            ('p4', 'güvenlik', 'Security', False, False, None),
            ('p1', 'terörizm', 'Terrorism', False, False, None),
            ('p2', 'terörizm', 'Terrorism', False, False, None),
            ('p3', 'insansız hava aracı', 'UAV', False, False, None),
        ]
    )
    texts = pd.Series(
        {
            'p1': 'security and terrorism',
            'p2': 'Security, terrorism',
            'p3': 'safety of the UAV',
            'p4': 'none of them',
        }
    )
    result = term_consistency(occurrences, texts, VARIANTS)
    # güvenlik: security, security, safety, (none) -> 2/3; terörizm: 2/2; UAV: single, skipped.
    assert result['terms_with_2_plus_occurrences'] == 2
    assert result['terms_scored'] == 2
    assert result['mean_consistency'] == round((2 / 3 + 1) / 2, 4)
    assert result['occurrence_consistency'] == round(4 / 5, 4)
    assert result['fully_consistent_terms'] == 0.5
    assert result['unmatched_occurrences'] == round(1 / 6, 4)


# ---------------------------------------------------------------- outputs and flags


def test_join_outputs_keeps_raw_text_and_needs_every_pair():
    pairs = pd.DataFrame({'pair_id': ['a', 'b'], 'tr': ['x', 'y'], 'en': ['x', 'y']})
    predictions = pd.DataFrame({'pair_id': ['b', 'a', 'c'], 'hyp': [' y ', None, 'z']})
    joined = join_outputs(pairs, predictions)
    assert joined.hyp.tolist() == ['', ' y ']
    with pytest.raises(ValueError, match='no prediction'):
        join_outputs(pairs, predictions[predictions.pair_id != 'a'])
    with pytest.raises(ValueError, match='repeat'):
        join_outputs(pairs, pd.concat([predictions, predictions]))


def test_language_flags():
    flags = language_flags(
        [
            'This study examines the role of unmanned aerial vehicles.',
            'Bu çalışma insansız hava araçlarının rolünü incelemektedir.',
            '   ',
            'NATO',
        ],
        ['turkish', 'english'],
        3,
    )
    assert flags.empty_output.tolist() == [False, False, True, False]
    assert flags.wrong_language.tolist() == [False, True, False, False]


def test_unexpected_characters():
    assert unexpected_characters('a � b — é', 'kaynak —', 'ref é') == '�'


def test_critical_check_confirmed_needs_the_reference():
    pairs = pd.DataFrame(
        {
            'pair_id': ['p1'],
            'tr': ['Oran %15 arttı ve 2025 yılında 3 sistem alındı.'],
            'en': ['The rate rose 15% and three systems were bought.'],  # drops 2025
        }
    )
    tables = critical_check(pairs, {'M1': ['The rate rose.']}, {})
    model, reference = tables['M1'].iloc[0], tables['reference'].iloc[0]
    assert reference.critical_missing == 'number: 2025'
    assert model.critical_missing == 'percent: 15; number: 2025; number: 3'
    assert model.critical_missing_confirmed == 'percent: 15; number: 3'
    assert model.missing_number == 2 and model.missing_percent == 1


# ---------------------------------------------------------------- significance


def test_percentile_ci_uses_sacrebleu_convention():
    assert percentile_ci(np.arange(1000)) == [25.0, 974.0]


def test_paired_bootstrap_covers_every_pair():
    refs = ['the cat sat on the mat', 'a plane flew over the sea', 'the army moved north'] * 4
    systems = {
        'M1': refs,
        'M2': ['the cat sat', 'a plane flew', 'the army moved'] * 4,
        'M3': ['cat mat', 'plane sea', 'army north'] * 4,
    }
    rows = paired_bootstrap(systems, refs, samples=100, seed=12345)
    assert {(r['system_a'], r['system_b']) for r in rows} == {
        ('M1', 'M2'),
        ('M1', 'M3'),
        ('M2', 'M3'),
    }
    assert {r['metric'] for r in rows} == {'BLEU', 'chrF2++'}
    for row in rows:
        low, high = row['delta_ci95']
        assert low <= row['delta_b_minus_a'] <= high
        assert 0 <= row['p_value'] <= 1
        assert 'bs:100' in row['signature']


def test_paired_bootstrap_compares_m4_with_m2():
    refs = ['the cat sat on the mat', 'a plane flew over the sea', 'the army moved north'] * 4
    systems = {
        'M1': refs,
        'M2': ['the cat sat', 'a plane flew', 'the army moved'] * 4,
        'M3': ['cat mat', 'plane sea', 'army north'] * 4,
        'M4': ['the cat sat on a mat', 'a plane flew over sea', 'the army moved'] * 4,
    }
    rows = paired_bootstrap(systems, refs, samples=100, seed=12345)
    m4_m2 = [r for r in rows if (r['system_a'], r['system_b']) == ('M2', 'M4')]
    # M2 is the baseline of the pair, so the delta is M4 - M2.
    assert {r['metric'] for r in m4_m2} == {'BLEU', 'chrF2++'}
    assert all(r['delta_b_minus_a'] > 0 for r in m4_m2)
    assert len(rows) == 6 * 2


# ---------------------------------------------------------------- COMET glue


@pytest.fixture
def fake_comet(monkeypatch):
    """comet-compare's bootstrap helpers (as in unbabel-comet 2.2.7) without the package."""

    def bootstrap_resampling(seg_scores, sample_size, num_splits):
        ids = np.random.choice(seg_scores.shape[1], size=(sample_size, num_splits), replace=True)
        return np.mean(np.take(seg_scores, ids, axis=1), axis=1)

    def pairwise_bootstrap(sys_scores, systems):
        from itertools import combinations

        for (x, xs), (y, ys) in combinations(zip(systems, sys_scores, strict=True), 2):
            delta = xs - ys
            yield {
                'x_name': x,
                'y_name': y,
                'bootstrap_resampling': {
                    'x-mean': float(xs.mean()),
                    'y-mean': float(ys.mean()),
                    'ties (%)': float((abs(delta) < 0.001).mean()),
                    'x_wins (%)': float((delta >= 0.001).mean()),
                    'y_wins (%)': float((delta <= -0.001).mean()),
                },
            }

    compare = types.ModuleType('comet.cli.compare')
    compare.bootstrap_resampling = bootstrap_resampling
    compare.pairwise_bootstrap = pairwise_bootstrap
    monkeypatch.setitem(sys.modules, 'comet', types.ModuleType('comet'))
    monkeypatch.setitem(sys.modules, 'comet.cli', types.ModuleType('comet.cli'))
    monkeypatch.setitem(sys.modules, 'comet.cli.compare', compare)


def test_comet_runner_zeroes_flagged_segments_before_statistics(fake_comet):
    raw = {'M1': [0.8, 0.9, 0.7, 0.85], 'M2': [0.6, 0.5, 0.65, 0.55]}

    def fake_score(model, revision, sources, references, systems, batch_size):
        return raw, {'model': model}

    payload = {
        'model': 'Unbabel/wmt22-comet-da',
        'revision': 'abc',
        'batch_size': 8,
        'num_splits': 200,
        'sample_ratio': 1.0,
        'seed': 1,
        'pair_ids': ['a', 'b', 'c', 'd'],
        'sources': ['s'] * 4,
        'references': ['r'] * 4,
        'systems': {'M1': ['m'] * 4, 'M2': ['m'] * 4},
        'zero': {'M1': [False, True, False, False], 'M2': [False] * 4},
    }
    result = comet_runner.run(payload, score_fn=fake_score)
    assert result['raw'] == raw
    assert result['zeroed']['M1'] == [0.8, 0.0, 0.7, 0.85]
    assert result['systems']['M1']['score'] == pytest.approx(np.mean([0.8, 0.0, 0.7, 0.85]))
    (pair,) = result['pairs']
    assert (pair['x_name'], pair['y_name']) == ('M1', 'M2')
    assert pair['delta_y_minus_x'] == pytest.approx(0.575 - 0.5875)
    low, high = pair['delta_ci95']
    assert low <= pair['delta_y_minus_x'] <= high
    assert 0 <= pair['paired_t-test']['p_value'] <= 1


def test_mcnemar_counts_discordant_pairs_for_every_pair_including_m4():
    ids = [f'p{i}' for i in range(12)]

    def frame(errors):
        flags = [i in errors for i in range(12)]
        return pd.DataFrame(
            {'pair_id': ids, 'critical_error': flags, 'critical_error_confirmed': flags}
        )

    frames = {
        'M1': frame(set(range(10))),
        'M2': frame({0, 1}),
        'M3': frame({0, 1}),
        'M4': frame({0}),
    }
    rows = mcnemar_rows(frames)
    assert len(rows) == 6 * 2
    by_pair = {(r['system_a'], r['system_b'], r['metric']): r for r in rows}
    m1_m2 = by_pair['M1', 'M2', 'critical_error_rate']
    # 8 pairs wrong only in M1, none only in M2: p = 2 * 0.5**8
    assert (m1_m2['errors_only_a'], m1_m2['errors_only_b']) == (8, 0)
    assert m1_m2['p_value'] == round(2 * 0.5**8, 4)
    assert m1_m2['delta_b_minus_a'] == round(2 / 12 - 10 / 12, 4)
    assert by_pair['M2', 'M3', 'critical_error_rate']['p_value'] == 1.0
    m2_m4 = by_pair['M2', 'M4', 'critical_error_rate_confirmed']
    assert (m2_m4['errors_only_a'], m2_m4['errors_only_b'], m2_m4['p_value']) == (1, 0, 1.0)
    assert {r['test'] for r in rows} == {'exact McNemar (two-sided)'}


def test_comet_environment_pins_setuptools_for_pkg_resources():
    packages = load_config()['evaluate']['comet']['packages']
    assert 'unbabel-comet==2.2.7' in packages
    assert 'setuptools<81' in packages


def test_manifest_records_the_loaded_code_not_the_disk(monkeypatch, tmp_path):
    from defence_mt import evaluate

    monkeypatch.setattr(evaluate, 'LOADED_CODE', {'commit': 'old', 'uncommitted_changes': None})
    monkeypatch.setattr(
        evaluate, 'code_version', lambda: {'commit': 'new', 'uncommitted_changes': None}
    )
    manifest = evaluate.write_manifest(tmp_path, 'test', {})
    assert manifest['code'] == {'commit': 'old', 'uncommitted_changes': None, 'matches_disk': False}
