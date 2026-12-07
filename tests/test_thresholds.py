import numpy as np
import pandas as pd
import pytest

from defence_mt.thresholds import (
    bin_weights,
    choose_threshold,
    read_labels,
    scores,
    threshold_sweep,
)


def test_scores_unweighted_and_weighted():
    labels = [1, 1, 0, 0]
    accepted = [True, False, True, False]
    plain = scores(labels, accepted)
    assert (plain['tp'], plain['fp'], plain['fn'], plain['tn']) == (1, 1, 1, 1)
    assert plain['precision'] == plain['recall'] == plain['f1'] == 0.5

    weighted = scores(labels, accepted, weights=[3, 1, 1, 1])
    assert weighted['precision'] == 0.75
    assert weighted['recall'] == 0.75


def test_scores_with_nothing_accepted():
    assert scores([1, 0], [False, False])['f1'] == 0.0


def test_bin_weights_scale_each_label_to_its_bin():
    sample = pd.DataFrame({'bin': ['[0.0, 0.5)', '[0.5, 1.01)', '[0.5, 1.01)']})
    population = pd.Series([0.1] * 10 + [0.7] * 40)
    weights = bin_weights(sample, population, [0.0, 0.5, 1.01])
    assert weights.tolist() == [10.0, 20.0, 20.0]


def test_choose_threshold_takes_middle_of_widest_tied_run():
    sweep = pd.DataFrame({'threshold': np.round(np.arange(0, 1, 0.1), 1)})
    sweep['f1'] = [0.5, 0.9, 0.9, 0.9, 0.9, 0.6, 0.9, 0.2, 0.1, 0.0]
    assert choose_threshold(sweep) == 0.3

    sweep['f1'] = [0.5, 0.6, 0.95, 0.9, 0.9, 0.6, 0.9, 0.2, 0.1, 0.0]
    assert choose_threshold(sweep) == 0.2


def test_threshold_sweep_separates_clean_labels():
    sample = pd.DataFrame({'similarity': [0.4, 0.6, 0.75, 0.85, 0.95], 'label': [0, 0, 1, 1, 1]})
    sweep = threshold_sweep(sample, weights=np.ones(5))
    assert 0.6 < choose_threshold(sweep) <= 0.75
    assert sweep.f1.max() == 1.0


def test_read_labels_rejects_unlabelled_rows(tmp_path):
    pd.DataFrame({'id': [1, 2], 'tr': ['a', 'b'], 'en': ['a', 'b'], 'label': ['1', '']}).to_csv(
        tmp_path / 'alignment_labels.csv', index=False, encoding='utf-8-sig'
    )
    pd.DataFrame({'id': [1, 2], 'similarity': [0.9, 0.5]}).to_csv(
        tmp_path / 'alignment_labels_key.csv', index=False
    )
    with pytest.raises(ValueError, match='1 rows without'):
        read_labels(tmp_path, 'alignment')
