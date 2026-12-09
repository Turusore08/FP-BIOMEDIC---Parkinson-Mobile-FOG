import numpy as np
from sklearn.metrics import average_precision_score, f1_score
from src.stage3_stats import _weighted_average_precision, paired_subject_comparison, paired_threshold_comparison


def test_weighted_ap_matches_repeated_patients_with_ties():
    y = np.array([0, 1, 1, 0, 1, 0])
    prob = np.array([.2, .8, .8, .8, .4, .1])
    subjects = np.array([0, 0, 1, 1, 2, 2])
    multiplicity = np.array([[1, 1, 1], [0, 2, 1], [3, 1, 2]])
    actual = _weighted_average_precision(y, prob, subjects, multiplicity)
    for i, weights in enumerate(multiplicity):
        idx = np.repeat(np.arange(len(y)), weights[subjects])
        np.testing.assert_allclose(actual[i], average_precision_score(y[idx], prob[idx]))


def test_identical_predictions_have_zero_delta_and_ci():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([.2, .8, .1, .9, .6, .5])
    result = paired_subject_comparison(y, p, p, [1, 1, 2, 2, 3, 3], draws=200)
    assert result['subjects_resampled'] == 3
    assert result['window_pr_delta'] == 0
    assert result['window_pr_delta_bootstrap_95ci'] == [0., 0.]
    assert result['patient_pr_wilcoxon_p'] == 1.


def test_paired_threshold_f1_uses_whole_subjects():
    y = np.array([0, 1, 0, 1, 0, 1])
    base = np.array([1, 0, 1, 0, 0, 0])
    candidate = np.array([0, 1, 0, 1, 0, 1])
    result = paired_threshold_comparison(y, base, candidate, [1, 1, 2, 2, 3, 3], draws=200)
    np.testing.assert_allclose(result["baseline_window_f1"], f1_score(y, base))
    np.testing.assert_allclose(result["candidate_window_f1"], f1_score(y, candidate))
    assert result["window_f1_delta_ci95_low"] > 0
    assert result["subjects_resampled"] == result["two_class_subjects"] == 3
