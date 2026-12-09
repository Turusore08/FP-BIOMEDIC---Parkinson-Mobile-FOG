"""Paired patient-resampling uncertainty for exploratory LOSO comparisons."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score


def _weighted_average_precision(y, scores, subject_index, multiplicity, batch_size=64):
    """Exact AP under integer subject weights, including tied scores."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    y = np.asarray(y, dtype=bool)[order]
    subject_index = np.asarray(subject_index)[order]
    scores = np.asarray(scores)[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    out = np.full(len(multiplicity), np.nan)
    for start in range(0, len(multiplicity), batch_size):
        weight = multiplicity[start:start + batch_size, subject_index].astype(float)
        tp = np.cumsum(weight * y, axis=1)[:, ends]
        total = np.cumsum(weight, axis=1)[:, ends]
        pos = tp[:, -1]
        delta = np.diff(np.concatenate([np.zeros((len(tp), 1)), tp], axis=1), axis=1)
        precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
        out[start:start + len(tp)] = np.divide((precision * delta).sum(axis=1), pos,
                                                out=np.full(len(tp), np.nan), where=pos > 0)
    return out


def paired_subject_comparison(y, baseline, candidate, subjects, *, draws=10000, seed=42):
    """Compare OOF window AP and 2-class patient AP via paired subject bootstrap.

    Window AP is bootstrapped by resampling all subjects, not individual windows.
    Wilcoxon tests per-patient AP differences for patients with both classes.
    This quantifies sampling variability only, not bias due to choosing a winner.
    """
    y = np.asarray(y, dtype=int)
    baseline = np.asarray(baseline, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    subjects = np.asarray(subjects)
    if not (len(y) == len(baseline) == len(candidate) == len(subjects)):
        raise ValueError('Predictions and subjects must be aligned')
    if not np.isfinite(baseline).all() or not np.isfinite(candidate).all():
        raise ValueError('Probabilities must be finite')
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Both FoG classes are required')
    ids, inverse = np.unique(subjects, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws_by_subject = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=draws)
    base_boot = _weighted_average_precision(y, baseline, inverse, draws_by_subject)
    cand_boot = _weighted_average_precision(y, candidate, inverse, draws_by_subject)
    differences = cand_boot - base_boot
    differences = differences[np.isfinite(differences)]
    if not len(differences):
        raise ValueError('No bootstrap replicate contained FoG')
    per_subject = []
    for idx, sid in enumerate(ids):
        mask = inverse == idx
        if len(np.unique(y[mask])) == 2:
            b = average_precision_score(y[mask], baseline[mask])
            c = average_precision_score(y[mask], candidate[mask])
            per_subject.append(float(c - b))
    diff = np.asarray(per_subject)
    p = float(wilcoxon(diff, alternative='two-sided').pvalue) if len(diff) and np.any(diff != 0) else 1.0
    return {
        'baseline_window_pr_auc': float(average_precision_score(y, baseline)),
        'candidate_window_pr_auc': float(average_precision_score(y, candidate)),
        'window_pr_delta': float(average_precision_score(y, candidate) - average_precision_score(y, baseline)),
        'window_pr_delta_bootstrap_95ci': [float(x) for x in np.quantile(differences, [.025, .975])],
        'bootstrap_draws': int(draws), 'valid_draws': len(differences),
        'subjects_resampled': len(ids), 'two_class_subjects': len(diff),
        'patient_pr_delta_mean': float(diff.mean()) if len(diff) else None,
        'patient_pr_wilcoxon_p': p,
    }


def paired_threshold_comparison(y, baseline_pred, candidate_pred, subjects, *, draws=10000, seed=42):
    """Compare pooled window F1 with a paired bootstrap over whole subjects."""
    y, baseline_pred, candidate_pred, subjects = map(np.asarray, (y, baseline_pred, candidate_pred, subjects))
    if not (len(y) == len(baseline_pred) == len(candidate_pred) == len(subjects)):
        raise ValueError("Predictions and subjects must be aligned")
    ids, inverse = np.unique(subjects, return_inverse=True)
    counts = np.zeros((len(ids), 2, 3), dtype=np.int64)
    two_class = []
    for i in range(len(ids)):
        mask = inverse == i
        true = y[mask] == 1
        if np.any(true) and np.any(~true):
            two_class.append(i)
        for j, pred in enumerate((baseline_pred[mask] == 1, candidate_pred[mask] == 1)):
            counts[i, j] = [(true & pred).sum(), (~true & pred).sum(), (true & ~pred).sum()]

    def f1(conf):
        denom = 2 * conf[..., 0] + conf[..., 1] + conf[..., 2]
        return np.divide(2 * conf[..., 0], denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)
    aggregate = np.einsum("bs,smc->bmc", weights, counts)
    boot_delta = f1(aggregate[:, 1]) - f1(aggregate[:, 0])
    overall = f1(counts.sum(axis=0))
    patient_f1 = f1(counts)
    patient_delta = patient_f1[two_class, 1] - patient_f1[two_class, 0]
    p = float(wilcoxon(patient_delta, alternative="two-sided").pvalue) if np.any(patient_delta != 0) else 1.0
    return {"baseline_window_f1": float(overall[0]), "candidate_window_f1": float(overall[1]),
            "window_f1_delta": float(overall[1] - overall[0]),
            "window_f1_delta_ci95_low": float(np.quantile(boot_delta, .025)),
            "window_f1_delta_ci95_high": float(np.quantile(boot_delta, .975)),
            "bootstrap_draws": draws, "subjects_resampled": len(ids), "two_class_subjects": len(two_class),
            "patient_f1_delta_mean": float(patient_delta.mean()) if len(patient_delta) else None,
            "patient_f1_wilcoxon_p": p}
