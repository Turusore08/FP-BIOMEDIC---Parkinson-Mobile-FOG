"""Three-level LOSO evaluation metrics: window, per-patient (with CI), and episode-level."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def select_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose threshold in [0.05, 0.95] maximizing F1 on inner validation."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.size == 0 or len(np.unique(y)) < 2:
        return 0.50

    best_thr = 0.50
    best_f1 = -1.0
    for thr in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = p >= thr
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum((~pred) & (y == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if (f1 > best_f1) or (abs(f1 - best_f1) < 1e-12 and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def compute_window_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute window-level classification metrics, guarding single-class cases."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(y_prob, dtype=np.float64)
    yhat = np.asarray(y_pred, dtype=bool)
    pos = y == 1
    neg = y == 0

    tp = int(np.sum(yhat & pos))
    fp = int(np.sum(yhat & neg))
    tn = int(np.sum((~yhat) & neg))
    fn = int(np.sum((~yhat) & pos))

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    bal_acc = float(0.5 * (rec + spec)) if (rec is not None and spec is not None) else None

    roc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    pr = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None
    brier = float(brier_score_loss(y, np.clip(p, 0.0, 1.0))) if y.size else None

    return {
        "n_windows": int(y.size),
        "n_pos": int(pos.sum()),
        "n_neg": int(neg.sum()),
        "pos_rate": float(pos.mean()) if y.size else 0.0,
        "roc_auc": roc,
        "pr_auc": pr,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "balanced_accuracy": bal_acc,
        "brier_score": brier,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _bootstrap_summary(values: list[float], n_bootstrap: int = 1000, seed: int = 42) -> dict[str, Any]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "ci95_low": None, "ci95_high": None}
    mean_v = float(arr.mean())
    std_v = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    med_v = float(np.median(arr))
    if arr.size == 1:
        return {"n": 1, "mean": mean_v, "std": 0.0, "median": med_v, "ci95_low": mean_v, "ci95_high": mean_v}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "n": int(arr.size),
        "mean": mean_v,
        "std": std_v,
        "median": med_v,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def compute_patient_metrics(df_oof: pd.DataFrame, n_bootstrap: int = 1000, seed: int = 42) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute per-patient mean/std/bootstrap-CI for 2-class subjects + specificity on FoG-free subjects."""
    two_class_rows: list[dict[str, Any]] = []
    fog_free_rows: list[dict[str, Any]] = []
    all_subject_rows: list[dict[str, Any]] = []

    for sid, g in df_oof.groupby("subject_id", sort=True):
        wm = compute_window_metrics(g["y_true"].to_numpy(), g["y_prob"].to_numpy(), g["y_pred"].to_numpy())
        has_both = wm["n_pos"] > 0 and wm["n_neg"] > 0
        far = (1.0 - wm["specificity"]) if wm["specificity"] is not None else None
        row = {
            "subject_id": int(sid),
            "in_clean68": bool(g["in_clean68"].all()) if "in_clean68" in g else True,
            "has_fog_episodes": bool(wm["n_pos"] > 0),
            "two_class_evaluable": bool(has_both),
            "chosen_threshold": float(g["chosen_threshold"].iloc[0]) if "chosen_threshold" in g else 0.5,
            **wm,
            "false_alarm_rate": float(far) if far is not None else None,
        }
        all_subject_rows.append(row)
        if has_both:
            two_class_rows.append(row)
        elif wm["n_pos"] == 0 and wm["n_neg"] > 0:
            fog_free_rows.append(row)

    summary = {
        "total_subjects": len(all_subject_rows),
        "two_class_subjects": len(two_class_rows),
        "fog_free_subjects": len(fog_free_rows),
        "roc_auc": _bootstrap_summary([r["roc_auc"] for r in two_class_rows], n_bootstrap=n_bootstrap, seed=seed),
        "pr_auc": _bootstrap_summary([r["pr_auc"] for r in two_class_rows], n_bootstrap=n_bootstrap, seed=seed + 1),
        "f1": _bootstrap_summary([r["f1"] for r in two_class_rows], n_bootstrap=n_bootstrap, seed=seed + 2),
        "sensitivity": _bootstrap_summary([r["recall"] for r in two_class_rows], n_bootstrap=n_bootstrap, seed=seed + 3),
        "specificity": _bootstrap_summary([r["specificity"] for r in two_class_rows], n_bootstrap=n_bootstrap, seed=seed + 4),
        "fog_free_specificity": _bootstrap_summary(
            [r["specificity"] for r in fog_free_rows], n_bootstrap=n_bootstrap, seed=seed + 5
        ),
        "fog_free_fa_rate": _bootstrap_summary(
            [r.get("false_alarm_rate") for r in fog_free_rows], n_bootstrap=n_bootstrap, seed=seed + 6
        ),
    }
    return summary, all_subject_rows


def _extract_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    if not mask.any():
        return []
    padded = np.r_[False, mask.astype(bool), False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _compute_episode_metrics_core(
    df_oof: pd.DataFrame,
    trials_meta: dict[str, dict[str, Any]],
    *,
    frame_probs_by_trial: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute episode + Ward metrics inside IMU mask using window-averaged or native 30Hz frame probs."""
    n_true = 0
    n_pred = 0
    detected = 0
    deletion = 0
    insertion = 0
    merge = 0
    fragmentation = 0
    latencies_sec: list[float] = []
    total_nonfog_frames = 0
    total_fps = []

    for trial_name, g in df_oof.groupby("trial_name", sort=True):
        tname_str = str(trial_name)
        meta = trials_meta[tname_str]
        n_frames = int(meta["n_frames"])
        fps = float(meta["fps"])
        total_fps.append(fps)
        imu = np.asarray(meta["inside_imu_mask"], dtype=bool)
        y_true_f = np.asarray(meta["y_fog"], dtype=bool) & imu

        prob_sum = np.zeros(n_frames, dtype=np.float64)
        prob_cnt = np.zeros(n_frames, dtype=np.int32)
        starts = g["win_start"].to_numpy(dtype=np.int32)
        ends = g["win_end"].to_numpy(dtype=np.int32)
        probs = g["y_prob"].to_numpy(dtype=np.float64)
        thresh = float(g["chosen_threshold"].iloc[0]) if "chosen_threshold" in g else 0.5

        for ws, we, pr in zip(starts, ends, probs):
            prob_sum[ws:we] += pr
            prob_cnt[ws:we] += 1

        covered = imu & (prob_cnt > 0)
        y_pred_f = np.zeros(n_frames, dtype=bool)
        if covered.any():
            if frame_probs_by_trial is not None and tname_str in frame_probs_by_trial:
                f_prob = np.asarray(frame_probs_by_trial[tname_str], dtype=np.float64)
                if len(f_prob) != n_frames:
                    raise ValueError(f"Frame prob length mismatch for {tname_str}: {len(f_prob)} != {n_frames}")
                y_pred_f[covered] = f_prob[covered] >= thresh
            else:
                y_pred_f[covered] = (prob_sum[covered] / prob_cnt[covered]) >= thresh

        total_nonfog_frames += int((covered & (~y_true_f)).sum())

        true_segs = _extract_segments(y_true_f & covered)
        pred_segs = _extract_segments(y_pred_f & covered)
        n_true += len(true_segs)
        n_pred += len(pred_segs)

        tol = round(1.0 * fps)
        true_to_pred: list[list[int]] = [[] for _ in true_segs]
        pred_to_true: list[list[int]] = [[] for _ in pred_segs]
        for ti, (ts, te) in enumerate(true_segs):
            for pi, (ps, pe) in enumerate(pred_segs):
                if ps < (te + tol) and pe > (ts - tol):
                    true_to_pred[ti].append(pi)
                    pred_to_true[pi].append(ti)

        for ti, (ts, _te) in enumerate(true_segs):
            matches = true_to_pred[ti]
            if matches:
                detected += 1
                if len(matches) >= 2:
                    fragmentation += 1
                first_ps = min(pred_segs[pi][0] for pi in matches)
                latencies_sec.append((first_ps - ts) / fps)
            else:
                deletion += 1

        for pi in range(len(pred_segs)):
            matches = pred_to_true[pi]
            if not matches:
                insertion += 1
            elif len(matches) >= 2:
                merge += 1

    mean_fps = float(np.mean(total_fps)) if total_fps else 30.0
    nonfog_hours = total_nonfog_frames / (mean_fps * 3600.0) if total_nonfog_frames > 0 else 0.0
    matched_pred = n_pred - insertion
    ev_prec = float(matched_pred / n_pred) if n_pred > 0 else (1.0 if n_true == 0 else 0.0)
    ev_rec = float(detected / n_true) if n_true > 0 else None
    ev_f1 = (
        float(2 * ev_prec * ev_rec / (ev_prec + ev_rec))
        if (ev_rec is not None and (ev_prec + ev_rec) > 0)
        else (0.0 if ev_rec is not None else None)
    )

    return {
        "n_true_episodes": n_true,
        "n_pred_episodes": n_pred,
        "detected": detected,
        "deletion": deletion,
        "insertion": insertion,
        "merge": merge,
        "fragmentation": fragmentation,
        "event_precision": ev_prec,
        "event_recall": ev_rec,
        "event_f1": ev_f1,
        "onset_latency_median_sec": float(np.median(latencies_sec)) if latencies_sec else None,
        "onset_latency_mean_sec": float(np.mean(latencies_sec)) if latencies_sec else None,
        "fa_per_hour": float(insertion / nonfog_hours) if nonfog_hours > 0 else None,
        "nonfog_hours": float(nonfog_hours),
        "smooth_sec": 0.0,
        "prob_source": "native_30hz" if frame_probs_by_trial is not None else "window_reconstructed",
    }


def compute_episode_metrics(df_oof: pd.DataFrame, trials_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Reconstruct frame-level probabilities inside IMU mask and compute episode + Ward metrics."""
    return _compute_episode_metrics_core(df_oof, trials_meta, frame_probs_by_trial=None)


def compute_frame_episode_metrics(
    frame_probs_by_trial: dict[str, np.ndarray],
    df_oof: pd.DataFrame,
    trials_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate native 30Hz per-frame probabilities using identical IMU coverage & per-subject thresholds."""
    return _compute_episode_metrics_core(df_oof, trials_meta, frame_probs_by_trial=frame_probs_by_trial)


def _evaluate_cohort_slice(
    df_slice: pd.DataFrame,
    trials_meta: dict[str, dict[str, Any]],
    *,
    cohort_label: str,
    n_bootstrap: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    win = compute_window_metrics(
        df_slice["y_true"].to_numpy(),
        df_slice["y_prob"].to_numpy(),
        df_slice["y_pred"].to_numpy(),
    )
    pat_summary, per_subj_rows = compute_patient_metrics(df_slice, n_bootstrap=n_bootstrap, seed=seed)
    ep = compute_episode_metrics(df_slice, trials_meta)
    cohort_dict = {
        "cohort": cohort_label,
        "window_oof": win,
        "patient_level": pat_summary,
        "episode_level": ep,
    }
    flat_row = {
        "cohort": cohort_label,
        "n_windows": win["n_windows"],
        "n_pos": win["n_pos"],
        "window_roc_auc": win["roc_auc"],
        "window_pr_auc": win["pr_auc"],
        "window_f1": win["f1"],
        "window_precision": win["precision"],
        "window_recall": win["recall"],
        "window_specificity": win["specificity"],
        "two_class_subjects": pat_summary["two_class_subjects"],
        "patient_roc_auc_mean": pat_summary["roc_auc"]["mean"],
        "patient_roc_auc_std": pat_summary["roc_auc"]["std"],
        "patient_pr_auc_mean": pat_summary["pr_auc"]["mean"],
        "patient_pr_auc_std": pat_summary["pr_auc"]["std"],
        "patient_pr_auc_ci95_low": pat_summary["pr_auc"]["ci95_low"],
        "patient_pr_auc_ci95_high": pat_summary["pr_auc"]["ci95_high"],
        "patient_f1_mean": pat_summary["f1"]["mean"],
        "patient_f1_std": pat_summary["f1"]["std"],
        "fog_free_subjects": pat_summary["fog_free_subjects"],
        "fog_free_spec_mean": pat_summary["fog_free_specificity"]["mean"],
        "n_true_episodes": ep["n_true_episodes"],
        "n_pred_episodes": ep["n_pred_episodes"],
        "episode_precision": ep["event_precision"],
        "episode_recall": ep["event_recall"],
        "episode_f1": ep["event_f1"],
        "onset_latency_median_sec": ep["onset_latency_median_sec"],
        "fa_per_hour": ep["fa_per_hour"],
        "ward_detected": ep["detected"],
        "ward_deletion": ep["deletion"],
        "ward_insertion": ep["insertion"],
        "ward_merge": ep["merge"],
        "ward_fragmentation": ep["fragmentation"],
    }
    for row in per_subj_rows:
        row["eval_cohort"] = cohort_label
    return cohort_dict, flat_row, per_subj_rows


def evaluate_oof_dataframe(
    df_oof: pd.DataFrame,
    trials_meta: dict[str, dict[str, Any]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate 3-level metrics on full OOF predictions (and clean68 subset when full71 was run)."""
    cohorts: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    per_fold_rows: list[dict[str, Any]] = []

    has_clean = "in_clean68" in df_oof and bool(df_oof["in_clean68"].any())
    has_excluded = "in_clean68" in df_oof and bool((~df_oof["in_clean68"]).any())

    if has_excluded:
        full_dict, full_row, full_subjs = _evaluate_cohort_slice(
            df_oof, trials_meta, cohort_label="full71", n_bootstrap=n_bootstrap, seed=seed
        )
        cohorts["full71"] = full_dict
        summary_rows.append(full_row)
        per_fold_rows.extend(full_subjs)
        if has_clean:
            clean_df = df_oof[df_oof["in_clean68"]].copy()
            clean_dict, clean_row, clean_subjs = _evaluate_cohort_slice(
                clean_df, trials_meta, cohort_label="clean68", n_bootstrap=n_bootstrap, seed=seed
            )
            cohorts["clean68"] = clean_dict
            summary_rows.append(clean_row)
            per_fold_rows.extend(clean_subjs)
    else:
        clean_dict, clean_row, clean_subjs = _evaluate_cohort_slice(
            df_oof, trials_meta, cohort_label="clean68", n_bootstrap=n_bootstrap, seed=seed
        )
        cohorts["clean68"] = clean_dict
        summary_rows.append(clean_row)
        per_fold_rows.extend(clean_subjs)

    return {"cohorts": cohorts}, summary_rows, per_fold_rows
