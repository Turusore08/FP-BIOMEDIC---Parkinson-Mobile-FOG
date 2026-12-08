"""Zero-leakage LOSO Numba MultiROCKET classifier for 30Hz multi-channel pose kinematics."""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np
from numba import njit, prange
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from .artifacts import ExperimentStore, commit_volume
from .data_loader import WindowedPoseDataset, split_inner_subjects
from .metrics import compute_window_metrics, select_best_threshold

MULTIROCKET_MODELS = ("multirocket",)
DILATIONS = (1, 2, 3, 5)
N_COMBOS_PER_KD = 1
N_BIAS_SAMPLE = 256
RIDGE_ALPHAS = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0)


def _generate_84_kernels() -> np.ndarray:
    """Return the canonical 84 MultiROCKET length-9 kernels (three +2, six -1)."""
    kernels = np.full((84, 9), -1.0, dtype=np.float32)
    for row, combo in enumerate(itertools.combinations(range(9), 3)):
        for c_idx in combo:
            kernels[row, c_idx] = 2.0
    return kernels


def _build_base_channels(dataset: WindowedPoseDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build raw (W, C, 60) kinematics, validity mask (W, C, 60), and quality features (W, 3*J)."""
    xy = dataset.xy  # (W, 60, J, 2), NaN where ~valid_mask
    vm = dataset.valid_mask
    imp = dataset.imputed_mask
    conf = dataset.conf
    w_n, t_n, j_n, _ = xy.shape

    v_xy = np.full_like(xy, np.nan, dtype=np.float32)
    v_valid = np.zeros_like(vm, dtype=bool)
    v_valid[:, 0, :] = vm[:, 0, :]
    v_xy[:, 0, :, :] = np.where(vm[:, 0, :, None], 0.0, np.nan)
    adj = vm[:, 1:, :] & vm[:, :-1, :]
    v_valid[:, 1:, :] = adj
    v_xy[:, 1:, :, :][adj] = (xy[:, 1:, :, :] - xy[:, :-1, :, :])[adj] * np.float32(30.0)

    names = list(dataset.joint_names)
    lk = names.index("L_Knee")
    rk = names.index("R_Knee")
    la = names.index("L_Ankle")
    ra = names.index("R_Ankle")

    global_ch = np.full((w_n, t_n, 8), np.nan, dtype=np.float32)
    global_vm = np.zeros((w_n, t_n, 8), dtype=bool)

    m_ank = vm[:, :, la] & vm[:, :, ra]
    ank_dx = np.where(m_ank, xy[:, :, la, 0] - xy[:, :, ra, 0], np.nan)
    ank_dy = np.where(m_ank, xy[:, :, la, 1] - xy[:, :, ra, 1], np.nan)
    global_ch[:, :, 0] = ank_dx
    global_ch[:, :, 1] = ank_dy
    global_ch[:, :, 2] = np.where(m_ank, np.hypot(ank_dx, ank_dy), np.nan)
    global_vm[:, :, 0:3] = m_ank[:, :, None]

    m_knee = vm[:, :, lk] & vm[:, :, rk]
    global_ch[:, :, 3] = np.where(m_knee, xy[:, :, lk, 0] - xy[:, :, rk, 0], np.nan)
    global_vm[:, :, 3] = m_knee

    for ch_i, j_idx in ((4, la), (5, ra), (6, lk), (7, rk)):
        mv = v_valid[:, :, j_idx]
        global_ch[:, :, ch_i] = np.where(mv, np.hypot(v_xy[:, :, j_idx, 0], v_xy[:, :, j_idx, 1]), np.nan)
        global_vm[:, :, ch_i] = mv

    # Stack (W, 60, C) -> (W, C, 60) with C = 4*J + 8
    xy_flat = xy.reshape(w_n, t_n, j_n * 2)
    xy_vm = np.repeat(vm, 2, axis=-1)
    v_flat = v_xy.reshape(w_n, t_n, j_n * 2)
    v_vm = np.repeat(v_valid, 2, axis=-1)

    all_ch = np.concatenate([xy_flat, v_flat, global_ch], axis=-1)
    all_vm = np.concatenate([xy_vm, v_vm, global_vm], axis=-1)
    X_base = np.transpose(all_ch, (0, 2, 1)).astype(np.float32, copy=False)
    M_base = np.transpose(all_vm, (0, 2, 1)).copy()

    # Window-local mask quality features (W, 3*J): valid_frac, imputed_frac, mean_conf
    valid_frac = vm.mean(axis=1).astype(np.float32)
    imp_frac = imp.mean(axis=1).astype(np.float32)
    conf_masked = np.where(vm, conf, 0.0)
    conf_cnt = np.maximum(vm.sum(axis=1), 1)
    mean_conf = (conf_masked.sum(axis=1) / conf_cnt).astype(np.float32)
    qual_feats = np.concatenate([valid_frac, imp_frac, mean_conf], axis=1)

    return X_base, M_base, qual_feats


def _standardize_fold(
    X_base: np.ndarray,
    M_base: np.ndarray,
    tr_mask: np.ndarray,
) -> np.ndarray:
    """Fit per-channel mean/std strictly on tr_mask valid entries and fill invalid with 0.0."""
    c_n = X_base.shape[1]
    mean = np.zeros(c_n, dtype=np.float32)
    std = np.ones(c_n, dtype=np.float32)
    X_tr = X_base[tr_mask]
    M_tr = M_base[tr_mask]

    for c in range(c_n):
        mc = M_tr[:, c, :]
        if mc.any():
            vals = X_tr[:, c, :][mc].astype(np.float64)
            mean[c] = np.float32(vals.mean())
            std[c] = np.float32(max(vals.std(), 1e-4))

    X_out = np.where(M_base, (X_base - mean[None, :, None]) / std[None, :, None], 0.0)
    return X_out.astype(np.float32, copy=False)


def _sample_filter_plan(n_channels: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic (672,) MultiROCKET filter table (kernel, dilation, channel combo)."""
    rng = np.random.default_rng(seed)
    k_ids: list[int] = []
    dils: list[int] = []
    ch_idx_list: list[list[int]] = []
    ch_len_list: list[int] = []
    ch_scale_list: list[float] = []

    for d in DILATIONS:
        for k in range(84):
            for _ in range(N_COMBOS_PER_KD):
                k_ch = int(rng.integers(1, min(4, n_channels) + 1))
                chosen = rng.choice(n_channels, size=k_ch, replace=False).tolist()
                padded = chosen + [-1] * (4 - len(chosen))
                k_ids.append(k)
                dils.append(d)
                ch_idx_list.append(padded)
                ch_len_list.append(k_ch)
                ch_scale_list.append(float(1.0 / np.sqrt(k_ch)))

    n_filters = len(k_ids)
    quantiles = rng.uniform(0.15, 0.85, size=n_filters).astype(np.float32)
    return (
        np.asarray(k_ids, dtype=np.int32),
        np.asarray(dils, dtype=np.int32),
        np.asarray(ch_idx_list, dtype=np.int32),
        np.asarray(ch_len_list, dtype=np.int32),
        np.asarray(ch_scale_list, dtype=np.float32),
        quantiles,
    )


@njit(parallel=True, cache=False)
def _fit_biases_numba(
    X_sub: np.ndarray,
    kernels: np.ndarray,
    f_kernel: np.ndarray,
    f_dil: np.ndarray,
    f_ch_idx: np.ndarray,
    f_ch_len: np.ndarray,
    f_ch_scale: np.ndarray,
    f_quantiles: np.ndarray,
) -> np.ndarray:
    """Compute per-filter bias quantiles strictly on inner-train subsample."""
    n_sub, _, t_len = X_sub.shape
    n_filters = len(f_kernel)
    biases = np.zeros(n_filters, dtype=np.float32)

    for f in prange(n_filters):
        k_id = f_kernel[f]
        d = f_dil[f]
        clen = f_ch_len[f]
        scale = f_ch_scale[f]
        c0 = f_ch_idx[f, 0]
        c1 = f_ch_idx[f, 1]
        c2 = f_ch_idx[f, 2]
        c3 = f_ch_idx[f, 3]
        out_len = t_len - 8 * d
        buf = np.empty(n_sub * out_len, dtype=np.float32)
        pos = 0
        for i in range(n_sub):
            for t in range(out_len):
                acc = np.float32(0.0)
                for m in range(9):
                    t_idx = t + m * d
                    s = X_sub[i, c0, t_idx]
                    if clen >= 2:
                        s += X_sub[i, c1, t_idx]
                    if clen >= 3:
                        s += X_sub[i, c2, t_idx]
                    if clen >= 4:
                        s += X_sub[i, c3, t_idx]
                    acc += kernels[k_id, m] * (s * scale)
                buf[pos] = acc
                pos += 1
        biases[f] = np.float32(np.quantile(buf, float(f_quantiles[f])))
    return biases


@njit(parallel=True, cache=False)
def _transform_multirocket_numba(
    X: np.ndarray,
    kernels: np.ndarray,
    f_kernel: np.ndarray,
    f_dil: np.ndarray,
    f_ch_idx: np.ndarray,
    f_ch_len: np.ndarray,
    f_ch_scale: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    """Extract 4 MultiROCKET statistics (PPV, MPV, MIPV, LSPV) per filter across all windows."""
    n_samples, _, t_len = X.shape
    n_filters = len(f_kernel)
    feats = np.empty((n_samples, n_filters * 4), dtype=np.float32)

    for i in prange(n_samples):
        for f in range(n_filters):
            k_id = f_kernel[f]
            d = f_dil[f]
            clen = f_ch_len[f]
            scale = f_ch_scale[f]
            b = biases[f]
            c0 = f_ch_idx[f, 0]
            c1 = f_ch_idx[f, 1]
            c2 = f_ch_idx[f, 2]
            c3 = f_ch_idx[f, 3]
            out_len = t_len - 8 * d

            pos_cnt = 0
            pos_diff_sum = np.float32(0.0)
            pos_idx_sum = 0
            cur_run = 0
            max_run = 0

            for t in range(out_len):
                acc = np.float32(0.0)
                for m in range(9):
                    t_idx = t + m * d
                    s = X[i, c0, t_idx]
                    if clen >= 2:
                        s += X[i, c1, t_idx]
                    if clen >= 3:
                        s += X[i, c2, t_idx]
                    if clen >= 4:
                        s += X[i, c3, t_idx]
                    acc += kernels[k_id, m] * (s * scale)

                diff = acc - b
                if diff > 0.0:
                    pos_cnt += 1
                    pos_diff_sum += diff
                    pos_idx_sum += t
                    cur_run += 1
                    if cur_run > max_run:
                        max_run = cur_run
                else:
                    cur_run = 0

            inv_l = np.float32(1.0 / out_len)
            base_col = f * 4
            feats[i, base_col] = np.float32(pos_cnt) * inv_l
            if pos_cnt > 0:
                inv_p = np.float32(1.0 / pos_cnt)
                feats[i, base_col + 1] = pos_diff_sum * inv_p
                feats[i, base_col + 2] = np.float32(pos_idx_sum) * inv_p * inv_l
            else:
                feats[i, base_col + 1] = np.float32(0.0)
                feats[i, base_col + 2] = np.float32(-1.0)
            feats[i, base_col + 3] = np.float32(max_run) * inv_l

    return feats


def _solve_ridge_and_calibrate(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_va: np.ndarray,
    y_va: np.ndarray,
    F_te: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], float, dict[str, Any]]:
    """Standardize features, sweep Ridge alpha on inner_val PR-AUC via single eigh, and Platt-calibrate."""
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(F_tr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    X_va_s = np.nan_to_num(scaler.transform(F_va), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    X_te_s = np.nan_to_num(scaler.transform(F_te), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)

    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    w_pos = min(float(neg / max(1, pos)), 10.0)
    w = np.where(y_tr == 1, w_pos, 1.0).astype(np.float64)
    w /= w.mean()

    sqrt_w = np.sqrt(w)
    Xw = X_tr_s * sqrt_w[:, None]
    yw = (2.0 * y_tr.astype(np.float64) - 1.0) * sqrt_w

    n_tr, n_dim = Xw.shape
    use_primal = n_dim <= n_tr
    Xw_f32 = Xw.astype(np.float32)
    gram = (Xw_f32.T @ Xw_f32).astype(np.float64) if use_primal else (Xw_f32 @ Xw_f32.T).astype(np.float64)
    rhs = (Xw.T @ yw) if use_primal else yw

    eigvals, eigvecs = eigh(gram, check_finite=False)
    eigvals = np.maximum(eigvals, 0.0)
    qt_rhs = eigvecs.T @ rhs

    can_score = len(np.unique(y_va)) == 2
    best_alpha = RIDGE_ALPHAS[0]
    best_val_ap = -1.0
    best_beta: np.ndarray | None = None
    best_va_raw = np.zeros(len(X_va_s), dtype=np.float64)
    history: list[dict[str, Any]] = []

    for step_idx, alpha in enumerate(RIDGE_ALPHAS, start=1):
        sol = eigvecs @ (qt_rhs / (eigvals + alpha))
        beta = sol if use_primal else (Xw.T @ sol)
        va_raw = X_va_s @ beta
        va_ap = float(average_precision_score(y_va, va_raw)) if can_score else 0.0
        history.append({"step": step_idx, "alpha": float(alpha), "val_pr_auc": va_ap})
        if va_ap > best_val_ap:
            best_val_ap = va_ap
            best_alpha = float(alpha)
            best_beta = beta
            best_va_raw = va_raw

    assert best_beta is not None
    te_raw = X_te_s @ best_beta

    # 1D Platt calibration strictly on inner_val scores
    if can_score:
        platt = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500, random_state=seed)
        platt.fit(best_va_raw[:, None], y_va)
        val_prob = platt.predict_proba(best_va_raw[:, None])[:, 1].astype(np.float32)
        test_prob = platt.predict_proba(te_raw[:, None])[:, 1].astype(np.float32)
        cal_state = {"coef": platt.coef_.tolist(), "intercept": platt.intercept_.tolist()}
    else:
        val_prob = (1.0 / (1.0 + np.exp(-np.clip(best_va_raw, -30.0, 30.0)))).astype(np.float32)
        test_prob = (1.0 / (1.0 + np.exp(-np.clip(te_raw, -30.0, 30.0)))).astype(np.float32)
        cal_state = {"type": "sigmoid_fallback"}

    preprocess = {
        "type": "multirocket_ridge_platt",
        "best_alpha": best_alpha,
        "use_primal": use_primal,
        "platt": cal_state,
    }
    return val_prob, test_prob, history, float(best_val_ap), preprocess


def train_multirocket_loso(
    dataset: WindowedPoseDataset,
    store: ExperimentStore,
    *,
    model_name: str,
    folds: list[int],
    all_subjects: list[int],
    seed: int = 42,
    resume: bool = True,
    modal_vol: Any | None = None,
) -> tuple[int, int]:
    """Run zero-leakage LOSO Numba MultiROCKET + Ridge + Platt calibration across folds."""
    if model_name not in MULTIROCKET_MODELS:
        raise ValueError(f"Unsupported MultiROCKET model {model_name!r}; expected one of {MULTIROCKET_MODELS}")

    if resume and all(store.is_fold_done(sid) for sid in folds):
        for sid in folds:
            store.append_log(sid, f"RESUME_SKIP fold_{sid:02d} already complete.")
        return 0, len(folds)

    X_base, M_base, qual_feats = _build_base_channels(dataset)
    kernels = _generate_84_kernels()
    plan_raw = _sample_filter_plan(X_base.shape[1], seed=seed * 31 + 7)
    plan_diff = _sample_filter_plan(X_base.shape[1], seed=seed * 31 + 19)
    y_by_subject = {sid: int((dataset.y[dataset.subject_id == sid] == 1).sum()) for sid in all_subjects}

    resumed_skips = 0
    completed_now = 0

    for idx, test_sid in enumerate(folds, start=1):
        if resume and store.is_fold_done(test_sid):
            resumed_skips += 1
            store.append_log(test_sid, f"RESUME_SKIP fold_{test_sid:02d} already complete.")
            continue

        t0 = time.monotonic()
        inner_train_subjs, inner_val_subjs = split_inner_subjects(
            all_subjects, y_by_subject, test_subject_id=test_sid, seed=seed, val_fraction=0.20
        )
        tr_mask = np.isin(dataset.subject_id, inner_train_subjs)
        va_mask = np.isin(dataset.subject_id, inner_val_subjs)
        te_mask = dataset.subject_id == test_sid

        store.append_log(
            test_sid,
            f"START model={model_name} inner_train={len(inner_train_subjs)} subjs ({tr_mask.sum()}w) "
            f"inner_val={len(inner_val_subjs)} subjs ({va_mask.sum()}w) test=({te_mask.sum()}w)",
        )

        X_std = _standardize_fold(X_base, M_base, tr_mask)
        X_diff = (X_std[:, :, 1:] - X_std[:, :, :-1]).astype(np.float32, copy=False)

        rng = np.random.default_rng(seed * 1009 + test_sid)
        tr_idx = np.flatnonzero(tr_mask)
        sub_pick = rng.choice(tr_idx, size=min(N_BIAS_SAMPLE, len(tr_idx)), replace=False)

        biases_raw = _fit_biases_numba(X_std[sub_pick], kernels, *plan_raw)
        biases_diff = _fit_biases_numba(X_diff[sub_pick], kernels, *plan_diff)

        fk_r, fd_r, fci_r, fcl_r, fcs_r, _ = plan_raw
        fk_d, fd_d, fci_d, fcl_d, fcs_d, _ = plan_diff

        feat_tr = np.concatenate(
            [
                _transform_multirocket_numba(X_std[tr_mask], kernels, fk_r, fd_r, fci_r, fcl_r, fcs_r, biases_raw),
                _transform_multirocket_numba(X_diff[tr_mask], kernels, fk_d, fd_d, fci_d, fcl_d, fcs_d, biases_diff),
                qual_feats[tr_mask],
            ],
            axis=1,
        )
        feat_va = np.concatenate(
            [
                _transform_multirocket_numba(X_std[va_mask], kernels, fk_r, fd_r, fci_r, fcl_r, fcs_r, biases_raw),
                _transform_multirocket_numba(X_diff[va_mask], kernels, fk_d, fd_d, fci_d, fcl_d, fcs_d, biases_diff),
                qual_feats[va_mask],
            ],
            axis=1,
        )
        feat_te = np.concatenate(
            [
                _transform_multirocket_numba(X_std[te_mask], kernels, fk_r, fd_r, fci_r, fcl_r, fcs_r, biases_raw),
                _transform_multirocket_numba(X_diff[te_mask], kernels, fk_d, fd_d, fci_d, fcl_d, fcs_d, biases_diff),
                qual_feats[te_mask],
            ],
            axis=1,
        )

        y_tr, y_va, y_te = dataset.y[tr_mask], dataset.y[va_mask], dataset.y[te_mask]
        val_prob, test_prob, history, val_score, preprocess = _solve_ridge_and_calibrate(
            feat_tr, y_tr, feat_va, y_va, feat_te, seed=seed + test_sid
        )
        chosen_thr = select_best_threshold(y_va, val_prob)
        test_pred = (test_prob >= chosen_thr).astype(np.int8)

        elapsed = time.monotonic() - t0
        test_win = compute_window_metrics(y_te, test_prob, test_pred)
        fold_metrics = {
            "model": model_name,
            "inner_val_pr_auc": float(val_score),
            "best_alpha": preprocess["best_alpha"],
            "n_features": int(feat_tr.shape[1]),
            "chosen_threshold": float(chosen_thr),
            "elapsed_sec": round(elapsed, 3),
            "n_inner_train_windows": int(tr_mask.sum()),
            "n_inner_val_windows": int(va_mask.sum()),
            "n_test_windows": int(te_mask.sum()),
            "n_test_pos": int((y_te == 1).sum()),
            "test_roc_auc": test_win["roc_auc"],
            "test_pr_auc": test_win["pr_auc"],
            "test_f1": test_win["f1"],
            "test_specificity": test_win["specificity"],
        }

        if history:
            store.save_epoch_history(test_sid, history)
        store.append_log(
            test_sid,
            f"DONE fold_{test_sid:02d} alpha={preprocess['best_alpha']:.0f} thr={chosen_thr:.2f} "
            f"val_pr_auc={val_score:.4f} test_pr_auc={test_win['pr_auc']} elapsed={elapsed:.2f}s",
        )
        store.finalize_fold(
            test_sid,
            fold_metrics=fold_metrics,
            test_preds={
                "probs": test_prob,
                "preds": test_pred,
                "y_true": y_te.astype(np.int8),
                "subject_id": dataset.subject_id[te_mask],
                "trial_name": dataset.trial_name[te_mask],
                "in_clean68": dataset.in_clean68[te_mask],
                "win_start": dataset.win_start[te_mask],
                "win_end": dataset.win_end[te_mask],
                "usable_flag": dataset.usable_flag[te_mask],
                "chosen_threshold": np.float32(chosen_thr),
            },
            val_preds={
                "probs": val_prob,
                "y_true": y_va.astype(np.int8),
                "subject_id": dataset.subject_id[va_mask],
                "chosen_threshold": np.float32(chosen_thr),
            },
            preprocess_state=preprocess,
        )
        completed_now += 1
        done_total = sum(1 for sid in all_subjects if store.is_fold_done(sid))
        store.update_run_status(
            {"status": "running", "completed_folds": done_total, "total_folds": len(all_subjects), "last_fold": test_sid}
        )
        store.update_experiment_progress(
            status="running",
            completed_folds=done_total,
            total_folds=len(all_subjects),
            resumed_count=resumed_skips,
        )
        commit_volume(modal_vol)
        print(
            f"[{idx}/{len(folds)}] fold={test_sid:02d} alpha={preprocess['best_alpha']:.0f} thr={chosen_thr:.2f} "
            f"val_pr_auc={val_score:.4f} test_pr_auc={test_win['pr_auc']} ({elapsed:.1f}s)",
            flush=True,
        )

    return completed_now, resumed_skips
