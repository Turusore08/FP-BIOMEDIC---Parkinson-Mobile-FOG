"""Zero-leakage, mask-aware kinematic & spectral feature extraction for 30Hz pose windows."""

from __future__ import annotations

import numpy as np

from .data_loader import WindowedPoseDataset

FPS = 30.0
EPS = 1e-8


def _safe_stats_1d(vals: np.ndarray) -> tuple[float, float, float, float]:
    """Return (mean, std, iqr, p90_p10_range) or NaNs if empty."""
    if vals.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    q10, q25, q75, q90 = np.quantile(vals, [0.10, 0.25, 0.75, 0.90])
    return float(vals.mean()), float(vals.std()), float(q75 - q25), float(q90 - q10)


def _fft_band_stats(sig: np.ndarray, valid: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
    """Compute Freeze Index & 30Hz spectral descriptors if >=50% frames valid, else NaNs."""
    n = len(sig)
    n_valid = int(valid.sum())
    if n_valid < max(6, n // 2):
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    idx_valid = np.flatnonzero(valid)
    interp = np.interp(np.arange(n), idx_valid, sig[idx_valid]).astype(np.float64)
    interp -= interp.mean()
    win = np.hanning(n)
    spec = np.fft.rfft(interp * win)
    freqs = np.fft.rfftfreq(n, d=1.0 / FPS)
    power = (spec.real ** 2 + spec.imag ** 2) / (np.sum(win ** 2) + EPS)

    # Ignore DC (0 Hz)
    mask_pos = freqs > 0.0
    if not mask_pos.any():
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    p_loco = float(power[(freqs >= 0.5) & (freqs < 3.0)].sum())
    p_fog = float(power[(freqs >= 3.0) & (freqs <= 8.0)].sum())
    p_high = float(power[(freqs > 8.0) & (freqs <= 12.0)].sum())
    p_tot = float(power[mask_pos].sum())
    freeze_idx = float(p_fog / (p_loco + EPS))
    fog_ratio = float(p_fog / (p_tot + EPS))

    pos_freqs = freqs[mask_pos]
    pos_pow = power[mask_pos]
    dom_freq = float(pos_freqs[int(np.argmax(pos_pow))])
    norm_pow = pos_pow / (pos_pow.sum() + EPS)
    nonzero = norm_pow > 0
    entropy = float(-np.sum(norm_pow[nonzero] * np.log2(norm_pow[nonzero])) / np.log2(max(2, len(norm_pow))))
    return p_loco, p_fog, p_high, freeze_idx, fog_ratio, dom_freq, entropy


def _longest_false_run(valid_frames: np.ndarray) -> int:
    if valid_frames.all():
        return 0
    boundaries = np.flatnonzero(np.diff(np.r_[True, valid_frames, True]))
    return int(np.max(boundaries[1::2] - boundaries[::2], initial=0))


def _max_lag_corr(a: np.ndarray, b: np.ndarray, valid: np.ndarray, max_lag: int = 5) -> tuple[float, float]:
    """Return (lag0_corr, max_abs_lag_corr) on adjacent valid pairs within-window."""
    if int(valid.sum()) < 8:
        return np.nan, np.nan
    idx = np.flatnonzero(valid)
    ia = np.interp(np.arange(len(a)), idx, a[idx])
    ib = np.interp(np.arange(len(b)), idx, b[idx])
    ia = ia - ia.mean()
    ib = ib - ib.mean()
    sa = float(np.std(ia))
    sb = float(np.std(ib))
    if sa < 1e-6 or sb < 1e-6:
        return np.nan, np.nan
    ia = ia / sa
    ib = ib / sb
    lag0 = float(np.dot(ia, ib) / len(ia))
    best = abs(lag0)
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            continue
        if lag > 0:
            c = float(np.dot(ia[lag:], ib[:-lag]) / len(ia[lag:]))
        else:
            c = float(np.dot(ia[:lag], ib[-lag:]) / len(ia[:lag]))
        if abs(c) > best:
            best = abs(c)
    return lag0, best


def _build_feature_names(joint_names: tuple[str, ...]) -> list[str]:
    names: list[str] = []
    stat_suffixes = ("mean", "std", "iqr", "range")
    for jn in joint_names:
        for ax in ("x", "y"):
            for s in stat_suffixes:
                names.append(f"{jn}_{ax}_{s}")
        for kstat in (
            "vx_mean", "vx_std", "vx_abs_mean",
            "vy_mean", "vy_std", "vy_abs_mean",
            "speed_mean", "speed_std", "speed_p90", "speed_energy",
            "acc_mean", "acc_p90", "jerk_rms",
        ):
            names.append(f"{jn}_{kstat}")
        for sig_name in ("vy", "speed"):
            for fstat in ("p_loco", "p_fog", "p_high", "freeze_idx", "fog_ratio", "dom_freq", "spec_entropy"):
                names.append(f"{jn}_{sig_name}_{fstat}")
        for qstat in ("valid_frac", "imputed_frac", "mean_conf", "min_conf"):
            names.append(f"{jn}_{qstat}")

    for base in ("ankles_dx", "ankles_dy", "ankles_dist"):
        for s in stat_suffixes:
            names.append(f"{base}_{s}")
    names.append("ankles_dist_min")
    names.append("ankles_rel_speed_mean")

    for base in ("knees_dx", "knees_dy", "knees_dist"):
        for s in ("mean", "std", "min"):
            names.append(f"{base}_{s}")

    for side in ("L", "R"):
        names.extend([f"shin_len_{side}_mean", f"shin_len_{side}_std"])

    names.extend(["ankle_vy_xcorr_lag0", "ankle_vy_xcorr_maxlag5", "ankle_speed_asym"])

    if len(joint_names) >= 8:
        for side in ("L", "R"):
            names.extend([
                f"foot_len_{side}_mean", f"foot_len_{side}_std",
                f"toe_clearance_{side}_mean", f"toe_clearance_{side}_std",
                f"toe_speed_{side}_p90",
            ])

    names.extend(["complete_frame_frac", "longest_incomplete_run_frac", "usable_flag"])
    return names


def extract_tabular_features(dataset: WindowedPoseDataset) -> tuple[np.ndarray, list[str]]:
    """Extract window-level NaN-safe kinematic, Freeze-Index spectral, geometry & mask features."""
    xy = dataset.xy  # (W, 60, J, 2)
    vm = dataset.valid_mask  # (W, 60, J)
    imp = dataset.imputed_mask
    conf = dataset.conf
    n_win, n_frames, n_joints, _ = xy.shape
    feature_names = _build_feature_names(dataset.joint_names)
    feats = np.full((n_win, len(feature_names)), np.nan, dtype=np.float32)

    dt = np.float32(1.0 / FPS)
    # Adjacent frame differences along time: (W, 59, J, 2)
    v_xy = np.diff(xy, axis=1) / dt
    v_valid = vm[:, 1:, :] & vm[:, :-1, :]
    transition = dataset.transition_mask
    if transition is not None:
        v_valid &= ~(transition[:, 1:, None] | transition[:, :-1, None])
    acc_xy = np.diff(v_xy, axis=1) / dt
    acc_valid = v_valid[:, 1:, :] & v_valid[:, :-1, :]
    jerk_xy = np.diff(acc_xy, axis=1) / dt
    jerk_valid = acc_valid[:, 1:, :] & acc_valid[:, :-1, :]

    for w in range(n_win):
        row: list[float] = []
        ankle_speeds = [np.nan, np.nan]
        ankle_vy_series: list[np.ndarray] = []
        ankle_vy_valids: list[np.ndarray] = []

        for j in range(n_joints):
            mj = vm[w, :, j]
            if mj.any():
                xj = xy[w, mj, j, 0]
                yj = xy[w, mj, j, 1]
                row.extend(_safe_stats_1d(xj))
                row.extend(_safe_stats_1d(yj))
            else:
                row.extend([np.nan] * 8)

            mv = v_valid[w, :, j]
            if mv.any():
                vx = v_xy[w, mv, j, 0]
                vy = v_xy[w, mv, j, 1]
                sp = np.hypot(vx, vy)
                row.extend([
                    float(vx.mean()), float(vx.std()), float(np.abs(vx).mean()),
                    float(vy.mean()), float(vy.std()), float(np.abs(vy).mean()),
                    float(sp.mean()), float(sp.std()), float(np.quantile(sp, 0.90)), float((sp ** 2).mean()),
                ])
                if j in (2, 3):
                    ankle_speeds[j - 2] = float(sp.mean())
            else:
                row.extend([np.nan] * 10)

            ma = acc_valid[w, :, j]
            if ma.any():
                ac = np.hypot(acc_xy[w, ma, j, 0], acc_xy[w, ma, j, 1])
                row.extend([float(ac.mean()), float(np.quantile(ac, 0.90))])
            else:
                row.extend([np.nan, np.nan])

            mk = jerk_valid[w, :, j]
            if mk.any():
                jk = np.hypot(jerk_xy[w, mk, j, 0], jerk_xy[w, mk, j, 1])
                row.append(float(np.sqrt(np.mean(jk ** 2))))
            else:
                row.append(np.nan)

            # Spectral FFT features on vy and speed
            vy_full = np.where(mv, v_xy[w, :, j, 1], 0.0)
            sp_full = np.where(mv, np.hypot(v_xy[w, :, j, 0], v_xy[w, :, j, 1]), 0.0)
            row.extend(_fft_band_stats(vy_full, mv))
            row.extend(_fft_band_stats(sp_full, mv))
            if j in (2, 3):
                ankle_vy_series.append(vy_full)
                ankle_vy_valids.append(mv)

            c_valid = conf[w, mj, j]
            row.extend([
                float(mj.mean()),
                float(imp[w, :, j].mean()),
                float(c_valid.mean()) if c_valid.size else 0.0,
                float(c_valid.min()) if c_valid.size else 0.0,
            ])

        # Bilateral ankles (indices 2, 3)
        ank_m = vm[w, :, 2] & vm[w, :, 3]
        if ank_m.any():
            adx = xy[w, ank_m, 2, 0] - xy[w, ank_m, 3, 0]
            ady = xy[w, ank_m, 2, 1] - xy[w, ank_m, 3, 1]
            adist = np.hypot(adx, ady)
            row.extend(_safe_stats_1d(adx))
            row.extend(_safe_stats_1d(ady))
            row.extend(_safe_stats_1d(adist))
            row.append(float(adist.min()))
            adj = ank_m[1:] & ank_m[:-1]
            if transition is not None:
                adj &= ~(transition[w, 1:] | transition[w, :-1])
            if adj.any():
                d_full = np.where(ank_m, np.hypot(xy[w, :, 2, 0] - xy[w, :, 3, 0], xy[w, :, 2, 1] - xy[w, :, 3, 1]), 0.0)
                rel_sp = np.abs(np.diff(d_full)[adj]) / dt
                row.append(float(rel_sp.mean()))
            else:
                row.append(np.nan)
        else:
            row.extend([np.nan] * 14)

        # Bilateral knees (indices 0, 1)
        kn_m = vm[w, :, 0] & vm[w, :, 1]
        if kn_m.any():
            kdx = xy[w, kn_m, 0, 0] - xy[w, kn_m, 1, 0]
            kdy = xy[w, kn_m, 0, 1] - xy[w, kn_m, 1, 1]
            kdist = np.hypot(kdx, kdy)
            for arr in (kdx, kdy, kdist):
                row.extend([float(arr.mean()), float(arr.std()), float(arr.min())])
        else:
            row.extend([np.nan] * 9)

        # Shins (0-2 and 1-3)
        for k_idx, a_idx in ((0, 2), (1, 3)):
            sm = vm[w, :, k_idx] & vm[w, :, a_idx]
            if sm.any():
                slen = np.hypot(xy[w, sm, k_idx, 0] - xy[w, sm, a_idx, 0], xy[w, sm, k_idx, 1] - xy[w, sm, a_idx, 1])
                row.extend([float(slen.mean()), float(slen.std())])
            else:
                row.extend([np.nan, np.nan])

        # Cross-corr & asymmetry
        ank_v_pair = ankle_vy_valids[0] & ankle_vy_valids[1]
        l0, l5 = _max_lag_corr(ankle_vy_series[0], ankle_vy_series[1], ank_v_pair)
        row.extend([l0, l5])
        sL, sR = ankle_speeds
        if np.isfinite(sL) and np.isfinite(sR):
            row.append(float(abs(sL - sR) / (sL + sR + 1e-6)))
        else:
            row.append(np.nan)

        # LB8 foot metrics (BigToe 4/5, Heel 6/7)
        if n_joints >= 8:
            for side_idx, (a_idx, t_idx, h_idx) in enumerate(((2, 4, 6), (3, 5, 7))):
                fm = vm[w, :, t_idx] & vm[w, :, h_idx]
                if fm.any():
                    flen = np.hypot(xy[w, fm, t_idx, 0] - xy[w, fm, h_idx, 0], xy[w, fm, t_idx, 1] - xy[w, fm, h_idx, 1])
                    row.extend([float(flen.mean()), float(flen.std())])
                else:
                    row.extend([np.nan, np.nan])
                cm = vm[w, :, t_idx] & vm[w, :, a_idx]
                if cm.any():
                    tclear = xy[w, cm, a_idx, 1] - xy[w, cm, t_idx, 1]
                    row.extend([float(tclear.mean()), float(tclear.std())])
                else:
                    row.extend([np.nan, np.nan])
                tv = v_valid[w, :, t_idx]
                if tv.any():
                    tsp = np.hypot(v_xy[w, tv, t_idx, 0], v_xy[w, tv, t_idx, 1])
                    row.append(float(np.quantile(tsp, 0.90)))
                else:
                    row.append(np.nan)

        complete = vm[w].all(axis=1)
        row.extend([
            float(complete.mean()),
            float(_longest_false_run(complete) / n_frames),
            float(dataset.usable_flag[w]),
        ])
        feats[w] = np.asarray(row, dtype=np.float32)

    return feats, feature_names
