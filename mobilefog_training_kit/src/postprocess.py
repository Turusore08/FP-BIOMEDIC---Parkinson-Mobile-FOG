"""Zero-leakage nested-LOSO temporal post-processing and OOF ensemble evaluator."""

from __future__ import annotations

import itertools
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .artifacts import atomic_write_csv, atomic_write_json, read_yaml
from .metrics import _extract_segments, evaluate_oof_dataframe, select_best_threshold

SMOOTH_FRAMES_GRID = (1, 15, 30, 45)
THR_DELTA_GRID = (-0.05, 0.0, 0.05)
THR_OFF_RATIO_GRID = (1.0, 0.80, 0.65)
MERGE_GAP_FRAMES_GRID = (0, 15, 30)
MIN_DUR_FRAMES_GRID = (0, 15, 30, 45)


def _causal_moving_average(prob: np.ndarray, covered: np.ndarray, smooth_frames: int) -> np.ndarray:
    """Strictly causal trailing mean inside covered frames."""
    if smooth_frames <= 1:
        return prob
    n = len(prob)
    p_masked = np.where(covered, prob, 0.0)
    c_sum = np.cumsum(np.r_[0.0, p_masked])
    c_cnt = np.cumsum(np.r_[0, covered.astype(np.int32)])
    starts = np.maximum(0, np.arange(n) - smooth_frames + 1)
    ends = np.arange(1, n + 1)
    num = c_sum[ends] - c_sum[starts]
    den = c_cnt[ends] - c_cnt[starts]
    return np.where(covered & (den > 0), num / np.maximum(den, 1), 0.0)


def _hysteresis_segments(
    smoothed: np.ndarray,
    covered: np.ndarray,
    thr_on: float,
    thr_off: float,
) -> list[tuple[int, int]]:
    """Extract contiguous FoG intervals using dual-threshold hysteresis inside covered mask."""
    if thr_off >= thr_on:
        return _extract_segments(covered & (smoothed >= thr_on))
    if not (covered & (smoothed >= thr_on)).any():
        return []
    n = len(smoothed)
    segs: list[tuple[int, int]] = []
    active = False
    start = 0
    cov_l = covered.tolist()
    val_l = smoothed.tolist()
    for i in range(n):
        if not cov_l[i]:
            if active:
                segs.append((start, i))
                active = False
            continue
        v = val_l[i]
        if not active:
            if v >= thr_on:
                active = True
                start = i
        else:
            if v < thr_off:
                segs.append((start, i))
                active = False
    if active:
        segs.append((start, n))
    return segs


def _filter_segments(
    segs: list[tuple[int, int]],
    covered: np.ndarray,
    merge_gap_frames: int,
    min_dur_frames: int,
) -> list[tuple[int, int]]:
    """Merge short micro-gaps within covered region, then enforce minimum episode duration."""
    if not segs:
        return []
    if merge_gap_frames > 0:
        merged: list[list[int]] = [[segs[0][0], segs[0][1]]]
        for s, e in segs[1:]:
            prev_e = merged[-1][1]
            if (s - prev_e) <= merge_gap_frames and covered[prev_e:s].all():
                merged[-1][1] = e
            else:
                merged.append([s, e])
    else:
        merged = [[s, e] for s, e in segs]

    if min_dur_frames > 1:
        return [(s, e) for s, e in merged if (e - s) >= min_dur_frames]
    return [(s, e) for s, e in merged]


def apply_temporal_postprocess(
    frame_prob: np.ndarray,
    covered: np.ndarray,
    thr_on: float,
    thr_off: float,
    smooth_frames: int,
    min_dur_frames: int,
    merge_gap_frames: int,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Apply causal smoothing + hysteresis + short-gap merge + min-duration filter."""
    smoothed = _causal_moving_average(frame_prob, covered, smooth_frames)
    segs = _hysteresis_segments(smoothed, covered, thr_on, thr_off)
    segs = _filter_segments(segs, covered, merge_gap_frames, min_dur_frames)
    mask = np.zeros(len(frame_prob), dtype=bool)
    for s, e in segs:
        mask[s:e] = True
    return mask, segs


def _match_episodes(
    true_segs: list[tuple[int, int]],
    pred_segs: list[tuple[int, int]],
    fps: float,
) -> tuple[int, int, int, int, int, list[float]]:
    """Compute Ward counts and onset latencies matching metrics.py ±1.0s rule."""
    tol = round(1.0 * fps)
    true_to_pred: list[list[int]] = [[] for _ in true_segs]
    pred_to_true: list[list[int]] = [[] for _ in pred_segs]
    for ti, (ts, te) in enumerate(true_segs):
        for pi, (ps, pe) in enumerate(pred_segs):
            if ps < (te + tol) and pe > (ts - tol):
                true_to_pred[ti].append(pi)
                pred_to_true[pi].append(ti)

    detected = 0
    deletion = 0
    insertion = 0
    merge = 0
    fragmentation = 0
    latencies: list[float] = []

    for ti, (ts, _te) in enumerate(true_segs):
        matches = true_to_pred[ti]
        if matches:
            detected += 1
            if len(matches) >= 2:
                fragmentation += 1
            first_ps = min(pred_segs[pi][0] for pi in matches)
            latencies.append((first_ps - ts) / fps)
        else:
            deletion += 1

    for pi in range(len(pred_segs)):
        matches = pred_to_true[pi]
        if not matches:
            insertion += 1
        elif len(matches) >= 2:
            merge += 1

    return detected, deletion, insertion, merge, fragmentation, latencies


def load_clean68_trials_meta(data_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Load frame-level metadata for clean68 trials from shared_trials.npz."""
    shared_path = Path(data_dir) / "shared_trials.npz"
    meta: dict[str, dict[str, Any]] = {}
    with np.load(shared_path, allow_pickle=False) as sh:
        offsets = sh["trial_offsets"]
        names = [str(x) for x in sh["trial_names"]]
        subj_ids = sh["subject_ids"].astype(np.int32)
        in_clean = sh["in_clean68"].astype(bool)
        fps_arr = sh["fps"].astype(np.float32)
        imu_all = sh["inside_imu_mask"].astype(bool)
        fog_all = sh["y_fog"].astype(bool)

        for i, tname in enumerate(names):
            if not in_clean[i]:
                continue
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            meta[tname] = {
                "trial_idx": i,
                "trial_name": tname,
                "subject_id": int(subj_ids[i]),
                "in_clean68": True,
                "fps": float(fps_arr[i]),
                "n_frames": s1 - s0,
                "inside_imu_mask": imu_all[s0:s1].copy(),
                "y_fog": fog_all[s0:s1].copy(),
            }
    return meta


def _read_oof(exp_dir: Path) -> pd.DataFrame:
    pq = exp_dir / "oof_predictions.parquet"
    if pq.is_file():
        return pd.read_parquet(pq)
    csv_p = exp_dir / "oof_predictions.csv"
    if csv_p.is_file():
        return pd.read_csv(csv_p)
    raise FileNotFoundError(f"Missing oof_predictions in {exp_dir}")


def _reconstruct_trial_frames(
    df_oof: pd.DataFrame,
    trials_meta: dict[str, dict[str, Any]],
    native_frame_probs: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, Any]]:
    """Reconstruct overlap-averaged or load native 30Hz continuous frame probabilities per clean68 trial."""
    frames_by_trial: dict[str, dict[str, Any]] = {}
    for tname, g in df_oof.groupby("trial_name", sort=True):
        tname_str = str(tname)
        meta = trials_meta[tname_str]
        n_frames = int(meta["n_frames"])
        fps = float(meta["fps"])
        imu = np.asarray(meta["inside_imu_mask"], dtype=bool)
        y_fog = np.asarray(meta["y_fog"], dtype=bool) & imu

        prob_sum = np.zeros(n_frames, dtype=np.float64)
        prob_cnt = np.zeros(n_frames, dtype=np.int32)
        starts = g["win_start"].to_numpy(dtype=np.int32)
        ends = g["win_end"].to_numpy(dtype=np.int32)
        probs = g["y_prob"].to_numpy(dtype=np.float64)
        thr_base = float(g["chosen_threshold"].iloc[0]) if "chosen_threshold" in g else 0.5

        for ws, we, pr in zip(starts, ends, probs):
            prob_sum[ws:we] += pr
            prob_cnt[ws:we] += 1

        covered = imu & (prob_cnt > 0)
        frame_prob = np.zeros(n_frames, dtype=np.float64)
        if covered.any():
            if native_frame_probs is not None and tname_str in native_frame_probs:
                nf = np.asarray(native_frame_probs[tname_str], dtype=np.float64)
                if len(nf) != n_frames:
                    raise ValueError(f"Native frame prob length mismatch for {tname_str}: {len(nf)} != {n_frames}")
                frame_prob[covered] = nf[covered]
            else:
                frame_prob[covered] = prob_sum[covered] / prob_cnt[covered]

        true_segs = _extract_segments(y_fog & covered)
        nonfog_covered = int((covered & (~y_fog)).sum())
        frames_by_trial[tname_str] = {
            "subject_id": int(meta["subject_id"]),
            "fps": fps,
            "covered": covered,
            "frame_prob": frame_prob,
            "thr_base": thr_base,
            "true_segs": true_segs,
            "n_nonfog": nonfog_covered,
            "n_covered": int(covered.sum()),
        }
    return frames_by_trial


def _build_grid() -> list[tuple[int, float, float, int, int]]:
    return list(
        itertools.product(
            SMOOTH_FRAMES_GRID,
            THR_DELTA_GRID,
            THR_OFF_RATIO_GRID,
            MERGE_GAP_FRAMES_GRID,
            MIN_DUR_FRAMES_GRID,
        )
    )


def _compute_metrics_from_counts(
    detected: int,
    deletion: int,
    insertion: int,
    merge: int,
    fragmentation: int,
    n_true: int,
    n_pred: int,
    nonfog_frames: int,
    mean_fps: float,
) -> dict[str, Any]:
    nonfog_hours = nonfog_frames / (mean_fps * 3600.0) if nonfog_frames > 0 else 0.0
    matched_pred = n_pred - insertion
    ep_prec = float(matched_pred / n_pred) if n_pred > 0 else (1.0 if n_true == 0 else 0.0)
    ep_rec = float(detected / n_true) if n_true > 0 else 0.0
    ep_f1 = float(2 * ep_prec * ep_rec / (ep_prec + ep_rec)) if (ep_prec + ep_rec) > 0 else 0.0
    fa_per_h = float(insertion / nonfog_hours) if nonfog_hours > 0 else 0.0
    return {
        "n_true_episodes": int(n_true),
        "n_pred_episodes": int(n_pred),
        "detected": int(detected),
        "deletion": int(deletion),
        "insertion": int(insertion),
        "merge": int(merge),
        "fragmentation": int(fragmentation),
        "event_precision": ep_prec,
        "event_recall": ep_rec,
        "event_f1": ep_f1,
        "fa_per_hour": fa_per_h,
    }


def evaluate_nested_loso_postprocess(
    df_oof: pd.DataFrame,
    trials_meta: dict[str, dict[str, Any]],
    native_frame_probs: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run strict zero-leakage 33-fold nested-LOSO temporal post-processing on clean68 OOF predictions."""
    frames_by_trial = _reconstruct_trial_frames(df_oof, trials_meta, native_frame_probs=native_frame_probs)
    subjects = sorted({t["subject_id"] for t in frames_by_trial.values()})
    subj_to_idx = {sid: i for i, sid in enumerate(subjects)}
    n_subj = len(subjects)
    mean_fps = float(np.mean([t["fps"] for t in frames_by_trial.values()]))

    grid = _build_grid()
    n_combos = len(grid)
    raw_idx = grid.index((1, 0.0, 1.0, 0, 0))

    # Map outer combinations (smooth, thr_delta, ratio) -> list of (combo_idx, merge_gap, min_dur)
    outer_map: dict[tuple[int, float, float], list[tuple[int, int, int]]] = {}
    for c_idx, (sm, td, rat, mg, md) in enumerate(grid):
        outer_map.setdefault((sm, td, rat), []).append((c_idx, mg, md))

    # counts shape: (n_subj, n_combos, 10) ->
    # [detected, deletion, insertion, merge, fragmentation, n_true, n_pred, nonfog_frames, fp_frames, neg_frames]
    counts = np.zeros((n_subj, n_combos, 10), dtype=np.int64)
    # Also keep per-trial latencies for baseline and OOS best per subject cleanly
    trial_lists_by_subj: list[list[dict[str, Any]]] = [[] for _ in range(n_subj)]
    for tinfo in frames_by_trial.values():
        trial_lists_by_subj[subj_to_idx[tinfo["subject_id"]]].append(tinfo)

    for s_idx, tlist in enumerate(trial_lists_by_subj):
        for tinfo in tlist:
            covered = tinfo["covered"]
            frame_prob = tinfo["frame_prob"]
            thr_base = tinfo["thr_base"]
            fps = tinfo["fps"]
            true_segs = tinfo["true_segs"]
            n_true = len(true_segs)
            n_nonfog = tinfo["n_nonfog"]
            neg_f = tinfo["n_covered"] if n_true == 0 else 0

            # Precompute smoothed probs per smooth_frames
            smoothed_cache = {
                sm: _causal_moving_average(frame_prob, covered, sm) for sm in SMOOTH_FRAMES_GRID
            }
            for (sm, td, rat), inner_list in outer_map.items():
                thr_on = float(np.clip(thr_base + td, 0.05, 0.95))
                thr_off = thr_on * rat
                hyst_segs = _hysteresis_segments(smoothed_cache[sm], covered, thr_on, thr_off)

                for c_idx, mg, md in inner_list:
                    pred_segs = _filter_segments(hyst_segs, covered, mg, md)
                    det, dele, ins, mrg, frag, _lats = _match_episodes(true_segs, pred_segs, fps)
                    fp_f = sum(pe - ps for ps, pe in pred_segs) if n_true == 0 else 0
                    counts[s_idx, c_idx, 0] += det
                    counts[s_idx, c_idx, 1] += dele
                    counts[s_idx, c_idx, 2] += ins
                    counts[s_idx, c_idx, 3] += mrg
                    counts[s_idx, c_idx, 4] += frag
                    counts[s_idx, c_idx, 5] += n_true
                    counts[s_idx, c_idx, 6] += len(pred_segs)
                    counts[s_idx, c_idx, 7] += n_nonfog
                    counts[s_idx, c_idx, 8] += fp_f
                    counts[s_idx, c_idx, 9] += neg_f

    total_counts = counts.sum(axis=0)  # (n_combos, 10)
    raw_tot = total_counts[raw_idx]
    raw_ep = _compute_metrics_from_counts(
        int(raw_tot[0]), int(raw_tot[1]), int(raw_tot[2]), int(raw_tot[3]), int(raw_tot[4]),
        int(raw_tot[5]), int(raw_tot[6]), int(raw_tot[7]), mean_fps,
    )

    # Strict nested-LOSO selection per outer subject
    oos_counts = np.zeros(10, dtype=np.int64)
    chosen_params_per_fold: list[tuple[int, float, float, int, int]] = []
    oos_latencies: list[float] = []
    raw_latencies: list[float] = []
    fog_free_specs_raw: list[float] = []
    fog_free_specs_pp: list[float] = []

    for s_idx, tlist in enumerate(trial_lists_by_subj):
        train_counts = total_counts - counts[s_idx]  # strictly 32 other subjects!
        det = train_counts[:, 0]
        ins = train_counts[:, 2]
        n_true_c = train_counts[:, 5]
        n_pred_c = train_counts[:, 6]
        nonfog_c = np.maximum(train_counts[:, 7], 1)

        matched_pred = n_pred_c - ins
        prec = np.where(n_pred_c > 0, matched_pred / np.maximum(n_pred_c, 1), 0.0)
        rec = np.where(n_true_c > 0, det / np.maximum(n_true_c, 1), 0.0)
        f1 = np.where((prec + rec) > 0, 2.0 * prec * rec / (prec + rec), 0.0)
        fa_h = ins / (nonfog_c / (mean_fps * 3600.0))

        # Maximize episode_f1, tie-break by lower fa_per_hour, then simpler settings
        best_c = int(np.lexsort((fa_h, -np.round(f1, 9)))[0])
        chosen = grid[best_c]
        chosen_params_per_fold.append(chosen)
        oos_counts += counts[s_idx, best_c]

        if counts[s_idx, best_c, 5] == 0 and counts[s_idx, best_c, 9] > 0:
            fog_free_specs_raw.append(1.0 - counts[s_idx, raw_idx, 8] / counts[s_idx, raw_idx, 9])
            fog_free_specs_pp.append(1.0 - counts[s_idx, best_c, 8] / counts[s_idx, best_c, 9])

        # Reconstruct latencies for held-out subject s_idx
        sm_b, td_b, rat_b, mg_b, md_b = chosen
        for tinfo in tlist:
            _, raw_segs = apply_temporal_postprocess(
                tinfo["frame_prob"], tinfo["covered"], tinfo["thr_base"], tinfo["thr_base"], 1, 0, 0
            )
            _, _, _, _, _, r_lats = _match_episodes(tinfo["true_segs"], raw_segs, tinfo["fps"])
            raw_latencies.extend(r_lats)

            thr_on = float(np.clip(tinfo["thr_base"] + td_b, 0.05, 0.95))
            _, pp_segs = apply_temporal_postprocess(
                tinfo["frame_prob"], tinfo["covered"], thr_on, thr_on * rat_b, sm_b, md_b, mg_b
            )
            _, _, _, _, _, p_lats = _match_episodes(tinfo["true_segs"], pp_segs, tinfo["fps"])
            oos_latencies.extend(p_lats)

    pp_ep = _compute_metrics_from_counts(
        int(oos_counts[0]), int(oos_counts[1]), int(oos_counts[2]), int(oos_counts[3]), int(oos_counts[4]),
        int(oos_counts[5]), int(oos_counts[6]), int(oos_counts[7]), mean_fps,
    )

    mode_tuple, mode_count = Counter(chosen_params_per_fold).most_common(1)[0]
    raw_fa = raw_ep["fa_per_hour"]
    pp_fa = pp_ep["fa_per_hour"]
    fa_red_pct = (100.0 * (raw_fa - pp_fa) / raw_fa) if raw_fa > 0 else 0.0

    return {
        "raw_episode_f1": raw_ep["event_f1"],
        "pp_episode_f1": pp_ep["event_f1"],
        "delta_episode_f1": pp_ep["event_f1"] - raw_ep["event_f1"],
        "raw_ep_precision": raw_ep["event_precision"],
        "pp_ep_precision": pp_ep["event_precision"],
        "raw_ep_recall": raw_ep["event_recall"],
        "pp_ep_recall": pp_ep["event_recall"],
        "raw_fa_per_hour": raw_fa,
        "pp_fa_per_hour": pp_fa,
        "fa_reduction_pct": fa_red_pct,
        "raw_onset_latency_median_sec": float(np.median(raw_latencies)) if raw_latencies else None,
        "pp_onset_latency_median_sec": float(np.median(oos_latencies)) if oos_latencies else None,
        "pp_ward_detected": pp_ep["detected"],
        "pp_ward_deletion": pp_ep["deletion"],
        "pp_ward_insertion": pp_ep["insertion"],
        "pp_ward_merge": pp_ep["merge"],
        "pp_ward_fragmentation": pp_ep["fragmentation"],
        "raw_fog_free_spec_mean": float(np.mean(fog_free_specs_raw)) if fog_free_specs_raw else None,
        "pp_fog_free_spec_mean": float(np.mean(fog_free_specs_pp)) if fog_free_specs_pp else None,
        "prob_source": "native_30hz" if native_frame_probs else "window_reconstructed",
        "mode_params": {
            "smooth_sec": round(mode_tuple[0] / 30.0, 2),
            "thr_delta": mode_tuple[1],
            "thr_off_ratio": mode_tuple[2],
            "merge_gap_sec": round(mode_tuple[3] / 30.0, 2),
            "min_dur_sec": round(mode_tuple[4] / 30.0, 2),
            "fold_agreement": f"{mode_count}/{n_subj}",
        },
    }


ENSEMBLE_SPECS: list[dict[str, Any]] = [
    {
        "exp_id": "ens_rtmpose_m_lb4_clean",
        "track": "rtmpose_m_lb4",
        "members": [
            "s1_rtmpose_m_lb4_clean_catboost",
            "s1_rtmpose_m_lb4_clean_lightgbm",
            "s1_rtmpose_m_lb4_clean_causal_conv_gru",
        ],
    },
    {
        "exp_id": "ens_dwpose_m_lb8_clean",
        "track": "dwpose_m_lb8",
        "members": [
            "s1_dwpose_m_lb8_clean_catboost",
            "s1_dwpose_m_lb8_clean_lightgbm",
            "s1_dwpose_m_lb8_clean_causal_conv_gru",
        ],
    },
    {
        "exp_id": "ens_pmpose_s_lb4_clean",
        "track": "pmpose_s_lb4",
        "members": [
            "s1_pmpose_s_lb4_clean_catboost",
            "s1_pmpose_s_lb4_clean_lightgbm",
            "s1_pmpose_s_lb4_clean_causal_conv_gru",
        ],
    },
    {
        "exp_id": "ens_cross_tracker_top",
        "track": "rtmpose_m+dwpose_lb8+pmpose",
        "members": [
            "s1_rtmpose_m_lb4_clean_catboost",
            "s1_dwpose_m_lb8_clean_lightgbm",
            "s1_pmpose_s_lb4_clean_lightgbm",
            "s1_rtmpose_m_lb4_clean_causal_conv_gru",
        ],
    },
    {
        "exp_id": "ens_s2_causal_dwpose_lb8",
        "track": "dwpose_m_lb8",
        "members": [
            "s1_dwpose_m_lb8_clean_catboost",
            "s2_dwpose_m_lb8_clean_multirocket",
            "s2_dwpose_m_lb8_clean_mstcn_causal",
            "s2_dwpose_m_lb8_clean_msgcn_causal",
        ],
    },
    {
        "exp_id": "ens_s2_causal_pmpose_s",
        "track": "pmpose_s_lb4",
        "members": [
            "s1_pmpose_s_lb4_clean_catboost",
            "s2_pmpose_s_lb4_clean_multirocket",
            "s2_pmpose_s_lb4_clean_mstcn_causal",
            "s2_pmpose_s_lb4_clean_mamba_causal",
        ],
    },
    {
        "exp_id": "ens_s2_causal_rtmpose_m",
        "track": "rtmpose_m_lb4",
        "members": [
            "s1_rtmpose_m_lb4_clean_catboost",
            "s2_rtmpose_m_lb4_clean_multirocket",
            "s2_rtmpose_m_lb4_clean_mstcn_causal",
            "s2_rtmpose_m_lb4_clean_mamba_causal",
        ],
    },
    {
        "exp_id": "ens_s2_causal_cross_top",
        "track": "dwpose_lb8+pmpose+rtmpose_m",
        "members": [
            "s1_dwpose_m_lb8_clean_catboost",
            "s1_pmpose_s_lb4_clean_catboost",
            "s1_rtmpose_m_lb4_clean_catboost",
            "s2_dwpose_m_lb8_clean_multirocket",
            "s2_pmpose_s_lb4_clean_mstcn_causal",
            "s2_dwpose_m_lb8_clean_msgcn_causal",
            "s2_pmpose_s_lb4_clean_mamba_causal",
        ],
    },
    {
        "exp_id": "ens_s2_acausal_upper_bound",
        "track": "dwpose_lb8+pmpose_acausal",
        "members": [
            "s1_dwpose_m_lb8_clean_catboost",
            "s2_dwpose_m_lb8_clean_mstcn_acausal",
            "s2_pmpose_s_lb4_clean_mstcn_acausal",
            "s2_dwpose_m_lb8_clean_msgcn_acausal",
            "s2_pmpose_s_lb4_clean_mamba_bi",
        ],
    },
]


def _build_ensemble_oof(runs_root: Path, member_ids: list[str]) -> pd.DataFrame | None:
    dfs = []
    for eid in member_ids:
        edir = runs_root / eid
        if not edir.is_dir():
            return None
        df = _read_oof(edir)
        df = df.sort_values(["subject_id", "trial_name", "win_start"]).reset_index(drop=True)
        dfs.append(df)

    base = dfs[0][["subject_id", "trial_name", "in_clean68", "win_start", "win_end", "usable_flag", "y_true"]].copy()
    probs = [dfs[0]["y_prob"].to_numpy(dtype=np.float64)]
    for other in dfs[1:]:
        if not np.array_equal(base["trial_name"].to_numpy(), other["trial_name"].to_numpy()):
            raise ValueError("Ensemble member trial_name mismatch")
        if not np.array_equal(base["win_start"].to_numpy(), other["win_start"].to_numpy()):
            raise ValueError("Ensemble member win_start mismatch")
        if not np.array_equal(base["y_true"].to_numpy(), other["y_true"].to_numpy()):
            raise ValueError("Ensemble member y_true mismatch")
        probs.append(other["y_prob"].to_numpy(dtype=np.float64))

    avg_prob = np.mean(np.stack(probs, axis=0), axis=0).astype(np.float32)
    base["y_prob"] = avg_prob
    y_true = base["y_true"].to_numpy(dtype=np.int8)
    subjs = base["subject_id"].to_numpy(dtype=np.int32)
    y_pred = np.zeros(len(base), dtype=np.int8)
    thr_col = np.zeros(len(base), dtype=np.float32)

    for sid in sorted(set(subjs.tolist())):
        tr_m = subjs != sid
        te_m = subjs == sid
        thr = select_best_threshold(y_true[tr_m], avg_prob[tr_m])
        thr_col[te_m] = thr
        y_pred[te_m] = (avg_prob[te_m] >= thr).astype(np.int8)

    base["chosen_threshold"] = thr_col
    base["y_pred"] = y_pred
    return base


def run_all_postprocess_and_ensembles(data_dir: str | Path, runs_root: str | Path) -> dict[str, Any]:
    """Run Blok B nested-LOSO post-processing across all completed runs and top ensembles."""
    t0 = time.monotonic()
    root = Path(runs_root)
    trials_meta = load_clean68_trials_meta(data_dir)

    exp_dirs = sorted(
        (
            p
            for p in root.iterdir()
            if p.is_dir()
            and not p.name.startswith("_")
            and p.name != "p000_setup_modal_env"
            and not p.name.startswith("ens_")
            and (p / "experiment.yaml").is_file()
            and ((p / "oof_predictions.parquet").is_file() or (p / "oof_predictions.csv").is_file())
        ),
        key=lambda p: p.name,
    )

    leaderboard_rows: list[dict[str, Any]] = []
    full_details: dict[str, Any] = {}

    for edir in exp_dirs:
        doc = read_yaml(edir / "experiment.yaml", default={}) or {}
        if doc.get("status") != "completed":
            continue
        eid = str(doc.get("exp_id") or edir.name)
        ds = dict(doc.get("dataset") or {})
        mdl = dict(doc.get("model") or {})
        hl = dict(doc.get("metrics_headline") or {})

        df_oof = _read_oof(edir)
        native_fp_path = edir / "oof_frame_predictions.npz"
        native_frame_probs: dict[str, np.ndarray] | None = None
        if native_fp_path.is_file():
            with np.load(native_fp_path, allow_pickle=False) as zf:
                native_frame_probs = {k: zf[k].astype(np.float64) for k in zf.files}
        pp_res = evaluate_nested_loso_postprocess(df_oof, trials_meta, native_frame_probs=native_frame_probs)
        atomic_write_json(edir / "postprocess_metrics.json", pp_res)

        row = {
            "exp_id": eid,
            "is_ensemble": False,
            "track": ds.get("track"),
            "input_variant": ds.get("input_variant"),
            "model": mdl.get("family"),
            "window_pr_auc": hl.get("clean68_window_pr_auc"),
            "window_roc_auc": hl.get("clean68_window_roc_auc"),
            "window_f1": hl.get("clean68_window_f1"),
            "patient_pr_auc_mean": hl.get("clean68_patient_pr_auc_mean"),
            **{k: v for k, v in pp_res.items() if k != "mode_params"},
            **{f"mode_{mk}": mv for mk, mv in pp_res["mode_params"].items()},
        }
        leaderboard_rows.append(row)
        full_details[eid] = pp_res

    # Evaluate top-track & cross-tracker OOF ensembles
    for spec in ENSEMBLE_SPECS:
        eeid = spec["exp_id"]
        df_ens = _build_ensemble_oof(root, spec["members"])
        if df_ens is None:
            continue
        summary_dict, _srows, _pfrows = evaluate_oof_dataframe(df_ens, trials_meta, n_bootstrap=1000, seed=42)
        c68 = summary_dict["cohorts"]["clean68"]
        pp_res = evaluate_nested_loso_postprocess(df_ens, trials_meta)

        ens_dir = root / eeid
        ens_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(ens_dir / "metrics_summary.json", summary_dict)
        atomic_write_json(ens_dir / "postprocess_metrics.json", pp_res)

        row = {
            "exp_id": eeid,
            "is_ensemble": True,
            "track": spec["track"],
            "input_variant": "clean_causal",
            "model": f"ensemble({len(spec['members'])})",
            "window_pr_auc": c68["window_oof"]["pr_auc"],
            "window_roc_auc": c68["window_oof"]["roc_auc"],
            "window_f1": c68["window_oof"]["f1"],
            "patient_pr_auc_mean": c68["patient_level"]["pr_auc"]["mean"],
            **{k: v for k, v in pp_res.items() if k != "mode_params"},
            **{f"mode_{mk}": mv for mk, mv in pp_res["mode_params"].items()},
        }
        leaderboard_rows.append(row)
        full_details[eeid] = {**pp_res, "members": spec["members"], "window_oof": c68["window_oof"], "patient_level": c68["patient_level"]}

    leaderboard_rows.sort(key=lambda r: float(r.get("pp_episode_f1") or -1.0), reverse=True)
    lb_csv = atomic_write_csv(root / "postprocess_leaderboard.csv", leaderboard_rows)
    pp_json = atomic_write_json(
        root / "postprocess_summary.json",
        {
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "total_evaluated": len(leaderboard_rows),
            "runs": full_details,
        },
    )
    return {
        "postprocess_leaderboard_csv": str(lb_csv),
        "postprocess_summary_json": str(pp_json),
        "total_evaluated": len(leaderboard_rows),
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "top_10": [
            {
                "exp_id": r["exp_id"],
                "win_pr_auc": r["window_pr_auc"],
                "raw_ep_f1": r["raw_episode_f1"],
                "pp_ep_f1": r["pp_episode_f1"],
                "raw_fa_h": r["raw_fa_per_hour"],
                "pp_fa_h": r["pp_fa_per_hour"],
            }
            for r in leaderboard_rows[:10]
        ],
    }
