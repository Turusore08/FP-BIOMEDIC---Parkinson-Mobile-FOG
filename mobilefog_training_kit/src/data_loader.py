"""Frozen 30Hz pose bundle loader and strict subject-stratified LOSO split utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

TRACK_IDS = (
    "rtmpose_m_lb4",
    "rtmpose_tiny_lb4",
    "dwpose_m_lb4",
    "dwpose_m_lb8",
    "pmpose_s_lb4",
    "yolo26n_lb4",
)

WINDOW_FRAMES = 60
STRIDE_FRAMES = 30
GAP_LIMIT_FRAMES = 6


@dataclass
class WindowedPoseDataset:
    """Standardized 30Hz 2s/1s windowed pose tensors (no zero-fill on missing points)."""

    track_id: str
    input_variant: str
    cohort: str
    joint_names: tuple[str, ...]
    xy: np.ndarray            # (W, 60, J, 2) float32, NaN where ~valid_mask
    valid_mask: np.ndarray    # (W, 60, J) bool
    imputed_mask: np.ndarray  # (W, 60, J) bool
    conf: np.ndarray          # (W, 60, J) float32
    y: np.ndarray             # (W,) int8
    fog_frac: np.ndarray      # (W,) float32
    subject_id: np.ndarray    # (W,) int32
    trial_idx: np.ndarray     # (W,) int32
    trial_name: np.ndarray    # (W,) <U...
    in_clean68: np.ndarray    # (W,) bool
    win_start: np.ndarray     # (W,) int32
    win_end: np.ndarray       # (W,) int32
    usable_flag: np.ndarray   # (W,) bool
    trials_meta: dict[str, dict[str, Any]]
    transition_mask: np.ndarray | None = None  # (W, 60), ambiguous bilateral identity


@dataclass
class FullTrialPoseDataset:
    """Full uncropped 30Hz trial pose tensors with aligned window metadata for sequence evaluation."""

    track_id: str
    input_variant: str
    cohort: str
    joint_names: tuple[str, ...]
    trials: list[dict[str, Any]]
    y: np.ndarray            # (W,) int8 concatenated window labels
    subject_id: np.ndarray   # (W,) int32 concatenated window subject IDs
    trials_meta: dict[str, dict[str, Any]]


def _consecutive(mask: np.ndarray, width: int) -> np.ndarray:
    return sliding_window_view(mask, width).all(axis=-1)


def _eligible_windows(complete: np.ndarray, starts: np.ndarray) -> np.ndarray:
    if len(starts) == 0:
        return np.zeros(0, dtype=bool)
    windows = sliding_window_view(complete, WINDOW_FRAMES)[starts]
    gap = sliding_window_view(~complete, GAP_LIMIT_FRAMES + 1).all(axis=-1)
    long_gap = sliding_window_view(gap, WINDOW_FRAMES - GAP_LIMIT_FRAMES)[starts].any(axis=-1)
    return (windows.mean(axis=1) >= 0.90) & ~long_gap


def _load_raw_bundle(
    data_dir: str | Path,
    track_id: str,
    input_variant: str,
    cohort: str,
) -> tuple[tuple[str, ...], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if track_id not in TRACK_IDS:
        raise ValueError(f"Unknown track_id={track_id!r}; expected one of {TRACK_IDS}")
    if input_variant not in ("raw_mask", "clean_causal"):
        raise ValueError(f"input_variant must be 'raw_mask' or 'clean_causal', got {input_variant!r}")
    if cohort not in ("clean68", "full71"):
        raise ValueError(f"cohort must be 'clean68' or 'full71', got {cohort!r}")

    data_root = Path(data_dir)
    shared_path = data_root / "shared_trials.npz"
    track_path = data_root / "tracks" / f"{track_id}.npz"
    if not shared_path.is_file():
        raise FileNotFoundError(f"Missing {shared_path}")
    if not track_path.is_file():
        raise FileNotFoundError(f"Missing {track_path}")

    with np.load(shared_path, allow_pickle=False) as sh, np.load(track_path, allow_pickle=False) as tr:
        trial_offsets = sh["trial_offsets"]
        trial_names = [str(x) for x in sh["trial_names"]]
        subject_ids = sh["subject_ids"].astype(np.int32)
        in_clean68_trials = sh["in_clean68"].astype(bool)
        fps_arr = sh["fps"].astype(np.float32)
        imu_all = sh["inside_imu_mask"].astype(bool)
        fog_all = sh["y_fog"].astype(bool)

        joint_names = tuple(str(x) for x in tr["joint_names"])
        conf_all = tr["conf"].astype(np.float32)
        if input_variant == "raw_mask":
            xy_all = tr["xy_raw_norm"].astype(np.float32)
            valid_all = tr["valid_mask"].astype(bool)
            imputed_all = np.zeros_like(valid_all, dtype=bool)
        else:
            xy_all = tr["xy_clean_norm"].astype(np.float32)
            valid_all = tr["clean_valid_mask"].astype(bool)
            imputed_all = tr["imputed_mask"].astype(bool)

    per_trial: list[dict[str, Any]] = []
    trials_meta: dict[str, dict[str, Any]] = {}

    for t_idx, t_name in enumerate(trial_names):
        is_clean = bool(in_clean68_trials[t_idx])
        if cohort == "clean68" and not is_clean:
            continue

        s0, s1 = int(trial_offsets[t_idx]), int(trial_offsets[t_idx + 1])
        n = s1 - s0
        imu_t = imu_all[s0:s1]
        fog_t = fog_all[s0:s1]
        xy_t = xy_all[s0:s1]
        vm_t = valid_all[s0:s1]
        imp_t = imputed_all[s0:s1]
        conf_t = conf_all[s0:s1]
        sid = int(subject_ids[t_idx])

        trials_meta[t_name] = {
            "trial_idx": t_idx,
            "subject_id": sid,
            "in_clean68": is_clean,
            "fps": float(fps_arr[t_idx]),
            "n_frames": n,
            "inside_imu_mask": imu_t.copy(),
            "y_fog": fog_t.copy(),
        }

        starts = np.arange(0, n - WINDOW_FRAMES + 1, STRIDE_FRAMES, dtype=np.int32)
        starts = starts[_consecutive(imu_t, WINDOW_FRAMES)[starts]]
        if len(starts) == 0:
            continue

        complete = vm_t.all(axis=1)
        usable = _eligible_windows(complete, starts)
        per_trial.append(
            {
                "trial_idx": t_idx,
                "trial_name": t_name,
                "subject_id": sid,
                "in_clean68": is_clean,
                "fps": float(fps_arr[t_idx]),
                "n_frames": n,
                "xy": xy_t,
                "valid_mask": vm_t,
                "imputed_mask": imp_t,
                "conf": conf_t,
                "inside_imu_mask": imu_t,
                "y_fog": fog_t,
                "starts": starts,
                "usable": usable,
            }
        )

    return joint_names, per_trial, trials_meta


def load_track_dataset(
    data_dir: str | Path,
    track_id: str,
    input_variant: str = "clean_causal",
    cohort: str = "clean68",
) -> WindowedPoseDataset:
    """Load frozen NPZ bundle and slice 30Hz 2s (60-frame) / stride 1s (30-frame) windows."""
    joint_names, per_trial, trials_meta = _load_raw_bundle(data_dir, track_id, input_variant, cohort)

    xy_windows: list[np.ndarray] = []
    vm_windows: list[np.ndarray] = []
    imp_windows: list[np.ndarray] = []
    conf_windows: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    fog_frac_list: list[np.ndarray] = []
    subj_list: list[np.ndarray] = []
    tidx_list: list[np.ndarray] = []
    tname_list: list[str] = []
    clean_list: list[np.ndarray] = []
    wstart_list: list[np.ndarray] = []
    wend_list: list[np.ndarray] = []
    usable_list: list[np.ndarray] = []

    for tr_item in per_trial:
        starts = tr_item["starts"]
        xy_w = sliding_window_view(tr_item["xy"], WINDOW_FRAMES, axis=0)[starts]
        # sliding_window_view appends window dim at the end -> (W, J, 2, 60); move to (W, 60, J, 2)
        xy_w = np.moveaxis(xy_w, -1, 1).copy()
        vm_w = np.moveaxis(sliding_window_view(tr_item["valid_mask"], WINDOW_FRAMES, axis=0)[starts], -1, 1).copy()
        imp_w = np.moveaxis(sliding_window_view(tr_item["imputed_mask"], WINDOW_FRAMES, axis=0)[starts], -1, 1).copy()
        conf_w = np.moveaxis(sliding_window_view(tr_item["conf"], WINDOW_FRAMES, axis=0)[starts], -1, 1).copy()

        # Re-verify strict no-zero-fill invariant on NaN positions
        xy_w[~vm_w] = np.nan

        fog_w = sliding_window_view(tr_item["y_fog"], WINDOW_FRAMES)[starts]
        fog_frac = fog_w.mean(axis=1).astype(np.float32)
        y_w = (fog_frac >= 0.5).astype(np.int8)

        nw = len(starts)
        xy_windows.append(xy_w)
        vm_windows.append(vm_w)
        imp_windows.append(imp_w)
        conf_windows.append(conf_w)
        y_list.append(y_w)
        fog_frac_list.append(fog_frac)
        subj_list.append(np.full(nw, tr_item["subject_id"], dtype=np.int32))
        tidx_list.append(np.full(nw, tr_item["trial_idx"], dtype=np.int32))
        tname_list.extend([tr_item["trial_name"]] * nw)
        clean_list.append(np.full(nw, tr_item["in_clean68"], dtype=bool))
        wstart_list.append(starts)
        wend_list.append(starts + WINDOW_FRAMES)
        usable_list.append(tr_item["usable"])

    return WindowedPoseDataset(
        track_id=track_id,
        input_variant=input_variant,
        cohort=cohort,
        joint_names=joint_names,
        xy=np.concatenate(xy_windows, axis=0),
        valid_mask=np.concatenate(vm_windows, axis=0),
        imputed_mask=np.concatenate(imp_windows, axis=0),
        conf=np.concatenate(conf_windows, axis=0),
        y=np.concatenate(y_list, axis=0),
        fog_frac=np.concatenate(fog_frac_list, axis=0),
        subject_id=np.concatenate(subj_list, axis=0),
        trial_idx=np.concatenate(tidx_list, axis=0),
        trial_name=np.asarray(tname_list),
        in_clean68=np.concatenate(clean_list, axis=0),
        win_start=np.concatenate(wstart_list, axis=0),
        win_end=np.concatenate(wend_list, axis=0),
        usable_flag=np.concatenate(usable_list, axis=0),
        trials_meta=trials_meta,
    )


def load_trial_dataset(
    data_dir: str | Path,
    track_id: str,
    input_variant: str = "clean_causal",
    cohort: str = "clean68",
) -> FullTrialPoseDataset:
    """Load full uncropped 30Hz trials with aligned window metadata for sequence evaluation."""
    joint_names, per_trial, trials_meta = _load_raw_bundle(data_dir, track_id, input_variant, cohort)

    trials: list[dict[str, Any]] = []
    y_list: list[np.ndarray] = []
    subj_list: list[np.ndarray] = []

    for tr_item in per_trial:
        starts = tr_item["starts"]
        vm_t = tr_item["valid_mask"].copy()
        xy_t = tr_item["xy"].copy()
        xy_t[~vm_t] = np.nan

        fog_w = sliding_window_view(tr_item["y_fog"], WINDOW_FRAMES)[starts]
        fog_frac = fog_w.mean(axis=1).astype(np.float32)
        win_y = (fog_frac >= 0.5).astype(np.int8)

        trials.append(
            {
                "trial_name": tr_item["trial_name"],
                "trial_idx": tr_item["trial_idx"],
                "subject_id": tr_item["subject_id"],
                "in_clean68": tr_item["in_clean68"],
                "fps": tr_item["fps"],
                "n_frames": tr_item["n_frames"],
                "xy": xy_t,
                "valid_mask": vm_t,
                "imputed_mask": tr_item["imputed_mask"].copy(),
                "conf": tr_item["conf"].copy(),
                "inside_imu_mask": tr_item["inside_imu_mask"].copy(),
                "y_fog": tr_item["y_fog"].astype(np.int8),
                "win_start": starts.astype(np.int32),
                "win_end": (starts + WINDOW_FRAMES).astype(np.int32),
                "win_y": win_y,
                "win_usable": tr_item["usable"].copy(),
            }
        )
        y_list.append(win_y)
        subj_list.append(np.full(len(starts), tr_item["subject_id"], dtype=np.int32))

    return FullTrialPoseDataset(
        track_id=track_id,
        input_variant=input_variant,
        cohort=cohort,
        joint_names=joint_names,
        trials=trials,
        y=np.concatenate(y_list, axis=0),
        subject_id=np.concatenate(subj_list, axis=0),
        trials_meta=trials_meta,
    )


def split_inner_subjects(
    train_subjects: list[int],
    y_by_subject: dict[int, int],
    *,
    test_subject_id: int,
    seed: int = 42,
    val_fraction: float = 0.20,
) -> tuple[list[int], list[int]]:
    """Deterministically split training subjects into inner_train and inner_val stratified by FoG presence."""
    candidates = [sid for sid in sorted(train_subjects) if sid != test_subject_id]
    pos_subjs = [sid for sid in candidates if y_by_subject.get(sid, 0) > 0]
    neg_subjs = [sid for sid in candidates if y_by_subject.get(sid, 0) == 0]

    rng = np.random.default_rng(int(seed) * 1009 + int(test_subject_id))
    pos_perm = [pos_subjs[i] for i in rng.permutation(len(pos_subjs))]
    neg_perm = [neg_subjs[i] for i in rng.permutation(len(neg_subjs))]

    n_val_pos = min(len(pos_perm) - 1, max(1, round(val_fraction * len(pos_perm)))) if len(pos_perm) >= 2 else 0
    n_val_neg = min(len(neg_perm) - 1, max(1, round(val_fraction * len(neg_perm)))) if len(neg_perm) >= 2 else 0

    inner_val = sorted(pos_perm[:n_val_pos] + neg_perm[:n_val_neg])
    val_set = set(inner_val)
    inner_train = [sid for sid in candidates if sid not in val_set]

    if not inner_val or not inner_train:
        raise ValueError(f"Invalid inner subject split for test_sid={test_subject_id}: {len(inner_train)}/{len(inner_val)}")
    return inner_train, inner_val
