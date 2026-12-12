"""Original training-bundle preprocessing functions; see modal_training/prepare_pose_dataset.py."""
import math
import numpy as np

CONF_THRESHOLD = 0.2

SPIKE_LOOKBACK = 6

SPIKE_MIN_PRIOR = 3

SPIKE_MAD_SCALE = 3.5 * 1.4826

SPIKE_FLOOR_NORM = 0.08

MAX_CONSEC_SPIKE_REJECT = 2

MAX_MICRO_GAP_FRAMES = 3

def _strict_points(
    xy: np.ndarray,
    score: np.ndarray,
    valid: np.ndarray,
    box_px: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    x, y = xy[..., 0], xy[..., 1]
    x1, y1, x2, y2 = box_px.T[:, :, None]
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    inside &= (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    return valid[:, None] & inside & np.isfinite(score) & (score >= CONF_THRESHOLD)

def _ffill_bfill_anchor(box_px: np.ndarray, detected: np.ndarray) -> np.ndarray:
    anchors = np.empty((len(box_px), 2), dtype=np.float32)
    anchors[:, 0] = (box_px[:, 0] + box_px[:, 2]) * 0.5
    anchors[:, 1] = box_px[:, 3]
    good = detected & np.isfinite(anchors).all(axis=1)
    if not good.any():
        raise ValueError("No valid PatientLock bbox frames to build anchor")
    if good.all():
        return anchors

    first_valid = int(np.flatnonzero(good)[0])
    out = anchors.copy()
    out[:first_valid] = anchors[first_valid]
    last = anchors[first_valid]
    for i in range(first_valid + 1, len(out)):
        if good[i]:
            last = anchors[i]
        else:
            out[i] = last
    return out

def _median_sorted(vals: list[float]) -> float:
    vals.sort()
    m = len(vals)
    mid = m // 2
    if m % 2 == 1:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])

def _causal_clean_trial(
    xy_raw: np.ndarray,
    valid_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Apply causal 1-frame spike rejection + <=3-frame linear gap fill per joint."""
    n_frames, n_joints, _ = xy_raw.shape
    xy_clean = xy_raw.copy()
    valid_clean = valid_raw.copy()
    imputed = np.zeros_like(valid_raw, dtype=bool)
    spike_rejected = 0
    gap_imputed = 0

    for j in range(n_joints):
        vm = valid_clean[:, j]
        xs = xy_clean[:, j, 0].tolist()
        ys = xy_clean[:, j, 1].tolist()
        vlist = vm.tolist()
        consec_rej = 0

        for t in range(n_frames):
            if not vlist[t]:
                consec_rej = 0
                continue

            start = 0 if t < SPIKE_LOOKBACK else t - SPIKE_LOOKBACK
            px_vals: list[float] = []
            py_vals: list[float] = []
            for k in range(start, t):
                if vlist[k]:
                    px_vals.append(xs[k])
                    py_vals.append(ys[k])

            if len(px_vals) < SPIKE_MIN_PRIOR:
                consec_rej = 0
                continue

            med_x = _median_sorted(list(px_vals))
            med_y = _median_sorted(list(py_vals))
            dists = [math.hypot(px - med_x, py - med_y) for px, py in zip(px_vals, py_vals)]
            mad = _median_sorted(dists)
            threshold = max(SPIKE_MAD_SCALE * mad, SPIKE_FLOOR_NORM)
            d_curr = math.hypot(xs[t] - med_x, ys[t] - med_y)

            if d_curr > threshold and consec_rej < MAX_CONSEC_SPIKE_REJECT:
                vlist[t] = False
                xs[t] = math.nan
                ys[t] = math.nan
                consec_rej += 1
                spike_rejected += 1
            else:
                consec_rej = 0

        vm_arr = np.asarray(vlist, dtype=bool)
        xy_clean[:, j, 0] = np.asarray(xs, dtype=np.float32)
        xy_clean[:, j, 1] = np.asarray(ys, dtype=np.float32)

        # Short micro-gap interpolation <= 3 frames strictly bounded by valid endpoints.
        boundaries = np.flatnonzero(np.diff(np.r_[True, vm_arr, True]))
        for gap_start, gap_end in zip(boundaries[0::2], boundaries[1::2]):
            gap_len = int(gap_end - gap_start)
            if gap_start > 0 and gap_end < n_frames and 1 <= gap_len <= MAX_MICRO_GAP_FRAMES:
                p0 = xy_clean[gap_start - 1, j]
                p1 = xy_clean[gap_end, j]
                for step in range(1, gap_len + 1):
                    alpha = np.float32(step / (gap_len + 1))
                    xy_clean[gap_start + step - 1, j] = (np.float32(1.0) - alpha) * p0 + alpha * p1
                vm_arr[gap_start:gap_end] = True
                imputed[gap_start:gap_end, j] = True
                gap_imputed += gap_len

        valid_clean[:, j] = vm_arr
        xy_clean[~vm_arr, j, :] = np.nan

    return xy_clean, valid_clean, imputed, spike_rejected, gap_imputed

def _normalize_hip_free(
    xy_px: np.ndarray,
    valid_mask: np.ndarray,
    anchor_px: np.ndarray,
    scale_px: float,
) -> np.ndarray:
    out = np.full(xy_px.shape, np.nan, dtype=np.float32)
    scale = np.float32(scale_px)
    v = valid_mask
    if v.any():
        diff = (xy_px - anchor_px[:, None, :]) / scale
        out[v] = diff[v].astype(np.float32, copy=False)
    if not np.isfinite(out[v]).all():
        raise ValueError("Non-finite normalized coordinates detected on valid points")
    return out
