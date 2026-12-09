"""Causal, per-trial pose trajectory corrections for Stage 3.

The caller supplies the appropriate raw or baseline coordinates. In particular,
``xy_clean_norm`` is not itself strictly causal: its gap interpolation can use
future samples and its normalization uses trial-wide bounding boxes. Selecting
``C_base`` therefore does not make that input causal.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np


_VARIANTS = {"C0_raw", "C_base", "C1a", "C1b", "C2", "C3", "C4"}
_ONE_EURO = {
    "C1a": (1.8, 0.08, 10.0),
    "C1b": (1.2, 0.05, 10.0),
}
_SIDES = ("L", "R")


def _joint_pairs(joint_names: Iterable[str]) -> tuple[dict[str, int], list[tuple[int, int]]]:
    names = {str(name): i for i, name in enumerate(joint_names)}
    pairs = []
    for suffix in ("Knee", "Ankle", "BigToe", "Heel"):
        left, right = names.get(f"L_{suffix}"), names.get(f"R_{suffix}")
        if left is not None and right is not None:
            pairs.append((left, right))
    return names, pairs


def _alpha(cutoff: float, fps: float) -> float:
    return 1.0 / (1.0 + fps / (2.0 * np.pi * cutoff))


def _one_euro(xy: np.ndarray, valid: np.ndarray, fps: float, variant: str) -> None:
    min_cutoff, beta, derivative_cutoff = _ONE_EURO[variant]
    max_gap = 3
    for joint in range(xy.shape[1]):
        last_frame = -1
        last_filtered = np.zeros(2, dtype=float)
        last_derivative = np.zeros(2, dtype=float)
        for frame in range(xy.shape[0]):
            if not valid[frame, joint] or not np.isfinite(xy[frame, joint]).all():
                continue
            point = xy[frame, joint].astype(float, copy=False)
            if last_frame < 0 or frame - last_frame - 1 > max_gap:
                filtered = point.copy()
                derivative = np.zeros(2, dtype=float)
            else:
                dt = (frame - last_frame) / fps
                raw_derivative = (point - last_filtered) / dt
                derivative_alpha = _alpha(derivative_cutoff, fps)
                derivative = derivative_alpha * raw_derivative + (1.0 - derivative_alpha) * last_derivative
                cutoff = min_cutoff + beta * np.abs(derivative)
                position_alpha = 1.0 / (1.0 + fps / (2.0 * np.pi * cutoff))
                filtered = position_alpha * point + (1.0 - position_alpha) * last_filtered
            xy[frame, joint] = filtered
            last_frame, last_filtered, last_derivative = frame, filtered, derivative


def _bone_length(xy: np.ndarray, frame: int, proximal: int, distal: int) -> float:
    return float(np.linalg.norm(xy[frame, distal] - xy[frame, proximal]))


def _bone_lengths_ok(xy: np.ndarray, valid: np.ndarray, frame: int, names: dict[str, int]) -> bool:
    """Reject a swap that would create an implausible within-frame shin length."""
    checked = False
    for side in _SIDES:
        knee, ankle = names.get(f"{side}_Knee"), names.get(f"{side}_Ankle")
        if knee is None or ankle is None or not (valid[frame, knee] and valid[frame, ankle]):
            continue
        length = _bone_length(xy, frame, knee, ankle)
        if not np.isfinite(length) or length <= 1e-8 or length > 0.50:
            return False
        checked = True
    return checked


def _swap_guard(xy: np.ndarray, valid: np.ndarray, names: dict[str, int], pairs: list[tuple[int, int]], fps: float, transition: np.ndarray, metadata) -> None:
    knee_pair = (names.get("L_Knee"), names.get("R_Knee"))
    ankle_pair = (names.get("L_Ankle"), names.get("R_Ankle"))
    if None in knee_pair or None in ankle_pair:
        return
    # Track prior unswapped observations for causal constant-velocity prediction.
    history: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    speed_history: list[float] = []
    for frame in range(xy.shape[0]):
        bilateral = all(valid[frame, j] and np.isfinite(xy[frame, j]).all()
                        for pair in (knee_pair, ankle_pair) for j in pair)
        if bilateral:
            keep_cost = swap_cost = 0.0
            can_compare = True
            for left, right in (knee_pair, ankle_pair):
                for joint, candidate in ((left, xy[frame, left]), (right, xy[frame, right])):
                    past = history[joint]
                    if not past:
                        can_compare = False
                        continue
                    prev_frame, prev_point = past[-1]
                    prediction = prev_point.copy()
                    if len(past) >= 2:
                        older_frame, older_point = past[-2]
                        elapsed = prev_frame - older_frame
                        if elapsed:
                            prediction += (prev_point - older_point) * ((frame - prev_frame) / elapsed)
                    keep_cost += float(np.linalg.norm(candidate - prediction))
                # Compare swapped observations against the corresponding side's prediction.
                lp, rp = history[left], history[right]
                if not lp or not rp:
                    can_compare = False
                else:
                    def predict(past: list[tuple[int, np.ndarray]]) -> np.ndarray:
                        f, p = past[-1]
                        result = p.copy()
                        if len(past) >= 2 and f != past[-2][0]:
                            result += (p - past[-2][1]) * ((frame - f) / (f - past[-2][0]))
                        return result
                    swap_cost += float(np.linalg.norm(xy[frame, right] - predict(lp)))
                    swap_cost += float(np.linalg.norm(xy[frame, left] - predict(rp)))
            if can_compare and swap_cost < 0.65 * keep_cost and _bone_lengths_ok(xy, valid, frame, names):
                for left, right in pairs:
                    xy[frame, [left, right]] = xy[frame, [right, left]]
                    valid[frame, [left, right]] = valid[frame, [right, left]]
                    for values in metadata:
                        values[frame, [left, right]] = values[frame, [right, left]]

            la, ra = ankle_pair
            ankle_distance = float(np.linalg.norm(xy[frame, la] - xy[frame, ra]))
            prior_speeds = []
            for side_joint in (la, ra):
                past = history[side_joint]
                if past:
                    prior_speeds.append(float(np.linalg.norm(xy[frame, side_joint] - past[-1][1]) * fps / (frame - past[-1][0])))
            if ankle_distance < 0.03 and prior_speeds and speed_history:
                speed = float(np.mean(prior_speeds))
                mean = float(np.mean(speed_history))
                std = float(np.std(speed_history))
                if speed > mean + 3.0 * std and speed > 1e-6:
                    transition[frame] = True
            for joint in range(xy.shape[1]):
                if valid[frame, joint] and np.isfinite(xy[frame, joint]).all():
                    past = history[joint]
                    past.append((frame, xy[frame, joint].copy()))
                    if len(past) > 2:
                        del past[0]
            if prior_speeds:
                speed_history.append(float(np.mean(prior_speeds)))


def _bone_clamp(xy: np.ndarray, valid: np.ndarray, names: dict[str, int]) -> None:
    links = []
    for side in _SIDES:
        for proximal_name, distal_name in (("Knee", "Ankle"), ("Heel", "BigToe")):
            proximal, distal = names.get(f"{side}_{proximal_name}"), names.get(f"{side}_{distal_name}")
            if proximal is not None and distal is not None:
                links.append((proximal, distal))
    past_lengths: list[list[float]] = [[] for _ in links]
    for frame in range(xy.shape[0]):
        for idx, (proximal, distal) in enumerate(links):
            if not (valid[frame, proximal] and valid[frame, distal]
                    and np.isfinite(xy[frame, [proximal, distal]]).all()):
                continue
            length = _bone_length(xy, frame, proximal, distal)
            if not np.isfinite(length) or length <= 1e-12:
                continue
            history = past_lengths[idx]
            # The first observed link supplies a causal initial bound. Thereafter
            # the running P95 uses only earlier observed frames (never a future
            # 30-frame prior, which would violate prefix invariance).
            maximum = float(np.quantile(history, 0.95)) if history else length
            bound = 1.20 * maximum
            if length > bound:
                vector = xy[frame, distal] - xy[frame, proximal]
                xy[frame, distal] = xy[frame, proximal] + vector * (bound / length)
                length = bound
            history.append(length)


def _dynamic_scale(xy: np.ndarray, valid: np.ndarray, bbox: np.ndarray | None,
                   bbox_detected: np.ndarray | None, scale_px: float | np.ndarray | None,
                   fps: float) -> None:
    if bbox is None:
        raise ValueError("C4 requires bbox with shape (T, 4)")
    boxes = np.asarray(bbox, dtype=float)
    frames = xy.shape[0]
    if boxes.shape != (frames, 4):
        raise ValueError(f"bbox must have shape ({frames}, 4)")
    detected = (np.ones(frames, dtype=bool) if bbox_detected is None
                else np.asarray(bbox_detected, dtype=bool))
    if detected.shape != (frames,):
        raise ValueError(f"bbox_detected must have shape ({frames},)")
    scale = np.asarray(1.0 if scale_px is None else scale_px, dtype=float)
    if scale.ndim == 0:
        references = np.full(frames, float(scale))
    elif scale.shape == (frames,):
        references = scale
    else:
        raise ValueError("scale_px must be a scalar or have shape (T,)")
    alpha = 1.0 - np.exp(-1.0 / (fps * 3.0))
    ema: float | None = None
    for frame in range(frames):
        height = boxes[frame, 3] - boxes[frame, 1]
        is_detection = (detected[frame] and np.isfinite(height) and height > 0
                        and np.isfinite(boxes[frame]).all())
        if is_detection:
            ema = float(height) if ema is None else (1.0 - alpha) * ema + alpha * float(height)
        if ema is None:
            # No past detection: use a neutral scale until one arrives.
            factor = 1.0
        elif ema <= 0:
            factor = 0.0 if references[frame] == 0 else 1.0
        else:
            factor = float(references[frame]) / ema
        frame_valid = valid[frame] & np.isfinite(xy[frame]).all(axis=1)
        xy[frame, frame_valid] *= factor


def apply_correction(
    xy,
    valid,
    joint_names,
    variant,
    *,
    bbox=None,
    bbox_detected=None,
    scale_px=None,
    fps=30.0,
    metadata=(),
):
    """Apply named causal corrections to normalized ``(T, J, 2)`` coordinates.

    ``variant`` may be a base name or ``+``-joined component names, e.g.
    ``"C1a+C2+C4"``. Components run in that order. The returned transition
    mask marks ambiguous C2 frames; it does not invalidate detections. Mutable
    frame-by-joint metadata arrays are swapped in place along with C2 joints.
    """
    coords = np.asarray(xy)
    validity = np.asarray(valid, dtype=bool)
    if coords.ndim != 3 or coords.shape[2] != 2:
        raise ValueError("xy must have shape (T, J, 2)")
    if validity.shape != coords.shape[:2]:
        raise ValueError("valid must have shape (T, J)")
    if len(joint_names) != coords.shape[1]:
        raise ValueError("joint_names length must match J")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if variant in ("C0_raw", "C_base"):
        return coords, validity, np.zeros(coords.shape[0], dtype=bool)
    components = str(variant).split("+")
    unknown = [name for name in components if name not in _ONE_EURO and name not in {"C2", "C3", "C4"}]
    if unknown:
        raise ValueError(f"unsupported correction variant(s): {', '.join(unknown)}")
    names, pairs = _joint_pairs(joint_names)
    out = coords.copy()
    valid_out = validity.copy() if "C2" in components else validity
    transition = np.zeros(coords.shape[0], dtype=bool)
    for component in components:
        if component in _ONE_EURO:
            _one_euro(out, valid_out, float(fps), component)
        elif component == "C2":
            _swap_guard(out, valid_out, names, pairs, float(fps), transition, metadata)
        elif component == "C3":
            _bone_clamp(out, valid_out, names)
        elif component == "C4":
            _dynamic_scale(out, valid_out, bbox, bbox_detected, scale_px, float(fps))
    return out, valid_out, transition
