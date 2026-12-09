import numpy as np
import pytest

from src.corrections import apply_correction


LB4 = ["L_Knee", "R_Knee", "L_Ankle", "R_Ankle"]
LB8 = LB4 + ["L_BigToe", "R_BigToe", "L_Heel", "R_Heel"]


def _trajectory(names, frames=18):
    xy = np.zeros((frames, len(names), 2), dtype=float)
    for j, name in enumerate(names):
        side = -1 if name.startswith("L_") else 1
        suffix = name.split("_", 1)[1]
        y = {"Knee": 0.2, "Ankle": 0.5, "BigToe": 0.56, "Heel": 0.55}[suffix]
        xy[:, j, 0] = side * 0.1 + np.arange(frames) * 0.001
        xy[:, j, 1] = y
    return xy


@pytest.mark.parametrize("variant", ["C1a", "C1b", "C2", "C3", "C4"])
def test_components_are_prefix_invariant(variant):
    names = LB8
    xy = _trajectory(names)
    valid = np.ones(xy.shape[:2], dtype=bool)
    kwargs = {}
    if variant == "C4":
        kwargs.update(bbox=np.tile([0, 0, 100, 200], (len(xy), 1)),
                      bbox_detected=np.ones(len(xy), dtype=bool), scale_px=180)
    whole = apply_correction(xy, valid, names, variant, **kwargs)
    cut = 9
    changed_xy = xy.copy()
    changed_xy[cut:] += 20
    changed_kwargs = dict(kwargs)
    if "bbox" in kwargs:
        changed_kwargs["bbox"] = kwargs["bbox"].copy()
        changed_kwargs["bbox"][cut:, 3] = 900
    changed = apply_correction(changed_xy, valid, names, variant, **changed_kwargs)
    np.testing.assert_allclose(whole[0][:cut], changed[0][:cut], equal_nan=True)
    np.testing.assert_array_equal(whole[1][:cut], changed[1][:cut])
    np.testing.assert_array_equal(whole[2][:cut], changed[2][:cut])


def test_one_euro_preserves_invalid_nan_and_resets_after_long_gap():
    names = ["L_Knee"]
    xy = np.zeros((9, 1, 2), dtype=float)
    xy[:, 0, 0] = np.arange(9, dtype=float)
    valid = np.ones((9, 1), dtype=bool)
    valid[2:7] = False
    xy[2:7] = np.nan
    out, out_valid, _ = apply_correction(xy, valid, names, "C1a")
    assert np.isnan(out[2:7]).all()
    assert out[7, 0, 0] == xy[7, 0, 0]
    np.testing.assert_array_equal(out_valid, valid)


@pytest.mark.parametrize("gap", [1, 2, 3, 4])
def test_one_euro_retains_state_only_across_gaps_up_to_three_frames(gap):
    xy = np.zeros((9, 1, 2), dtype=float)
    xy[:, 0, 0] = np.arange(9, dtype=float)
    valid = np.ones((9, 1), dtype=bool)
    valid[2:2 + gap] = False
    xy[~valid] = np.nan
    out, _, _ = apply_correction(xy, valid, ["L_Knee"], "C1a")
    resumed = 2 + gap
    if gap <= 3:
        assert out[resumed, 0, 0] != xy[resumed, 0, 0]
    else:
        assert out[resumed, 0, 0] == xy[resumed, 0, 0]


def test_c2_corrects_synchronous_left_right_swap_for_lb4_and_lb8():
    for names in (LB4, LB8):
        xy = _trajectory(names, frames=8)
        valid = np.ones(xy.shape[:2], dtype=bool)
        # Swap each available left/right landmark at one instant.
        for left, name in enumerate(names):
            if name.startswith("L_"):
                right = names.index("R_" + name[2:])
                xy[4, [left, right]] = xy[4, [right, left]]
        out, out_valid, _ = apply_correction(xy, valid, names, "C2")
        np.testing.assert_allclose(out[4], _trajectory(names, frames=8)[4])
        np.testing.assert_array_equal(out_valid, valid)


def test_c2_swaps_confidence_and_imputation_with_landmarks():
    xy = _trajectory(LB4, frames=8)
    valid = np.ones(xy.shape[:2], dtype=bool)
    conf = np.tile(np.array([.1, .9, .2, .8]), (8, 1))
    imputed = np.tile(np.array([False, True, False, True]), (8, 1))
    for left, right in ((0, 1), (2, 3)):
        xy[4, [left, right]] = xy[4, [right, left]]
        conf[4, [left, right]] = conf[4, [right, left]]
        imputed[4, [left, right]] = imputed[4, [right, left]]
    apply_correction(xy, valid, LB4, "C2", metadata=(conf, imputed))
    np.testing.assert_allclose(conf[4], [.1, .9, .2, .8])
    np.testing.assert_array_equal(imputed[4], [False, True, False, True])


def test_c4_uses_detected_bbox_and_zero_reference_scale_is_finite():
    names = ["L_Knee"]
    xy = np.ones((4, 1, 2), dtype=float)
    valid = np.ones((4, 1), dtype=bool)
    bbox = np.array([[0, 0, 100, 200], [0, 0, 100, 400],
                     [0, 0, 100, 800], [0, 0, 100, 1000]], dtype=float)
    detected = np.array([True, False, True, True])
    scaled, _, _ = apply_correction(xy, valid, names, "C4", bbox=bbox,
                                    bbox_detected=detected, scale_px=0)
    assert np.isfinite(scaled).all()
    np.testing.assert_array_equal(scaled, np.zeros_like(xy))
    reference, _, _ = apply_correction(xy, valid, names, "C4", bbox=bbox,
                                       bbox_detected=detected, scale_px=200)
    np.testing.assert_allclose(reference[0], xy[0])
    np.testing.assert_allclose(reference[1], xy[1])  # held EMA across missing detection
    assert reference[2, 0, 0] < reference[1, 0, 0]


def test_c3_clamps_shin_and_foot_lengths_without_touching_invalid_entries():
    names = LB8
    xy = _trajectory(names, frames=5)
    valid = np.ones(xy.shape[:2], dtype=bool)
    # A sudden observed elongation is clamped against the causal past length.
    xy[3, names.index("L_Ankle"), 1] = 1.0
    xy[3, names.index("L_BigToe"), 1] = 0.9
    valid[4, names.index("R_Heel")] = False
    xy[4, names.index("R_Heel")] = np.nan
    out, out_valid, _ = apply_correction(xy, valid, names, "C3")
    knee, ankle = names.index("L_Knee"), names.index("L_Ankle")
    assert np.linalg.norm(out[3, ankle] - out[3, knee]) <= 1.2 * 0.3 + 1e-12
    assert np.isnan(out[4, names.index("R_Heel")]).all()
    np.testing.assert_array_equal(out_valid, valid)


def test_composed_variant_and_argument_validation():
    names = LB4
    xy = _trajectory(names, frames=6)
    valid = np.ones(xy.shape[:2], dtype=bool)
    bbox = np.tile([0, 0, 100, 200], (len(xy), 1))
    out, _, transition = apply_correction(xy, valid, names, "C1a+C2+C3+C4",
                                          bbox=bbox, scale_px=200)
    assert out.shape == xy.shape
    assert transition.shape == (len(xy),)
    with pytest.raises(ValueError, match="bbox"):
        apply_correction(xy, valid, names, "C4")
