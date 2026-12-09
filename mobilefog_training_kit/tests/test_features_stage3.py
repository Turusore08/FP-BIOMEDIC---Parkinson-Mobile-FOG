from types import SimpleNamespace

import numpy as np

from src.features_stage3 import (
    extract_stage3_features, fit_fe1, transform_fe1, transform_fe2, transform_fe3,
)
from src.features import extract_tabular_features


def _dataset(joints=4, trials=None, missing=False, labels=None):
    names4 = ("L_Knee", "R_Knee", "L_Ankle", "R_Ankle")
    names8 = names4 + ("L_BigToe", "R_BigToe", "L_Heel", "R_Heel")
    names = names4 if joints == 4 else names8
    w, n = 4, 60
    t = np.arange(n) / 30
    xy = np.zeros((w, n, joints, 2), float)
    for wi in range(w):
        for ji in range(joints):
            xy[wi, :, ji, 0] = .1 * ji + .04 * np.sin(2 * np.pi * (1 + .1 * ji) * t + wi)
            xy[wi, :, ji, 1] = .2 * ji + .03 * np.cos(2 * np.pi * 2 * t + ji)
    valid = np.ones((w, n, joints), bool)
    if missing:
        valid[1, 10:20, 2] = False
        xy[1, 10:20, 2] = np.nan
    return SimpleNamespace(
        xy=xy, valid_mask=valid, imputed_mask=np.zeros_like(valid),
        conf=np.where(valid, .9, np.nan), y=np.asarray(labels if labels is not None else [0, 1, 0, 1]),
        usable_flag=np.ones(w, bool), joint_names=names,
        trial_name=np.asarray(trials if trials is not None else ["a", "a", "b", "b"]),
        win_start=np.asarray([0, 30, 0, 30]), subject_id=np.asarray([1, 1, 2, 2]),
    )


def test_lb4_lb8_shapes_and_bbox_missing_values():
    d4 = _dataset(4, missing=True)
    b4, m4 = extract_stage3_features(d4, bbox_windows=np.full((4, 60, 4), np.nan))
    assert b4["FE3"].shape == (4, 0)
    assert b4["Q_only"].shape == (4, 19)
    assert b4["FE2"].shape == (4, 18)
    assert b4["FE4"].shape == (4, 16)
    assert np.isnan(b4["FE4"][:, :6]).all()
    assert np.isfinite(b4["FE4"][:, 6:9]).all()
    b8, m8 = extract_stage3_features(_dataset(8))
    assert b8["FE3"].shape == (4, 32)
    assert b8["Q_only"].shape == (4, 35)
    assert b8["FE2"].shape == (4, 22)
    assert b8["FE6"].shape == (4, 12)
    assert m8["names"]["FE1"] and m4["names"]["FE1"]


def test_prefix_invariance_and_trial_history_reset():
    d = _dataset(4, trials=["a", "a", "b", "b"])
    before, md = extract_stage3_features(d)
    changed = _dataset(4, trials=["a", "a", "b", "b"])
    changed.xy[1:] += 4.0
    after, _ = extract_stage3_features(changed)
    np.testing.assert_allclose(before["Q_only"][0], after["Q_only"][0], equal_nan=True)
    np.testing.assert_allclose(before["FE5"][0], after["FE5"][0], equal_nan=True)
    assert md["prior_window_indices"][0] == []
    assert md["prior_window_indices"][2] == []
    assert md["prior_window_indices"][1] == [0]
    assert md["prior_window_indices"][3] == [2]


def test_fe1_floor_is_training_only_and_fe2_uses_fold_state():
    b, md = extract_stage3_features(_dataset(4))
    train = np.array([True, True, False, False])
    state = fit_fe1(md, train)
    modified = dict(md)
    modified["p_loco"] = md["p_loco"].copy()
    modified["p_loco"][~train] *= 1e9
    assert fit_fe1(modified, train) == state
    f1 = transform_fe1(md, state)
    assert f1.shape == (4, 4 * 4 + 6)
    assert transform_fe2(md, state).shape == b["FE2"].shape
    np.testing.assert_allclose(transform_fe2(md, state)[[0, 2], 2], 0.)


def test_q_only_is_label_independent():
    a, _ = extract_stage3_features(_dataset(labels=[0, 0, 0, 0]))
    b, _ = extract_stage3_features(_dataset(labels=[1, 1, 1, 1]))
    np.testing.assert_allclose(a["Q_only"], b["Q_only"], equal_nan=True)


def test_fe4_normalization_and_fe3_fold_gating():
    dataset = _dataset(8)
    base = np.zeros((4, 60, 4), float)
    tt = np.arange(60)
    base[..., 0] = 20 + tt
    base[..., 1] = 40 + tt
    base[..., 2] = 80 + tt
    base[..., 3] = 200 + tt
    one, md = extract_stage3_features(dataset, bbox_windows=base)
    two, _ = extract_stage3_features(dataset, bbox_windows=base * 7)
    np.testing.assert_allclose(one["FE4"], two["FE4"], equal_nan=True)
    state = fit_fe1(md, np.array([True, True, False, False]))
    fe3 = transform_fe3(md, state)
    assert fe3.shape == (4, 32)
    names = md["names"]["FE3"]
    assert np.isfinite(fe3[:, [names.index("left_heel_vy_fi_gated"),
                               names.index("right_heel_vy_fi_gated"),
                               names.index("left_pitch_vel_fi_gated"),
                               names.index("right_pitch_vel_fi_gated")]]).all()
    no_bbox, _ = extract_stage3_features(dataset)
    assert np.isfinite(no_bbox["FE4"][:, 6:9]).all()


def test_fe2_heel_ratio_uses_heel_speeds_not_ankles():
    dataset = _dataset(8)
    time = np.arange(60) / 30
    for window, amplitude in ((0, .01), (1, .05)):
        for joint in (6, 7):
            dataset.xy[window, :, joint, 0] = joint * .1 + amplitude * np.sin(2 * np.pi * time)
            dataset.xy[window, :, joint, 1] = joint * .2
    blocks, meta = extract_stage3_features(dataset)
    index = meta["names"]["FE2"].index("heel_speed_drop_ratio")
    assert blocks["FE2"][1, index] > 4.5


def test_quality_features_support_more_windows_than_frames():
    dataset = _dataset(4, missing=True)
    for key, value in vars(dataset).copy().items():
        if isinstance(value, np.ndarray) and value.shape[0] == 4:
            setattr(dataset, key, value[np.arange(61) % 4])
    dataset.trial_name = np.asarray([f"trial_{i}" for i in range(61)])
    result, _ = extract_stage3_features(dataset)
    assert result["Q_only"].shape == (61, 19)
    np.testing.assert_allclose(result["Q_only"][:, 0], dataset.valid_mask.mean(axis=(1, 2)))


def test_ambiguous_transition_masks_motion_but_not_positions_or_quality():
    dataset = _dataset(4)
    dataset.xy[0, 30, :, :] += 10
    dataset.transition_mask = np.zeros((4, 60), dtype=bool)
    baseline, names = extract_tabular_features(dataset)
    q_before, _ = extract_stage3_features(dataset)
    dataset.transition_mask[0, 30] = True
    masked, _ = extract_tabular_features(dataset)
    q_after, _ = extract_stage3_features(dataset)
    assert masked[0, names.index("L_Ankle_speed_mean")] < baseline[0, names.index("L_Ankle_speed_mean")]
    assert masked[0, names.index("L_Ankle_x_mean")] == baseline[0, names.index("L_Ankle_x_mean")]
    np.testing.assert_allclose(q_before["Q_only"], q_after["Q_only"])
