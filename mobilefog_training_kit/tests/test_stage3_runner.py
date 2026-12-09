from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.stage3_ablation_runner import _build_design, _corrected_windows, _feature_selections


def _write_bundle(root: Path):
    (root / "tracks").mkdir(parents=True)
    n_frames = 120
    xy = np.zeros((n_frames, 4, 2), dtype=np.float32)
    xy[:, :, 0] = np.arange(n_frames, dtype=np.float32)[:, None]
    xy[:, :, 1] = 2 * np.arange(n_frames, dtype=np.float32)[:, None]
    valid = np.ones((n_frames, 4), dtype=bool)
    conf = np.full((n_frames, 4), .9, dtype=np.float32)
    bbox = np.tile(np.array([[0., 0., 100., 200.]], dtype=np.float32), (n_frames, 1))
    detected = np.ones(n_frames, dtype=bool)
    detected[15] = False
    fog = np.zeros(n_frames, dtype=bool)
    fog[30:60] = True
    np.savez(
        root / "shared_trials.npz",
        trial_offsets=np.array([0, n_frames], dtype=np.int64),
        trial_names=np.array(["trial_a"]), subject_ids=np.array([7], dtype=np.int32),
        in_clean68=np.array([True]), fps=np.array([30.], dtype=np.float32),
        bbox_xyxy_px=bbox, bbox_detected=detected, scale_px=np.array([1.], dtype=np.float32),
        inside_imu_mask=np.ones(n_frames, dtype=bool), y_fog=fog,
    )
    np.savez(
        root / "tracks" / "rtmpose_m_lb4.npz",
        joint_names=np.array(["L_Knee", "R_Knee", "L_Ankle", "R_Ankle"]),
        xy_raw_norm=xy, valid_mask=valid, conf=conf,
    )


def test_corrected_windows_preserve_frame_bbox_and_label_alignment(tmp_path):
    _write_bundle(tmp_path)
    dataset, bbox_windows = _corrected_windows(
        tmp_path, "rtmpose_m_lb4", "C0_raw", input_variant="raw_mask", cohort="clean68", fps=30.
    )

    np.testing.assert_array_equal(dataset.win_start, [0, 30, 60])
    np.testing.assert_array_equal(dataset.y, [1, 1, 0])
    np.testing.assert_array_equal(dataset.subject_id, [7, 7, 7])
    np.testing.assert_array_equal(dataset.trial_name, ["trial_a"] * 3)
    np.testing.assert_array_equal(dataset.xy[:, 0, 0, 0], [0., 30., 60.])
    assert bbox_windows.shape == (3, 60, 4)
    assert np.isnan(bbox_windows[0, 15]).all()


def test_design_adds_fe_blocks_to_baseline_and_fits_energy_floor_on_train_rows():
    n, joints = 4, 8
    base = np.arange(n * 2, dtype=float).reshape(n, 2)
    p_loco = np.tile(np.array([[1.], [3.], [100.], [200.]]), (1, joints))
    p_fog = np.tile(np.array([[2.], [4.], [20.], [40.]]), (1, joints))
    p_total = p_loco + p_fog
    fe3_names = [f"fe3_{i}" for i in range(32)]
    for index, name in ((16, "left_heel_vy_fi_gated"), (18, "left_pitch_vel_fi_gated"),
                        (23, "right_heel_vy_fi_gated"), (25, "right_pitch_vel_fi_gated")):
        fe3_names[index] = name
    metadata = {
        "names": {
            "FE1": [f"fe1_{i}" for i in range(4 * joints + 6)],
            "FE2": [f"fe2_{i}" for i in range(22)],
            "FE3": fe3_names,
        },
        "joint_names": tuple(f"joint_{i}" for i in range(joints)),
        "p_loco": p_loco, "p_fog": p_fog, "p_total": p_total,
        "still_frame_frac": np.full(n, .2), "knee_p_fog": np.ones(n),
        "ankle_p_fog": np.ones(n), "fe2_base": np.zeros((n, 22)),
        "prior_window_indices": {0: [], 1: [0], 2: [0, 1], 3: [0, 1, 2]},
        "fe3_base": np.zeros((n, 32)),
        "heel_p_loco": np.full((n, 2), 2.), "heel_p_fog": np.full((n, 2), 5.),
        "pitch_p_loco": np.full((n, 2), 4.), "pitch_p_fog": np.full((n, 2), 10.),
    }
    blocks = {"FE2": metadata["fe2_base"], "FE3": metadata["fe3_base"]}
    selection, additions = _feature_selections("FE1+FE2+FE3")[0]
    x, names, state = _build_design(
        SimpleNamespace(y=np.zeros(n, dtype=np.int8)), base, ["base_a", "base_b"],
        blocks, metadata, selection, additions, np.array([True, True, False, False]),
    )

    assert selection == "B0+FE1+FE2+FE3"
    assert state["train_count"] == 2
    assert state["p_loco_floor"] == 1.0
    assert x.shape[1] == len(names) == base.shape[1] + 4 * joints + 6 + 22 + 32
    np.testing.assert_array_equal(x[:, :2], base)
    np.testing.assert_allclose(x[:, names.index("left_heel_vy_fi_gated")], 5. / 3.0)
    np.testing.assert_allclose(x[:, names.index("left_pitch_vel_fi_gated")], 2.0)


def test_waterfall_and_leave_one_out_expand_to_unique_baseline_combinations():
    waterfall = _feature_selections("waterfall")
    loo = _feature_selections("LOO")
    assert [label for label, _ in waterfall] == [
        "B0+FE1", "B0+FE1+FE2", "B0+FE1+FE2+FE3",
        "B0+FE1+FE2+FE3+FE4", "B0+FE1+FE2+FE3+FE4+FE5",
        "B0+FE1+FE2+FE3+FE4+FE5+FE6",
    ]
    assert len(loo) == 7
    assert len({label for label, _ in loo}) == len(loo)
