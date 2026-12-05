import numpy as np
import pytest

from dwpose.src import ablation_keypoints as ak


@pytest.fixture(scope="module")
def team():
    return ak.load_team_code()


def _kps(T=120, K=23, seed=0):
    rng = np.random.default_rng(seed)
    k = rng.uniform(100, 600, size=(T, K, 3)).astype(np.float32)
    k[:, :, 2] = rng.uniform(0.0, 1.0, size=(T, K))
    return k


def test_lb6_scenario_b_equals_team_code(team):
    k = _kps()
    for fs in (15.0, 30.0):
        _, team_b = team["build_scenario_a_and_b"](k, fs=fs)
        assert np.array_equal(team_b, ak.build_scenario_b(k, fs, ak.JOINT_SETS["LB6"], team))


def test_lb6_features_equal_team_code(team):
    X = np.random.default_rng(1).normal(size=(20, 9, 30, 6)).astype(np.float32)
    assert np.array_equal(team["extract_fft_kinematic_features"](X, 15.0), ak.fft_features(X, 15.0, ak.JOINT_SETS["LB6"]))


def test_lb4_drops_hips_and_uses_knee_normalisation(team):
    k = _kps()
    js = ak.JOINT_SETS["LB4"]
    out = ak.build_scenario_b(k, 15.0, js, team)
    assert out.shape == (120, 4, 9)
    hips_moved = k.copy()
    hips_moved[:, 11:13, :2] += 1000.0  # LB4 must not depend on the hips at all
    assert np.array_equal(out, ak.build_scenario_b(hips_moved, 15.0, js, team))
    assert np.all(out[:, :2, 7:9] == 0)  # knees are roots: no bone vector


def test_feature_count_scales_with_joints():
    for name, n_pairs in [("LB4", 2), ("LB6", 3), ("LB10", 5)]:
        js = ak.JOINT_SETS[name]
        V = len(js.idx)
        X = np.zeros((3, 9, 30, V), dtype=np.float32)
        assert ak.fft_features(X, 15.0, js).shape[1] == 12 * V + 6 * V + 4 * n_pairs + V


def test_lb10_foot_indices_are_wholebody_heel_and_big_toe():
    js = ak.JOINT_SETS["LB10"]
    assert js.idx[6:] == (19, 22, 17, 20) and js.needs_feet
    assert all(js.parent[v] in (4, 5) for v in range(6, 10))
