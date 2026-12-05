import json
import re

import cv2
import numpy as np
import pytest

from dwpose.src import build_review_notebook as br
from dwpose.src import review_video as rv

NAMES = re.compile(r"(?<![a-z])(rhama|sultan|faiz|panji|arya|hamdi|jailani|daulay|hizbullah)(?![a-z])", re.I)


def _pose_npz(path, T=20, K=17, selector=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    kps = np.zeros((T, K, 3), np.float32)
    kps[:, :, :2] = 100
    kps[:, :, 2] = 0.9
    extra = {"selector": np.array(selector)} if selector else {}
    np.savez(path, kps=kps, boxes=np.tile([[50, 50, 200, 200]], (T, 1)).astype(np.float32),
             valid=np.ones(T, bool), **extra)


def test_find_pose_dir_prefers_patientlock(tmp_path):
    _pose_npz(tmp_path / "a_raw" / "dwpose_m" / "train" / "PDFE02_1.npz", K=133)
    _pose_npz(tmp_path / "b_pl" / "dwpose_m" / "train" / "PDFE02_1.npz", K=133, selector="patientlock-2pass")
    _pose_npz(tmp_path / "c" / "yolo26n_team" / "train" / "PDFE02_1.npz")
    assert rv.find_pose_dir([tmp_path], "dwpose") == tmp_path / "b_pl" / "dwpose_m"
    assert rv.find_pose_dir([tmp_path], "yolo") == tmp_path / "c" / "yolo26n_team"
    assert rv.find_pose_dir([tmp_path / "missing"], "yolo") is None


def test_lowconf_pct_groups_and_invalid_frames():
    kps = np.ones((10, 17, 3), np.float32)
    kps[:5, 11, 2] = 0.1             # left hip low in half the frames
    valid = np.ones(10, bool)
    valid[9] = False                 # an invalid frame counts as low for every group
    out = rv.lowconf_pct(kps, valid)
    assert out["hip"] == 60.0 and out["knee"] == 10.0 and out["ankle"] == 10.0
    assert np.isnan(out["feet"])     # COCO-17 has no feet


def test_strip_marks_fog_outside_imu_and_hip_low():
    n, width = 300, 1920             # more columns than frames: no gaps allowed
    y = np.zeros(n, int)
    y[100:200] = 1
    mask = np.ones(n, int)
    mask[:30] = 0
    low = np.zeros(n, bool)
    low[250:] = True
    s = rv.build_strip(width, n, y, mask, [low])
    fog_cols = np.flatnonzero((s[0] == rv.C_FOG).all(axis=1))
    assert fog_cols.min() == 100 * width // n and fog_cols.max() == 200 * width // n - 1
    assert len(fog_cols) == fog_cols.max() - fog_cols.min() + 1
    assert (s[0, : 30 * width // n] == rv.C_NOLAB).all()
    assert (s[rv.STRIP_ROW_H, 250 * width // n:] == (40, 40, 220)).all()


def test_render_trial_writes_playable_video(tmp_path):
    vid = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for _ in range(20):
        vw.write(np.full((180, 320, 3), 120, np.uint8))
    vw.release()
    kps = np.zeros((20, 23, 3), np.float32)
    kps[:, :, :2] = 100
    kps[:, :, 2] = 0.9
    kps[:, 11, 1] = -50              # hip above the frame -> edge marker, must not crash
    poses = [("A", kps, np.tile([[10, 10, 300, 170]], (20, 1)), np.ones(20, bool)),
             ("B", kps[:, :17], np.tile([[10, 10, 300, 170]], (20, 1)), np.ones(20, bool))]
    out = tmp_path / "o" / "t.mp4"
    assert rv.render_trial(vid, poses, np.zeros(20), np.ones(20), "t", out, panel_w=320) == 20
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20 and int(cap.get(3)) == 640
    assert not list(out.parent.glob("*.part.mp4"))


@pytest.fixture(scope="module")
def nb(tmp_path_factory):
    p = tmp_path_factory.mktemp("nb") / "review.ipynb"
    br.build(p)
    return json.loads(p.read_text(encoding="utf-8"))


def test_review_notebook_has_no_personal_names(nb):
    hits = [l for c in nb["cells"] for l in "".join(c["source"]).splitlines() if NAMES.search(l)]
    assert hits == []
    assert not NAMES.search(br.OUT_NB.name)


def test_review_notebook_code_compiles_without_inline_imports(nb):
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            compile(src, "cell", "exec")
            assert "from dwpose.src" not in src
