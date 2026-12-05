from pathlib import Path

from dwpose.src import render_full_videos as rf


def _videos(root: Path, names):
    for split, tid in names:
        d = root / split / "videos"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{tid}.mp4").write_bytes(b"")


def test_list_trials_sorted_with_split(tmp_path):
    _videos(tmp_path, [("val", "PDFE08_1"), ("train", "PDFE02_1"), ("test", "PDFE01_1")])
    assert rf.list_trials(tmp_path) == [("test", "PDFE01_1"), ("train", "PDFE02_1"), ("val", "PDFE08_1")]


def test_done_log_survives_moved_files(tmp_path):
    out = tmp_path / "full_videos"
    out.mkdir()
    rf.mark_done(out, "PDFE02_1", "tanpa_bbox")
    rf.mark_done(out, "PDFE02_1", "dengan_patientlock")
    # files were moved to Google Drive: only the log remains
    assert rf.is_done(out, "PDFE02_1", "tanpa_bbox")
    assert rf.is_done(out, "PDFE02_1", "dengan_patientlock")
    assert not rf.is_done(out, "PDFE03_1", "tanpa_bbox")


def test_existing_file_counts_as_done(tmp_path):
    out = tmp_path / "full_videos"
    out.mkdir()
    (out / "PDFE19_1_tanpa_bbox.mp4").write_bytes(b"x" * 10)
    assert rf.is_done(out, "PDFE19_1", "tanpa_bbox")
    (out / "PDFE19_1_dengan_patientlock.mp4").write_bytes(b"")  # empty = broken, not done
    assert not rf.is_done(out, "PDFE19_1", "dengan_patientlock")


def test_pending_trials_skip_fully_done(tmp_path):
    _videos(tmp_path / "ds", [("train", "PDFE02_1"), ("train", "PDFE03_1"), ("val", "PDFE08_1")])
    out = tmp_path / "full_videos"
    out.mkdir()
    for v in rf.VERSIONS:
        rf.mark_done(out, "PDFE02_1", v)
    rf.mark_done(out, "PDFE03_1", "tanpa_bbox")  # half done -> still pending
    assert rf.pending_trials(tmp_path / "ds", out) == [("train", "PDFE03_1"), ("val", "PDFE08_1")]
