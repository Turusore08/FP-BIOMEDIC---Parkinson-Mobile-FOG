"""Render FULL-length DWPose skeleton overlay videos, one trial at a time.

For each trial two files are written to dwpose/output/full_videos/:
  {trial}_tanpa_bbox.mp4          (first run, no bounding box)
  {trial}_dengan_patientlock.mp4  (PatientLock-2Pass run)

Finished videos are recorded in full_videos/_done.txt, so files that were already moved to
Google Drive are never rendered again. Stops before a video if free disk space is too low.

Usage (from the repo root):
  python dwpose/src/render_full_videos.py              # next 1 trial (2 videos)
  python dwpose/src/render_full_videos.py --count 3    # next 3 trials
  python dwpose/src/render_full_videos.py --status     # show progress only
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

DATASET = REPO / "dataset"
OUT_DIR = REPO / "dwpose" / "output" / "full_videos"
POSES = {
    "tanpa_bbox": REPO / "dwpose/output/results_raw/mobilefog_dwpose/01_extracted_poses_raw/dwpose_m",
    "dengan_patientlock": REPO / "dwpose/output/results_patientlock/mobilefog_dwpose_patientlock/01_extracted_poses_raw/dwpose_m",
}
VERSIONS = tuple(POSES)
LB6 = [11, 12, 13, 14, 15, 16]
DONE_LOG = "_done.txt"


def list_trials(dataset_root: Path) -> list[tuple[str, str]]:
    return sorted((p.parent.parent.name, p.stem) for p in Path(dataset_root).glob("*/videos/*.mp4"))


def _done_set(out_dir: Path) -> set[str]:
    log = Path(out_dir) / DONE_LOG
    return set(log.read_text(encoding="utf-8").split()) if log.exists() else set()


def mark_done(out_dir: Path, trial: str, version: str) -> None:
    with (Path(out_dir) / DONE_LOG).open("a", encoding="utf-8") as f:
        f.write(f"{trial}_{version}\n")


def is_done(out_dir: Path, trial: str, version: str) -> bool:
    f = Path(out_dir) / f"{trial}_{version}.mp4"
    return f"{trial}_{version}" in _done_set(out_dir) or (f.exists() and f.stat().st_size > 0)


def pending_trials(dataset_root: Path, out_dir: Path) -> list[tuple[str, str]]:
    return [(s, t) for s, t in list_trials(dataset_root) if not all(is_done(out_dir, t, v) for v in VERSIONS)]


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024**3


def render_one(split: str, trial: str, version: str, out_dir: Path) -> Path:
    import numpy as np
    import pandas as pd

    from dwpose.src.qc_visual import render_clip

    z = np.load(POSES[version] / split / f"{trial}.npz")
    y30 = pd.read_csv(DATASET / split / "labels_30hz" / f"{trial}.csv")["y_fog"].to_numpy()
    out = Path(out_dir) / f"{trial}_{version}.mp4"
    tmp = out.with_name(out.stem + ".part.mp4")
    n = render_clip(str(DATASET / split / "videos" / f"{trial}.mp4"), z["kps"], z["boxes"], z["valid"], y30,
                    0, len(z["kps"]), tmp, LB6)
    tmp.replace(out)  # only a complete file gets the final name
    print(f"  {out.name}: {n} frame ({n / 29.98:.1f} detik), {out.stat().st_size / 1024**2:.0f} MB", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=1, help="jumlah trial yang dibuat pada run ini")
    ap.add_argument("--min-free-gb", type=float, default=3.0, help="berhenti jika sisa disk di bawah ini")
    ap.add_argument("--status", action="store_true", help="hanya tampilkan progres")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for (split, trial) in list_trials(DATASET):  # files rendered earlier without the log
        for v in VERSIONS:
            f = OUT_DIR / f"{trial}_{v}.mp4"
            if f.exists() and f.stat().st_size > 0 and f"{trial}_{v}" not in _done_set(OUT_DIR):
                mark_done(OUT_DIR, trial, v)

    total = len(list_trials(DATASET))
    pending = pending_trials(DATASET, OUT_DIR)
    print(f"Progres: {total - len(pending)}/{total} trial selesai | sisa disk {free_gb(OUT_DIR):.1f} GB")
    if args.status or not pending:
        if not pending:
            print("Semua trial sudah dibuat.")
        return

    for split, trial in pending[: args.count]:
        print(f"[{split}] {trial}", flush=True)
        for v in VERSIONS:
            if is_done(OUT_DIR, trial, v):
                continue
            if free_gb(OUT_DIR) < args.min_free_gb:
                print(f"BERHENTI: sisa disk {free_gb(OUT_DIR):.1f} GB < {args.min_free_gb} GB. "
                      "Pindahkan video ke Google Drive lalu jalankan lagi.")
                return
            t0 = time.time()
            render_one(split, trial, v, OUT_DIR)
            mark_done(OUT_DIR, trial, v)
            print(f"    ({time.time() - t0:.0f} detik)", flush=True)
    left = len(pending_trials(DATASET, OUT_DIR))
    print(f"Selesai run ini. Sisa {left} trial. Pindahkan file .mp4 di {OUT_DIR} ke Google Drive, "
          "lalu jalankan lagi untuk trial berikutnya.")


if __name__ == "__main__":
    main()
