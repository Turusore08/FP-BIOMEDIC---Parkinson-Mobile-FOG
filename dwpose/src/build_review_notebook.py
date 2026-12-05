"""Generate MobileFOG_Keypoint_Review_Videos.ipynb (Kaggle, CPU only).

Usage:  python dwpose/src/build_review_notebook.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
REPO = PKG.parent.parent
sys.path.insert(0, str(REPO))

from dwpose.src.build_notebook import _code, _md, _read, _strip_inline  # noqa: E402

OUT_NB = REPO / "dwpose" / "notebooks" / "MobileFOG_Keypoint_Review_Videos.ipynb"

TITLE_MD = """
# Mobile-FOG: Video Review Keypoint (DWPose vs YOLO) untuk cek manual 4 vs 6 titik

Notebook ini **tidak melatih model**. Ia hanya membuat **satu video per trial** berisi panel
**DWPose-m | YOLO26n-pose** berdampingan, dari pose mentah yang sudah diekstraksi, supaya bisa dicek
manual apakah titik **pinggul** memang sering bermasalah (dasar ide memakai 4 titik: lutut + pergelangan kaki).

**Kaggle:** Accelerator **None (CPU)** cukup, Internet tidak perlu. Estimasi ±15–30 menit untuk 71 trial (±8 MB per video, total ±600 MB).

**Input yang perlu ditambahkan (Add Input):**
1. Dataset video `Train Val Test` (sama dengan notebook ekstraksi).
2. Output notebook ekstraksi DWPose PatientLock (berisi `01_extracted_poses_raw/dwpose_m/`).
3. Output notebook ekstraksi YOLO tim (berisi `01_extracted_poses_raw/yolo26n.../`).

Kalau salah satu pose tidak dilampirkan, video tetap dibuat dengan panel yang tersedia saja.

**Cara membaca video:**
| Tanda | Arti |
|---|---|
| Titik **kuning** | Pinggul (2 titik yang dibuang di versi 4 titik) |
| Titik **biru / merah** | Lutut & pergelangan kaki kiri / kanan (versi 4 titik) |
| Titik **hijau** | Tumit & jempol kaki (hanya DWPose, versi 10 titik) |
| **Lingkaran abu-abu bertanda X** | Titik dengan confidence < 0,2 (tidak dipercaya; di preprocessing akan diinterpolasi) |
| Kotak kuning tipis | Box pasien (PatientLock) |
| Teks atas tiap panel | Rata-rata confidence per kelompok titik pada frame itu |
| Strip bawah, baris 1 | Label: **oranye = FoG**, abu-abu = di luar rekaman IMU (tanpa label) |
| Strip bawah, baris 2, 3 | Per estimator (urutan sama dengan panel): **merah = ada pinggul ber-confidence < 0,2** |
| Garis putih di strip | Posisi frame saat ini |

**Output** (`/kaggle/working/keypoint_review/`):
- `videos/{trial}.mp4`: H.264, bisa diputar langsung dari tab Output Kaggle.
- `review_index.csv`: % frame yang salah satu titiknya ber-confidence < 0,2, per kelompok titik per estimator, terurut dari pinggul YOLO terburuk. Gunakan untuk memilih trial yang ditonton dulu.
- `review_checklist.csv`: lembar isian cek manual (kosong; unduh, isi, simpan ke repo).
"""

CONFIG = """
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_ROOTS = [Path("/kaggle/input")] + [Path(p) for p in os.environ.get("MOBILEFOG_INPUT_ROOTS", "").split(os.pathsep) if p]
OUTPUT_ROOT = Path(os.environ.get("MOBILEFOG_REVIEW_OUT", "/kaggle/working/keypoint_review"))

TRIALS = "ALL"      # atau daftar trial, mis. ["PDFE02_1", "PDFE19_2"]
PANEL_W = 960       # lebar tiap panel (piksel); 2 panel -> video 1920 px
CRF = 28            # kualitas H.264 (lebih kecil = lebih bagus & lebih besar)
N_WORKERS = max(1, os.cpu_count() or 1)
MAX_FRAMES = None   # isi angka (mis. 300) untuk uji cepat; hasilnya masuk folder terpisah

if MAX_FRAMES:
    MAX_FRAMES = int(MAX_FRAMES)
VIDEO_DIR = OUTPUT_ROOT / ("videos" if not MAX_FRAMES else f"videos_uji_{MAX_FRAMES}f")
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
print("OUTPUT  :", OUTPUT_ROOT)
print("VIDEO   :", VIDEO_DIR)
print("WORKERS :", N_WORKERS)
"""

LOCATE = """
DATASET_ROOT = find_dataset_root(INPUT_ROOTS)
POSE_DIRS = {}
_d = find_pose_dir(INPUT_ROOTS, "dwpose")
_y = find_pose_dir(INPUT_ROOTS, "yolo")
if _d is not None:
    POSE_DIRS["DWPose-m"] = _d
if _y is not None:
    POSE_DIRS["YOLO26n-pose"] = _y
assert POSE_DIRS, ("Pose mentah tidak ditemukan. Tambahkan output notebook ekstraksi DWPose "
                   "(01_extracted_poses_raw/dwpose_m) dan/atau YOLO (01_extracted_poses_raw/yolo26n...) sebagai Input.")
print("DATASET :", DATASET_ROOT)
for k, v in POSE_DIRS.items():
    print(f"{k:13s}:", v)
if "DWPose-m" in POSE_DIRS:
    _z = np.load(next(iter(sorted((POSE_DIRS["DWPose-m"] / "train").glob("*.npz")))))
    print("DWPose selector:", str(_z["selector"]) if "selector" in _z.files else "(tidak ada: run tanpa PatientLock!)")

ALL_TRIALS = list_trials(DATASET_ROOT)
if TRIALS != "ALL":
    _want = set(TRIALS)
    ALL_TRIALS = [(s, t) for s, t in ALL_TRIALS if t in _want]
    missing = _want - {t for _, t in ALL_TRIALS}
    assert not missing, f"Trial tidak ditemukan: {sorted(missing)}"
print("Trial   :", len(ALL_TRIALS))
"""

INDEX = """
rows = []
for split, tid in ALL_TRIALS:
    lab = pd.read_csv(DATASET_ROOT / split / "labels_30hz" / f"{tid}.csv")
    inside = lab["inside_imu_mask"].to_numpy() == 1
    row = {"trial_id": tid, "split": split, "fog_pct": round(float(lab["y_fog"].to_numpy()[inside].mean() * 100), 2)}
    for name, d in POSE_DIRS.items():
        z = np.load(d / split / f"{tid}.npz")
        key = "dwpose" if name.startswith("DWPose") else "yolo"
        for grp, v in lowconf_pct(z["kps"], z["valid"]).items():
            if not np.isnan(v):
                row[f"{key}_{grp}_low_pct"] = v
    rows.append(row)

df_index = pd.DataFrame(rows)
_sort = "yolo_hip_low_pct" if "yolo_hip_low_pct" in df_index else "dwpose_hip_low_pct"
df_index = df_index.sort_values(_sort, ascending=False).reset_index(drop=True)
df_index.to_csv(OUTPUT_ROOT / "review_index.csv", index=False)
print(f"% frame dengan salah satu titik ber-confidence < 0.2 (diurutkan menurut {_sort}); 15 trial teratas:")
display(df_index.head(15))
print("\\nRata-rata semua trial:")
display(df_index.filter(like="_low_pct").mean().round(2).to_frame("mean_%").T)
"""

RENDER = """
import multiprocessing as mp


def render_one(task):
    split, tid = task
    out = VIDEO_DIR / f"{tid}.mp4"
    if out.exists() and out.stat().st_size > 0:
        return tid, 0, 0.0, "sudah ada"
    t0 = time.time()
    lab = pd.read_csv(DATASET_ROOT / split / "labels_30hz" / f"{tid}.csv")
    poses = []
    for name, d in POSE_DIRS.items():
        z = np.load(d / split / f"{tid}.npz")
        poses.append((name, z["kps"], z["boxes"], z["valid"]))
    n = render_trial(DATASET_ROOT / split / "videos" / f"{tid}.mp4", poses, lab["y_fog"].to_numpy(),
                     lab["inside_imu_mask"].to_numpy(), f"{tid} [{split}]", out,
                     panel_w=PANEL_W, crf=CRF, max_frames=MAX_FRAMES)
    return tid, n, time.time() - t0, "baru"


# urutan render = urutan review_index (trial paling bermasalah dulu)
_order = {t: i for i, t in enumerate(df_index["trial_id"])}
tasks = sorted(ALL_TRIALS, key=lambda st: _order.get(st[1], 1e9))
print("Encoder :", "H.264 (ffmpeg)" if find_ffmpeg() else "mp4v (ffmpeg tidak ada; mungkin tidak bisa diputar di browser)")
t_all = time.time()
if N_WORKERS > 1 and "fork" in mp.get_all_start_methods():
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        results = pool.imap_unordered(render_one, tasks)
        for k, (tid, n, sec, st) in enumerate(results, 1):
            print(f"[{k}/{len(tasks)}] {tid}: {st} {n} frame ({sec:.0f} s)", flush=True)
else:
    for k, task in enumerate(tasks, 1):
        tid, n, sec, st = render_one(task)
        print(f"[{k}/{len(tasks)}] {tid}: {st} {n} frame ({sec:.0f} s)", flush=True)
print(f"Selesai dalam {(time.time() - t_all) / 60:.1f} menit.")
"""

FINISH = """
import csv

checklist = OUTPUT_ROOT / "review_checklist.csv"
if not checklist.exists():
    with checklist.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["trial_id", "split", "checked_by", "hip_dwpose_ok", "hip_yolo_ok",
                    "knee_ankle_ok", "feet_dwpose_ok", "notes"])
        for _, r in df_index.iterrows():
            w.writerow([r["trial_id"], r["split"], "", "", "", "", "", ""])

vids = sorted(VIDEO_DIR.glob("*.mp4"))
vids = [v for v in vids if not v.name.endswith(".part.mp4")]
size_gb = sum(v.stat().st_size for v in vids) / 1024**3
print(f"{len(vids)} video di {VIDEO_DIR} ({size_gb:.2f} GB)")
print("review_index.csv     :", OUTPUT_ROOT / "review_index.csv")
print("review_checklist.csv :", checklist)
assert len(vids) == len(ALL_TRIALS), f"Baru {len(vids)}/{len(ALL_TRIALS)} video; jalankan ulang sel render."
"""


def build(out_path: Path = OUT_NB) -> None:
    helpers = _strip_inline(_read("nb_helpers.py")) + "\n\n" + _strip_inline(_read("review_video.py"))
    cells = [
        _md(TITLE_MD),
        _md("## 1. Konfigurasi"), _code(CONFIG),
        _md("## 2. Fungsi bantu (deteksi input + render video)"), _code(helpers, verbatim=True),
        _md("## 3. Cari dataset dan pose mentah"), _code(LOCATE),
        _md("## 4. Indeks kualitas titik per trial (`review_index.csv`)"), _code(INDEX),
        _md("## 5. Render video (satu per trial, paralel di semua core CPU)"), _code(RENDER),
        _md("## 6. Lembar cek manual & ringkasan output"), _code(FINISH),
    ]
    nb = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Notebook ditulis: {out_path}")


if __name__ == "__main__":
    build()
