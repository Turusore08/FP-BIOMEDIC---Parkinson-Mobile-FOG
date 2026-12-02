"""Audit pose extraction frame coverage across all extracted trials (.npz).

Generates a per-video CSV report of frame counts, valid detection coverage,
LB6 all-6-joint coverage (conf >= 0.20), per-joint LB6 coverage, and mean LB6 confidence.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mobilefog.paths import POSE_EXTRACTION_DIR, RESULTS_METRICS_DIR  # noqa: E402

LB6_INDICES = [11, 12, 13, 14, 15, 16]
CONF_THRES = 0.20
EXCLUDED_SUBJECTS = {"15", "24", "27"}


def audit_pose_dir(pose_root: Path) -> list[dict[str, object]]:
    files = sorted(pose_root.glob("*/*.npz"))
    rows: list[dict[str, object]] = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        kps = d["kps"]
        valid = d["valid"].astype(bool)
        n = len(valid)
        n_val = int(valid.sum())
        lb6_c = kps[:, LB6_INDICES, 2]
        all6 = int((lb6_c >= CONF_THRES).all(axis=1).sum())
        any1 = int((lb6_c >= CONF_THRES).any(axis=1).sum())
        joint_cov = float((lb6_c >= CONF_THRES).mean() * 100.0) if n > 0 else 0.0
        mean_c = float(lb6_c[valid].mean()) if n_val > 0 else 0.0
        sid = f.stem.split("_")[0].replace("PDFE", "")
        rows.append(
            {
                "split": f.parent.name,
                "trial_id": f.stem,
                "subject_id": sid,
                "in_clean32": int(sid not in EXCLUDED_SUBJECTS),
                "n_frames": n,
                "valid_frames": n_val,
                "valid_pct": round(100.0 * n_val / max(n, 1), 2),
                "lb6_all6_frames": all6,
                "lb6_all6_pct": round(100.0 * all6 / max(n, 1), 2),
                "lb6_any_frames": any1,
                "lb6_any_pct": round(100.0 * any1 / max(n, 1), 2),
                "lb6_joint_pct": round(joint_cov, 2),
                "lb6_mean_conf": round(mean_c, 4),
            }
        )
    return rows


def main() -> None:
    pose_root = POSE_EXTRACTION_DIR / "mobilefog_rhama" / "01_extracted_poses_raw" / "yolo26n_rhama"
    if len(sys.argv) > 1:
        pose_root = Path(sys.argv[1])
    out_csv = RESULTS_METRICS_DIR / "pose_coverage_raw_71videos.csv"
    if len(sys.argv) > 2:
        out_csv = Path(sys.argv[2])

    rows = audit_pose_dir(pose_root)
    assert rows, f"No pose .npz files found under {pose_root}"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    tot_f = sum(int(r["n_frames"]) for r in rows)
    tot_v = sum(int(r["valid_frames"]) for r in rows)
    tot_a = sum(int(r["lb6_all6_frames"]) for r in rows)
    print(f"Saved {out_csv} ({len(rows)} videos, {tot_f:,} frames)")
    print(f"  Valid detection : {tot_v:,}/{tot_f:,} ({100.0 * tot_v / tot_f:.2f}%)")
    print(f"  All-6 LB6 >=0.20: {tot_a:,}/{tot_f:,} ({100.0 * tot_a / tot_f:.2f}%)")


if __name__ == "__main__":
    main()
