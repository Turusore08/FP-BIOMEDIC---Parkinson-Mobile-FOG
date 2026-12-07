"""Verify integrity (SHA-256, cohorts, zero-fill invariants) of resources/data_bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_bundle(bundle_dir: Path) -> dict:
    manifest_path = bundle_dir / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    verified = 0
    for rel_path, meta in manifest["files"].items():
        fpath = bundle_dir / rel_path
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing bundle file: {fpath}")
        if fpath.stat().st_size != meta["size_bytes"]:
            raise AssertionError(f"Size mismatch on {rel_path}: {fpath.stat().st_size} != {meta['size_bytes']}")
        digest = _sha256_file(fpath)
        if digest != meta["sha256"]:
            raise AssertionError(f"SHA-256 mismatch on {rel_path}: {digest} != {meta['sha256']}")
        verified += 1

    with np.load(bundle_dir / "shared_trials.npz", allow_pickle=False) as sh:
        trial_names = list(sh["trial_names"])
        in_clean68 = sh["in_clean68"].astype(bool)
        subject_ids = sh["subject_ids"]
        n_full = len(trial_names)
        n_clean = int(in_clean68.sum())
        subj_full = len(set(subject_ids.tolist()))
        subj_clean = len(set(subject_ids[in_clean68].tolist()))
        if n_full != 71 or subj_full != 35:
            raise AssertionError(f"Expected 71 full videos / 35 subjects, got {n_full}/{subj_full}")
        if n_clean != 68 or subj_clean != 33:
            raise AssertionError(f"Expected 68 clean videos / 33 subjects, got {n_clean}/{subj_clean}")

    track_checks = {}
    for tid in manifest["tracks"]:
        tpath = bundle_dir / "tracks" / f"{tid}.npz"
        with np.load(tpath, allow_pickle=False) as tr:
            xy_raw = tr["xy_raw_norm"]
            xy_clean = tr["xy_clean_norm"]
            vm = tr["valid_mask"]
            cvm = tr["clean_valid_mask"]
            if not np.isfinite(xy_raw[vm]).all():
                raise AssertionError(f"{tid}: non-finite xy_raw_norm on valid_mask")
            if not np.isnan(xy_raw[~vm]).all():
                raise AssertionError(f"{tid}: expected NaN (no zero-fill) where valid_mask is False")
            if not np.isfinite(xy_clean[cvm]).all():
                raise AssertionError(f"{tid}: non-finite xy_clean_norm on clean_valid_mask")
            if not np.isnan(xy_clean[~cvm]).all():
                raise AssertionError(f"{tid}: expected NaN (no zero-fill) where clean_valid_mask is False")
            track_checks[tid] = {"shape": list(xy_raw.shape), "raw_cov_pct": round(float(vm.all(axis=1).mean() * 100), 2)}

    return {
        "bundle_dir": str(bundle_dir),
        "verified_files": verified,
        "full71": {"videos": n_full, "subjects": subj_full},
        "clean68": {"videos": n_clean, "subjects": subj_clean},
        "tracks": track_checks,
    }


def main() -> None:
    default_dir = Path(__file__).resolve().parent / "data_bundle"
    parser = argparse.ArgumentParser(description="Verify pose data_bundle checksums and invariants.")
    parser.add_argument("--bundle-dir", type=Path, default=default_dir)
    args = parser.parse_args()
    summary = verify_bundle(args.bundle_dir)
    print("BUNDLE_VERIFY_OK " + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
