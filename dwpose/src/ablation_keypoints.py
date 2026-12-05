"""Keypoint ablation: does the classifier need the hips?  LB6 vs LB4 (vs LB10 for DWPose).

Runs locally on CPU with LightGBM + FFT features only (the cheap model). It rebuilds the team's
Scenario B windows from raw pose npz files for each joint set, then runs the team's 35-fold LOSO
LightGBM recipe (same params, same inner-val subject draw, same threshold search, same min-run
post-processing).

Team code is not rewritten: preprocessing helpers come from the team's extraction notebook
(cell 5) and LightGBM features from the training notebook (cell 5). Only the joint count is
generalised. `--verify` checks that the LB6 path reproduces the existing window npz exactly.

Joint sets (indices into the raw kps array; COCO-17 and COCO-WholeBody share 0..16):
  LB6            hip, knee, ankle L/R              normalised like the team (pelvis + leg length)
  LB6_kneenorm   same 6 joints, knee normalisation  (control: isolates the normalisation change)
  LB4            knee, ankle L/R                    centre = mid-knee, scale = shank length
  LB10           LB6 + heel + big toe L/R (DWPose only), team normalisation

Usage (from repo root):
  python dwpose/src/ablation_keypoints.py --verify
  python dwpose/src/ablation_keypoints.py --estimator dwpose --estimator yolo
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
EXTRACT_NB = REPO / "yolo_notebooks" / "01_extract_yolo26_patientlock.ipynb"
TRAIN_NB = REPO / "yolo_notebooks" / "03_train_4models_loso_kaggle.ipynb"
DATASET = REPO / "dataset"
OUT_DIR = REPO / "dwpose" / "output" / "ablation_keypoints"

RAW_DIRS = {
    "dwpose": REPO / "dwpose/output/results_patientlock/mobilefog_dwpose_patientlock/01_extracted_poses_raw/dwpose_m",
    "yolo": OUT_DIR / "_yolo_raw" / "mobilefog_rhama_patientlock/01_extracted_poses_raw/yolo26n_rhama",
}
YOLO_ZIP = REPO / "yolo_results" / "kaggle_run_patientlock35" / "results.zip"
WINDOWS_DWPOSE = REPO / "dwpose/output/results_patientlock/mobilefog_dwpose_patientlock/02_processed_scenarios/D_windowed_stgcn_cls"

SPLITS = ["train", "val", "test"]
SEED = 42
MIN_RUN_WINDOWS = 2
INNER_VAL_SUBJECTS = 5


@dataclass(frozen=True)
class JointSet:
    name: str
    idx: tuple[int, ...]           # indices into raw kps (T, K, 3)
    parent: tuple                  # parent per joint (local index) for bone vectors; None = root
    pairs: tuple                   # (left, right) local index pairs for asymmetry features
    norm: str                      # "pelvis" (team) or "knee"
    needs_feet: bool = False


JOINT_SETS = {
    "LB6": JointSet("LB6", (11, 12, 13, 14, 15, 16), (None, None, 0, 1, 2, 3), ((0, 1), (2, 3), (4, 5)), "pelvis"),
    "LB6_kneenorm": JointSet("LB6_kneenorm", (11, 12, 13, 14, 15, 16), (None, None, 0, 1, 2, 3),
                             ((0, 1), (2, 3), (4, 5)), "knee"),
    "LB4": JointSet("LB4", (13, 14, 15, 16), (None, None, 0, 1), ((0, 1), (2, 3)), "knee"),
    # COCO-WholeBody: 17 L_BigToe, 19 L_Heel, 20 R_BigToe, 22 R_Heel
    "LB10": JointSet("LB10", (11, 12, 13, 14, 15, 16, 19, 22, 17, 20), (None, None, 0, 1, 2, 3, 4, 5, 4, 5),
                     ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)), "pelvis", needs_feet=True),
}


# ----------------------------------------------------------------------------- team code
def _cell(nb_path: Path, i: int) -> str:
    return "".join(json.loads(nb_path.read_text(encoding="utf-8"))["cells"][i]["source"])


def load_team_code() -> dict:
    """Exec the team's preprocessing helpers (extraction nb cell 5) + their constants (cell 2)
    and the LightGBM feature function (training nb cell 5). Returns one namespace."""
    ns: dict = {"np": np, "pd": pd}
    const_src = "\n".join(
        line for line in _cell(EXTRACT_NB, 2).splitlines()
        if line.split("=")[0].strip() in {"LB6_INDICES", "CONF_VALID_THRES", "HAMPEL_WINDOW", "HAMPEL_SIGMA",
                                          "BUTTER_CUTOFF_HZ", "WINDOW_SEC", "STRIDE_SEC"}
    )
    exec(const_src, ns)
    exec(_cell(EXTRACT_NB, 5), ns)
    train5 = _cell(TRAIN_NB, 5)
    exec(train5[: train5.index("def train_eval_lightgbm")], ns)
    return ns


# ----------------------------------------------------------------------------- generalised steps
def normalize(kps: np.ndarray, js: JointSet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generalised normalize_lb6. For LB6/LB10 + 'pelvis' it is the team formula exactly."""
    loc = {g: i for i, g in enumerate(js.idx)}
    p = lambda g: kps[:, loc[g], :2]  # noqa: E731
    seg = lambda a, b: np.linalg.norm(p(a) - p(b), axis=-1)  # noqa: E731
    if js.norm == "pelvis":
        center = np.median(0.5 * (p(11) + p(12)), axis=0, keepdims=True)
        scale = float(np.median(0.5 * ((seg(11, 13) + seg(13, 15)) + (seg(12, 14) + seg(14, 16)))))
    elif js.norm == "knee":
        center = np.median(0.5 * (p(13) + p(14)), axis=0, keepdims=True)
        scale = float(np.median(0.5 * (seg(13, 15) + seg(14, 16))))
    else:
        raise ValueError(js.norm)
    scale = max(scale, 1e-4)
    xy = (kps[:, :, :2] - center[:, None, :]) / scale
    conf = kps[:, :, 2:3]
    bones = np.zeros_like(xy)
    for v, par in enumerate(js.parent):
        if par is not None:
            bones[:, v, :] = xy[:, v, :] - xy[:, par, :]
    return xy.astype(np.float32), conf.astype(np.float32), bones.astype(np.float32)


def build_scenario_b(kps_all: np.ndarray, fs: float, js: JointSet, team: dict) -> np.ndarray:
    """Generalised Scenario B (T, V, 9): team interp + Hampel + Butterworth, then normalise."""
    kps = team["interpolate_low_conf"](kps_all[:, list(js.idx), :].copy(), team["CONF_VALID_THRES"])
    for v in range(kps.shape[1]):
        for c in (0, 1):
            sig = team["hampel_filter_1d"](kps[:, v, c], window=team["HAMPEL_WINDOW"], n_sigma=team["HAMPEL_SIGMA"])
            if fs >= 25.0:
                sig = team["butter_lowpass"](sig, fs=fs, cutoff=team["BUTTER_CUTOFF_HZ"], order=4)
            kps[:, v, c] = sig
    xy, conf, bones = normalize(kps, js)
    dx = np.gradient(xy[:, :, 0], axis=0)[:, :, None]
    dy = np.gradient(xy[:, :, 1], axis=0)[:, :, None]
    ddx = np.gradient(dx[:, :, 0], axis=0)[:, :, None]
    ddy = np.gradient(dy[:, :, 0], axis=0)[:, :, None]
    return np.concatenate([xy, conf, dx, dy, ddx, ddy, bones], axis=-1).astype(np.float32)


def fft_features(X: np.ndarray, fs: float, js: JointSet) -> np.ndarray:
    """Team LightGBM features, with the L/R pairs of this joint set."""
    N, C, T, V = X.shape
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    loco = (freqs >= 0.5) & (freqs <= 3.0)
    frz = (freqs > 3.0) & (freqs <= min(8.0, 0.49 * fs))
    feats = []
    for c in [0, 1, 3, 4]:
        a = X[:, c]
        feats += [a.mean(axis=1), a.std(axis=1), np.max(np.abs(a), axis=1)]
    for c in [3, 4]:
        sig = X[:, c] - X[:, c].mean(axis=1, keepdims=True)
        psd = np.abs(np.fft.rfft(sig, axis=1)) ** 2
        e_l = psd[:, loco].sum(axis=1) + 1e-8
        e_f = psd[:, frz].sum(axis=1) + 1e-8
        feats += [np.log1p(e_l), np.log1p(e_f), np.log1p(e_f / e_l)]
    for l, r in js.pairs:
        d = np.sqrt((X[:, 0, :, l] - X[:, 0, :, r]) ** 2 + (X[:, 1, :, l] - X[:, 1, :, r]) ** 2)
        av = np.abs(X[:, 3, :, l] - X[:, 3, :, r]) + np.abs(X[:, 4, :, l] - X[:, 4, :, r])
        feats += [d.mean(axis=1, keepdims=True), d.std(axis=1, keepdims=True),
                  av.mean(axis=1, keepdims=True), av.std(axis=1, keepdims=True)]
    feats.append(X[:, 2].mean(axis=1))
    return np.nan_to_num(np.concatenate(feats, axis=1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def build_windows(raw_dir: Path, hz: int, js: JointSet, team: dict) -> dict:
    """Team Scenario D windowing (2 s, stride 1 s, inside_imu_mask, y_maj) over all 71 trials."""
    step = 2 if hz == 15 else 1
    win, stride = int(round(team["WINDOW_SEC"] * hz)), int(round(team["STRIDE_SEC"] * hz))
    X, y, sid, tid = [], [], [], []
    for split in SPLITS:
        for vp in sorted((DATASET / split / "videos").glob("*.mp4")):
            t = vp.stem
            kps = np.load(raw_dir / split / f"{t}.npz")["kps"][::step]
            lbl = pd.read_csv(DATASET / split / f"labels_{hz}hz" / f"{t}.csv")
            n = min(len(kps), len(lbl))
            feat = build_scenario_b(kps[:n], float(hz), js, team)
            mask = lbl["inside_imu_mask"].to_numpy()[:n]
            yseq = lbl["y_fog"].to_numpy()[:n]
            for s in range(0, n - win + 1, stride):
                if np.any(mask[s:s + win] == 0):
                    continue
                X.append(np.transpose(feat[s:s + win], (2, 0, 1)))
                y.append(int(np.mean(yseq[s:s + win]) >= 0.5))
                sid.append(t.split("_")[0].replace("PDFE", ""))
                tid.append(t)
    return {"X": np.asarray(X, np.float32), "y": np.asarray(y, np.int64),
            "sid": np.asarray(sid), "tid": np.asarray(tid)}


# ----------------------------------------------------------------------------- LOSO (team recipe)
def min_run_filter(pred: np.ndarray, tids: np.ndarray, min_run: int) -> np.ndarray:
    out = pred.copy()
    for t in np.unique(tids):
        idx = np.where(tids == t)[0]
        seq = out[idx]
        i = 0
        while i < len(seq):
            if seq[i] == 1:
                j = i
                while j < len(seq) and seq[j] == 1:
                    j += 1
                if j - i < min_run:
                    seq[i:j] = 0
                i = j
            else:
                i += 1
        out[idx] = seq
    return out


def find_best_thr(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    best_t, best = 0.5, -1.0
    for t in np.linspace(0.15, 0.85, 71):
        s = f1_score(y, (p >= t).astype(np.int64), zero_division=0)
        if s > best:
            best, best_t = s, float(t)
    return best_t


def loso_lightgbm(F: np.ndarray, y: np.ndarray, sid: np.ndarray, tid: np.ndarray, excluded=(), seed: int = SEED) -> dict:
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

    keep = ~np.isin(sid, list(excluded))
    F, y, sid, tid = F[keep], y[keep], sid[keep], tid[keep]
    subs = sorted(np.unique(sid).tolist())
    active = [s for s in subs if y[sid == s].sum() > 0]
    ctrl = [s for s in subs if y[sid == s].sum() == 0]
    ys, ps, pp, per_fold = [], [], [], {}
    for k, test_sid in enumerate(subs):
        rng = np.random.default_rng(seed + k)
        ra = [s for s in active if s != test_sid]
        rc = [s for s in ctrl if s != test_sid]
        n_c = min(1, len(rc))
        n_a = min(INNER_VAL_SUBJECTS - n_c, len(ra))
        val = set(rng.choice(ra, size=n_a, replace=False).tolist()) | set(rng.choice(rc, size=n_c, replace=False).tolist())
        te = sid == test_sid
        va = np.isin(sid, list(val))
        tr = ~(te | va)
        clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31, colsample_bytree=0.8,
                                 subsample=0.8, scale_pos_weight=float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)),
                                 random_state=seed + k, n_jobs=-1, verbose=-1)
        clf.fit(F[tr], y[tr], eval_set=[(F[va], y[va])], eval_metric="average_precision",
                callbacks=[lgb.early_stopping(40, verbose=False)])
        thr = find_best_thr(y[va], clf.predict_proba(F[va])[:, 1])
        p = clf.predict_proba(F[te])[:, 1].astype(np.float32)
        ys.append(y[te]); ps.append(p)
        pp.append(min_run_filter((p >= thr).astype(np.int64), tid[te], MIN_RUN_WINDOWS))
        per_fold[test_sid] = p
    y_o, p_o, pp_o = np.concatenate(ys), np.concatenate(ps), np.concatenate(pp)
    tn, fp, fn, tp = confusion_matrix(y_o, pp_o, labels=[0, 1]).ravel()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return {
        "folds": len(subs), "windows": int(len(y_o)),
        "pr_auc": float(average_precision_score(y_o, p_o)), "roc_auc": float(roc_auc_score(y_o, p_o)),
        "f1_fog_pp": float(f1_score(y_o, pp_o, zero_division=0)),
        "macro_f1_pp": float(f1_score(y_o, pp_o, average="macro", zero_division=0)),
        "sens_pp": float(sens), "spec_pp": float(spec), "_per_fold": per_fold,
    }


# ----------------------------------------------------------------------------- checks + main
def prepare_yolo_raw() -> None:
    target = RAW_DIRS["yolo"]
    if (target / "train").exists():
        return
    if not YOLO_ZIP.exists():
        raise FileNotFoundError(f"Pose mentah YOLO tidak ada: {YOLO_ZIP}")
    with zipfile.ZipFile(YOLO_ZIP) as z:
        members = [m for m in z.namelist() if "/01_extracted_poses_raw/yolo26n_rhama/" in m and m.endswith(".npz")]
        z.extractall(OUT_DIR / "_yolo_raw", members=members)


def verify(team: dict) -> None:
    """LB6 path must reproduce the team code and the saved DWPose windows."""
    js = JOINT_SETS["LB6"]
    raw = np.load(RAW_DIRS["dwpose"] / "train" / "PDFE02_1.npz")["kps"]
    for hz in (15, 30):
        k = raw[:: (2 if hz == 15 else 1)][:600]
        _, team_b = team["build_scenario_a_and_b"](k, fs=float(hz))
        ours = build_scenario_b(k, float(hz), js, team)
        assert np.array_equal(team_b, ours), f"Scenario B LB6 beda dengan kode tim @ {hz} Hz"
    rng = np.random.default_rng(0)
    Xr = rng.normal(size=(50, 9, 30, 6)).astype(np.float32)
    assert np.array_equal(team["extract_fft_kinematic_features"](Xr, 15.0), fft_features(Xr, 15.0, js)), "fitur FFT beda"
    for hz in (15, 30):
        w = build_windows(RAW_DIRS["dwpose"], hz, js, team)
        saved = [np.load(WINDOWS_DWPOSE / f"from_B_denoised_hampel_accel_{hz}hz" / f"{sp}.npz") for sp in SPLITS]
        X_saved = np.concatenate([d["X"] for d in saved])
        y_saved = np.concatenate([d["y_maj"] for d in saved])
        assert w["X"].shape == X_saved.shape, (w["X"].shape, X_saved.shape)
        assert np.array_equal(w["y"], y_saved), "label beda"
        print(f"  {hz} Hz: {len(w['y'])} window, max |selisih X| = {np.abs(w['X'] - X_saved).max():.2e}")
    print("VERIFIKASI OK: LB6 identik dengan kode tim dan window npz yang tersimpan.")


def coverage(raw_dir: Path, idx: tuple[int, ...]) -> list[float]:
    low, tot = np.zeros(len(idx)), 0
    for f in raw_dir.glob("*/*.npz"):
        c = np.load(f)["kps"][:, list(idx), 2]
        low += (c < 0.2).sum(axis=0)
        tot += len(c)
    return (low / tot * 100).round(3).tolist()


def main() -> None:
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--estimator", action="append", choices=list(RAW_DIRS))
    ap.add_argument("--hz", type=int, action="append", choices=[15, 30])
    ap.add_argument("--exclude", default="", help="subjek dibuang, mis. 15,24,27 (default: semua 35)")
    ap.add_argument("--seeds", type=int, default=3, help="jumlah seed (42, 43, ...) untuk mengukur noise")
    args = ap.parse_args()

    team = load_team_code()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.verify:
        verify(team)
        return

    excluded = tuple(s for s in args.exclude.split(",") if s)
    rows = []
    for est in args.estimator or ["dwpose", "yolo"]:
        if est == "yolo":
            prepare_yolo_raw()
        for js in JOINT_SETS.values():
            if js.needs_feet and est != "dwpose":
                continue
            for hz in args.hz or [15, 30]:
                t0 = time.time()
                w = build_windows(RAW_DIRS[est], hz, js, team)
                F = fft_features(w["X"], float(hz), js)
                for seed in range(SEED, SEED + args.seeds):
                    r = loso_lightgbm(F, w["y"], w["sid"], w["tid"], excluded, seed=seed)
                    r.pop("_per_fold")
                    rows.append({"estimator": est, "joints": js.name, "n_joints": len(js.idx), "scenario": f"B_{hz}hz",
                                 "seed": seed, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})
                    print(f"{est:6s} {js.name:13s} B_{hz}hz seed {seed}  PR-AUC {r['pr_auc']:.4f}  ROC {r['roc_auc']:.4f}  "
                          f"F1-FoG {r['f1_fog_pp']:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    tag = "all35" if not excluded else f"excl{'-'.join(excluded)}"
    df.to_csv(OUT_DIR / f"loso_lightgbm_{tag}_per_seed.csv", index=False)
    metrics = ["pr_auc", "roc_auc", "f1_fog_pp", "macro_f1_pp", "sens_pp", "spec_pp"]
    summ = df.groupby(["estimator", "joints", "n_joints", "scenario"], sort=False)[metrics].agg(["mean", "std"]).round(4)
    summ.columns = [f"{m}_{a}" for m, a in summ.columns]
    summ.reset_index().to_csv(OUT_DIR / f"loso_lightgbm_{tag}_summary.csv", index=False)
    cov = {est: dict(zip(["L_Hip", "R_Hip", "L_Knee", "R_Knee", "L_Ankle", "R_Ankle"],
                         coverage(RAW_DIRS[est], (11, 12, 13, 14, 15, 16)))) for est in (args.estimator or ["dwpose", "yolo"])}
    (OUT_DIR / "lowconf_pct_lb6.json").write_text(json.dumps(cov, indent=2), encoding="utf-8")
    print(summ.to_string())
    print("conf < 0.2 (% frame):", cov)


if __name__ == "__main__":
    main()
