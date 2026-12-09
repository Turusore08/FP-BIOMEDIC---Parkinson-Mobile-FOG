"""Strict subject-LOSO runner for corrected Stage 3 feature ablations.

``clean_causal`` is an offline cleaned input and is not causal as evaluated here.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import models_tabular
from .corrections import apply_correction
from .artifacts import ExperimentStore, atomic_write_json, commit_volume
from .data_loader import (
    STRIDE_FRAMES,
    TRACK_IDS,
    WINDOW_FRAMES,
    WindowedPoseDataset,
    _load_raw_bundle,
    split_inner_subjects,
)
from .features import extract_tabular_features
from .metrics import compute_window_metrics, evaluate_oof_dataframe, select_best_threshold

ABLATION_SETS = ("Q_only", "B0", "FE1", "FE2", "FE3", "FE4", "FE5", "FE6")
SUPPORTED_MODELS = ("logreg", "catboost", "xgboost")


def _feature_selections(spec: str | Iterable[str]) -> list[tuple[str, tuple[str, ...]]]:
    """Resolve aliases and FE combinations to stable, separately named runs."""
    feats = tuple(f"FE{i}" for i in range(1, 7))

    def one(value: str) -> tuple[str, tuple[str, ...]]:
        token = value.strip()
        low = token.lower()
        if low == "q_only":
            return "Q_only", ()
        if low == "b0":
            return "B0", ()
        parts = [p.strip().upper() for p in token.split("+") if p.strip()]
        unknown = set(parts) - {"B0", *feats}
        if not parts or unknown:
            raise ValueError(f"Invalid Stage3 feature selection {value!r}")
        selected = tuple(f for f in feats if f in parts)
        if not selected:
            return "B0", ()
        return "+".join(("B0", *selected)), selected

    if isinstance(spec, str):
        mode = spec.strip().lower()
        if mode == "all":
            raw = ["Q_only", "B0", *(f"FE{i}" for i in range(1, 7))]
        elif mode == "waterfall":
            raw = ["+".join(("B0", *feats[:i])) for i in range(1, 7)]
        elif mode in ("loo", "leave_one_out"):
            raw = ["+".join(("B0", *feats))]
            raw.extend("+".join(("B0", *(f for f in feats if f != omitted))) for omitted in feats)
        else:
            raw = [spec]
    else:
        raw = list(spec)
    resolved = [one(item) for item in raw]
    unique: dict[str, tuple[str, tuple[str, ...]]] = {}
    for item in resolved:
        unique[item[0]] = item
    if not unique:
        raise ValueError("feature_blocks must select at least one Stage3 design")
    return list(unique.values())


def _validate_alignment(dataset: WindowedPoseDataset) -> None:
    n = len(dataset.y)
    vectors = (dataset.fog_frac, dataset.subject_id, dataset.trial_idx, dataset.trial_name,
               dataset.in_clean68, dataset.win_start, dataset.win_end, dataset.usable_flag)
    if any(len(v) != n for v in vectors):
        raise ValueError("Window metadata vectors are not aligned")
    if dataset.xy.shape[:2] != (n, WINDOW_FRAMES) or dataset.valid_mask.shape[:2] != (n, WINDOW_FRAMES):
        raise ValueError("Window frame arrays are not aligned")
    if dataset.xy.shape[2] != len(dataset.joint_names) or dataset.valid_mask.shape[2] != len(dataset.joint_names):
        raise ValueError("Window joints are not aligned with joint_names")
    if np.any(dataset.win_end - dataset.win_start != WINDOW_FRAMES):
        raise ValueError("Unexpected window bounds")
    if np.any(np.isfinite(dataset.xy[~dataset.valid_mask])):
        raise ValueError("Invalid pose coordinates must remain NaN")


def _corrected_windows(
    data_dir: str | Path, track: str, correction: str, *, input_variant: str, cohort: str,
    fps: float,
) -> tuple[WindowedPoseDataset, np.ndarray]:
    joint_names, trials, trials_meta = _load_raw_bundle(data_dir, track, input_variant, cohort)
    bbox_by_trial = {}
    with np.load(Path(data_dir) / "shared_trials.npz", allow_pickle=False) as shared:
        offsets = shared["trial_offsets"]
        for ix, name in enumerate(shared["trial_names"]):
            bbox = shared["bbox_xyxy_px"][int(offsets[ix]):int(offsets[ix + 1])]
            detected = shared["bbox_detected"][int(offsets[ix]):int(offsets[ix + 1])].astype(bool)
            bbox = bbox.copy()
            bbox[~detected] = np.nan
            bbox_by_trial[str(name)] = (bbox, detected, float(shared["scale_px"][ix]))
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in (
        "xy", "valid", "imputed", "conf", "y", "frac", "subject", "trial_idx", "name",
        "clean", "start", "end", "usable", "transition")}
    bbox_windows: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for tr in trials:
        b, detected, scale_px = bbox_by_trial[tr["trial_name"]]
        if "C2" in correction.split("+"):
            confidence, imputed = tr["conf"].copy(), tr["imputed_mask"].copy()
            side_metadata = (confidence, imputed)
        else:
            confidence, imputed, side_metadata = tr["conf"], tr["imputed_mask"], ()
        xy_out, valid_out, transition = apply_correction(
            tr["xy"], tr["valid_mask"], joint_names, correction, bbox=b,
            bbox_detected=detected, scale_px=scale_px, fps=float(tr["fps"] or fps), metadata=side_metadata,
        )
        xy_out = np.asarray(xy_out, dtype=np.float32)
        valid_out = np.asarray(valid_out, dtype=bool)
        transition = np.asarray(transition, dtype=bool)
        n = len(tr["starts"])
        starts = np.asarray(tr["starts"], dtype=np.int32)
        if xy_out.shape != tr["xy"].shape or valid_out.shape != tr["valid_mask"].shape:
            raise ValueError(f"Correction changed frame/joint alignment for {tr['trial_name']}")
        if transition.shape != (len(xy_out),):
            raise ValueError(f"Transition mask is not frame-aligned for {tr['trial_name']}")
        xy_out[~valid_out] = np.nan
        xy_win = np.moveaxis(sliding_window_view(xy_out, WINDOW_FRAMES, axis=0)[starts], -1, 1).copy()
        vm_win = np.moveaxis(sliding_window_view(valid_out, WINDOW_FRAMES, axis=0)[starts], -1, 1).copy()
        imp_win = np.moveaxis(sliding_window_view(imputed, WINDOW_FRAMES, axis=0)[starts], -1, 1).copy()
        conf_win = np.moveaxis(sliding_window_view(confidence, WINDOW_FRAMES, axis=0)[starts], -1, 1).copy()
        xy_win[~vm_win] = np.nan
        fog_frac = sliding_window_view(tr["y_fog"], WINDOW_FRAMES)[starts].mean(axis=1).astype(np.float32)
        chunks["xy"].append(xy_win)
        chunks["valid"].append(vm_win)
        chunks["imputed"].append(imp_win)
        chunks["conf"].append(conf_win)
        chunks["transition"].append(sliding_window_view(transition, WINDOW_FRAMES)[starts].copy())
        chunks["y"].append((fog_frac >= .5).astype(np.int8))
        chunks["frac"].append(fog_frac)
        chunks["subject"].append(np.full(n, tr["subject_id"], np.int32))
        chunks["trial_idx"].append(np.full(n, tr["trial_idx"], np.int32))
        chunks["name"].extend([tr["trial_name"]] * n)
        chunks["clean"].append(np.full(n, tr["in_clean68"], bool))
        chunks["start"].append(starts)
        chunks["end"].append(starts + WINDOW_FRAMES)
        chunks["usable"].append(tr["usable"])
        bbox_windows[tr["trial_name"]] = (
            starts.copy(), np.moveaxis(sliding_window_view(b, WINDOW_FRAMES, axis=0)[starts], -1, 1).copy()
        )
    if not chunks["y"]:
        raise ValueError("No IMU-covered windows in selected cohort")
    dataset = WindowedPoseDataset(
        track_id=track, input_variant=input_variant, cohort=cohort, joint_names=joint_names,
        xy=np.concatenate(chunks["xy"]), valid_mask=np.concatenate(chunks["valid"]),
        imputed_mask=np.concatenate(chunks["imputed"]), conf=np.concatenate(chunks["conf"]),
        y=np.concatenate(chunks["y"]), fog_frac=np.concatenate(chunks["frac"]),
        subject_id=np.concatenate(chunks["subject"]), trial_idx=np.concatenate(chunks["trial_idx"]),
        trial_name=np.asarray(chunks["name"]), in_clean68=np.concatenate(chunks["clean"]),
        win_start=np.concatenate(chunks["start"]), win_end=np.concatenate(chunks["end"]),
        usable_flag=np.concatenate(chunks["usable"]), trials_meta=trials_meta,
        transition_mask=np.concatenate(chunks["transition"]),
    )
    return dataset, _stack_bbox_windows(dataset, bbox_windows)


def _stack_bbox_windows(dataset: WindowedPoseDataset, bbox_by_trial: dict[str, tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    rows = []
    for name, start in zip(dataset.trial_name, dataset.win_start):
        starts, values = bbox_by_trial[str(name)]
        pos = int(np.searchsorted(starts, start))
        if pos == len(starts) or starts[pos] != start:
            raise ValueError(f"Bounding-box window alignment failed for {name} at {start}")
        rows.append(values[pos])
    return np.stack(rows)


def _feature_matrix(dataset: WindowedPoseDataset, bbox_windows: np.ndarray, fps: float, *, stage3: bool = True):
    base_x, base_names = extract_tabular_features(dataset)
    if stage3:
        from .features_stage3 import extract_stage3_features
        blocks, metadata = extract_stage3_features(dataset, bbox_windows=bbox_windows, fps=fps)
    else:
        blocks, metadata = {}, {}
    if len(base_x) != len(dataset.y):
        raise ValueError("Baseline feature rows do not match window labels")
    for key, value in blocks.items():
        if np.asarray(value).shape[0] != len(dataset.y):
            raise ValueError(f"Feature block {key!r} is not window-aligned")
    return base_x, list(base_names), blocks, metadata




def _build_design(dataset, base_x, base_names, blocks, metadata, selection, additions, train_mask):
    if selection == "Q_only":
        x = np.asarray(blocks["Q_only"])
        names = list(metadata["names"]["Q_only"])
        fit_state = None
    elif not additions:
        x, names, fit_state = base_x, base_names, None
    else:
        from .features_stage3 import fit_fe1, transform_fe1, transform_fe2, transform_fe3
        fit_state = fit_fe1(metadata, train_mask) if any(f in ("FE1", "FE2", "FE3") for f in additions) else None
        matrices = [base_x]
        names = list(base_names)
        for feature in additions:
            if feature == "FE1":
                block = transform_fe1(metadata, fit_state)
            elif feature == "FE2":
                block = transform_fe2(metadata, fit_state)
            elif feature == "FE3":
                if not metadata["names"]["FE3"]:
                    raise ValueError("FE3 requires an eight-joint LB8 track")
                block = transform_fe3(metadata, fit_state)
            else:
                block = np.asarray(blocks[feature])
            block_names = list(metadata["names"][feature])
            if block.ndim != 2 or block.shape != (len(dataset.y), len(block_names)):
                raise ValueError(f"Feature block {feature} has invalid row/name alignment")
            matrices.append(block)
            names.extend(block_names)
        x = np.concatenate(matrices, axis=1)
    if x.ndim != 2 or x.shape[0] != len(dataset.y) or x.shape[1] != len(names):
        raise ValueError(f"Feature selection {selection} has invalid row/name alignment")
    return x, names, fit_state

def _fit_model(model_name, xtr, ytr, xva, yva, seed, feature_names, device):
    if model_name == "logreg":
        return models_tabular._fit_logreg(xtr, ytr, xva, yva, seed)
    pos, neg = int((ytr == 1).sum()), int((ytr == 0).sum())
    scale_pos = min(float(neg / max(1, pos)), 10.0)
    if model_name == "catboost":
        from catboost import CatBoostClassifier
        options = dict(iterations=600, learning_rate=0.04, depth=6, eval_metric="PRAUC",
                       scale_pos_weight=scale_pos, random_seed=seed, thread_count=4, verbose=False)
        if device == "cuda":
            options.update(task_type="GPU", devices="0")
        clf = CatBoostClassifier(**options)
        clf.fit(xtr, ytr, eval_set=(xva, yva), early_stopping_rounds=40, verbose=False)
        curve = clf.get_evals_result().get("validation", {}).get("PRAUC") or []
        history = [{"iteration": i + 1, "val_prauc": float(v)} for i, v in enumerate(curve)]
        from sklearn.metrics import average_precision_score
        score = float(average_precision_score(yva, clf.predict_proba(xva)[:, 1])) if len(np.unique(yva)) == 2 else 0.0
        prep = {"type": "native_nan_passthrough", "feature_names": feature_names, "scale_pos_weight": scale_pos}
        return clf, prep, history, score
    import xgboost as xgb
    options = dict(n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.8,
                   colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=scale_pos,
                   eval_metric="aucpr", early_stopping_rounds=40, random_state=seed,
                   n_jobs=4, tree_method="hist")
    if device == "cuda":
        options["device"] = "cuda"
    clf = xgb.XGBClassifier(**options)
    clf.fit(xtr, ytr, eval_set=[(xva, yva)], verbose=False)
    curve = clf.evals_result().get("validation_0", {}).get("aucpr") or []
    history = [{"iteration": i + 1, "val_aucpr": float(v)} for i, v in enumerate(curve)]
    from sklearn.metrics import average_precision_score
    score = float(average_precision_score(yva, clf.predict_proba(xva)[:, 1])) if len(np.unique(yva)) == 2 else 0.0
    prep = {"type": "native_nan_passthrough", "feature_names": feature_names, "scale_pos_weight": scale_pos}
    return clf, prep, history, score



def _exp_id(track, correction, model, selection):
    raw = f"s3_{track}_{correction}_{model}_{selection}"
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw)
    return safe[:120]


def _hash_input(data_dir: str | Path, track: str) -> dict[str, str]:
    paths = [Path(data_dir) / "shared_trials.npz", Path(data_dir) / "tracks" / f"{track}.npz"]
    result = {}
    for path in paths:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for part in iter(lambda: f.read(1024 * 1024), b""):
                h.update(part)
        result[path.name] = h.hexdigest()
    return result


def run_stage3(
    data_dir: str | Path, runs_root: str | Path, *, track: str, correction: str,
    feature_blocks: str | Iterable[str], model: str, seed: int = 42,
    modal_vol: Any | None = None, input_variant: str | None = None, cohort: str = "clean68",
    exp_id: str | None = None, resume: bool = True, folds: Iterable[int] | None = None,
    fps: float = 30.0, n_bootstrap: int = 1000, device: str = "cpu",
) -> dict[str, Any]:
    """Run strict LOSO ablations; fold-fitted FE1/FE2/FE3 state uses inner-train subjects only."""
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    if input_variant is None:
        input_variant = "raw_mask" if correction == "C0_raw" else "clean_causal"
    if input_variant not in ("raw_mask", "clean_causal"):
        raise ValueError("input_variant must be 'raw_mask' or 'clean_causal'")
    if track not in TRACK_IDS:
        raise ValueError(f"Unknown track={track!r}; expected {TRACK_IDS}")
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported Stage3 model {model!r}; expected {SUPPORTED_MODELS}")
    selections = _feature_selections(feature_blocks)
    dataset, bbox_windows = _corrected_windows(data_dir, track, correction, input_variant=input_variant, cohort=cohort, fps=fps)
    all_subjects = sorted(int(x) for x in np.unique(dataset.subject_id))
    if len(all_subjects) != (33 if cohort == "clean68" else 35):
        raise ValueError(f"Expected {33 if cohort == 'clean68' else 35} LOSO subjects for {cohort}, got {len(all_subjects)}")
    run_folds = all_subjects if folds is None else [int(x) for x in folds]
    if not run_folds:
        raise ValueError("At least one LOSO fold is required")
    if len(set(run_folds)) != len(run_folds) or not set(run_folds).issubset(all_subjects):
        raise ValueError("Requested folds must be unique subjects in the selected cohort")
    needs_stage3 = any(selection != "B0" for selection, _ in selections)
    base_x, base_names, blocks, metadata = _feature_matrix(dataset, bbox_windows, fps, stage3=needs_stage3)
    if any("FE3" in additions for _, additions in selections) and not metadata["names"]["FE3"]:
        raise ValueError("Requested FE3 ablation, but FE3 is available only for an eight-joint LB8 track")
    y_by_subject = {sid: int(np.any(dataset.y[dataset.subject_id == sid] == 1)) for sid in all_subjects}
    outputs: dict[str, Any] = {}
    for selection, additions in selections:
        run_id = exp_id if len(selections) == 1 and exp_id else _exp_id(track, correction, model, selection)
        if len(selections) > 1 and exp_id:
            run_id = f"{exp_id}_{selection}"
        store = ExperimentStore(runs_root, run_id, sync_registry=False)
        config = {
            "stage": "stage3_ablation", "track": track, "correction": correction,
            "input_variant": input_variant, "cohort": cohort, "feature_selection": selection,
            "model": model, "device": device, "seed": seed, "fps": fps, "window_frames": WINDOW_FRAMES,
            "data_sha256": _hash_input(data_dir, track),
            "provenance": {
                "strict_outer_loso": True,
                "fe1_fe3_fit_scope": "inner_train subjects within each held-out fold",
                "feature_selection_status": "Exploratory ablation comparison; selecting the best feature set using these OOF results is not an unbiased final estimate.",
                "c2_transition_handling": "Transition frames retain positions; differences touching them are excluded from velocity and derivative features.",
                "clean_causal_note": "clean_causal input is offline/acausal; not a causal evaluation",
                "postprocess_note": "No postprocess evaluator is called. Its cross-fitted OOF results are not strict nested LOSO and are not described as leakage-free.",
            },
        }
        store.save_config(config)
        store.init_experiment_yaml(
            patch_id="stage3_ablation", stage="Stage3",
            objective="Compare corrected pose and feature ablations under subject-wise LOSO.",
            dataset={"track": track, "cohort": cohort, "input_variant": input_variant},
            model={"name": model, "feature_selection": selection}, total_folds=len(all_subjects),
            notes=["Strict outer subject LOSO; no held-out subject used for model selection."],
        )
        oof_rows: list[dict[str, Any]] = []
        fold_rows: list[dict[str, Any]] = []
        resumed = 0
        completed = 0
        for idx, test_sid in enumerate(run_folds, 1):
            if resume and store.is_fold_done(test_sid):
                resumed += 1
                pred = np.load(store.test_preds_path(test_sid), allow_pickle=False)
                # Fold OOF records are recoverable from the saved aligned prediction bundle.
                for j in range(len(pred["probs"])):
                    oof_rows.append(_oof_row(pred, j, selection, model, test_sid))
                fold = store.load_fold_metrics(test_sid) or {}
                fold_rows.append({"subject_id": test_sid, **fold})
                continue
            t0 = time.monotonic()
            inner_train, inner_val = split_inner_subjects(all_subjects, y_by_subject, test_subject_id=test_sid, seed=seed, val_fraction=.20)
            if set(inner_train) & set(inner_val) or test_sid in inner_train or test_sid in inner_val:
                raise ValueError("LOSO inner split overlaps the held-out subject or itself")
            tr_mask = np.isin(dataset.subject_id, inner_train)
            va_mask = np.isin(dataset.subject_id, inner_val)
            te_mask = dataset.subject_id == test_sid
            if not tr_mask.any() or not va_mask.any() or not te_mask.any():
                raise ValueError(f"Empty train/validation/test partition for subject {test_sid}")
            x, feature_names, fe1_fit_state = _build_design(
                dataset, base_x, base_names, blocks, metadata, selection, additions, tr_mask
            )
            xtr, ytr = x[tr_mask], dataset.y[tr_mask]
            xva, yva = x[va_mask], dataset.y[va_mask]
            xte, yte = x[te_mask], dataset.y[te_mask]
            clf, prep, history, val_score = _fit_model(model, xtr, ytr, xva, yva, seed, feature_names, device)
            val_prob = models_tabular._predict_probs(model, clf, prep, xva)
            threshold = select_best_threshold(yva, val_prob)
            probs = models_tabular._predict_probs(model, clf, prep, xte)
            preds = (probs >= threshold).astype(np.int8)
            test_window_metrics = compute_window_metrics(yte, probs, preds)
            fold_metrics = {
                "model": model, "device": device, "feature_selection": selection,
                "fe1_fit_state": fe1_fit_state,
                "inner_val_pr_auc": float(val_score), "chosen_threshold": float(threshold),
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "n_inner_train_windows": int(tr_mask.sum()), "n_inner_val_windows": int(va_mask.sum()),
                "n_test_windows": int(te_mask.sum()), "n_test_pos": int((yte == 1).sum()),
                "test_roc_auc": test_window_metrics["roc_auc"], "test_pr_auc": test_window_metrics["pr_auc"],
                "test_f1": test_window_metrics["f1"], "test_specificity": test_window_metrics["specificity"],
            }
            test_preds = {
                "probs": probs, "preds": preds, "y_true": yte.astype(np.int8),
                "subject_id": dataset.subject_id[te_mask], "trial_idx": dataset.trial_idx[te_mask],
                "trial_name": dataset.trial_name[te_mask], "in_clean68": dataset.in_clean68[te_mask],
                "win_start": dataset.win_start[te_mask], "win_end": dataset.win_end[te_mask],
                "usable_flag": dataset.usable_flag[te_mask], "chosen_threshold": np.float32(threshold),
            }
            store.finalize_fold(test_sid, fold_metrics=fold_metrics, test_preds=test_preds,
                                val_preds={"probs": val_prob, "y_true": yva, "subject_id": dataset.subject_id[va_mask]},
                                preprocess_state=prep, tabular_model=clf)
            if history:
                store.save_epoch_history(test_sid, history)
            for j in range(len(probs)):
                oof_rows.append(_oof_row(test_preds, j, selection, model, test_sid))
            fold_rows.append({"subject_id": test_sid, **fold_metrics})
            completed += 1
            done = sum(store.is_fold_done(s) for s in all_subjects)
            store.update_run_status({"status": "running", "completed_folds": done, "total_folds": len(all_subjects), "last_fold": test_sid})
            store.update_experiment_progress(status="running", completed_folds=done, total_folds=len(all_subjects), resumed_count=resumed)
            commit_volume(modal_vol)
            print(f"[{idx}/{len(run_folds)}] {run_id} fold={test_sid} done", flush=True)
        df = pd.DataFrame(oof_rows)
        if not df.empty:
            df = df.sort_values(["subject_id", "trial_idx", "win_start"], kind="stable").reset_index(drop=True)
            from .artifacts import atomic_write_csv
            if set(run_folds) == set(all_subjects):
                summary, summary_rows, per_subject = evaluate_oof_dataframe(
                    df, dataset.trials_meta, n_bootstrap=n_bootstrap, seed=seed
                )
                summary.update({
                    "exp_id": run_id, "track": track, "correction": correction,
                    "input_variant": input_variant, "cohort_trained": cohort, "model": model,
                    "device": device, "completed_folds": len(all_subjects), "total_folds": len(all_subjects),
                })
                store.save_aggregated_outputs(
                    oof_df=df, per_fold_rows=per_subject, summary_dict=summary, summary_rows=summary_rows
                )
                atomic_write_csv(store.exp_dir / "per_subject_metrics.csv", per_subject)
                store.update_experiment_progress(
                    status="completed", completed_folds=len(all_subjects), total_folds=len(all_subjects),
                    resumed_count=resumed, metrics_headline=summary_rows[0] if summary_rows else {},
                )
                store.update_run_status({"status": "completed", "completed_folds": len(all_subjects), "total_folds": len(all_subjects)})
            else:
                store.save_aggregated_outputs(oof_df=df)
            atomic_write_csv(store.exp_dir / "fold_model_metrics.csv", fold_rows)
        done_total = sum(store.is_fold_done(sid) for sid in all_subjects)
        if done_total < len(all_subjects):
            store.update_experiment_progress(
                status="partial", completed_folds=done_total, total_folds=len(all_subjects), resumed_count=resumed
            )
            store.update_run_status({"status": "partial", "completed_folds": done_total, "total_folds": len(all_subjects)})
        outputs[selection] = {"exp_id": run_id, "completed_now": completed, "resumed_skips": resumed, "oof_rows": len(oof_rows)}
    return outputs


def _oof_row(pred: Any, i: int, selection: str, model: str, fold: int) -> dict[str, Any]:
    return {
        "subject_id": int(pred["subject_id"][i]), "trial_idx": int(pred["trial_idx"][i]),
        "trial_name": str(pred["trial_name"][i]), "y_true": int(pred["y_true"][i]),
        "y_prob": float(pred["probs"][i]), "y_pred": int(pred["preds"][i]),
        "in_clean68": bool(pred["in_clean68"][i]), "win_start": int(pred["win_start"][i]),
        "win_end": int(pred["win_end"][i]), "usable_flag": bool(pred["usable_flag"][i]),
        "chosen_threshold": float(pred["chosen_threshold"]), "fold_subject_id": int(fold),
        "feature_selection": selection, "model": model,
    }
