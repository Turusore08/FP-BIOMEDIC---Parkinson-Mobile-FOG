"""Unified LOSO training & evaluation pipeline for local, Kaggle/Colab, and Modal."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KIT_ROOT = Path(__file__).resolve().parents[1]
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

from src.artifacts import ExperimentStore, atomic_save_npz, commit_volume
from src.data_loader import TRACK_IDS, load_track_dataset, load_trial_dataset
from src.metrics import compute_frame_episode_metrics, evaluate_oof_dataframe
from src.models_tabular import TABULAR_MODELS, train_tabular_loso

MULTIROCKET_MODELS = ("multirocket",)
TORCH_MODELS = ("causal_tcn", "light_stgcn", "causal_conv_gru")
FULL_TRIAL_MODELS = (
    "mstcn_causal",
    "mstcn_acausal",
    "msgcn_causal",
    "msgcn_acausal",
    "mamba_causal",
    "mamba_bi",
)
ALL_MODELS = TABULAR_MODELS + MULTIROCKET_MODELS + TORCH_MODELS + FULL_TRIAL_MODELS


def _parse_folds(folds_arg: str, all_subjects: list[int]) -> list[int]:
    if not folds_arg or folds_arg.strip().lower() == "all":
        return list(all_subjects)
    chosen = [int(x.strip()) for x in folds_arg.split(",") if x.strip()]
    unknown = [sid for sid in chosen if sid not in all_subjects]
    if unknown:
        raise ValueError(f"Requested folds {unknown} not present in cohort subjects {all_subjects}")
    return chosen


def _collect_oof_frame_probs(store: ExperimentStore, all_subjects: list[int]) -> dict[str, np.ndarray]:
    frame_probs: dict[str, np.ndarray] = {}
    for sid in all_subjects:
        fpath = store.fold_dir(sid) / "test_frame_preds.npz"
        if not fpath.is_file():
            continue
        with np.load(fpath, allow_pickle=False) as z:
            for key in z.files:
                if key.startswith("prob__"):
                    frame_probs[key[len("prob__") :]] = z[key].astype(np.float32)
    return frame_probs


def _collect_oof_dataframe(store: ExperimentStore, all_subjects: list[int]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for sid in all_subjects:
        if not store.is_fold_done(sid):
            continue
        with np.load(store.test_preds_path(sid), allow_pickle=False) as z:
            thr = float(z["chosen_threshold"]) if "chosen_threshold" in z else 0.5
            frames.append(
                pd.DataFrame(
                    {
                        "subject_id": z["subject_id"].astype(np.int32),
                        "trial_name": [str(x) for x in z["trial_name"]],
                        "in_clean68": z["in_clean68"].astype(bool),
                        "win_start": z["win_start"].astype(np.int32),
                        "win_end": z["win_end"].astype(np.int32),
                        "usable_flag": z["usable_flag"].astype(bool),
                        "y_true": z["y_true"].astype(np.int8),
                        "y_prob": z["probs"].astype(np.float32),
                        "y_pred": z["preds"].astype(np.int8),
                        "chosen_threshold": np.full(len(z["probs"]), thr, dtype=np.float32),
                    }
                )
            )
    if not frames:
        raise RuntimeError("No completed fold predictions found to aggregate")
    return pd.concat(frames, ignore_index=True)


def run_experiment(
    *,
    exp_id: str,
    track: str,
    input_variant: str,
    cohort: str,
    model: str,
    data_dir: str | Path,
    runs_root: str | Path,
    patch_id: str | None = None,
    parent_exp_id: str | None = "p000_setup_modal_env",
    stage: str = "stage1",
    objective: str | None = None,
    changes: list[str] | None = None,
    seed: int = 42,
    resume: bool = True,
    folds_arg: str = "all",
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    commit_every_epochs: int = 5,
    device: str = "auto",
    sync_registry: bool = True,
    modal_vol: Any | None = None,
) -> dict[str, Any]:
    """Run LOSO training, aggregate 3-level metrics, and persist full resume/YAML artifacts."""
    if model not in ALL_MODELS:
        raise ValueError(f"Unsupported model={model!r}; expected one of {ALL_MODELS}")

    t_start = time.monotonic()
    data_path = Path(data_dir)
    manifest_file = data_path / "dataset_manifest.json"
    manifest_sha = hashlib.sha256(manifest_file.read_bytes()).hexdigest() if manifest_file.is_file() else None

    is_fulltrial = model in FULL_TRIAL_MODELS
    is_tabular = model in TABULAR_MODELS
    is_multirocket = model in MULTIROCKET_MODELS
    is_cpu = is_tabular or is_multirocket

    dataset = (
        load_trial_dataset(data_path, track_id=track, input_variant=input_variant, cohort=cohort)
        if is_fulltrial
        else load_track_dataset(data_path, track_id=track, input_variant=input_variant, cohort=cohort)
    )
    all_subjects = sorted({int(x) for x in dataset.subject_id.tolist()})
    target_folds = _parse_folds(folds_arg, all_subjects)

    store = ExperimentStore(runs_root, exp_id, sync_registry=sync_registry)
    effective_patch = patch_id or f"{exp_id}.0"
    effective_obj = objective or (
        f"LOSO benchmark on track={track}, input={input_variant}, cohort={cohort}, model={model}."
    )
    hardware = "cpu" if is_cpu else ("cuda" if device == "cuda" else device)

    if is_tabular:
        hparams: dict[str, Any] = {"model": model}
    elif is_multirocket:
        hparams = {"model": model, "type": "numba_multirocket_ridge"}
    else:
        hparams = {
            "model": model,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
        }

    store.save_config(
        {
            "patch_id": effective_patch,
            "parent_exp_id": parent_exp_id,
            "stage": stage,
            "track": track,
            "input_variant": input_variant,
            "cohort": cohort,
            "model": model,
            "seed": seed,
            "resume": resume,
            "folds_requested": folds_arg,
            "target_folds": target_folds,
            "total_subjects": len(all_subjects),
            "dataset_manifest_sha256": manifest_sha,
            "window_spec": {"fps": 30, "window_frames": 60, "stride_frames": 30, "zero_fill": False},
            "hyperparameters": hparams,
        }
    )
    store.init_experiment_yaml(
        patch_id=effective_patch,
        stage=stage,
        objective=effective_obj,
        parent_exp_id=parent_exp_id,
        changes_from_parent=changes or [f"track={track}, input={input_variant}, cohort={cohort}, model={model}"],
        dataset={
            "track": track,
            "input_variant": input_variant,
            "cohort": cohort,
            "n_windows": int(len(dataset.y)),
            "n_pos_windows": int((dataset.y == 1).sum()),
            "n_subjects": len(all_subjects),
            "dataset_manifest_sha256": manifest_sha,
        },
        model={"family": model, "hardware": hardware, "seed": seed, "epochs": None if is_cpu else epochs},
        total_folds=len(all_subjects),
    )
    store.append_patch_entry(
        patch_id=effective_patch,
        parent_patch=None,
        summary=effective_obj,
        reason="Recorded training execution config.",
        changes=changes or [f"Run {model} on {track} ({input_variant}, {cohort}) folds={folds_arg}"],
        extra={"epochs": None if is_cpu else epochs, "resume": resume},
    )

    if is_tabular:
        completed_now, resumed_count = train_tabular_loso(
            dataset,
            store,
            model_name=model,
            folds=target_folds,
            all_subjects=all_subjects,
            seed=seed,
            resume=resume,
            modal_vol=modal_vol,
        )
    elif is_multirocket:
        from src.models_multirocket import train_multirocket_loso

        completed_now, resumed_count = train_multirocket_loso(
            dataset,
            store,
            model_name=model,
            folds=target_folds,
            all_subjects=all_subjects,
            seed=seed,
            resume=resume,
            modal_vol=modal_vol,
        )
    elif is_fulltrial:
        from src.models_fulltrial import train_fulltrial_loso

        completed_now, resumed_count = train_fulltrial_loso(
            dataset,
            store,
            model_name=model,
            folds=target_folds,
            all_subjects=all_subjects,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            commit_every_epochs=commit_every_epochs,
            device_pref=device,
            resume=resume,
            modal_vol=modal_vol,
        )
    else:
        from src.models_torch import train_torch_loso

        completed_now, resumed_count = train_torch_loso(
            dataset,
            store,
            model_name=model,
            folds=target_folds,
            all_subjects=all_subjects,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            commit_every_epochs=commit_every_epochs,
            device_pref=device,
            resume=resume,
            modal_vol=modal_vol,
        )

    oof_df = _collect_oof_dataframe(store, all_subjects)
    summary_dict, summary_rows, per_fold_rows = evaluate_oof_dataframe(
        oof_df, dataset.trials_meta, n_bootstrap=1000, seed=seed
    )
    summary_dict["exp_id"] = exp_id
    summary_dict["track"] = track
    summary_dict["input_variant"] = input_variant
    summary_dict["cohort_trained"] = cohort
    summary_dict["model"] = model
    summary_dict["completed_folds"] = sum(1 for sid in all_subjects if store.is_fold_done(sid))
    summary_dict["total_folds"] = len(all_subjects)

    native_ep: dict[str, Any] | None = None
    if is_fulltrial:
        frame_probs_by_trial = _collect_oof_frame_probs(store, all_subjects)
        if frame_probs_by_trial:
            atomic_save_npz(store.exp_dir / "oof_frame_predictions.npz", compressed=True, **frame_probs_by_trial)
            clean_df = oof_df[oof_df["in_clean68"]].copy() if ("in_clean68" in oof_df and cohort != "clean68") else oof_df
            native_ep = compute_frame_episode_metrics(frame_probs_by_trial, clean_df, dataset.trials_meta)
            if "clean68" in summary_dict["cohorts"]:
                summary_dict["cohorts"]["clean68"]["native_frame_episode_level"] = native_ep

    store.save_aggregated_outputs(
        oof_df=oof_df,
        per_fold_rows=per_fold_rows,
        summary_dict=summary_dict,
        summary_rows=summary_rows,
    )

    elapsed_call = time.monotonic() - t_start
    elapsed_folds = sum(float((store.load_fold_metrics(s) or {}).get("elapsed_sec", 0.0)) for s in all_subjects)
    elapsed_total = max(elapsed_call, elapsed_folds)
    done_total = summary_dict["completed_folds"]
    final_status = "completed" if done_total == len(all_subjects) else "partial"

    headline: dict[str, Any] = {}
    for cname, cdata in summary_dict["cohorts"].items():
        headline[f"{cname}_window_pr_auc"] = cdata["window_oof"]["pr_auc"]
        headline[f"{cname}_window_roc_auc"] = cdata["window_oof"]["roc_auc"]
        headline[f"{cname}_window_f1"] = cdata["window_oof"]["f1"]
        headline[f"{cname}_patient_pr_auc_mean"] = cdata["patient_level"]["pr_auc"]["mean"]
        headline[f"{cname}_episode_f1"] = cdata["episode_level"]["event_f1"]
    if native_ep is not None:
        headline["clean68_native_episode_f1"] = native_ep["event_f1"]
        headline["clean68_native_fa_per_hour"] = native_ep["fa_per_hour"]

    store.update_run_status(
        {
            "status": final_status,
            "completed_folds": done_total,
            "total_folds": len(all_subjects),
            "completed_this_call": completed_now,
            "resumed_count": resumed_count,
            "elapsed_sec": round(elapsed_total, 3),
        }
    )
    store.update_experiment_progress(
        status=final_status,
        completed_folds=done_total,
        total_folds=len(all_subjects),
        resumed_count=resumed_count,
        elapsed_sec=elapsed_total,
        metrics_headline=headline,
        note=f"Evaluated {done_total}/{len(all_subjects)} folds in {elapsed_total:.1f}s.",
    )
    commit_volume(modal_vol)

    return {
        "exp_id": exp_id,
        "status": final_status,
        "completed_folds": done_total,
        "total_folds": len(all_subjects),
        "completed_this_call": completed_now,
        "resumed_count": resumed_count,
        "elapsed_sec": round(elapsed_total, 3),
        "runs_dir": str(store.exp_dir),
        "headline": headline,
    }


def _build_parser() -> argparse.ArgumentParser:
    default_data = KIT_ROOT / "resources" / "data_bundle"
    default_runs = KIT_ROOT / "runs"
    p = argparse.ArgumentParser(description="MobileFoG LOSO training pipeline")
    p.add_argument("--exp-id", required=True)
    p.add_argument("--track", required=True, choices=TRACK_IDS)
    p.add_argument("--input-variant", default="clean_causal", choices=("raw_mask", "clean_causal"))
    p.add_argument("--cohort", default="clean68", choices=("clean68", "full71"))
    p.add_argument("--model", required=True, choices=ALL_MODELS)
    p.add_argument("--data-dir", type=Path, default=default_data)
    p.add_argument("--runs-root", type=Path, default=default_runs)
    p.add_argument("--patch-id", default=None)
    p.add_argument("--parent-exp-id", default="p000_setup_modal_env")
    p.add_argument("--stage", default="stage1")
    p.add_argument("--objective", default=None)
    p.add_argument("--changes", action="append", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", default="all", help="'all' or comma-separated subject IDs e.g. '1,6'")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--commit-every-epochs", type=int, default=5)
    p.add_argument("--device", default="auto")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    result = run_experiment(
        exp_id=args.exp_id,
        track=args.track,
        input_variant=args.input_variant,
        cohort=args.cohort,
        model=args.model,
        data_dir=args.data_dir,
        runs_root=args.runs_root,
        patch_id=args.patch_id,
        parent_exp_id=args.parent_exp_id,
        stage=args.stage,
        objective=args.objective,
        changes=args.changes,
        seed=args.seed,
        resume=not args.no_resume,
        folds_arg=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        commit_every_epochs=args.commit_every_epochs,
        device=args.device,
    )
    print("PIPELINE_DONE " + json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
