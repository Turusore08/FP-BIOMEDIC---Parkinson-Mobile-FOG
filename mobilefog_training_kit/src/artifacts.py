"""Atomic persistence, YAML experiment tracking, and resume-safe checkpointing helpers."""

from __future__ import annotations

import csv
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}")


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write text file via temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(target)
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


def atomic_write_json(path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Atomically write JSON file."""
    return atomic_write_text(path, json.dumps(payload, indent=indent, default=str) + "\n")


def atomic_write_yaml(path: str | Path, payload: Any) -> Path:
    """Atomically write YAML file preserving insertion key order."""
    import yaml

    text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    return atomic_write_text(path, text)


def read_yaml(path: str | Path, default: Any = None) -> Any:
    """Load YAML file safely, returning default when missing or empty."""
    import yaml

    target = Path(path)
    if not target.is_file():
        return default
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    return default if data is None else data


def atomic_write_csv(
    path: str | Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> Path:
    """Atomically write rows to UTF-8 CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys())) if rows else []
    tmp = _tmp_path(target)
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if fieldnames:
                writer.writeheader()
                writer.writerows(rows)
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


def atomic_save_npz(path: str | Path, compressed: bool = True, **arrays: Any) -> Path:
    """Atomically save NumPy arrays to .npz without pickle."""
    import numpy as np

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.npz")
    try:
        with tmp.open("wb") as handle:
            if compressed:
                np.savez_compressed(handle, **arrays)
            else:
                np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


def atomic_save_torch(path: str | Path, state: dict[str, Any]) -> Path:
    """Atomically save PyTorch checkpoint/state dict."""
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(target)
    try:
        torch.save(state, tmp)
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


def atomic_save_joblib(path: str | Path, obj: Any) -> Path:
    """Atomically save sklearn/GBDT/scaler objects via joblib."""
    import joblib

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(target)
    try:
        joblib.dump(obj, tmp, compress=3)
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch (if available) RNG states for exact resume."""
    import random
    import numpy as np

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch

        state["torch_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore Python, NumPy, and PyTorch RNG states saved in a checkpoint."""
    if not state:
        return
    import random
    import numpy as np

    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    try:
        import torch

        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"].detach().to("cpu", dtype=torch.uint8))
        if "torch_cuda" in state and torch.cuda.is_available():
            cuda_states = [t.detach().to("cpu", dtype=torch.uint8) for t in state["torch_cuda"]]
            torch.cuda.set_rng_state_all(cuda_states)
    except ImportError:
        pass


def commit_volume(vol: Any | None) -> None:
    """Commit Modal volume safely when running inside a Modal container."""
    if vol is not None:
        vol.commit()


class ExperimentStore:
    """Directory manager for reproducible, resume-safe LOSO experiment outputs."""

    def __init__(self, runs_root: str | Path, exp_id: str, *, sync_registry: bool = True) -> None:
        self.runs_root = Path(runs_root)
        self.exp_id = exp_id
        self.sync_registry = sync_registry
        self.exp_dir = self.runs_root / exp_id
        self.folds_dir = self.exp_dir / "folds"
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.folds_dir.mkdir(parents=True, exist_ok=True)

    @property
    def experiment_yaml_path(self) -> Path:
        return self.exp_dir / "experiment.yaml"

    @property
    def patch_history_yaml_path(self) -> Path:
        return self.exp_dir / "patch_history.yaml"

    @property
    def registry_yaml_path(self) -> Path:
        return self.runs_root / "experiments_registry.yaml"

    @staticmethod
    def _default_artifacts() -> dict[str, str]:
        return {
            "config": "config.json",
            "run_status": "run_status.json",
            "experiment_yaml": "experiment.yaml",
            "patch_history_yaml": "patch_history.yaml",
            "oof_parquet": "oof_predictions.parquet",
            "oof_csv": "oof_predictions.csv",
            "per_fold_metrics": "per_fold_metrics.csv",
            "metrics_summary": "metrics_summary.json",
            "folds_dir": "folds/",
        }

    def fold_dir(self, subject_id: int) -> Path:
        path = self.folds_dir / f"fold_{int(subject_id):02d}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def fold_done_path(self, subject_id: int) -> Path:
        return self.fold_dir(subject_id) / "fold_metrics.json"

    def checkpoint_last_path(self, subject_id: int) -> Path:
        return self.fold_dir(subject_id) / "checkpoint_last.pt"

    def model_best_torch_path(self, subject_id: int) -> Path:
        return self.fold_dir(subject_id) / "model_best.pt"

    def model_best_joblib_path(self, subject_id: int) -> Path:
        return self.fold_dir(subject_id) / "model_best.joblib"

    def preprocess_path(self, subject_id: int) -> Path:
        return self.fold_dir(subject_id) / "preprocess_state.joblib"

    def epoch_log_path(self, subject_id: int) -> Path:
        return self.fold_dir(subject_id) / "epoch_loss_log.csv"

    def train_log_path(self, subject_id: int) -> Path:
        return self.fold_dir(subject_id) / "train.log"

    def val_preds_path(self, subject_id: int) -> Path:
        return self.fold_dir(subject_id) / "val_oof_preds.npz"

    def test_preds_path(self, subject_id: int) -> Path:
        return self.fold_dir(subject_id) / "test_preds.npz"

    def save_config(self, config: dict[str, Any]) -> Path:
        payload = {**config, "exp_id": self.exp_id, "updated_at_utc": utc_now_iso()}
        return atomic_write_json(self.exp_dir / "config.json", payload)

    def update_run_status(self, status: dict[str, Any]) -> Path:
        payload = {**status, "exp_id": self.exp_id, "updated_at_utc": utc_now_iso()}
        return atomic_write_json(self.exp_dir / "run_status.json", payload)

    def is_fold_done(self, subject_id: int) -> bool:
        return (
            self.fold_done_path(subject_id).is_file()
            and self.test_preds_path(subject_id).is_file()
        )

    def load_fold_metrics(self, subject_id: int) -> dict[str, Any] | None:
        path = self.fold_done_path(subject_id)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def append_log(self, subject_id: int, message: str) -> None:
        log_file = self.train_log_path(subject_id)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write(f"[{utc_now_iso()}] {message}\n")

    def save_epoch_history(self, subject_id: int, history: list[dict[str, Any]]) -> Path:
        return atomic_write_csv(self.epoch_log_path(subject_id), history)

    def load_epoch_history(self, subject_id: int) -> list[dict[str, Any]]:
        path = self.epoch_log_path(subject_id)
        if not path.is_file():
            return []
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def save_resume_checkpoint(
        self,
        subject_id: int,
        *,
        epoch: int,
        model_state: dict[str, Any],
        optimizer_state: dict[str, Any] | None = None,
        scheduler_state: dict[str, Any] | None = None,
        best_metric: float | None = None,
        best_epoch: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        payload: dict[str, Any] = {
            "epoch": int(epoch),
            "model_state": model_state,
            "optimizer_state": optimizer_state,
            "scheduler_state": scheduler_state,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "rng_state": capture_rng_state(),
            "saved_at_utc": utc_now_iso(),
        }
        if extra:
            payload["extra"] = extra
        return atomic_save_torch(self.checkpoint_last_path(subject_id), payload)

    def load_resume_checkpoint(self, subject_id: int, map_location: str = "cpu") -> dict[str, Any] | None:
        import torch

        path = self.checkpoint_last_path(subject_id)
        if not path.is_file():
            return None
        return torch.load(path, map_location=map_location, weights_only=False)

    def finalize_fold(
        self,
        subject_id: int,
        *,
        fold_metrics: dict[str, Any],
        test_preds: dict[str, Any],
        val_preds: dict[str, Any] | None = None,
        preprocess_state: Any | None = None,
        tabular_model: Any | None = None,
        torch_best_state: dict[str, Any] | None = None,
    ) -> Path:
        if preprocess_state is not None:
            atomic_save_joblib(self.preprocess_path(subject_id), preprocess_state)
        if tabular_model is not None:
            atomic_save_joblib(self.model_best_joblib_path(subject_id), tabular_model)
        if torch_best_state is not None:
            atomic_save_torch(self.model_best_torch_path(subject_id), torch_best_state)
        if val_preds is not None:
            atomic_save_npz(self.val_preds_path(subject_id), compressed=True, **val_preds)
        atomic_save_npz(self.test_preds_path(subject_id), compressed=True, **test_preds)
        marker = {**fold_metrics, "subject_id": int(subject_id), "completed_at_utc": utc_now_iso()}
        return atomic_write_json(self.fold_done_path(subject_id), marker)

    def save_aggregated_outputs(
        self,
        *,
        oof_df: Any | None = None,
        per_fold_rows: list[dict[str, Any]] | None = None,
        summary_dict: dict[str, Any] | None = None,
        summary_rows: list[dict[str, Any]] | None = None,
    ) -> None:
        if oof_df is not None:
            csv_tmp = _tmp_path(self.exp_dir / "oof_predictions.csv")
            try:
                oof_df.to_csv(csv_tmp, index=False)
                os.replace(csv_tmp, self.exp_dir / "oof_predictions.csv")
            except BaseException:
                if csv_tmp.exists():
                    csv_tmp.unlink()
                raise

            pq_tmp = _tmp_path(self.exp_dir / "oof_predictions.parquet")
            try:
                oof_df.to_parquet(pq_tmp, index=False)
                os.replace(pq_tmp, self.exp_dir / "oof_predictions.parquet")
            except ImportError as exc:
                if pq_tmp.exists():
                    pq_tmp.unlink()
                warnings.warn(
                    f"Skipping oof_predictions.parquet (missing parquet engine: {exc}); CSV was saved.",
                    stacklevel=2,
                )
            except BaseException:
                if pq_tmp.exists():
                    pq_tmp.unlink()
                raise
        if per_fold_rows is not None:
            atomic_write_csv(self.exp_dir / "per_fold_metrics.csv", per_fold_rows)
        if summary_rows is not None:
            atomic_write_csv(self.exp_dir / "metrics_summary.csv", summary_rows)
        if summary_dict is not None:
            atomic_write_json(self.exp_dir / "metrics_summary.json", summary_dict)

    def sync_registry_entry(self, doc: dict[str, Any]) -> Path:
        """Upsert compact experiment summary in runs_root/experiments_registry.yaml."""
        if not self.sync_registry:
            return self.registry_yaml_path
        now = utc_now_iso()
        registry = read_yaml(
            self.registry_yaml_path,
            default={"schema_version": "1.1.0", "updated_at_utc": now, "experiments": []},
        )
        entries: list[dict[str, Any]] = list(registry.get("experiments") or [])
        summary_entry = {
            "exp_id": doc["exp_id"],
            "patch_id": doc.get("patch_id"),
            "parent_exp_id": doc.get("parent_exp_id"),
            "stage": doc.get("stage"),
            "status": doc.get("status"),
            "created_at_utc": doc.get("created_at_utc"),
            "updated_at_utc": doc.get("updated_at_utc", now),
            "changes_from_parent": list(doc.get("changes_from_parent") or []),
            "progress": dict(doc.get("progress") or {}),
            "metrics_headline": dict(doc.get("metrics_headline") or {}),
            "yaml_file": f"{doc['exp_id']}/experiment.yaml",
        }
        replaced = False
        for idx, existing in enumerate(entries):
            if existing.get("exp_id") == doc["exp_id"]:
                entries[idx] = summary_entry
                replaced = True
                break
        if not replaced:
            entries.append(summary_entry)
        registry["schema_version"] = "1.1.0"
        registry["updated_at_utc"] = now
        registry["experiments"] = entries
        return atomic_write_yaml(self.registry_yaml_path, registry)

    def init_experiment_yaml(
        self,
        *,
        patch_id: str,
        stage: str,
        objective: str,
        parent_exp_id: str | None = None,
        changes_from_parent: list[str] | None = None,
        dataset: dict[str, Any] | None = None,
        model: dict[str, Any] | None = None,
        total_folds: int = 35,
        notes: list[str] | None = None,
    ) -> Path:
        """Initialize or resume-update per-experiment experiment.yaml and master registry."""
        now = utc_now_iso()
        existing = read_yaml(self.experiment_yaml_path, default={}) or {}
        existing_progress = dict(existing.get("progress") or {})
        prev_completed = int(existing_progress.get("completed_folds", 0))
        prev_resumed = int(existing_progress.get("resumed_count", 0))
        status = existing.get("status") if existing.get("status") == "completed" else "running"

        existing_notes = list(existing.get("notes") or [])
        for n in notes or []:
            if n not in existing_notes:
                existing_notes.append(n)

        doc: dict[str, Any] = {
            "schema_version": "1.1.0",
            "exp_id": self.exp_id,
            "patch_id": patch_id,
            "parent_exp_id": parent_exp_id,
            "stage": stage,
            "status": status,
            "created_at_utc": existing.get("created_at_utc", now),
            "updated_at_utc": now,
            "objective": objective,
            "changes_from_parent": list(changes_from_parent or []),
            "dataset": dict(dataset if dataset is not None else (existing.get("dataset") or {})),
            "model": dict(model if model is not None else (existing.get("model") or {})),
            "progress": {
                "total_folds": int(total_folds),
                "completed_folds": prev_completed,
                "remaining_folds": max(0, int(total_folds) - prev_completed),
                "resumed_count": prev_resumed,
                "elapsed_sec": existing_progress.get("elapsed_sec"),
            },
            "metrics_headline": dict(existing.get("metrics_headline") or {}),
            "patches": list(existing.get("patches") or []),
            "artifacts": self._default_artifacts(),
            "notes": existing_notes,
        }
        path = atomic_write_yaml(self.experiment_yaml_path, doc)
        self.sync_registry_entry(doc)
        return path

    def update_experiment_progress(
        self,
        *,
        status: str,
        completed_folds: int | None = None,
        total_folds: int | None = None,
        resumed_count: int | None = None,
        elapsed_sec: float | None = None,
        metrics_headline: dict[str, Any] | None = None,
        note: str | None = None,
    ) -> Path:
        """Update fold progress, status, and headline metrics in experiment.yaml + registry."""
        now = utc_now_iso()
        doc = read_yaml(self.experiment_yaml_path, default={}) or {}
        if not doc:
            doc = {
                "schema_version": "1.1.0",
                "exp_id": self.exp_id,
                "patch_id": None,
                "parent_exp_id": None,
                "stage": None,
                "created_at_utc": now,
                "objective": "",
                "changes_from_parent": [],
                "dataset": {},
                "model": {},
                "progress": {"total_folds": 35, "completed_folds": 0, "remaining_folds": 35, "resumed_count": 0},
                "metrics_headline": {},
                "patches": [],
                "artifacts": self._default_artifacts(),
                "notes": [],
            }

        progress = dict(doc.get("progress") or {})
        tot = int(total_folds if total_folds is not None else progress.get("total_folds", 35))
        comp = int(completed_folds if completed_folds is not None else progress.get("completed_folds", 0))
        progress["total_folds"] = tot
        progress["completed_folds"] = comp
        progress["remaining_folds"] = max(0, tot - comp)
        if resumed_count is not None:
            progress["resumed_count"] = int(resumed_count)
        if elapsed_sec is not None:
            progress["elapsed_sec"] = round(float(elapsed_sec), 3)

        doc["status"] = status
        doc["updated_at_utc"] = now
        doc["progress"] = progress

        if metrics_headline is not None:
            headline = dict(doc.get("metrics_headline") or {})
            headline.update(metrics_headline)
            doc["metrics_headline"] = headline

        if note:
            notes = list(doc.get("notes") or [])
            if note not in notes:
                notes.append(note)
            doc["notes"] = notes

        path = atomic_write_yaml(self.experiment_yaml_path, doc)
        self.sync_registry_entry(doc)
        return path

    def append_patch_entry(
        self,
        *,
        patch_id: str,
        summary: str,
        changes: list[str],
        parent_patch: str | None = None,
        reason: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Record or update a patch entry in patch_history.yaml and mirror into experiment.yaml."""
        now = utc_now_iso()
        history = read_yaml(
            self.patch_history_yaml_path,
            default={"exp_id": self.exp_id, "patches": []},
        )
        patches: list[dict[str, Any]] = list(history.get("patches") or [])

        entry: dict[str, Any] = {
            "patch_id": patch_id,
            "parent_patch": parent_patch,
            "recorded_at_utc": now,
            "summary": summary,
            "reason": reason,
            "changes": list(changes),
        }
        if extra:
            entry["extra"] = dict(extra)

        replaced = False
        for idx, prev in enumerate(patches):
            if prev.get("patch_id") == patch_id:
                entry["recorded_at_utc"] = prev.get("recorded_at_utc", now)
                entry["updated_at_utc"] = now
                patches[idx] = entry
                replaced = True
                break
        if not replaced:
            patches.append(entry)

        history["exp_id"] = self.exp_id
        history["updated_at_utc"] = now
        history["patches"] = patches
        patch_path = atomic_write_yaml(self.patch_history_yaml_path, history)

        doc = read_yaml(self.experiment_yaml_path, default={}) or {}
        if doc:
            doc["patch_id"] = patch_id
            doc["updated_at_utc"] = now
            doc["patches"] = patches
            atomic_write_yaml(self.experiment_yaml_path, doc)
            self.sync_registry_entry(doc)

        return patch_path


def rebuild_experiments_registry(runs_root: str | Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Scan runs_root/*/experiment.yaml & metrics_summary.csv to rebuild registry & leaderboard safely."""
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    now = utc_now_iso()

    exp_dirs = sorted(
        (
            p
            for p in root.iterdir()
            if p.is_dir() and not p.name.startswith("_") and (p / "experiment.yaml").is_file()
        ),
        key=lambda p: (0 if p.name == "p000_setup_modal_env" else 1, p.name),
    )

    entries: list[dict[str, Any]] = []
    leaderboard_rows: list[dict[str, Any]] = []

    for exp_dir in exp_dirs:
        doc = read_yaml(exp_dir / "experiment.yaml", default={}) or {}
        exp_id = str(doc.get("exp_id") or exp_dir.name)
        entries.append(
            {
                "exp_id": exp_id,
                "patch_id": doc.get("patch_id"),
                "parent_exp_id": doc.get("parent_exp_id"),
                "stage": doc.get("stage"),
                "status": doc.get("status"),
                "created_at_utc": doc.get("created_at_utc"),
                "updated_at_utc": doc.get("updated_at_utc", now),
                "changes_from_parent": list(doc.get("changes_from_parent") or []),
                "progress": dict(doc.get("progress") or {}),
                "metrics_headline": dict(doc.get("metrics_headline") or {}),
                "yaml_file": f"{exp_id}/experiment.yaml",
            }
        )

        ms_csv = exp_dir / "metrics_summary.csv"
        if ms_csv.is_file():
            ds = dict(doc.get("dataset") or {})
            mdl = dict(doc.get("model") or {})
            prog = dict(doc.get("progress") or {})
            with ms_csv.open("r", encoding="utf-8", newline="") as f:
                for mrow in csv.DictReader(f):
                    joined: dict[str, Any] = {
                        "exp_id": exp_id,
                        "stage": doc.get("stage"),
                        "status": doc.get("status"),
                        "track": ds.get("track"),
                        "input_variant": ds.get("input_variant"),
                        "cohort_trained": ds.get("cohort"),
                        "model": mdl.get("family"),
                        "seed": mdl.get("seed"),
                        "completed_folds": prog.get("completed_folds"),
                        "total_folds": prog.get("total_folds"),
                        "elapsed_sec": prog.get("elapsed_sec"),
                    }
                    joined.update(mrow)
                    leaderboard_rows.append(joined)

    registry_payload = {
        "schema_version": "1.1.0",
        "updated_at_utc": now,
        "experiments": entries,
    }
    reg_path = atomic_write_yaml(root / "experiments_registry.yaml", registry_payload)

    def _sort_key(row: dict[str, Any]) -> tuple[int, float]:
        is_clean = 0 if str(row.get("cohort")) == "clean68" else 1
        try:
            pr = -float(row.get("window_pr_auc") or -1.0)
        except (TypeError, ValueError):
            pr = 1.0
        return (is_clean, pr)

    leaderboard_rows.sort(key=_sort_key)
    lb_path = atomic_write_csv(root / "leaderboard_summary.csv", leaderboard_rows)
    return reg_path, lb_path, leaderboard_rows
