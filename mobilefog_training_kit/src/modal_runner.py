"""Self-contained Modal runner (single run or concurrency-safe parallel batch) for MobileFoG."""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

KIT_ROOT = Path(__file__).resolve().parents[1]
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

from src.tls_helper import configure_proxy_ca

configure_proxy_ca()

import modal

SRC_DIR = Path(__file__).resolve().parent
VOLUME_NAME = "mobilefog-classifier-vol"
VOL_MOUNT = "/vol"
DATA_DIR = f"{VOL_MOUNT}/data"
RUNS_DIR = f"{VOL_MOUNT}/runs"

TABULAR_SET = {"logreg", "lightgbm", "xgboost", "catboost"}

app = modal.App("mobilefog-team-trainer")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

IGNORE_PATTERNS = ["__pycache__", "**/__pycache__", "*.pyc"]

cpu_tabular_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install(
        "numpy==1.26.4",
        "scipy==1.14.1",
        "pandas==2.2.3",
        "pyarrow==18.1.0",
        "scikit-learn==1.5.2",
        "lightgbm==4.5.0",
        "xgboost==2.1.2",
        "catboost==1.2.7",
        "numba==0.60.0",
        "joblib==1.4.2",
        "pyyaml==6.0.2",
        "tqdm==4.67.1",
    )
    .env({"PYTHONPATH": "/root", "OMP_NUM_THREADS": "2"})
    .add_local_dir(str(SRC_DIR), remote_path="/root/src", ignore=IGNORE_PATTERNS)
)

gpu_torch_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install(
        "numpy==1.26.4",
        "scipy==1.14.1",
        "pandas==2.2.3",
        "pyarrow==18.1.0",
        "scikit-learn==1.5.2",
        "joblib==1.4.2",
        "pyyaml==6.0.2",
        "tqdm==4.67.1",
        "einops==0.8.0",
    )
    .env({"PYTHONPATH": "/root"})
    .add_local_dir(str(SRC_DIR), remote_path="/root/src", ignore=IGNORE_PATTERNS)
)


def upload_kit_resources(vol_obj: modal.Volume | None = None) -> None:
    """Upload resources/data_bundle & YAML templates to teammate's Modal volume."""
    target_vol = vol_obj or vol
    res_dir = KIT_ROOT / "resources"
    bundle_dir = res_dir / "data_bundle"
    if not (bundle_dir / "dataset_manifest.json").is_file():
        raise FileNotFoundError(f"Missing bundle at {bundle_dir}")

    with target_vol.batch_upload(force=True) as batch:
        batch.put_directory(str(bundle_dir), "/data", recursive=True)
        for fname in ("artifacts_schema.json", "TEMPLATE_experiment.yaml"):
            fpath = res_dir / fname
            if fpath.is_file():
                batch.put_file(str(fpath), f"/resources/{fname}")
    print(f"Uploaded {bundle_dir} to Modal volume {VOLUME_NAME}:/data", flush=True)


@app.function(
    image=cpu_tabular_image,
    volumes={VOL_MOUNT: vol},
    cpu=4.0,
    memory=8192,
    timeout=3600,
)
def run_tabular_modal(kwargs: dict[str, Any]) -> dict[str, Any]:
    from src.train_pipeline import run_experiment

    vol.reload()
    return run_experiment(data_dir=DATA_DIR, runs_root=RUNS_DIR, modal_vol=vol, **kwargs)


@app.function(
    image=gpu_torch_image,
    volumes={VOL_MOUNT: vol},
    gpu="T4",
    cpu=2.0,
    memory=8192,
    timeout=7200,
)
def run_torch_modal(kwargs: dict[str, Any]) -> dict[str, Any]:
    from src.train_pipeline import run_experiment

    vol.reload()
    return run_experiment(data_dir=DATA_DIR, runs_root=RUNS_DIR, modal_vol=vol, device="cuda", **kwargs)


@app.function(
    image=cpu_tabular_image,
    volumes={VOL_MOUNT: vol},
    cpu=2.0,
    memory=4096,
    timeout=300,
)
def rebuild_registry_modal() -> dict[str, Any]:
    from src.artifacts import commit_volume, rebuild_experiments_registry

    vol.reload()
    reg_path, lb_path, rows = rebuild_experiments_registry(RUNS_DIR)
    commit_volume(vol)
    return {
        "registry_yaml": str(reg_path),
        "leaderboard_csv": str(lb_path),
        "n_leaderboard_rows": len(rows),
        "leaderboard": rows,
    }


@app.function(
    image=cpu_tabular_image,
    volumes={VOL_MOUNT: vol},
    cpu=4.0,
    memory=8192,
    timeout=900,
)
def run_postprocess_all_modal() -> dict[str, Any]:
    from src.artifacts import commit_volume
    from src.postprocess import run_all_postprocess_and_ensembles

    vol.reload()
    res = run_all_postprocess_and_ensembles(DATA_DIR, RUNS_DIR)
    commit_volume(vol)
    return res


def _run_batch(batch_file: Path, *, max_cpu: int, max_gpu: int, resume: bool) -> None:
    import yaml

    if not batch_file.is_file():
        raise FileNotFoundError(f"Missing batch file: {batch_file}")
    cfg = yaml.safe_load(batch_file.read_text(encoding="utf-8"))
    runs = list(cfg.get("runs") or [])
    defaults = dict(cfg.get("defaults") or {})
    if not runs:
        raise ValueError(f"No runs listed in {batch_file}")

    cpu_queue: deque[dict[str, Any]] = deque()
    gpu_queue: deque[dict[str, Any]] = deque()

    for item in runs:
        merged = {**defaults, **item}
        model = str(merged["model"])
        kwargs: dict[str, Any] = {
            "exp_id": str(merged["exp_id"]),
            "track": str(merged["track"]),
            "input_variant": str(merged.get("input_variant", "clean_causal")),
            "cohort": str(merged.get("cohort", "clean68")),
            "model": model,
            "seed": int(merged.get("seed", 42)),
            "folds_arg": str(merged.get("folds", "all")),
            "resume": bool(resume),
            "patch_id": merged.get("patch_id"),
            "stage": str(merged.get("stage", cfg.get("stage", "stage1"))),
            "parent_exp_id": merged.get("parent_exp_id", "p000_setup_modal_env"),
            "sync_registry": False,
        }
        if model in TABULAR_SET:
            cpu_queue.append(kwargs)
        else:
            kwargs.update({
                "epochs": int(merged.get("epochs", 30)),
                "batch_size": int(merged.get("batch_size", 128)),
                "lr": float(merged.get("lr", 1e-3)),
                "weight_decay": float(merged.get("weight_decay", 1e-4)),
                "patience": int(merged.get("patience", 10)),
                "commit_every_epochs": int(merged.get("commit_every_epochs", 5)),
            })
            gpu_queue.append(kwargs)

    print(
        f"BATCH_START total={len(runs)} cpu_runs={len(cpu_queue)} (max_cpu={max_cpu}) "
        f"gpu_runs={len(gpu_queue)} (max_gpu={max_gpu}) resume={resume}",
        flush=True,
    )

    active_cpu: list[tuple[str, Any]] = []
    active_gpu: list[tuple[str, Any]] = []
    completed_results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    timeout_excs = (TimeoutError, getattr(modal.exception, "TimeoutError", TimeoutError))

    t0 = time.monotonic()

    def _fill_queues() -> None:
        while cpu_queue and len(active_cpu) < max_cpu:
            kw = cpu_queue.popleft()
            fc = run_tabular_modal.spawn(kw)
            active_cpu.append((kw["exp_id"], fc))
            print(f"[SPAWN CPU] {kw['exp_id']} ({kw['track']} / {kw['input_variant']} / {kw['model']})", flush=True)
        while gpu_queue and len(active_gpu) < max_gpu:
            kw = gpu_queue.popleft()
            fc = run_torch_modal.spawn(kw)
            active_gpu.append((kw["exp_id"], fc))
            print(f"[SPAWN GPU] {kw['exp_id']} ({kw['track']} / {kw['input_variant']} / {kw['model']})", flush=True)

    _fill_queues()

    while active_cpu or active_gpu or cpu_queue or gpu_queue:
        time.sleep(10.0)

        for pool_label, pool in (("CPU", active_cpu), ("GPU", active_gpu)):
            still_running: list[tuple[str, Any]] = []
            for eid, fc in pool:
                try:
                    res = fc.get(timeout=0)
                    completed_results.append(res)
                    hl = res.get("headline") or {}
                    pr = hl.get("clean68_window_pr_auc")
                    pat_pr = hl.get("clean68_patient_pr_auc_mean")
                    ep_f1 = hl.get("clean68_episode_f1")
                    pr_str = f"{pr:.4f}" if isinstance(pr, (int, float)) else str(pr)
                    pat_str = f"{pat_pr:.4f}" if isinstance(pat_pr, (int, float)) else str(pat_pr)
                    ep_str = f"{ep_f1:.4f}" if isinstance(ep_f1, (int, float)) else str(ep_f1)
                    print(
                        f"[DONE {pool_label}] ({len(completed_results) + len(errors)}/{len(runs)}) {eid}: "
                        f"{res['completed_folds']}/{res['total_folds']} folds in {res['elapsed_sec']}s | "
                        f"win_pr={pr_str} pat_pr={pat_str} ep_f1={ep_str}",
                        flush=True,
                    )
                except timeout_excs:
                    still_running.append((eid, fc))
                except Exception as exc:
                    errors.append({"exp_id": eid, "error": f"{type(exc).__name__}: {exc}"})
                    print(
                        f"[FAIL {pool_label}] ({len(completed_results) + len(errors)}/{len(runs)}) {eid}: {exc}",
                        flush=True,
                    )
            pool[:] = still_running

        _fill_queues()

    print("Rebuilding unified experiments_registry.yaml & leaderboard_summary.csv on Modal...", flush=True)
    reg_summary = rebuild_registry_modal.remote()
    total_wall = round(time.monotonic() - t0, 2)

    out_payload = {
        "total_runs": len(runs),
        "succeeded": len(completed_results),
        "failed": len(errors),
        "errors": errors,
        "wall_time_sec": total_wall,
        "leaderboard_rows": reg_summary["n_leaderboard_rows"],
    }
    print("MODAL_BATCH_DONE " + json.dumps(out_payload, indent=2), flush=True)


@app.local_entrypoint()
def main(
    exp_id: str = "",
    track: str = "rtmpose_m_lb4",
    input_variant: str = "clean_causal",
    cohort: str = "clean68",
    model: str = "lightgbm",
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    commit_every_epochs: int = 5,
    seed: int = 42,
    folds: str = "all",
    resume: bool = True,
    patch_id: str = "",
    setup_volume: bool = False,
    run_postprocess: bool = False,
    batch_file: str = "",
    max_cpu: int = 6,
    max_gpu: int = 4,
) -> None:
    if setup_volume:
        upload_kit_resources(vol)
        if not exp_id and not batch_file and not run_postprocess:
            return

    if run_postprocess:
        pp_res = run_postprocess_all_modal.remote()
        print("MODAL_POSTPROCESS_DONE " + json.dumps(pp_res, indent=2), flush=True)
        return

    if batch_file:
        _run_batch(Path(batch_file), max_cpu=max_cpu, max_gpu=max_gpu, resume=resume)
        return

    if not exp_id:
        raise ValueError("--exp-id or --batch-file is required unless --setup-volume alone is passed")

    kwargs: dict[str, Any] = {
        "exp_id": exp_id,
        "track": track,
        "input_variant": input_variant,
        "cohort": cohort,
        "model": model,
        "seed": seed,
        "folds_arg": folds,
        "resume": resume,
        "patch_id": patch_id or None,
    }
    if model in TABULAR_SET:
        res = run_tabular_modal.remote(kwargs)
    else:
        kwargs.update({
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "commit_every_epochs": commit_every_epochs,
        })
        res = run_torch_modal.remote(kwargs)

    print("MODAL_TRAIN_DONE " + json.dumps(res, indent=2), flush=True)
