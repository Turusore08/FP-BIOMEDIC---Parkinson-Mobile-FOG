"""Self-contained Modal runner for MobileFoG training kit (teammates use their own Modal profile)."""

from __future__ import annotations

import json
import sys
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
    cpu=4.0,
    memory=12288,
    timeout=7200,
)
def run_torch_modal(kwargs: dict[str, Any]) -> dict[str, Any]:
    from src.train_pipeline import run_experiment

    vol.reload()
    return run_experiment(data_dir=DATA_DIR, runs_root=RUNS_DIR, modal_vol=vol, device="cuda", **kwargs)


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
) -> None:
    if setup_volume:
        upload_kit_resources(vol)
        if not exp_id:
            return

    if not exp_id:
        raise ValueError("--exp-id is required unless --setup-volume alone is passed")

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
    if model in ("logreg", "lightgbm", "xgboost", "catboost"):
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
