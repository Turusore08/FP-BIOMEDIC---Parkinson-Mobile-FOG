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

TABULAR_SET = {"logreg", "lightgbm", "xgboost", "catboost", "multirocket"}
FULL_TRIAL_SET = {"mstcn_causal", "mstcn_acausal", "msgcn_causal", "msgcn_acausal", "mamba_causal", "mamba_bi"}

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
    gpu="L40S",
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


@app.function(
    image=cpu_tabular_image,
    volumes={VOL_MOUNT: vol},
    cpu=4.0,
    memory=8192,
    timeout=600,
)
def smoke_blockc_cpu_modal() -> dict[str, Any]:
    import shutil
    import numpy as np
    from src.artifacts import ExperimentStore
    from src.data_loader import load_track_dataset
    from src.models_multirocket import train_multirocket_loso

    vol.reload()
    tmp_runs = Path("/tmp/_smoke_mr")
    shutil.rmtree(tmp_runs, ignore_errors=True)
    ds = load_track_dataset(DATA_DIR, track_id="dwpose_m_lb8", input_variant="clean_causal", cohort="clean68")
    all_subjs = sorted({int(x) for x in ds.subject_id.tolist()})
    store = ExperimentStore(tmp_runs, "smoke_mr_folds12", sync_registry=False)
    train_multirocket_loso(
        ds, store, model_name="multirocket", folds=[1, 2], all_subjects=all_subjs, seed=42, resume=False
    )
    fm1 = store.load_fold_metrics(1) or {}
    fm2 = store.load_fold_metrics(2) or {}
    for sid in (1, 2):
        with np.load(store.test_preds_path(sid), allow_pickle=False) as tp, np.load(store.val_preds_path(sid), allow_pickle=False) as vp:
            assert np.isfinite(tp["probs"]).all(), f"NaN/Inf in MultiROCKET test probs fold={sid}"
            assert np.isfinite(vp["probs"]).all(), f"NaN/Inf in MultiROCKET val probs fold={sid}"
            assert len(tp["probs"]) > 0
    assert float(fm2.get("inner_val_pr_auc", 0.0)) > 0.50, f"Low fold_02 val_pr_auc={fm2.get('inner_val_pr_auc')}"
    shutil.rmtree(tmp_runs, ignore_errors=True)
    return {
        "status": "PASS",
        "fold_01_sec": fm1.get("elapsed_sec"),
        "fold_02_sec": fm2.get("elapsed_sec"),
        "fold_01_val_pr_auc": fm1.get("inner_val_pr_auc"),
        "fold_02_val_pr_auc": fm2.get("inner_val_pr_auc"),
        "fold_01_test_pr_auc": fm1.get("test_pr_auc"),
        "fold_02_test_pr_auc": fm2.get("test_pr_auc"),
        "n_features": fm2.get("n_features"),
        "best_alpha_02": fm2.get("best_alpha"),
    }


@app.function(
    image=gpu_torch_image,
    volumes={VOL_MOUNT: vol},
    gpu="T4",
    cpu=2.0,
    memory=8192,
    timeout=900,
)
def smoke_blockc_gpu_modal() -> dict[str, Any]:
    import shutil
    import numpy as np
    import torch
    from src.artifacts import ExperimentStore
    from src.data_loader import load_track_dataset, load_trial_dataset
    from src.models_fulltrial import (
        FULL_TRIAL_MODELS,
        _build_fulltrial_model,
        _multistage_fog_loss,
        train_fulltrial_loso,
    )

    vol.reload()
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    causality_diffs: dict[str, float] = {}

    for n_joints in (4, 8):
        for model_name in FULL_TRIAL_MODELS:
            model = _build_fulltrial_model(model_name, n_joints=n_joints, node_ch=9, global_ch=8).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            x_shape = (2, 1800, n_joints, 9) if model_name.startswith("msgcn_") else (2, 1800, n_joints * 9 + 8)
            xb = torch.randn(x_shape, device=device, dtype=torch.float32)
            yb = (torch.rand((2, 1800), device=device) > 0.8).float()
            mb = torch.ones((2, 1800), device=device, dtype=torch.float32)
            pw = torch.tensor([4.0], device=device, dtype=torch.float32)

            model.train()
            opt.zero_grad(set_to_none=True)
            outs = model(xb)
            loss = _multistage_fog_loss(outs, yb, mb, pos_weight=pw)
            assert torch.isfinite(loss), f"Non-finite loss for {model_name} J={n_joints}"
            loss.backward()
            for p_name, param in model.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), f"Non-finite grad in {model_name} J={n_joints} {p_name}"
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            model.eval()
            with torch.no_grad():
                eval_shape = (1, 3688) + x_shape[2:]
                xe = torch.randn(eval_shape, device=device, dtype=torch.float32)
                assert torch.isfinite(model(xe)[-1]).all(), f"Non-finite T=3688 eval for {model_name} J={n_joints}"

            if model_name in ("mstcn_causal", "msgcn_causal", "mamba_causal"):
                with torch.no_grad():
                    xc1 = torch.randn((1, 1800) + x_shape[2:], device=device, dtype=torch.float32)
                    xc2 = xc1.clone()
                    xc2[:, 900:, ...] += 5.0
                    d = float((model(xc1)[-1][:, :900] - model(xc2)[-1][:, :900]).abs().max().item())
                    causality_diffs[f"{model_name}_J{n_joints}"] = d
                    assert d < 1e-5, f"Causality leak in {model_name} J={n_joints}: diff={d}"

    # Warmup + steady-state B=8 T=1800 J=8 step benchmark for mamba_bi and msgcn_causal
    def _bench_step(m_name: str, x_shape: tuple[int, ...]) -> tuple[float, float]:
        torch.cuda.reset_peak_memory_stats(device)
        bm = _build_fulltrial_model(m_name, n_joints=8, node_ch=9, global_ch=8).to(device)
        bo = torch.optim.AdamW(bm.parameters(), lr=1e-3)
        xb_b = torch.randn(x_shape, device=device, dtype=torch.float32)
        yb_b = (torch.rand((x_shape[0], x_shape[1]), device=device) > 0.8).float()
        mb_b = torch.ones((x_shape[0], x_shape[1]), device=device, dtype=torch.float32)
        pw_b = torch.tensor([4.0], device=device, dtype=torch.float32)
        bm.train()
        dt_sec = 0.0
        for it in range(2):
            torch.cuda.synchronize()
            t0_b = time.monotonic()
            bo.zero_grad(set_to_none=True)
            loss_b = _multistage_fog_loss(bm(xb_b), yb_b, mb_b, pos_weight=pw_b)
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(bm.parameters(), 1.0)
            bo.step()
            torch.cuda.synchronize()
            if it == 1:
                dt_sec = round(time.monotonic() - t0_b, 3)
        vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        del bm, bo, xb_b, yb_b, mb_b, loss_b
        torch.cuda.empty_cache()
        return dt_sec, vram_mb

    mamba_bi_step_sec, vram_mamba = _bench_step("mamba_bi", (8, 1800, 80))
    msgcn_step_sec, vram_msgcn = _bench_step("msgcn_causal", (8, 1800, 8, 9))
    peak_vram_mb = max(vram_mamba, vram_msgcn)
    assert peak_vram_mb < 8192.0, f"Peak VRAM too high: {peak_vram_mb} MB"
    assert mamba_bi_step_sec < 0.80, f"mamba_bi steady step too slow: {mamba_bi_step_sec}s"
    assert msgcn_step_sec < 0.80, f"msgcn_causal steady step too slow: {msgcn_step_sec}s"

    # 2-epoch 1-fold end-to-end check on pmpose_s_lb4 mstcn_causal
    tmp_runs = Path("/tmp/_smoke_ft")
    shutil.rmtree(tmp_runs, ignore_errors=True)
    ft_ds = load_trial_dataset(DATA_DIR, track_id="pmpose_s_lb4", input_variant="clean_causal", cohort="clean68")
    win_ds = load_track_dataset(DATA_DIR, track_id="pmpose_s_lb4", input_variant="clean_causal", cohort="clean68")
    all_subjs = sorted({int(x) for x in ft_ds.subject_id.tolist()})
    store = ExperimentStore(tmp_runs, "smoke_ft_fold1", sync_registry=False)
    train_fulltrial_loso(
        ft_ds, store, model_name="mstcn_causal", folds=[1], all_subjects=all_subjs,
        epochs=2, batch_size=8, lr=1e-3, weight_decay=1e-3, patience=5, device_pref="cuda", resume=False,
    )
    fm = store.load_fold_metrics(1) or {}
    fpath = store.fold_dir(1) / "test_frame_preds.npz"
    assert fpath.is_file(), "Missing test_frame_preds.npz"
    with np.load(store.test_preds_path(1), allow_pickle=False) as tp:
        assert np.isfinite(tp["probs"]).all()
        assert len(tp["probs"]) == int((win_ds.subject_id == 1).sum())
    shutil.rmtree(tmp_runs, ignore_errors=True)

    return {
        "status": "PASS",
        "causality_max_diffs": causality_diffs,
        "mamba_bi_b8_step_sec": mamba_bi_step_sec,
        "msgcn_j8_b8_step_sec": msgcn_step_sec,
        "peak_vram_mb": peak_vram_mb,
        "e2e_fold01_sec": fm.get("elapsed_sec"),
        "e2e_val_pr_auc": fm.get("inner_val_pr_auc"),
        "e2e_test_pr_auc": fm.get("test_pr_auc"),
    }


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
            is_ft = model in FULL_TRIAL_SET
            kwargs.update({
                "epochs": int(merged.get("epochs", 50 if is_ft else 30)),
                "batch_size": int(merged.get("batch_size", 8 if is_ft else 128)),
                "lr": float(merged.get("lr", 1e-3)),
                "weight_decay": float(merged.get("weight_decay", 1e-3 if is_ft else 1e-4)),
                "patience": int(merged.get("patience", 15 if is_ft else 10)),
                "commit_every_epochs": int(merged.get("commit_every_epochs", 10 if is_ft else 5)),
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
    smoke_blockc: bool = False,
    batch_file: str = "",
    max_cpu: int = 6,
    max_gpu: int = 4,
) -> None:
    if setup_volume:
        upload_kit_resources(vol)
        if not exp_id and not batch_file and not run_postprocess and not smoke_blockc:
            return

    if smoke_blockc:
        cpu_fc = smoke_blockc_cpu_modal.spawn()
        gpu_fc = smoke_blockc_gpu_modal.spawn()
        cpu_res = cpu_fc.get()
        gpu_res = gpu_fc.get()
        print("BLOCKC_SMOKE_ALL_PASS " + json.dumps({"cpu_multirocket": cpu_res, "gpu_fulltrial": gpu_res}, indent=2), flush=True)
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
