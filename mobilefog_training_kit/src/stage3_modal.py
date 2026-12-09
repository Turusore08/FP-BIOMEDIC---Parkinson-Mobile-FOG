"""Isolated Modal worker for one Stage 3 LOSO experiment.

One application per experiment prevents a disconnected coordinator from
starting overlapping workers on the same checkpoints. Existing data is read
from the team's shared volume; each run must use a distinct experiment ID.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parents[1]
if str(KIT_ROOT) not in sys.path:
    sys.path.insert(0, str(KIT_ROOT))

from src.tls_helper import configure_proxy_ca

configure_proxy_ca()

import modal

app = modal.App("mobilefog-stage3-ablation")
volume = modal.Volume.from_name("mobilefog-classifier-vol", create_if_missing=False, version=2)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgomp1")
    .pip_install(
        "numpy==1.26.4", "scipy==1.14.1", "pandas==2.2.3", "pyarrow==18.1.0",
        "scikit-learn==1.5.2", "catboost==1.2.7", "xgboost==2.1.2",
        "joblib==1.4.2", "pyyaml==6.0.2", "tqdm==4.67.1", "pytest==8.3.5",
    )
    .env({"PYTHONPATH": "/root", "OMP_NUM_THREADS": "4"})
    .add_local_dir(str(Path(__file__).resolve().parent), remote_path="/root/src",
                   ignore=["__pycache__", "**/__pycache__", "*.pyc"])
    .add_local_dir(str(KIT_ROOT / "tests"), remote_path="/root/tests",
                   ignore=["__pycache__", "**/__pycache__", "*.pyc"])
)

def _feature_run_id(track: str, correction: str, model: str, selection: str) -> str:
    """Do not resume pre-fix models for feature blocks whose values changed."""
    from src.stage3_ablation_runner import _exp_id, _feature_selections
    label, additions = _feature_selections(selection)[0]
    run_id = _exp_id(track, correction, model, label)
    return "s3v2_" + run_id[3:] if {"FE2", "FE3"} & set(additions) else run_id



@app.function(image=image, cpu=2, memory=4096, timeout=300)
def test_components() -> dict:
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "/root/tests/test_corrections.py",
         "/root/tests/test_features_stage3.py", "/root/tests/test_stage3_runner.py",
         "/root/tests/test_stage3_selection.py", "/root/tests/test_stage3_stats.py",
         "/root/tests/test_stage3_nested.py"],
        cwd="/root", text=True, capture_output=True,
    )
    print(result.stdout, result.stderr, flush=True)
    if result.returncode:
        raise RuntimeError(f"Stage 3 component tests failed: {result.returncode}")
    return {"status": "passed"}


@app.function(image=image, volumes={"/vol": volume}, cpu=4, memory=8192, timeout=7200)
def run_cpu(kwargs: dict) -> dict:
    from src.stage3_ablation_runner import run_stage3
    volume.reload()
    return run_stage3(data_dir="/vol/data", runs_root="/vol/runs", modal_vol=volume,
                      device="cpu", **kwargs)


@app.function(image=image, volumes={"/vol": volume}, gpu="T4", cpu=4, memory=8192, timeout=7200)
def run_gpu(kwargs: dict) -> dict:
    from src.stage3_ablation_runner import run_stage3
    volume.reload()
    return run_stage3(data_dir="/vol/data", runs_root="/vol/runs", modal_vol=volume,
                      device="cuda", **kwargs)


def _run_parallel(jobs: list[dict], label: str) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    def execute(kwargs):
        print("START " + json.dumps(kwargs), flush=True)
        return run_cpu.remote(kwargs)

    done, failed = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = {pool.submit(execute, job): job for job in jobs}
        for future in as_completed(pending):
            job = pending[future]
            try:
                result = future.result()
            except Exception as exc:
                failed.append({"job": job, "error": repr(exc)})
                print("FAILED " + json.dumps(failed[-1]), flush=True)
            else:
                done.append({"job": job, "result": result})
                print("DONE " + json.dumps(done[-1], default=str), flush=True)
    summary = {"completed": len(done), "failed": failed, "total": len(jobs)}
    print(label + "_DONE " + json.dumps(summary, default=str), flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(jobs)} Stage 3 {label} runs failed")
    return summary


@app.function(image=image, cpu=1, memory=2048, timeout=14400)
def phase1() -> dict:
    """Evaluate independent correction variants before selecting C_star."""
    jobs = [
        {"track": track, "correction": correction, "feature_blocks": ["B0"],
         "model": model, "seed": 42,
         "input_variant": "raw_mask" if correction == "C0_raw" else "clean_causal"}
        for track in ("dwpose_m_lb8", "rtmpose_m_lb4")
        for correction in ("C0_raw", "C_base", "C1a", "C1b", "C2", "C3", "C4")
        for model in ("logreg", "catboost")
    ]
    return _run_parallel(jobs, "PHASE1")


@app.function(image=image, cpu=1, memory=2048, timeout=14400)
def phase1_c2_fixed() -> dict:
    """Re-evaluate C2 with position, validity and metadata swapped together."""
    jobs = [
        {"track": track, "correction": "C2", "feature_blocks": ["B0"],
         "model": model, "seed": 42, "input_variant": "clean_causal",
         "exp_id": f"s3_{track}_C2v3_{model}_B0"}
        for track in ("dwpose_m_lb8", "rtmpose_m_lb4")
        for model in ("logreg", "catboost")
    ]
    return _run_parallel(jobs, "PHASE1_C2_FIXED")


@app.function(image=image, volumes={"/vol": volume}, cpu=4, memory=8192, timeout=7200)
def analyze_phase1() -> dict:
    """Apply documented gates as exploratory analysis, not strict nested evaluation."""
    import pandas as pd
    from src.artifacts import atomic_write_json
    from src.postprocess import evaluate_nested_loso_postprocess, load_clean68_trials_meta
    from src.stage3_selection import select_correction

    volume.reload()
    trials = load_clean68_trials_meta("/vol/data")
    result = {"warning": (
        "Exploratory only: selecting from outer-LOSO scores reuses evaluation subjects. "
        "The existing cross-fitted OOF postprocessing may indirectly include each outer test "
        "subject in other models' training; it is not strict nested evaluation."
    ), "tracks": {}}
    for track in ("dwpose_m_lb8", "rtmpose_m_lb4"):
        rows = {}
        for correction in ("C0_raw", "C_base", "C1a", "C1b", "C2", "C3", "C4"):
            run_name = "C2v3" if correction == "C2" else correction
            root = Path("/vol/runs") / f"s3_{track}_{run_name}_catboost_B0"
            summary = json.loads((root / "metrics_summary.json").read_text())
            if summary["completed_folds"] != 33:
                raise ValueError(f"Incomplete LOSO output: {root}")
            metrics = summary["cohorts"]["clean68"]
            pp = evaluate_nested_loso_postprocess(pd.read_csv(root / "oof_predictions.csv"), trials)
            rows[correction] = {
                "window_pr_auc": metrics["window_oof"]["pr_auc"],
                "patient_pr_auc": metrics["patient_level"]["pr_auc"]["mean"],
                "episode_f1": pp["pp_episode_f1"],
                "false_alarm_per_hour": pp["pp_fa_per_hour"],
                "fog_free_specificity": pp["pp_fog_free_spec_mean"],
            }
            print(f"ANALYZED {track} {correction}", flush=True)
        chosen, gates = select_correction(rows)
        result["tracks"][track] = {"chosen_exploratory": chosen, "rows": rows, "gates": gates}
    target = Path("/vol/runs/stage3_ablation/phase1_exploratory_selection.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, result)
    volume.commit()
    print("PHASE1_SELECTION " + json.dumps(result), flush=True)
    return result


@app.function(image=image, volumes={"/vol": volume}, cpu=4, memory=8192, timeout=7200)
def phase1_bootstrap_track(track: str) -> dict:
    """Paired subject bootstrap and Wilcoxon for each correction vs C_base."""
    import pandas as pd
    from src.stage3_stats import paired_subject_comparison

    volume.reload()
    root = Path("/vol/runs")
    base = pd.read_csv(root / f"s3_{track}_C_base_catboost_B0" / "oof_predictions.csv")
    keys = ["subject_id", "trial_name", "win_start", "win_end", "y_true"]
    results = []
    for correction in ("C0_raw", "C_base", "C1a", "C1b", "C2", "C3", "C4"):
        name = "C2v3" if correction == "C2" else correction
        candidate = pd.read_csv(root / f"s3_{track}_{name}_catboost_B0" / "oof_predictions.csv")
        paired = base.merge(candidate, on=keys, suffixes=("_base", "_candidate"), validate="one_to_one")
        if len(paired) != len(base) or len(paired) != len(candidate):
            raise ValueError(f"OOF windows differ for {track} {correction}")
        stats = paired_subject_comparison(paired["y_true"], paired["y_prob_base"],
                                          paired["y_prob_candidate"], paired["subject_id"])
        lo, hi = stats.pop("window_pr_delta_bootstrap_95ci")
        results.append({"track": track, "correction": correction, **stats,
                        "window_pr_delta_ci95_low": lo, "window_pr_delta_ci95_high": hi})
        print(f"PHASE1_BOOTSTRAP {track} {correction}", flush=True)
    output = root / "stage3_ablation" / f"phase1_paired_{track}.csv"
    pd.DataFrame(results).to_csv(output, index=False)
    volume.commit()
    return {"path": str(output), "comparisons": len(results)}


@app.function(image=image, cpu=1, memory=2048, timeout=14400)
def phase2(dw_correction: str, rtm_correction: str) -> dict:
    """Evaluate quality-only and each applicable feature addition in parallel."""
    jobs = [
        {"track": track, "correction": correction, "feature_blocks": [block],
         "model": model, "seed": 42, "exp_id": _feature_run_id(track, correction, model, block),
         "input_variant": "raw_mask" if correction == "C0_raw" else "clean_causal"}
        for track, correction in (("dwpose_m_lb8", dw_correction), ("rtmpose_m_lb4", rtm_correction))
        for block in (("Q_only", "FE1", "FE2", "FE3", "FE4", "FE5", "FE6")
                      if track == "dwpose_m_lb8" else ("Q_only", "FE1", "FE2", "FE4", "FE5", "FE6"))
        for model in ("logreg", "catboost")
    ]
    return _run_parallel(jobs, "PHASE2")


@app.function(image=image, volumes={"/vol": volume}, cpu=4, memory=8192, timeout=7200)
def analyze_phase2(dw_correction: str, rtm_correction: str) -> dict:
    """Rank feature additions for exploration, without claiming unbiased selection."""
    import pandas as pd
    from src.artifacts import atomic_write_json
    from src.postprocess import evaluate_nested_loso_postprocess, load_clean68_trials_meta
    from src.stage3_selection import correction_gate

    volume.reload()
    trials = load_clean68_trials_meta("/vol/data")
    first = json.loads(Path("/vol/runs/stage3_ablation/phase1_exploratory_selection.json").read_text())
    result = {"warning": first["warning"], "tracks": {}}
    for track, correction in (("dwpose_m_lb8", dw_correction), ("rtmpose_m_lb4", rtm_correction)):
        baseline = first["tracks"][track]["rows"][correction]
        rows, gates = {}, {}
        applicable = (["FE1", "FE2", "FE3", "FE4", "FE5", "FE6"]
                      if track == "dwpose_m_lb8" else ["FE1", "FE2", "FE4", "FE5", "FE6"])
        for block in ["Q_only", *applicable]:
            root = Path("/vol/runs") / _feature_run_id(track, correction, "catboost", block)
            summary = json.loads((root / "metrics_summary.json").read_text())
            if summary["completed_folds"] != 33:
                raise ValueError(f"Incomplete LOSO output: {root}")
            metrics = summary["cohorts"]["clean68"]
            pp = evaluate_nested_loso_postprocess(pd.read_csv(root / "oof_predictions.csv"), trials)
            rows[block] = {
                "window_pr_auc": metrics["window_oof"]["pr_auc"],
                "patient_pr_auc": metrics["patient_level"]["pr_auc"]["mean"],
                "episode_f1": pp["pp_episode_f1"],
                "false_alarm_per_hour": pp["pp_fa_per_hour"],
                "fog_free_specificity": pp["pp_fog_free_spec_mean"],
            }
            if block != "Q_only":
                gates[block] = correction_gate(rows[block], baseline)
            print(f"ANALYZED_FEATURE {track} {block}", flush=True)
        order = sorted(applicable, key=lambda b: rows[b]["window_pr_auc"], reverse=True)
        result["tracks"][track] = {"baseline": baseline, "rows": rows, "gates": gates, "order": order}
    target = Path("/vol/runs/stage3_ablation/phase2_exploratory_selection.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, result)
    volume.commit()
    print("PHASE2_SELECTION " + json.dumps(result), flush=True)
    return result


@app.function(image=image, cpu=1, memory=2048, timeout=14400)
def phase2_combinations(dw_correction: str, rtm_correction: str, dw_order: str, rtm_order: str) -> dict:
    """Run unique cumulative and leave-one-block-out CatBoost designs."""
    from src.stage3_ablation_runner import _feature_selections

    jobs = []
    for track, correction, text in (("dwpose_m_lb8", dw_correction, dw_order),
                                    ("rtmpose_m_lb4", rtm_correction, rtm_order)):
        order = text.split(",")
        expected = {"FE1", "FE2", "FE4", "FE5", "FE6"} | ({"FE3"} if track == "dwpose_m_lb8" else set())
        if len(order) != len(expected) or set(order) != expected:
            raise ValueError(f"Feature order for {track} must contain exactly {sorted(expected)}")
        specs = ["+".join(order[:i]) for i in range(2, len(order) + 1)]
        specs.extend("+".join(x for x in order if x != removed) for removed in order)
        unique = {label: spec for spec in specs for label, _ in _feature_selections(spec)}
        for spec in unique.values():
            jobs.append({"track": track, "correction": correction, "feature_blocks": [spec],
                         "model": "catboost", "seed": 42, "exp_id": _feature_run_id(track, correction, "catboost", spec),
                         "input_variant": "raw_mask" if correction == "C0_raw" else "clean_causal"})
    return _run_parallel(jobs, "PHASE2_COMBINATIONS")


@app.function(image=image, volumes={"/vol": volume}, cpu=4, memory=8192, timeout=7200)
def analyze_combinations() -> dict:
    """Evaluate completed waterfall/LOO runs and compute paired subject uncertainty."""
    import pandas as pd
    from src.artifacts import atomic_write_json
    from src.postprocess import evaluate_nested_loso_postprocess, load_clean68_trials_meta
    from src.stage3_ablation_runner import _exp_id, _feature_selections
    from src.stage3_selection import correction_gate
    from src.stage3_stats import paired_subject_comparison

    volume.reload()
    trials = load_clean68_trials_meta("/vol/data")
    additions = json.loads(Path("/vol/runs/stage3_ablation/phase2_exploratory_selection.json").read_text())
    selected = {"warning": additions["warning"], "tracks": {}}
    table, errors = [], []
    for track in ("dwpose_m_lb8", "rtmpose_m_lb4"):
        correction, data = "C_base", additions["tracks"][track]
        order, baseline = data["order"], data["baseline"]
        table.append({"track": track, "selection": "B0", **baseline})
        table.append({"track": track, "selection": "Q_only", **data["rows"]["Q_only"]})
        specs = ["+".join(order[:i]) for i in range(2, len(order) + 1)]
        specs.extend("+".join(x for x in order if x != removed) for removed in order)
        labels = {label: chosen for spec in specs for label, chosen in _feature_selections(spec)}
        rows = {f"B0+{key}": value for key, value in data["rows"].items() if key != "Q_only"}
        run_ids = {f"B0+{key}": _feature_run_id(track, correction, "catboost", f"B0+{key}")
                   for key in data["rows"] if key != "Q_only"}
        for label in labels:
            run_id = _feature_run_id(track, correction, "catboost", label)
            root = Path("/vol/runs") / run_id
            summary = json.loads((root / "metrics_summary.json").read_text())
            if summary["completed_folds"] != 33:
                raise ValueError(f"Incomplete LOSO output: {root}")
            metric = summary["cohorts"]["clean68"]
            pp = evaluate_nested_loso_postprocess(pd.read_csv(root / "oof_predictions.csv"), trials)
            rows[label] = {
                "window_pr_auc": metric["window_oof"]["pr_auc"],
                "patient_pr_auc": metric["patient_level"]["pr_auc"]["mean"],
                "episode_f1": pp["pp_episode_f1"], "false_alarm_per_hour": pp["pp_fa_per_hour"],
                "fog_free_specificity": pp["pp_fog_free_spec_mean"],
            }
            run_ids[label] = run_id
            print(f"ANALYZED_COMBINATION {track} {label}", flush=True)
        full = _feature_selections("+".join(order))[0][0]
        redundant = []
        for block in order:
            without = _feature_selections("+".join(x for x in order if x != block))[0][0]
            if (rows[without]["window_pr_auc"] > rows[full]["window_pr_auc"] and
                    rows[without]["patient_pr_auc"] > rows[full]["patient_pr_auc"]):
                redundant.append(block)
        candidates = []
        for label, metrics in rows.items():
            gate = correction_gate(metrics, baseline)
            table.append({"track": track, "selection": label, **metrics, **gate})
            if gate["keep"] and not set(label.split("+")) & set(redundant):
                candidates.append(label)
        best = max(candidates, key=lambda x: rows[x]["window_pr_auc"]) if candidates else "B0"
        base_id = _exp_id(track, correction, "catboost", "B0")
        best_id = run_ids[best] if best != "B0" else base_id
        base_df = pd.read_csv(Path("/vol/runs") / base_id / "oof_predictions.csv")
        best_df = pd.read_csv(Path("/vol/runs") / best_id / "oof_predictions.csv")
        keys = ["subject_id", "trial_name", "win_start", "win_end", "y_true"]
        paired = base_df.merge(best_df, on=keys, suffixes=("_base", "_best"), validate="one_to_one")
        if len(paired) != len(base_df) or len(paired) != len(best_df):
            raise ValueError(f"OOF windows not aligned for {track}")
        stats = paired_subject_comparison(paired["y_true"], paired["y_prob_base"],
                                          paired["y_prob_best"], paired["subject_id"])
        from src.metrics import compute_window_metrics
        no_fog = set(paired.groupby("subject_id")["y_true"].max().loc[lambda x: x == 0].index)
        for sid in sorted(no_fog | {5, 14, 21, 23, 34, 35}):
            part = paired[paired["subject_id"] == sid]
            if not len(part):
                continue
            record = {"track": track, "subject_id": int(sid), "windows": len(part),
                      "fog_free_subject": sid in no_fog}
            for name in ("base", "best"):
                prediction = part[f"y_pred_{name}"]
                metric = compute_window_metrics(part.y_true.to_numpy(), part[f"y_prob_{name}"].to_numpy(),
                                                prediction.to_numpy())
                record.update({f"{name}_threshold": float(part[f"chosen_threshold_{name}"].iloc[0]),
                               f"{name}_fp_windows": int(((part.y_true == 0) & (prediction == 1)).sum()),
                               f"{name}_fn_windows": int(((part.y_true == 1) & (prediction == 0)).sum()),
                               f"{name}_window_recall": metric["recall"], f"{name}_window_f1": metric["f1"],
                               f"{name}_window_specificity": metric["specificity"]})
            errors.append(record)
        selected["tracks"][track] = {"chosen_exploratory": best, "run_id": best_id,
                                     "redundant_blocks": redundant, "paired_subject_comparison": stats}
    out = Path("/vol/runs/stage3_ablation")
    atomic_write_json(out / "phase2_final_exploratory_selection.json", selected)
    pd.DataFrame(table).to_csv(out / "stage3_phase2_feature_ablation.csv", index=False)
    pd.DataFrame(errors).to_csv(out / "stage3_targeted_error_slices.csv", index=False)
    volume.commit()
    print("FEATURE_COMBINATIONS_SELECTION " + json.dumps(selected), flush=True)
    return selected


@app.function(image=image, cpu=1, memory=2048, timeout=14400, volumes={"/vol": volume})
def phase3_xgboost() -> dict:
    """Run XGBoost on the selected designs for each track."""
    volume.reload()
    selected = json.loads(Path("/vol/runs/stage3_ablation/phase2_final_exploratory_selection.json").read_text())
    jobs = [{"track": track, "correction": "C_base",
             "feature_blocks": [value["chosen_exploratory"]], "model": "xgboost",
             "exp_id": _feature_run_id(track, "C_base", "xgboost", value["chosen_exploratory"]),
             "seed": 42, "input_variant": "clean_causal"}
            for track, value in selected["tracks"].items()]
    return _run_parallel(jobs, "PHASE3_XGBOOST")


@app.function(image=image, cpu=4, memory=8192, timeout=14400, volumes={"/vol": volume})
def run_nested(kwargs: dict) -> dict:
    from src.stage3_nested import run_nested_threshold
    volume.reload()
    return run_nested_threshold("/vol/data", "/vol/runs", modal_vol=volume, **kwargs)


@app.function(image=image, cpu=1, memory=2048, timeout=21600, volumes={"/vol": volume})
def phase3_nested(models: str = "catboost,xgboost", feature_override: str = "") -> dict:
    """Calibrate thresholds using four disjoint inner OOF groups per outer subject."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from src.stage3_ablation_runner import _exp_id

    volume.reload()
    selected = json.loads(Path("/vol/runs/stage3_ablation/phase2_final_exploratory_selection.json").read_text())
    jobs = []
    model_names = models.split(",")
    if not model_names or set(model_names) - {"catboost", "xgboost"}:
        raise ValueError("models must be catboost and/or xgboost")
    for track, value in selected["tracks"].items():
        selection = feature_override or value["chosen_exploratory"]
        for model in model_names:
            jobs.append({"track": track, "correction": "C_base", "feature_selection": selection,
                         "model": model, "source_run": _feature_run_id(track, "C_base", model, selection)})
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run_nested.remote, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            result = future.result()
            results.append({"job": job, "result": result})
            print("NESTED_DONE " + json.dumps(results[-1], default=str), flush=True)
    return {"completed": len(results), "results": results}


@app.function(image=image, cpu=4, memory=8192, timeout=14400, volumes={"/vol": volume})
def run_shap(track: str, selection: str, run_id: str) -> dict:
    from src.stage3_shap import export_oof_shap
    volume.reload()
    result = export_oof_shap("/vol/data", "/vol/runs", "/vol/runs/stage3_ablation",
                             track=track, run_id=run_id, selection=selection)
    volume.commit()
    return result


@app.function(image=image, cpu=1, memory=2048, timeout=14400, volumes={"/vol": volume})
def phase3_shap() -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    volume.reload()
    selected = json.loads(Path("/vol/runs/stage3_ablation/phase2_final_exploratory_selection.json").read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_shap.remote, track, val["chosen_exploratory"], val["run_id"])
                   for track, val in selected["tracks"].items()]
        results = [future.result() for future in as_completed(futures)]
    print("SHAP_DONE " + json.dumps(results), flush=True)
    return {"results": results}


@app.function(image=image, cpu=4, memory=8192, timeout=7200, volumes={"/vol": volume})
def phase3_ensembles() -> dict:
    """Reuse unchanged C_base sequence runs; OOF ensemble calibration is exploratory."""
    import pandas as pd
    from src.artifacts import atomic_write_json
    from src.metrics import evaluate_oof_dataframe
    from src.postprocess import _build_ensemble_oof, evaluate_nested_loso_postprocess, load_clean68_trials_meta

    volume.reload()
    selected = json.loads(Path("/vol/runs/stage3_ablation/phase2_final_exploratory_selection.json").read_text())
    trials = load_clean68_trials_meta("/vol/data")
    results = {}
    for track, value in selected["tracks"].items():
        for mode in ("causal_architecture", "acausal_architecture"):
            neural = "mstcn_causal" if mode == "causal_architecture" else "mstcn_acausal"
            members = [value["run_id"], f"s2_{track}_clean_multirocket", f"s2_{track}_clean_{neural}"]
            frame = _build_ensemble_oof(Path("/vol/runs"), members)
            if frame is None:
                raise FileNotFoundError(f"Missing ensemble member in {members}")
            metrics, flat, subject = evaluate_oof_dataframe(frame, trials, n_bootstrap=1000, seed=42)
            pp = evaluate_nested_loso_postprocess(frame, trials)
            out = Path("/vol/runs") / f"ens_s3_{mode}_{track}"
            out.mkdir(parents=True, exist_ok=True)
            frame.to_csv(out / "oof_predictions.csv", index=False)
            pd.DataFrame(flat).to_csv(out / "metrics_summary.csv", index=False)
            pd.DataFrame(subject).to_csv(out / "per_subject_metrics.csv", index=False)
            atomic_write_json(out / "metrics_summary.json", {**metrics, "members": members,
                "warning": "Exploratory: ensemble threshold and postprocessing reuse cross-fitted OOF predictions. Clean input uses future data and is offline, even for causal architectures."})
            atomic_write_json(out / "postprocess_metrics.json", pp)
            results[f"{mode}_{track}"] = {"window": metrics["cohorts"]["clean68"]["window_oof"],
                                          "postprocess": pp, "members": members}
            print(f"ENSEMBLE_DONE {mode} {track}", flush=True)
    atomic_write_json(Path("/vol/runs/stage3_ablation/stage3_ensemble_summary.json"), results)
    volume.commit()
    return results


@app.function(image=image, cpu=4, memory=8192, timeout=7200, volumes={"/vol": volume})
def phase2_top_ranking_stats() -> dict:
    """Quantify the best ranking score, even if it fails clinical selection gates."""
    import pandas as pd
    from src.artifacts import atomic_write_json
    from src.stage3_stats import paired_subject_comparison
    volume.reload()
    root = Path("/vol/runs")
    ablations = pd.read_csv(root / "stage3_ablation/stage3_phase2_feature_ablation.csv")
    results = {}
    keys = ["subject_id", "trial_name", "win_start", "win_end", "y_true"]
    for track in ("dwpose_m_lb8", "rtmpose_m_lb4"):
        subset = ablations[(ablations.track == track) & (ablations.selection != "Q_only")]
        best = subset.loc[subset.window_pr_auc.idxmax()]
        selection = best["selection"]
        base = pd.read_csv(root / _feature_run_id(track, "C_base", "catboost", "B0") / "oof_predictions.csv")
        candidate = pd.read_csv(root / _feature_run_id(track, "C_base", "catboost", selection) / "oof_predictions.csv")
        paired = base.merge(candidate, on=keys, suffixes=("_base", "_candidate"), validate="one_to_one")
        if len(paired) != len(base) or len(paired) != len(candidate):
            raise ValueError(f"OOF windows differ for {track}")
        stats = paired_subject_comparison(paired.y_true, paired.y_prob_base, paired.y_prob_candidate,
                                          paired.subject_id)
        results[track] = {"selection": selection, "passes_gates": str(best["keep"]).lower() == "true",
                          "episode_f1": float(best["episode_f1"]), "false_alarm_per_hour": float(best["false_alarm_per_hour"]),
                          "comparison": stats}
        print(f"TOP_RANKING_STATS {track} {selection}", flush=True)
    atomic_write_json(root / "stage3_ablation/stage3_top_ranking_exploratory.json", results)
    volume.commit()
    return results


@app.function(image=image, cpu=4, memory=8192, timeout=7200, volumes={"/vol": volume})
def phase3_threshold_stats() -> dict:
    """Compare F1 changes from inner-val to strict inner-OOF thresholds."""
    import numpy as np
    import pandas as pd
    from src.stage3_stats import paired_threshold_comparison
    volume.reload()
    root = Path("/vol/runs")
    selected = json.loads((root / "stage3_ablation/phase2_final_exploratory_selection.json").read_text())
    keys = ["subject_id", "trial_name", "win_start", "win_end", "y_true"]
    rows = []
    for track, value in selected["tracks"].items():
        designs = [(model, value["chosen_exploratory"]) for model in ("catboost", "xgboost")]
        if value["chosen_exploratory"] != "B0+FE2":
            designs.append(("catboost", "B0+FE2"))
        for model, selection in designs:
            run_id = _feature_run_id(track, "C_base", model, selection)
            base = pd.read_csv(root / run_id / "oof_predictions.csv")
            nested = pd.read_csv(root / (run_id + "_nested_threshold") / "oof_predictions.csv")
            paired = base.merge(nested, on=keys, suffixes=("_base", "_nested"), validate="one_to_one")
            if len(paired) != len(base) or len(paired) != len(nested) or not np.allclose(paired.y_prob_base, paired.y_prob_nested):
                raise ValueError(f"Nested predictions differ from source for {run_id}")
            stats = paired_threshold_comparison(paired.y_true, paired.y_pred_base, paired.y_pred_nested, paired.subject_id)
            rows.append({"track": track, "model": model, "selection": selection, **stats})
            print(f"THRESHOLD_STATS {track} {model}", flush=True)
    path = root / "stage3_ablation/stage3_nested_threshold_stats.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    from src.metrics import compute_window_metrics
    comparisons, slices = [], []
    for track in selected["tracks"]:
        run0 = _feature_run_id(track, "C_base", "catboost", "B0") + "_nested_threshold"
        run2 = _feature_run_id(track, "C_base", "catboost", "B0+FE2") + "_nested_threshold"
        base = pd.read_csv(root / run0 / "oof_predictions.csv")
        feature = pd.read_csv(root / run2 / "oof_predictions.csv")
        paired = base.merge(feature, on=keys, suffixes=("_base", "_fe2"), validate="one_to_one")
        if len(paired) != len(base) or len(paired) != len(feature):
            raise ValueError(f"FE2 nested windows differ for {track}")
        metrics = paired_threshold_comparison(paired.y_true, paired.y_pred_base, paired.y_pred_fe2, paired.subject_id)
        ep0 = json.loads((root / run0 / "metrics_summary.json").read_text())["cohorts"]["clean68"]["episode_level"]
        ep2 = json.loads((root / run2 / "metrics_summary.json").read_text())["cohorts"]["clean68"]["episode_level"]
        comparisons.append({"track": track, **metrics,
                            "base_episode_f1": ep0["event_f1"], "fe2_episode_f1": ep2["event_f1"],
                            "base_false_alarm_per_hour": ep0["fa_per_hour"], "fe2_false_alarm_per_hour": ep2["fa_per_hour"]})
        for sid, part in paired.groupby("subject_id"):
            record = {"track": track, "subject_id": int(sid), "windows": len(part),
                      "fog_free_subject": not bool(part.y_true.any())}
            for name in ("base", "fe2"):
                pred = part[f"y_pred_{name}"]
                metric = compute_window_metrics(part.y_true.to_numpy(), part[f"y_prob_{name}"].to_numpy(), pred.to_numpy())
                record.update({f"{name}_threshold": float(part[f"chosen_threshold_{name}"].iloc[0]),
                               f"{name}_fp_windows": int(((part.y_true == 0) & (pred == 1)).sum()),
                               f"{name}_fn_windows": int(((part.y_true == 1) & (pred == 0)).sum()),
                               f"{name}_window_recall": metric["recall"], f"{name}_window_f1": metric["f1"],
                               f"{name}_window_specificity": metric["specificity"]})
            slices.append(record)
    pd.DataFrame(comparisons).to_csv(root / "stage3_ablation/stage3_fe2_vs_baseline_nested.csv", index=False)
    pd.DataFrame(slices).to_csv(root / "stage3_ablation/stage3_fe2_subject_comparison.csv", index=False)
    volume.commit()
    return {"path": str(path), "comparisons": len(rows)}


@app.function(image=image, cpu=2, memory=4096, timeout=7200, volumes={"/vol": volume})
def export_stage3_runs() -> dict:
    """Bundle reproducible result tables and OOF predictions without model weights."""
    import os
    import zipfile
    import pandas as pd
    from src.stage3_ablation_runner import _exp_id
    volume.reload()
    root = Path("/vol/runs")
    out = root / "stage3_ablation"
    table = pd.read_csv(out / "stage3_phase2_feature_ablation.csv")
    selected = json.loads((out / "phase2_final_exploratory_selection.json").read_text())
    run_ids = set()
    for track, value in selected["tracks"].items():
        for correction in ("C0_raw", "C_base", "C1a", "C1b", "C2v3", "C3", "C4"):
            for model in ("logreg", "catboost"):
                run_ids.add(_exp_id(track, correction, model, "B0"))
        track_table = table[table.track == track]
        for label in track_table.selection:
            run_ids.add(_feature_run_id(track, "C_base", "catboost", label))
            if label == "Q_only" or label.count("+") == 1:
                run_ids.add(_feature_run_id(track, "C_base", "logreg", label))
        for model in ("catboost", "xgboost"):
            source = _feature_run_id(track, "C_base", model, value["chosen_exploratory"])
            run_ids.update((source, source + "_nested_threshold"))
        run_ids.add(_feature_run_id(track, "C_base", "catboost", "B0+FE2") + "_nested_threshold")
        for model in ("multirocket", "mstcn_causal", "mstcn_acausal"):
            run_ids.add(f"s2_{track}_clean_{model}")
        for mode in ("causal_architecture", "acausal_architecture"):
            run_ids.add(f"ens_s3_{mode}_{track}")
    files = ("config.json", "experiment.yaml", "metrics_summary.json", "metrics_summary.csv",
             "per_fold_metrics.csv", "per_subject_metrics.csv", "fold_model_metrics.csv",
             "oof_predictions.csv", "oof_predictions.parquet", "nested_thresholds.json",
             "postprocess_metrics.json", "run_status.json")
    target = out / "stage3_results_no_weights.zip"
    temp = out / "stage3_results_no_weights.zip.tmp"
    missing, included = [], []
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for run_id in sorted(run_ids):
            folder = root / run_id
            if not folder.is_dir():
                missing.append(run_id)
                continue
            included.append(run_id)
            for filename in files:
                path = folder / filename
                if path.is_file():
                    archive.write(path, f"runs/{run_id}/{filename}")
        for path in sorted(out.iterdir()):
            if path.is_file() and path.suffix in (".json", ".csv"):
                archive.write(path, f"summary/{path.name}")
        archive.writestr("manifest.json", json.dumps({"included_runs": included, "missing_runs": missing,
            "note": "No model weights or raw pose arrays. Feature selection and temporal postprocessing are exploratory."},
            indent=2))
    if missing:
        raise FileNotFoundError(f"Missing results, archive not published: {missing}")
    os.replace(temp, target)
    volume.commit()
    print(f"EXPORT_STAGE3 runs={len(included)} bytes={target.stat().st_size}", flush=True)
    return {"path": str(target), "runs": len(included), "bytes": target.stat().st_size}


@app.local_entrypoint()
def main(track: str, correction: str, feature_blocks: str, model: str, gpu: bool = False,
         seed: int = 42, exp_id: str = "", folds: str = ""):
    kwargs = {"track": track, "correction": correction,
              "feature_blocks": [x for x in feature_blocks.split(",") if x],
              "model": model, "seed": seed,
              "input_variant": "raw_mask" if correction == "C0_raw" else "clean_causal"}
    if exp_id:
        kwargs["exp_id"] = exp_id
    if folds:
        kwargs["folds"] = [int(x) for x in folds.split(",")]
    result = (run_gpu if gpu else run_cpu).remote(kwargs)
    print("STAGE3_RUN_DONE " + json.dumps(result, default=str), flush=True)
