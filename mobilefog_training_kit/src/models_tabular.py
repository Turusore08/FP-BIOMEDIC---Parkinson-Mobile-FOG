"""Zero-leakage LOSO tabular classifier trainer (LogReg, LightGBM, XGBoost, CatBoost)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .artifacts import ExperimentStore, commit_volume
from .data_loader import WindowedPoseDataset, split_inner_subjects
from .features import extract_tabular_features
from .metrics import compute_window_metrics, select_best_threshold

TABULAR_MODELS = ("logreg", "lightgbm", "xgboost", "catboost")


def _fit_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[Any, Any, list[dict[str, Any]], float]:
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    X_tr_proc = scaler.fit_transform(imputer.fit_transform(X_tr))
    X_val_proc = scaler.transform(imputer.transform(X_val))

    best_c = 1.0
    best_model = None
    best_score = -1.0
    history: list[dict[str, Any]] = []
    can_score = len(np.unique(y_val)) == 2

    for idx, c_val in enumerate((0.03, 0.1, 0.3, 1.0, 3.0), start=1):
        clf = LogisticRegression(
            C=c_val,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
            solver="lbfgs",
        )
        clf.fit(X_tr_proc, y_tr)
        val_prob = clf.predict_proba(X_val_proc)[:, 1]
        score = float(average_precision_score(y_val, val_prob)) if can_score else float(clf.score(X_val_proc, y_val))
        history.append({"step": idx, "C": c_val, "val_pr_auc": score})
        if score > best_score:
            best_score = score
            best_c = c_val
            best_model = clf

    preprocess = Pipeline([("imputer", imputer), ("scaler", scaler)])
    return best_model, preprocess, history, best_score


def _fit_lightgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    feature_names: list[str],
) -> tuple[Any, dict[str, Any], list[dict[str, Any]], float]:
    import lightgbm as lgb

    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    scale_pos = min(float(neg / max(1, pos)), 10.0)
    clf = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(
        X_tr,
        y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    evals = clf.evals_result_.get("valid_0", {})
    ap_curve = evals.get("average_precision") or evals.get("binary_logloss") or []
    history = [{"iteration": i + 1, "val_metric": float(v)} for i, v in enumerate(ap_curve)]
    val_prob = clf.predict_proba(X_val)[:, 1]
    val_ap = float(average_precision_score(y_val, val_prob)) if len(np.unique(y_val)) == 2 else 0.0
    preprocess = {"type": "native_nan_passthrough", "feature_names": feature_names, "scale_pos_weight": scale_pos}
    return clf, preprocess, history, val_ap


def _fit_xgboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    feature_names: list[str],
) -> tuple[Any, dict[str, Any], list[dict[str, Any]], float]:
    import xgboost as xgb

    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    scale_pos = min(float(neg / max(1, pos)), 10.0)
    clf = xgb.XGBClassifier(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    evals = clf.evals_result().get("validation_0", {})
    ap_curve = evals.get("aucpr") or []
    history = [{"iteration": i + 1, "val_aucpr": float(v)} for i, v in enumerate(ap_curve)]
    val_prob = clf.predict_proba(X_val)[:, 1]
    val_ap = float(average_precision_score(y_val, val_prob)) if len(np.unique(y_val)) == 2 else 0.0
    preprocess = {"type": "native_nan_passthrough", "feature_names": feature_names, "scale_pos_weight": scale_pos}
    return clf, preprocess, history, val_ap


def _fit_catboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    feature_names: list[str],
) -> tuple[Any, dict[str, Any], list[dict[str, Any]], float]:
    from catboost import CatBoostClassifier

    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    scale_pos = min(float(neg / max(1, pos)), 10.0)
    clf = CatBoostClassifier(
        iterations=600,
        learning_rate=0.04,
        depth=6,
        eval_metric="PRAUC",
        scale_pos_weight=scale_pos,
        random_seed=seed,
        thread_count=4,
        verbose=False,
    )
    clf.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=40, verbose=False)
    evals = clf.get_evals_result().get("validation", {})
    ap_curve = evals.get("PRAUC") or []
    history = [{"iteration": i + 1, "val_prauc": float(v)} for i, v in enumerate(ap_curve)]
    val_prob = clf.predict_proba(X_val)[:, 1]
    val_ap = float(average_precision_score(y_val, val_prob)) if len(np.unique(y_val)) == 2 else 0.0
    preprocess = {"type": "native_nan_passthrough", "feature_names": feature_names, "scale_pos_weight": scale_pos}
    return clf, preprocess, history, val_ap


def _predict_probs(model_name: str, model: Any, preprocess: Any, X: np.ndarray) -> np.ndarray:
    if model_name == "logreg":
        X_proc = preprocess.transform(X)
        return model.predict_proba(X_proc)[:, 1].astype(np.float32)
    return model.predict_proba(X)[:, 1].astype(np.float32)


def train_tabular_loso(
    dataset: WindowedPoseDataset,
    store: ExperimentStore,
    *,
    model_name: str,
    folds: list[int],
    all_subjects: list[int],
    seed: int = 42,
    resume: bool = True,
    modal_vol: Any | None = None,
) -> tuple[int, int]:
    """Run zero-leakage LOSO training across requested folds for a tabular classifier."""
    if model_name not in TABULAR_MODELS:
        raise ValueError(f"Unsupported tabular model {model_name!r}; expected one of {TABULAR_MODELS}")

    if resume and all(store.is_fold_done(sid) for sid in folds):
        for sid in folds:
            store.append_log(sid, f"RESUME_SKIP fold_{sid:02d} already complete.")
        return 0, len(folds)

    X_all, feature_names = extract_tabular_features(dataset)
    y_by_subject = {sid: int((dataset.y[dataset.subject_id == sid] == 1).sum()) for sid in all_subjects}
    resumed_skips = 0
    completed_now = 0

    for idx, test_sid in enumerate(folds, start=1):
        if resume and store.is_fold_done(test_sid):
            resumed_skips += 1
            store.append_log(test_sid, f"RESUME_SKIP fold_{test_sid:02d} already complete.")
            continue

        t0 = time.monotonic()
        inner_train_subjs, inner_val_subjs = split_inner_subjects(
            all_subjects, y_by_subject, test_subject_id=test_sid, seed=seed, val_fraction=0.20
        )

        tr_mask = np.isin(dataset.subject_id, inner_train_subjs)
        va_mask = np.isin(dataset.subject_id, inner_val_subjs)
        te_mask = dataset.subject_id == test_sid

        X_tr, y_tr = X_all[tr_mask], dataset.y[tr_mask]
        X_va, y_va = X_all[va_mask], dataset.y[va_mask]
        X_te, y_te = X_all[te_mask], dataset.y[te_mask]

        store.append_log(
            test_sid,
            f"START model={model_name} inner_train={len(inner_train_subjs)} subjs ({tr_mask.sum()}w) "
            f"inner_val={len(inner_val_subjs)} subjs ({va_mask.sum()}w) test=({te_mask.sum()}w)",
        )

        if model_name == "logreg":
            model, preprocess, history, val_score = _fit_logreg(X_tr, y_tr, X_va, y_va, seed)
        elif model_name == "lightgbm":
            model, preprocess, history, val_score = _fit_lightgbm(X_tr, y_tr, X_va, y_va, seed, feature_names)
        elif model_name == "xgboost":
            model, preprocess, history, val_score = _fit_xgboost(X_tr, y_tr, X_va, y_va, seed, feature_names)
        else:
            model, preprocess, history, val_score = _fit_catboost(X_tr, y_tr, X_va, y_va, seed, feature_names)

        val_prob = _predict_probs(model_name, model, preprocess, X_va)
        chosen_thr = select_best_threshold(y_va, val_prob)
        test_prob = _predict_probs(model_name, model, preprocess, X_te)
        test_pred = (test_prob >= chosen_thr).astype(np.int8)

        elapsed = time.monotonic() - t0
        test_win = compute_window_metrics(y_te, test_prob, test_pred)
        fold_metrics = {
            "model": model_name,
            "inner_val_pr_auc": float(val_score),
            "chosen_threshold": float(chosen_thr),
            "elapsed_sec": round(elapsed, 3),
            "n_inner_train_windows": int(tr_mask.sum()),
            "n_inner_val_windows": int(va_mask.sum()),
            "n_test_windows": int(te_mask.sum()),
            "n_test_pos": int((y_te == 1).sum()),
            "test_roc_auc": test_win["roc_auc"],
            "test_pr_auc": test_win["pr_auc"],
            "test_f1": test_win["f1"],
            "test_specificity": test_win["specificity"],
        }

        if history:
            store.save_epoch_history(test_sid, history)
        store.append_log(
            test_sid,
            f"DONE fold_{test_sid:02d} thr={chosen_thr:.2f} val_pr_auc={val_score:.4f} "
            f"test_pr_auc={test_win['pr_auc']} elapsed={elapsed:.2f}s",
        )
        store.finalize_fold(
            test_sid,
            fold_metrics=fold_metrics,
            test_preds={
                "probs": test_prob,
                "preds": test_pred,
                "y_true": y_te.astype(np.int8),
                "subject_id": dataset.subject_id[te_mask],
                "trial_name": dataset.trial_name[te_mask],
                "in_clean68": dataset.in_clean68[te_mask],
                "win_start": dataset.win_start[te_mask],
                "win_end": dataset.win_end[te_mask],
                "usable_flag": dataset.usable_flag[te_mask],
                "chosen_threshold": np.float32(chosen_thr),
            },
            val_preds={
                "probs": val_prob,
                "y_true": y_va.astype(np.int8),
                "subject_id": dataset.subject_id[va_mask],
                "chosen_threshold": np.float32(chosen_thr),
            },
            preprocess_state=preprocess,
            tabular_model=model,
        )
        completed_now += 1
        done_total = sum(1 for sid in all_subjects if store.is_fold_done(sid))
        store.update_run_status(
            {"status": "running", "completed_folds": done_total, "total_folds": len(all_subjects), "last_fold": test_sid}
        )
        store.update_experiment_progress(
            status="running",
            completed_folds=done_total,
            total_folds=len(all_subjects),
            resumed_count=resumed_skips,
        )
        commit_volume(modal_vol)
        print(
            f"[{idx}/{len(folds)}] fold={test_sid:02d} thr={chosen_thr:.2f} "
            f"val_pr_auc={val_score:.4f} test_pr_auc={test_win['pr_auc']} ({elapsed:.1f}s)",
            flush=True,
        )

    return completed_now, resumed_skips
