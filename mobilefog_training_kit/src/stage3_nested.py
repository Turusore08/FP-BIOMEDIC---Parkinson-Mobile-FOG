"""Per-outer-subject grouped inner-OOF threshold calibration for Stage 3."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .artifacts import atomic_write_json, commit_volume
from .data_loader import split_inner_subjects
from .metrics import evaluate_oof_dataframe, select_best_threshold
from .models_tabular import _predict_probs
from .stage3_ablation_runner import _build_design, _corrected_windows, _feature_matrix, _feature_selections, _fit_model


def inner_oof_groups(subject_ids, has_fog, outer_subject, *, seed=42):
    """Four patient-disjoint inner OOF folds, excluding the outer test patient."""
    subjects = np.asarray(sorted(int(x) for x in subject_ids if int(x) != int(outer_subject)))
    labels = np.asarray([int(bool(has_fog[int(s)])) for s in subjects])
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    return [(subjects[train].tolist(), subjects[held].tolist())
            for train, held in splitter.split(subjects, labels)]


def run_nested_threshold(data_dir, runs_root, *, track, correction, feature_selection,
                         model, source_run, seed=42, modal_vol=None):
    """Recalibrate existing outer OOF scores using only nested training-subject OOF.

    Each inner OOF model receives an independent train-only validation split for
    early stopping and a further disjoint held-out group for threshold calibration.
    The final model's stored outer-test probabilities are not retrained or changed.
    """
    source = Path(runs_root) / source_run
    output = Path(runs_root) / f'{source_run}_nested_threshold'
    output.mkdir(parents=True, exist_ok=True)
    ds, bbox = _corrected_windows(data_dir, track, correction, input_variant='clean_causal',
                                  cohort='clean68', fps=30.0)
    selections = _feature_selections(feature_selection)
    if len(selections) != 1:
        raise ValueError('Nested calibration requires exactly one feature design')
    selection, additions = selections[0]
    base_x, base_names, blocks, meta = _feature_matrix(ds, bbox, 30.0, stage3=selection != 'B0')
    all_subjects = sorted(int(x) for x in np.unique(ds.subject_id))
    if len(all_subjects) != 33:
        raise ValueError('Expected 33 subjects in clean68')
    by_subject = {s: int(np.any(ds.y[ds.subject_id == s] == 1)) for s in all_subjects}
    source_df = pd.read_csv(source / 'oof_predictions.csv')
    if set(source_df.subject_id.unique()) != set(all_subjects):
        raise ValueError('Source OOF does not include each outer test subject')
    threshold_file = output / 'nested_thresholds.json'
    thresholds = json.loads(threshold_file.read_text()) if threshold_file.is_file() else {}
    for pos, outer in enumerate(all_subjects, 1):
        if str(outer) in thresholds:
            continue
        inner_probs = np.full(len(ds.y), np.nan, dtype=np.float32)
        groups = inner_oof_groups(all_subjects, by_subject, outer, seed=seed + outer)
        for index, (inner_train, inner_held) in enumerate(groups):
            fit, val = split_inner_subjects(inner_train, by_subject, test_subject_id=outer,
                                            seed=seed + outer * 11 + index, val_fraction=.20)
            if (set(fit) & set(val) or set(fit) & set(inner_held) or
                    set(val) & set(inner_held) or outer in fit + val + inner_held):
                raise ValueError('Nested patient groups overlap')
            tr = np.isin(ds.subject_id, fit)
            va = np.isin(ds.subject_id, val)
            held = np.isin(ds.subject_id, inner_held)
            x, names, _ = _build_design(ds, base_x, base_names, blocks, meta, selection, additions, tr)
            clf, prep, _, _ = _fit_model(model, x[tr], ds.y[tr], x[va], ds.y[va], seed, names, 'cpu')
            inner_probs[held] = _predict_probs(model, clf, prep, x[held])
        eligible = ds.subject_id != outer
        if not np.isfinite(inner_probs[eligible]).all() or np.isfinite(inner_probs[~eligible]).any():
            raise ValueError('Inner OOF predictions are incomplete or include the outer patient')
        thresholds[str(outer)] = float(select_best_threshold(ds.y[eligible], inner_probs[eligible]))
        atomic_write_json(threshold_file, thresholds)
        commit_volume(modal_vol)
        print(f'NESTED [{pos}/33] {track} {model} outer={outer} threshold={thresholds[str(outer)]:.2f}', flush=True)
    source_df['chosen_threshold'] = source_df.subject_id.map(lambda s: thresholds[str(int(s))])
    source_df['y_pred'] = (source_df.y_prob >= source_df.chosen_threshold).astype(np.int8)
    summary, summary_rows, per_subject = evaluate_oof_dataframe(source_df, ds.trials_meta, n_bootstrap=1000, seed=seed)
    summary.update({'source_run': source_run, 'calibration': '4-fold grouped inner OOF per outer patient',
                    'outer_folds': 33, 'feature_selection': selection, 'model': model,
                    'warning': 'Feature set may have been selected using these outer OOF results; score is exploratory.'})
    source_df.to_csv(output / 'oof_predictions.csv', index=False)
    pd.DataFrame(summary_rows).to_csv(output / 'metrics_summary.csv', index=False)
    pd.DataFrame(per_subject).to_csv(output / 'per_subject_metrics.csv', index=False)
    atomic_write_json(output / 'metrics_summary.json', summary)
    commit_volume(modal_vol)
    return {'output': str(output), 'thresholds': len(thresholds),
            'window': summary['cohorts']['clean68']['window_oof'],
            'episode': summary['cohorts']['clean68']['episode_level']}
