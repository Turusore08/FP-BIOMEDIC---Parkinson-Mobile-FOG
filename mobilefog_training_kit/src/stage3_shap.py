"""Out-of-fold CatBoost SHAP using held-out subject windows only."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import Pool

from .data_loader import split_inner_subjects
from .stage3_ablation_runner import _build_design, _corrected_windows, _feature_matrix, _feature_selections


def export_oof_shap(data_dir, runs_root, output_dir, *, track, run_id, selection):
    ds, bbox = _corrected_windows(data_dir, track, 'C_base', input_variant='clean_causal',
                                  cohort='clean68', fps=30.0)
    resolved = _feature_selections(selection)
    if len(resolved) != 1:
        raise ValueError('SHAP requires exactly one feature design')
    label, additions = resolved[0]
    base_x, base_names, blocks, meta = _feature_matrix(ds, bbox, 30.0, stage3=label != 'B0')
    subjects = sorted(int(s) for s in np.unique(ds.subject_id))
    by_subject = {s: int(np.any(ds.y[ds.subject_id == s] == 1)) for s in subjects}
    sums = None
    n_windows = 0
    for subject in subjects:
        fit_ids, _ = split_inner_subjects(subjects, by_subject, test_subject_id=subject, seed=42,
                                          val_fraction=.20)
        x, names, _ = _build_design(ds, base_x, base_names, blocks, meta, label, additions,
                                    np.isin(ds.subject_id, fit_ids))
        test_x = x[ds.subject_id == subject]
        folder = Path(runs_root) / run_id / 'folds' / f'fold_{subject:02d}'
        model = joblib.load(folder / 'model_best.joblib')
        saved = np.load(folder / 'test_preds.npz', allow_pickle=False)
        if not np.allclose(model.predict_proba(test_x)[:, 1], saved['probs'], atol=1e-6):
            raise ValueError(f'SHAP input does not reproduce saved predictions for subject {subject}')
        vals = model.get_feature_importance(Pool(test_x, feature_names=names), type='ShapValues', thread_count=4)
        importance = np.abs(vals[:, :-1]).sum(axis=0)
        sums = importance if sums is None else sums + importance
        n_windows += len(test_x)
        print(f'SHAP {track} subject={subject} windows={len(test_x)}', flush=True)
    table = pd.DataFrame({'feature': names, 'mean_abs_shap': sums / n_windows})
    table = table.sort_values('mean_abs_shap', ascending=False).head(30).reset_index(drop=True)
    table.insert(0, 'rank', np.arange(1, len(table) + 1))
    table['n_oof_windows'] = n_windows
    target = Path(output_dir) / f'stage3_shap_top30_{track}.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    return {'path': str(target), 'subjects': len(subjects), 'windows': n_windows, 'run_id': run_id}
