"""Research inference on preprocessed LB4 windows; does not extract pose from video."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from catboost import CatBoostClassifier
from src.features import extract_tabular_features

HERE = Path(__file__).resolve().parent

def predict(xy, valid_mask, imputed_mask, conf, usable_flag):
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    path = HERE / 'model.cbm'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['model_sha256']:
        raise ValueError('Model hash mismatch')
    xy = np.asarray(xy, dtype=np.float32)
    if xy.ndim != 4 or xy.shape[1:] != (60, 4, 2):
        raise ValueError('xy must have shape (N, 60, 4, 2)')
    shape = xy.shape[:3]
    valid = np.asarray(valid_mask, dtype=bool)
    imputed = np.asarray(imputed_mask, dtype=bool)
    conf = np.asarray(conf, dtype=np.float32)
    usable = np.asarray(usable_flag, dtype=bool)
    if valid.shape != shape or imputed.shape != shape or conf.shape != shape or usable.shape != (len(xy),):
        raise ValueError('Mask, confidence or usable_flag shape mismatch')
    if np.any(valid & ~np.isfinite(xy).all(axis=-1)) or np.any(imputed & ~valid):
        raise ValueError('Invalid valid/imputed mask or coordinates')
    xy = xy.copy(); xy[~valid] = np.nan
    batch = SimpleNamespace(xy=xy, valid_mask=valid, imputed_mask=imputed, conf=conf,
        joint_names=tuple(manifest['joint_names']), usable_flag=usable, transition_mask=None)
    features, names = extract_tabular_features(batch)
    if names != manifest['feature_names']:
        raise ValueError('Feature order does not match the trained model')
    model = CatBoostClassifier(); model.load_model(str(path))
    scores = model.predict_proba(features)[:, 1]
    return {'fog_score': scores, 'fog_prediction': scores >= manifest['threshold'],
            'threshold': manifest['threshold'], 'usable_flag': usable}
