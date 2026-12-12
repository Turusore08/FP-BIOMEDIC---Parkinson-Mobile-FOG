"""Train the YOLO26n LB4 final research classifier on Modal, using frozen LOSO artifacts."""
from pathlib import Path
import sys

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
from src.modal_runner import app, cpu_tabular_image, vol


@app.function(image=cpu_tabular_image, volumes={'/vol': vol}, cpu=4, memory=8192, timeout=1800)
def train_final():
    import glob, hashlib, json, tempfile
    import joblib
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier
    from src.data_loader import load_track_dataset
    from src.features import extract_tabular_features
    from src.metrics import select_best_threshold

    vol.reload()
    root = '/vol/runs/s1_yolo26n_lb4_clean_catboost'
    oof = pd.read_csv(root + '/oof_predictions.csv')
    data = load_track_dataset('/vol/data', track_id='yolo26n_lb4', input_variant='clean_causal', cohort='clean68')
    assert len(oof) == len(data.y) == 8002 and oof.subject_id.nunique() == 33
    assert not oof.duplicated(['subject_id', 'trial_name', 'win_start']).any()
    expected = pd.DataFrame({'subject_id': data.subject_id, 'trial_name': data.trial_name,
                             'win_start': data.win_start, 'label': data.y})
    audit = expected.merge(oof[['subject_id','trial_name','win_start','y_true']],
                           on=['subject_id','trial_name','win_start'], validate='one_to_one')
    assert len(audit) == len(expected) and (audit.label == audit.y_true).all()
    threshold = select_best_threshold(oof.y_true.to_numpy(), oof.y_prob.to_numpy())
    paths = sorted(glob.glob(root + '/folds/fold_*/model_best.joblib'))
    assert len(paths) == 33
    counts = [int(joblib.load(p).tree_count_) for p in paths]
    iterations = int(np.median(counts))
    X, names = extract_tabular_features(data)
    assert len(names) == 189 and X.shape == (8002, 189)
    npos = int(data.y.sum()); nneg = int(len(data.y) - npos)
    model = CatBoostClassifier(iterations=iterations, learning_rate=0.04, depth=6,
                               eval_metric='PRAUC', scale_pos_weight=min(nneg/max(1,npos),10.0),
                               random_seed=42, thread_count=4, verbose=False, allow_writing_files=False)
    model.fit(X, data.y)
    with tempfile.NamedTemporaryFile(suffix='.cbm') as f:
        model.save_model(f.name, format='cbm')
        model_bytes = Path(f.name).read_bytes()
        reloaded = CatBoostClassifier(); reloaded.load_model(f.name)
    sample = np.zeros((1, len(names)), dtype=np.float32)
    sample[0, 0] = np.nan
    p1 = model.predict_proba(sample)[:, 1]; p2 = reloaded.predict_proba(sample)[:, 1]
    assert np.allclose(p1, p2, rtol=0, atol=1e-12)
    manifest = {'model': 'yolo26n_lb4_catboost_final', 'status': 'research_prototype',
        'track': 'yolo26n_lb4', 'input_variant': 'clean_causal', 'fps': 30,
        'yolo_checkpoint_url': 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt',
        'yolo_checkpoint_sha256': 'eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9',
        'yolo_provenance_note': 'Extraction notebook logs this URL; 71 exported keypoint arrays match its outputs. Original checkpoint hash was not recorded.',
        'window_frames': 60, 'stride_frames': 30, 'joint_names': list(data.joint_names),
        'feature_names': names, 'feature_count': len(names), 'subjects': 33, 'windows': len(data.y),
        'positive_windows': npos, 'negative_windows': nneg, 'seed': 42,
        'iterations': iterations, 'fold_tree_counts': counts,
        'iteration_selection': 'median of 33 saved LOSO fold tree counts',
        'threshold': threshold, 'threshold_selection': 'maximize pooled LOSO OOF window F1 on 0.05-0.95 grid',
        'threshold_caveat': 'selected on same OOF labels; tuned score is not independent validation; final model scores may shift',
        'preprocessing_caveat': 'clean_causal source uses offline interpolation and trial-wide bbox scaling',
        'model_sha256': hashlib.sha256(model_bytes).hexdigest(), 'catboost_version': __import__('catboost').__version__,
        'synthetic_smoke_probability': float(p2[0])}
    return model_bytes, manifest


@app.local_entrypoint()
def build_yolo_final():
    import json
    model, manifest = train_final.remote()
    out = KIT / 'deployment' / 'yolo26n_lb4_catboost'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'model.cbm').write_bytes(model)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('subjects','windows','iterations','threshold','model_sha256')}, indent=2))


@app.function(image=cpu_tabular_image.add_local_dir(str(KIT / 'deployment'), remote_path='/root/deployment'),
              volumes={'/vol': vol}, cpu=2, memory=8192, timeout=300)
def verify_adapter():
    import json
    import numpy as np
    from catboost import CatBoostClassifier
    from src.data_loader import load_track_dataset
    from src.features import extract_tabular_features
    from deployment.yolo26n_lb4_catboost.predict import predict
    vol.reload()
    data = load_track_dataset('/vol/data', track_id='yolo26n_lb4', input_variant='clean_causal', cohort='clean68')
    features, names = extract_tabular_features(data)
    model = CatBoostClassifier(); model.load_model('/root/deployment/yolo26n_lb4_catboost/model.cbm')
    ids = np.linspace(0, len(data.y)-1, 20, dtype=int)
    out = predict(data.xy[ids], data.valid_mask[ids], data.imputed_mask[ids], data.conf[ids], data.usable_flag[ids])
    direct = model.predict_proba(features[ids])[:, 1]
    assert np.allclose(out['fog_score'], direct, rtol=0, atol=1e-12)
    assert (out['fog_prediction'] == (direct >= out['threshold'])).all()
    from deployment.yolo26n_lb4_catboost.example import main as example
    example()
    print(json.dumps({'verified_windows': len(ids), 'max_score_difference': float(np.max(np.abs(out['fog_score']-direct))),
                      'threshold': out['threshold']}))


@app.local_entrypoint()
def verify_yolo_final():
    verify_adapter.remote()
