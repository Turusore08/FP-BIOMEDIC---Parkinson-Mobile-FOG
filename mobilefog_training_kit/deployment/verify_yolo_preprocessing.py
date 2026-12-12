"""Compare fresh keypoint preprocessing to the frozen bundle; no patient data is exported."""
import argparse
from pathlib import Path
import numpy as np
from deployment.yolo26n_lb4_catboost.pipeline import prepare_trial

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--yolo-npz-dir', type=Path, required=True)
    args = parser.parse_args()
    shared = np.load(args.bundle / 'shared_trials.npz', allow_pickle=False)
    track = np.load(args.bundle / 'tracks' / 'yolo26n_lb4.npz', allow_pickle=False)
    checked = 0; windows = 0
    for i, name in enumerate(shared['trial_names']):
        if not shared['in_clean68'][i]:
            continue
        a, b = (int(v) for v in shared['trial_offsets'][i:i+2])
        with np.load(args.yolo_npz_dir / (str(name) + '.npz'), allow_pickle=False) as src:
            got = prepare_trial(src['kps_lb6'], src['pose_valid'], src['bbox_valid'], src['bbox_xyxy'],
                shared['bbox_xyxy_px'][a:b], shared['bbox_detected'][a:b],
                int(shared['widths'][i]), int(shared['heights'][i]), float(shared['fps'][i]))
        starts = got['win_start']
        ix = starts[:,None] + np.arange(60)[None,:] + a
        np.testing.assert_allclose(got['xy'], track['xy_clean_norm'][ix], rtol=0, atol=0, equal_nan=True)
        np.testing.assert_array_equal(got['valid_mask'], track['clean_valid_mask'][ix])
        np.testing.assert_array_equal(got['imputed_mask'], track['imputed_mask'][ix])
        np.testing.assert_allclose(got['conf'], track['conf'][ix], rtol=0, atol=0)
        checked += 1; windows += len(starts)
    print(f'PREPROCESS_PARITY_OK trials={checked} windows={windows}')

if __name__ == '__main__':
    main()
