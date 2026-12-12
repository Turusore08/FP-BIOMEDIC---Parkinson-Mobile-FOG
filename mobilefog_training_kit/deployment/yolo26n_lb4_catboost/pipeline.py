"""Offline YOLO keypoints + patient boxes to FoG window scores."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from src.data_loader import _eligible_windows
from .preprocess import _strict_points, _ffill_bfill_anchor, _normalize_hip_free, _causal_clean_trial


def prepare_trial(keypoints, pose_valid, pose_bbox_valid, pose_boxes_xyxy,
                  patient_boxes_xyxy, patient_box_detected, width, height, fps=30):
    """Reproduce frozen-bundle preprocessing. All coordinates are full-frame pixels.

    keypoints is (T,17,3) COCO ordering, (T,6,3) LB6 ordering, or
    (T,4,3) [left knee,right knee,left ankle,right ankle].
    pose_boxes_xyxy are the boxes used for YOLO validity; patient_boxes_xyxy
    are the aligned PatientLock boxes used for normalization. These can differ.
    """
    if not np.isfinite(fps) or round(float(fps)) != 30 or round(2 * float(fps)) != 60:
        raise ValueError('Input must be sampled at 30 Hz; resample before calling')
    points = np.asarray(keypoints, dtype=np.float32)
    if points.ndim != 3 or points.shape[1:] not in ((17,3),(6,3),(4,3)):
        raise ValueError('keypoints must have shape (T,17,3), (T,6,3), or (T,4,3)')
    n = len(points)
    if n < 60 or int(width) <= 0 or int(height) <= 0:
        raise ValueError('At least 60 frames and positive image dimensions are required')
    pvalid = np.asarray(pose_valid, dtype=bool)
    bvalid = np.asarray(pose_bbox_valid, dtype=bool)
    detected = np.asarray(patient_box_detected, dtype=bool)
    pbox = np.asarray(pose_boxes_xyxy, dtype=np.float32)
    bbox = np.asarray(patient_boxes_xyxy, dtype=np.float32)
    if any(a.shape != (n,) for a in (pvalid,bvalid,detected)) or pbox.shape != (n,4) or bbox.shape != (n,4):
        raise ValueError('Masks must be (T,), and boxes must be (T,4)')
    if not np.isfinite(bbox[detected]).all() or not np.isfinite(pbox[bvalid]).all():
        raise ValueError('Detected boxes must contain finite full-frame coordinates')
    xy = points[:, 13:17, :2] if points.shape[1] == 17 else points[:, 2:6, :2] if points.shape[1] == 6 else points[:, :, :2]
    conf = points[:, 13:17, 2] if points.shape[1] == 17 else points[:, 2:6, 2] if points.shape[1] == 6 else points[:, :, 2]
    valid = _strict_points(xy, conf, pvalid & bvalid, pbox, int(width), int(height))
    heights = bbox[detected, 3] - bbox[detected, 1]
    heights = heights[np.isfinite(heights) & (heights > 0)]
    if not len(heights):
        raise ValueError('No detected patient bounding box has positive height')
    scale = float(np.median(heights))
    anchors = _ffill_bfill_anchor(bbox, detected)
    raw = _normalize_hip_free(xy, valid, anchors, scale)
    clean, clean_valid, imputed, rejected, filled = _causal_clean_trial(raw, valid)
    conf = np.where(np.isfinite(conf), conf, 0).astype(np.float32)
    starts = np.arange(0, n - 60 + 1, 30, dtype=np.int32)
    usable = _eligible_windows(clean_valid.all(axis=1), starts)
    def windows(a):
        return np.moveaxis(sliding_window_view(a, 60, axis=0)[starts], -1, 1).copy()
    return {'xy': windows(clean), 'valid_mask': windows(clean_valid),
            'imputed_mask': windows(imputed), 'conf': windows(conf),
            'usable_flag': usable, 'win_start': starts, 'scale_px': scale,
            'spikes_rejected': rejected, 'joint_frames_imputed': filled}


def predict_trial(keypoints, pose_valid, pose_bbox_valid, pose_boxes_xyxy,
                  patient_boxes_xyxy, patient_box_detected, width, height, fps=30):
    from .predict import predict
    batch = prepare_trial(keypoints, pose_valid, pose_bbox_valid, pose_boxes_xyxy,
                          patient_boxes_xyxy, patient_box_detected, width, height, fps)
    result = predict(batch['xy'], batch['valid_mask'], batch['imputed_mask'], batch['conf'], batch['usable_flag'])
    return {'window_start_frame': batch['win_start'], 'window_end_frame_exclusive': batch['win_start'] + 60,
            'fog_score': result['fog_score'], 'fog_prediction': result['fog_prediction'],
            'usable_flag': batch['usable_flag'], 'threshold': result['threshold']}
