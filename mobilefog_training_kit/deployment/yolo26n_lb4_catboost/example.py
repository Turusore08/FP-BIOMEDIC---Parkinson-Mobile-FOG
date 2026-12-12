"""Synthetic example. Run from the training-kit root with python -m deployment.yolo26n_lb4_catboost.example."""
import numpy as np
from .pipeline import predict_trial

def main():
    n, width, height = 90, 640, 480
    keypoints = np.zeros((n, 17, 3), dtype=np.float32)
    phase = np.arange(n, dtype=np.float32) / 30.0
    for joint, x, y in ((13, 280, 280), (14, 360, 280), (15, 280, 390), (16, 360, 390)):
        keypoints[:, joint, 0] = x + 8 * np.sin(phase * 5 + joint)
        keypoints[:, joint, 1] = y
        keypoints[:, joint, 2] = 0.9
    boxes = np.tile(np.array([200, 50, 440, 450], np.float32), (n, 1))
    detected = np.ones(n, dtype=bool)
    out = predict_trial(keypoints=keypoints, pose_valid=detected, pose_bbox_valid=detected,
                        pose_boxes_xyxy=boxes, patient_boxes_xyxy=boxes,
                        patient_box_detected=detected, width=width, height=height)
    for start, end, score, flag, usable in zip(out['window_start_frame'], out['window_end_frame_exclusive'],
                                               out['fog_score'], out['fog_prediction'], out['usable_flag']):
        print(f'frames [{start},{end}) score={score:.4f} prediction={int(flag)} usable={bool(usable)}')

if __name__ == '__main__':
    main()
