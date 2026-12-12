# YOLO26n LB4 + CatBoost: offline inference prototype

This package turns a **selected patient's YOLO keypoints and bounding boxes**
into window-level FoG scores. It does not run YOLO, select or track the patient,
or capture video. The reference implementation is Python; a mobile app needs
a Python service or a separately implemented and validated native port.

## Files and installation

- `model.cbm`: final CatBoost model; trained on all 33 clean68 subjects.
- `manifest.json`: exact feature and joint order, threshold, and model SHA-256.
- `pipeline.py`: YOLO keypoint preprocessing, framing, and inference.
- `preprocess.py`: functions copied from the original bundle preparation script.
- `predict.py`: classifier adapter for already prepared LB4 windows.
- `example.py`: executable example using synthetic inputs.
- `../train_yolo_catboost_final.py`: training and inference parity checks on Modal.
- `../verify_yolo_preprocessing.py`: parity check against locally held experiment data.

From `mobilefog_training_kit`, use Python 3.11 and install:

```bash
pip install numpy==1.26.4 scipy==1.14.1 catboost==1.2.7
python -m deployment.yolo26n_lb4_catboost.example
```

The example prints window start/end, FoG score, prediction, and usability.
It contains synthetic values and has no clinical meaning.

## YOLO checkpoint used in the extraction

Use the official Ultralytics `yolo26n-pose.pt` release asset:

`https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt`

SHA-256: `eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9`

For example, on Windows PowerShell:

```powershell
curl.exe -L -o yolo26n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt
Get-FileHash .\yolo26n-pose.pt -Algorithm SHA256
```

The extraction notebook logged that exact download URL and Ultralytics
`8.4.216`; the released asset's SHA-256 was checked against the locally held
weight file. All 71 exported COCO-keypoint arrays match that notebook's raw
outputs exactly. The original extraction did not record a checkpoint hash,
so byte identity of the original file cannot be independently proven. Pin the
release asset and hash above to prevent silent drift. The training data were
produced using 640-pixel input, detection confidence 0.20, 15% PatientLock
crop padding, supervisor masking, and 0.20 IoU matching; matching the weight
alone does not recreate these steps.

## Interface

```python
from deployment.yolo26n_lb4_catboost.pipeline import predict_trial

result = predict_trial(
    keypoints=keypoints,                   # float, T x 17 x 3: x, y, confidence
    pose_valid=pose_valid,                 # bool, T: selected person has pose
    pose_bbox_valid=pose_bbox_valid,       # bool, T: YOLO person box available
    pose_boxes_xyxy=pose_boxes_xyxy,       # float, T x 4: selected YOLO boxes
    patient_boxes_xyxy=patient_boxes_xyxy, # float, T x 4: tracked PatientLock boxes
    patient_box_detected=patient_box_detected, # bool, T
    width=640, height=480, fps=30,
)
```

- All coordinates and boxes are **full-frame pixels** in `[x1,y1,x2,y2]`;
  map crop coordinates back to the original frame before calling.
- Track one patient consistently. `pose_boxes_xyxy` gates keypoint validity;
  `patient_boxes_xyxy` sets the normalization anchor and median scale. They
  are distinct sources in the experiment and may coincide only when appropriate.
- Keypoints support COCO 17-point order, LB6 `[L hip,R hip,L knee,R knee,
  L ankle,R ankle]`, or LB4 `[L knee,R knee,L ankle,R ankle]`, with x/y/conf.
  A missing detection must have its corresponding validity flag set to false.
- Supply every frame at nominal 30 Hz, in order; use a resampling procedure
  if the source is different. At least 60 frames are required. Missing patient
  boxes are filled for normalization as in training; if none are valid, an
  exception is raised.
- `window_start_frame` is inclusive and `window_end_frame_exclusive` is
  exclusive. Each window has 60 frames, with a stride of 30. Scores range from
  0 to 1; `fog_prediction` compares them with `threshold`. For `usable_flag`
  false, treat the output as **insufficient pose**, not a confirmed negative.

The preprocessing applies the original 0.2 confidence/ROI rule, trial-median
height scaling, bottom-center anchor, spike rejection, and short-gap filling.
It processes all video windows. Training evaluation used only windows covered
by the IMU annotation interval, so arbitrary unannotated video is not equivalent.

## Boundaries and evaluation

This is an **offline** pipeline: the full trial determines median height and
short-gap interpolation may use future frames. The model has not been validated
on new camera recordings, as a real-time detector, or on a mobile device.
Original extraction used PatientLock boxes and the Turusore YOLO output.
Different tracking, crops or weights can change the inputs and scores.

The classifier was refit on all 33 `clean68` subjects, using 115 trees (median
of the 33 LOSO models). Threshold 0.60 maximizes pooled LOSO out-of-fold F1;
it is a development threshold and may not transfer to the final refit model.
The reported LOSO F1 of 0.7347 describes fold models, not an independent test
of this model. No independent validation is provided. Research use only; the
output is not a clinical diagnosis.
