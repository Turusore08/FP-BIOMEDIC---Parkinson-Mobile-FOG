"""Side-by-side keypoint review videos (DWPose | YOLO) for manually checking the 4- vs 6-point question.

Per trial one H.264 mp4: every estimator found gets a panel, all panels share one header and one
timeline. Colours: hips yellow (the 2 points LB4 drops), knees/ankles left blue / right red (LB4),
DWPose feet green (heel + big toe, the extra LB10 points). A point with conf < 0.2 is drawn as a
grey ring with an X instead of being hidden, so weak hips are easy to spot.
"""
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

CONF_LOW = 0.2
HIP, KNEE, ANKLE, FEET = (11, 12), (13, 14), (15, 16), (17, 19, 20, 22)  # FEET: L toe, L heel, R toe, R heel
LEFT = {11, 13, 15, 17, 19}
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 19), (19, 17), (15, 17), (16, 22), (22, 20), (16, 20)]
C_HIP, C_L, C_R, C_FOOT = (0, 230, 255), (255, 160, 0), (0, 80, 255), (80, 220, 80)  # BGR
C_LOW, C_FOG, C_NOLAB = (150, 150, 150), (0, 140, 255), (90, 90, 90)
HEADER_H, STRIP_ROW_H = 54, 12
SKIP_WALK = {"videos", "imu_128hz", "labels_15hz", "labels_30hz", "02_processed_scenarios", "03_qc"}


# ----------------------------------------------------------------------------- inputs
def _npz_dirs(roots, name_ok):
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for d, dirs, _ in os.walk(root):
            p = Path(d)
            if name_ok(p.name) and any((p / "train").glob("*.npz")):
                yield p
            dirs[:] = sorted(x for x in dirs if x not in SKIP_WALK)


def find_pose_dir(roots, kind):
    """kind 'dwpose': a dwpose_m/ folder, PatientLock run preferred over the first (no-bbox) run.
    kind 'yolo': a folder whose name starts with 'yolo26n'. Returns None if not attached."""
    if kind == "dwpose":
        found = list(_npz_dirs(roots, lambda n: n == "dwpose_m"))
        for p in found:
            z = np.load(next(iter(sorted((p / "train").glob("*.npz")))))
            if "selector" in z.files and str(z["selector"]) == "patientlock-2pass":
                return p
        return found[0] if found else None
    if kind == "yolo":
        return next(iter(_npz_dirs(roots, lambda n: n.startswith("yolo26n"))), None)
    raise ValueError(kind)


def list_trials(dataset_root):
    return sorted((p.parent.parent.name, p.stem) for p in Path(dataset_root).glob("*/videos/*.mp4"))


def lowconf_pct(kps, valid):
    """% of frames in which ANY point of the group has conf < 0.2 (invalid frames count as low).
    Same rule as the red ticks on the video timeline."""
    kps = np.asarray(kps)
    valid = np.asarray(valid, bool)
    out = {}
    for name, idx in (("hip", HIP), ("knee", KNEE), ("ankle", ANKLE), ("feet", FEET)):
        if kps.shape[1] <= max(idx):
            out[name] = np.nan
            continue
        low = (kps[:, list(idx), 2] < CONF_LOW).any(axis=1) | ~valid
        out[name] = round(float(low.mean() * 100), 2)
    return out


# ----------------------------------------------------------------------------- drawing
def _color(j):
    if j in HIP:
        return C_HIP
    if j in FEET:
        return C_FOOT
    return C_L if j in LEFT else C_R


def panel_text(k, valid, label):
    """Header text for one panel: mean confidence per point group on this frame."""
    if not valid:
        return f"{label}  NO POSE"
    parts = [label]
    for name, idx in (("hip", HIP), ("knee", KNEE), ("ankle", ANKLE), ("feet", FEET)):
        if len(k) > max(idx):
            parts.append(f"{name} {float(np.mean(k[list(idx), 2])):.2f}")
    return "  ".join(parts)


def draw_panel(img, k, box, valid, scale):
    """Draw one estimator on an already-resized frame. k = raw (K, 3) pixel keypoints.
    A point outside the image is drawn as a triangle on the nearest edge."""
    K = len(k)
    h, w = img.shape[:2]
    pts = {j: (int(round(k[j, 0] * scale)), int(round(k[j, 1] * scale))) for j in range(min(K, 23))}
    good = {j: k[j, 2] >= CONF_LOW for j in pts}
    if valid:
        x0, y0, x1, y1 = (int(round(v * scale)) for v in box)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 1)
        for a, b in BONES:
            if a in pts and b in pts:
                ok = good[a] and good[b]
                cv2.line(img, pts[a], pts[b], _color(b) if ok else C_LOW, 3 if ok else 1, cv2.LINE_AA)
        for j in (*HIP, *KNEE, *ANKLE, *FEET):
            if j not in pts:
                continue
            x, y = pts[j]
            if not (0 <= x < w and 0 <= y < h):
                cx, cy = min(max(x, 8), w - 9), min(max(y, 8), h - 9)
                tri = np.array([[cx, cy - 8], [cx - 8, cy + 7], [cx + 8, cy + 7]], np.int32)
                cv2.fillPoly(img, [tri], _color(j) if good[j] else C_LOW, cv2.LINE_AA)
                cv2.polylines(img, [tri], True, (0, 0, 0), 1, cv2.LINE_AA)
            elif good[j]:
                cv2.circle(img, pts[j], 6, _color(j), -1, cv2.LINE_AA)
                cv2.circle(img, pts[j], 6, (0, 0, 0), 1, cv2.LINE_AA)
            else:
                cv2.circle(img, (x, y), 7, C_LOW, 2, cv2.LINE_AA)
                cv2.line(img, (x - 5, y - 5), (x + 5, y + 5), C_LOW, 2, cv2.LINE_AA)
                cv2.line(img, (x - 5, y + 5), (x + 5, y - 5), C_LOW, 2, cv2.LINE_AA)
    return img


def build_strip(width, n_frames, y30, mask30, hip_low_rows):
    """Timeline image: row 0 = label (FoG orange, outside IMU grey); one row per estimator with
    red ticks where a hip has conf < 0.2."""
    rows = 1 + len(hip_low_rows)
    strip = np.full((rows * STRIP_ROW_H, width, 3), 30, np.uint8)
    n = max(int(n_frames), 1)
    f0 = (np.arange(width) * n) // width                       # first frame of each column
    f1 = np.maximum(f0 + 1, (np.arange(1, width + 1) * n) // width)

    def any_in(flags):
        flags = np.zeros(n, bool) if flags is None else np.asarray(flags, bool)
        flags = np.concatenate([flags[:n], np.zeros(max(0, n - len(flags)), bool)])
        cs = np.concatenate([[0], np.cumsum(flags)])
        return (cs[f1] - cs[f0]) > 0

    outside = any_in(np.asarray(mask30) == 0) if len(mask30) else np.ones(width, bool)
    fog = any_in(np.asarray(y30) == 1)
    strip[:STRIP_ROW_H - 1][:, outside] = C_NOLAB
    strip[:STRIP_ROW_H - 1][:, fog] = C_FOG
    for r, low in enumerate(hip_low_rows, start=1):
        strip[r * STRIP_ROW_H:(r + 1) * STRIP_ROW_H - 1][:, any_in(low)] = (40, 40, 220)
    return strip


# ----------------------------------------------------------------------------- writing
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class VideoOut:
    """H.264 via an ffmpeg pipe (plays in browsers / Kaggle preview); mp4v fallback without ffmpeg."""

    def __init__(self, path, fps, size, crf=28, threads=2):
        self.path, self.size = str(path), size
        exe = find_ffmpeg()
        self.codec = "h264" if exe else "mp4v"
        if exe:
            cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                   "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                   "-pix_fmt", "yuv420p", "-threads", str(threads), "-movflags", "+faststart", "-f", "mp4", self.path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.proc = None
            self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, img):
        if self.proc:
            self.proc.stdin.write(img.tobytes())
        else:
            self.vw.write(img)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg gagal menulis {self.path}")
        else:
            self.vw.release()


def render_trial(video_path, poses, y30, mask30, title, out_mp4, panel_w=960, crf=28, max_frames=None):
    """poses: list of (label, kps, boxes, valid). Writes <out>.part.mp4 then renames. Returns frames."""
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 29.97)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = panel_w / W
    panel_h = int(round(H * scale)) // 2 * 2
    n = min(len(p[1]) for p in poses)
    if max_frames:
        n = min(n, int(max_frames))
    hip_low = [((np.asarray(kp)[:, list(HIP), 2] < CONF_LOW).any(axis=1) | ~np.asarray(va, bool))
               for _, kp, _, va in poses]
    width = panel_w * len(poses)
    strip = build_strip(width, n, y30, mask30, hip_low)
    height = HEADER_H + panel_h + strip.shape[0]
    height += height % 2
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp4.with_name(out_mp4.stem + ".part.mp4")
    vo = VideoOut(tmp, fps, (width, height), crf=crf)
    written = 0
    try:
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((height, width, 3), np.uint8)
            for p, (label, kp, bx, va) in enumerate(poses):
                canvas[HEADER_H:HEADER_H + panel_h, p * panel_w:(p + 1) * panel_w] = draw_panel(
                    small.copy(), kp[i], bx[i], bool(va[i]), scale)
                cv2.putText(canvas, panel_text(kp[i], bool(va[i]), label), (p * panel_w + 8, 46),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            fog = int(y30[i]) if i < len(y30) else -1
            inside = int(mask30[i]) if i < len(mask30) else 0
            status = "NO LABEL (di luar IMU)" if not inside or fog < 0 else ("FoG" if fog == 1 else "normal")
            cv2.putText(canvas, f"{title}   f={i}  t={i / fps:6.2f}s   {status}", (8, 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255) if status == "FoG" else (255, 255, 255), 1, cv2.LINE_AA)
            y0 = HEADER_H + panel_h
            canvas[y0:y0 + strip.shape[0]] = strip
            cx = int(i * width / max(n, 1))
            canvas[y0:y0 + strip.shape[0], max(cx - 1, 0):cx + 1] = 255
            vo.write(canvas)
            written += 1
    finally:
        cap.release()
        vo.close()
    tmp.replace(out_mp4)
    return written
