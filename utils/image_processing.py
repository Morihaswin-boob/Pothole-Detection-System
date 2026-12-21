"""
utils/image_processing.py - Module 1: input handling.
Load images, extract video frames, read GPS from photos / GPS track files.
"""
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import io


def decode_image(file_bytes: bytes) -> np.ndarray:
    """Convert uploaded image bytes to an OpenCV BGR image."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read the image. Please upload a valid JPG/PNG file.")
    return img


def resize_max_side(img: np.ndarray, max_side: int = 1280):
    """Shrink the image if it is bigger than max_side. Returns (image, scale)."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img, 1.0
    scale = max_side / float(longest)
    resized = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_bytes_to_temp(file_bytes: bytes, suffix: str) -> str:
    """Write uploaded bytes to a temporary file (OpenCV needs a real file path for video)."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(file_bytes)
    tmp.close()
    return tmp.name


def extract_frames(video_path: str, interval_s: float = 1.0, max_frames: int = 10):
    """
    Extract one frame every `interval_s` seconds.
    Returns a list of dicts: {"frame_idx", "time_s", "bgr"}.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 25.0
    step = max(1, int(round(fps * interval_s)))

    frames = []
    idx = 0
    while len(frames) < max_frames:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                frames.append({"frame_idx": idx, "time_s": idx / fps, "bgr": frame})
        idx += 1
    cap.release()
    if not frames:
        raise ValueError("No frames could be extracted from the video.")
    return frames


def draw_detections(img_bgr: np.ndarray, detections: list) -> np.ndarray:
    """Draw bounding boxes + confidence on a copy of the image."""
    out = img_bgr.copy()
    h = out.shape[0]
    thickness = max(2, int(round(h / 300)))
    font_scale = max(0.5, h / 1000)
    for i, d in enumerate(detections, start=1):
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        color = (0, 0, 255) if d.get("source") == "yolo" else (0, 165, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        conf = d.get("confidence")
        label = f"#{i} {conf:.2f}" if conf is not None else f"#{i} manual"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = max(th + 4, y1)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(out, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ GPS helpers
def _dms_to_deg(dms, ref):
    deg = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
    if ref in ("S", "W"):
        deg = -deg
    return deg


def extract_exif_gps(file_bytes: bytes):
    """Return (lat, lon) from photo EXIF data, or None if not available."""
    try:
        img = Image.open(io.BytesIO(file_bytes))
        exif = img.getexif()
        gps = exif.get_ifd(0x8825)  # GPS IFD
        if not gps or 2 not in gps or 4 not in gps:
            return None
        lat = _dms_to_deg(gps[2], gps.get(1, "N"))
        lon = _dms_to_deg(gps[4], gps.get(3, "E"))
        if abs(lat) > 90 or abs(lon) > 180:
            return None
        return lat, lon
    except Exception:
        return None


def load_gps_track(file_bytes: bytes):
    """
    Read a GPS track CSV with columns: time_s, lat, lon
    (time in seconds from the start of the video).
    """
    df = pd.read_csv(io.BytesIO(file_bytes))
    df.columns = [c.strip().lower() for c in df.columns]
    needed = {"time_s", "lat", "lon"}
    if not needed.issubset(df.columns):
        raise ValueError("GPS CSV must have columns: time_s, lat, lon")
    df = df.dropna(subset=list(needed)).sort_values("time_s")
    if len(df) == 0:
        raise ValueError("GPS CSV is empty.")
    return df


def gps_at_time(track: pd.DataFrame, t: float):
    """Linear interpolation of the GPS track at time t (seconds)."""
    lat = float(np.interp(t, track["time_s"], track["lat"]))
    lon = float(np.interp(t, track["time_s"], track["lon"]))
    return lat, lon
