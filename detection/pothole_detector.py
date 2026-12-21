"""
detection/pothole_detector.py - Module 2: pothole detection with YOLOv11.

IMPORTANT: YOLOv11 does not know "pothole" by default.
You must put weights trained on a pothole dataset in models/best.pt
(see README.md -> "Getting pothole weights").
"""
from pathlib import Path

import config


class PotholeDetector:
    def __init__(self, weights_path=None, keywords=config.POTHOLE_CLASS_KEYWORDS):
        weights_path = Path(weights_path or config.YOLO_WEIGHTS)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"YOLO pothole weights not found: {weights_path}\n"
                "Place your trained YOLOv11 pothole weights there (see README.md)."
            )
        from ultralytics import YOLO  # imported here so the app can start without weights
        self.model = YOLO(str(weights_path))
        self.names = self.model.names
        self.keywords = tuple(k.lower() for k in keywords)
        # If any class name looks like "pothole", keep only those classes.
        self.allowed = {i for i, n in self.names.items() if any(k in str(n).lower() for k in self.keywords)}

    def detect(self, img_bgr, conf: float = 0.25):
        """Return a list of dicts: {"bbox": (x1,y1,x2,y2), "confidence": float, "source": "yolo"}."""
        results = self.model.predict(img_bgr, conf=conf, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if self.allowed and cls_id not in self.allowed:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            detections.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": float(box.conf[0]),
                "class_name": str(self.names[cls_id]),
                "source": "yolo",
            })
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections


def manual_detection(img_shape, x_pct, y_pct, w_pct, h_pct):
    """
    Build a detection from a manually chosen region (percent of image size).
    This is NOT an AI detection. It exists so you can test depth/3D/measurement
    modules before you have YOLO weights. The app labels it as 'manual'.
    """
    h, w = img_shape[:2]
    x1 = w * x_pct / 100.0
    y1 = h * y_pct / 100.0
    x2 = min(w - 1, x1 + w * w_pct / 100.0)
    y2 = min(h - 1, y1 + h * h_pct / 100.0)
    return [{"bbox": (x1, y1, x2, y2), "confidence": None, "class_name": "manual", "source": "manual"}]
