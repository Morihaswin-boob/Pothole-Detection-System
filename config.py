"""
config.py - central settings for the whole project.
All folder paths and default values are kept here so other files stay clean.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------- folders ----------
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
SAMPLE_DIR = BASE_DIR / "sample_data"
ANNOTATED_DIR = OUTPUT_DIR / "annotated"
DEPTH_DIR = OUTPUT_DIR / "depth_maps"
CLOUD_DIR = OUTPUT_DIR / "point_clouds"
REPORT_DIR = OUTPUT_DIR / "reports"
DB_PATH = OUTPUT_DIR / "pothole_records.csv"

for _d in (MODELS_DIR, OUTPUT_DIR, SAMPLE_DIR, ANNOTATED_DIR, DEPTH_DIR, CLOUD_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------- detection ----------
# YOLOv11 weights trained on a POTHOLE dataset (put your file here).
YOLO_WEIGHTS = MODELS_DIR / "best.pt"
DEFAULT_CONFIDENCE = 0.25
POTHOLE_CLASS_KEYWORDS = ("pothole", "pot-hole", "hole")  # used to filter class names

# ---------- depth ----------
DEPTH_MODELS = {
    "Small (fastest, recommended)": "depth-anything/Depth-Anything-V2-Small-hf",
    "Base (better, slower)": "depth-anything/Depth-Anything-V2-Base-hf",
    "Large (best, needs strong PC)": "depth-anything/Depth-Anything-V2-Large-hf",
}

# ---------- image / video ----------
MAX_IMAGE_SIDE = 1280          # big images are shrunk to this for speed
DEFAULT_FRAME_INTERVAL_S = 1.0  # take one frame every N seconds from video
DEFAULT_MAX_FRAMES = 10

# ---------- camera (ASSUMPTION unless you calibrate your camera) ----------
DEFAULT_HFOV_DEG = 70.0  # typical dashcam / phone horizontal field of view

# ---------- severity thresholds (ILLUSTRATIVE, only used with metric depth) ----------
SEVERITY_LOW_CM = 2.5
SEVERITY_HIGH_CM = 5.0

# ---------- point cloud ----------
MAX_POINTS_3D = 60000
MAX_POINTS_PLOT = 40000
