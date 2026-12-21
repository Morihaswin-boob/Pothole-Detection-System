# LiDAR-Camera Sensor Fusion for Pothole Depth Estimation & Road Asset Mapping
Domain: 3D Perception & Smart Infrastructure | Individual Software Mini Project (B.Tech AI & DS)

## Languages / file types used
- **Python 3** - all program logic (every `.py` file)
- `requirements.txt` - plain-text library list; `README.md` - Markdown documentation
- `run_app.bat` - Windows batch launcher
- HTML/CSS - created automatically by Streamlit, Plotly and Folium (you do not write it)

## What it does
Upload a road image or dashcam video -> YOLOv11 detects potholes -> Depth Anything V2 makes a depth map ->
Open3D builds a 3D point cloud -> size/depth are estimated -> records, map and PDF report are produced.

## Honest limitations (put these in your report)
1. Depth Anything V2 gives **relative** depth, not centimetres.
2. **Depth in cm and volume are shown only if you upload a metric/reference depth file** (`.npy`, metres, e.g. from real LiDAR). Otherwise they show "N/A".
3. With a known scale reference (e.g. 30 cm ruler) the app gives width/length **estimates**, always marked "(est.)".
4. No real LiDAR is used by default. Camera-only point clouds are labelled *"Estimated from monocular depth - NOT LiDAR data"*.
5. Field of view is an **assumption** (default 70 deg) unless you calibrate your camera.
6. YOLOv11 needs **pothole-trained weights** (`models/best.pt`) - not included.

## Setup (Windows + VS Code) - step by step
1. Unzip `pothole_detection_system.zip` (right-click -> Extract All) to e.g. `C:\Users\<you>\Desktop`.
2. Install **Python 3.11** from python.org (tick **Add Python to PATH**) and **VS Code** with the *Python* extension.
3. VS Code -> **File -> Open Folder** -> choose `pothole_detection_system`.
4. Terminal -> New Terminal, then:
   ```
   python -m venv venv
   venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
   (If activation says scripts are disabled: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`)
5. Check installation: `python check_install.py`
6. Test the logic without any AI model: `python tests/test_synthetic.py` (should end with `ALL SYNTHETIC TESTS PASSED`)

## Getting pothole weights (needed for YOLO detection)
Option A - download a pretrained YOLO pothole `best.pt` from Roboflow Universe / Kaggle / Hugging Face (it must be a YOLOv8/YOLO11 model) and save it as `models/best.pt`.
Option B - train your own: download a pothole dataset in YOLO format, edit `DATA_YAML` in `train_yolo.py`, run it on Google Colab (free GPU), then copy `runs/detect/train/weights/best.pt` to `models/best.pt`.

## Run the project
```
venv\Scripts\activate
streamlit run app.py
```
(or double-click `run_app.bat`). Your browser opens at http://localhost:8501.
The **first run downloads the Depth Anything V2 model (~100 MB for Small)** - internet is needed once.

1. Upload a road image (or video) in the main page.
2. No weights yet? Keep **"Use MANUAL region"** ticked in the sidebar and move the sliders so the orange box covers a pothole. This is for testing only and is labelled *manual*.
3. Click **Run analysis**, then open the tabs: Detection, Depth map, 3D point cloud, Measurements, Road condition & map, Report.
4. Download the PDF/CSV/JSON report from the **Report** tab.

## Optional inputs
- **GPS:** geotagged photos are read automatically; or tick "Enter location manually"; for video upload a CSV with columns `time_s,lat,lon`.
- **Scale reference:** sidebar -> "Known reference length" -> real length in cm and its length in pixels (measure in Paint).
- **Reference/LiDAR depth:** `.npy` float array (metres), same width/height as the image. `make_demo_reference_depth.py` makes a SIMULATED file only for testing the code path - it is not real sensor data.
- Open a saved cloud in the desktop Open3D window: `python view_point_cloud.py outputs/point_clouds/<file>.ply`

## Folder structure
```
pothole_detection_system/
  app.py                      Streamlit dashboard (Module 7)
  config.py                   settings and paths
  requirements.txt  README.md  check_install.py  run_app.bat
  train_yolo.py  view_point_cloud.py  make_demo_reference_depth.py
  models/                     put best.pt here
  detection/pothole_detector.py        Module 2 (YOLOv11)
  depth/depth_estimator.py             Module 3 (Depth Anything V2, Matplotlib depth maps)
  reconstruction/point_cloud.py        Module 4 (Open3D)
  measurement/pothole_measurement.py   Module 5
  mapping/road_mapping.py              Module 6 (database, map, PDF report)
  utils/image_processing.py            Module 1 (images, video frames, GPS)
  tests/test_synthetic.py     model-free tests
  sample_data/  outputs/      your test files / generated results
```

## Common errors
- `FileNotFoundError ... best.pt` -> add weights or use manual region.
- `No module named ...` -> venv not active; run `venv\Scripts\activate` then `pip install -r requirements.txt`.
- Slow first run -> model downloading / CPU mode; use the Small depth model and fewer video frames.
- Open3D install fails -> use Python 3.10/3.11 (not 3.13).
