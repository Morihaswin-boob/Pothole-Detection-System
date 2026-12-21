"""
train_yolo.py - train YOLOv11 on a pothole dataset (optional, best on Google Colab with a free GPU).

1. Download a pothole dataset in "YOLOv11 / YOLOv8" format (Roboflow Universe or Kaggle).
   It contains a data.yaml file and train/valid folders.
2. Set DATA_YAML below to the path of data.yaml.
3. Run:  python train_yolo.py
4. Copy runs/detect/train/weights/best.pt  to  models/best.pt
"""
from ultralytics import YOLO

DATA_YAML = "path/to/your/data.yaml"   # <-- change this
EPOCHS = 50
IMG_SIZE = 640

model = YOLO("yolo11n.pt")  # small pretrained YOLOv11 (downloads automatically)
model.train(data=DATA_YAML, epochs=EPOCHS, imgsz=IMG_SIZE)
print("Finished. Copy runs/detect/train/weights/best.pt to models/best.pt")
