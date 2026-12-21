import sys
import cv2, numpy as np, torch, open3d as o3d, streamlit, ultralytics, transformers, matplotlib
import plotly, folium, fpdf, pandas

print("Python      :", sys.version.split()[0])
print("OpenCV      :", cv2.__version__)
print("NumPy       :", np.__version__)
print("PyTorch     :", torch.__version__)
print("CUDA GPU    :", torch.cuda.is_available())
print("Open3D      :", o3d.__version__)
print("Streamlit   :", streamlit.__version__)
print("Ultralytics :", ultralytics.__version__)
print("Transformers:", transformers.__version__)
print("Matplotlib  :", matplotlib.__version__)
print("Plotly      :", plotly.__version__)
print("Folium      :", folium.__version__)
print("All libraries imported successfully!")
