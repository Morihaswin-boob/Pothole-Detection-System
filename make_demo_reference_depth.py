"""
make_demo_reference_depth.py - creates a SIMULATED metric depth file for TESTING the metric code path.
This is NOT real LiDAR data. Real LiDAR/reference depth must be a .npy (metres) with the same
height/width as your image. Usage:
    python make_demo_reference_depth.py <image_path>
"""
import sys
import cv2
import numpy as np

img = cv2.imread(sys.argv[1])
H, W = img.shape[:2]
yy, xx = np.mgrid[0:H, 0:W]
depth = 4.0 + 0.002 * (H - yy)  # flat road getting farther toward the top
np.save("simulated_depth_NOT_LIDAR.npy", depth.astype(np.float32))
print("Saved simulated_depth_NOT_LIDAR.npy (flat road only; SIMULATED, not real sensor data).")
