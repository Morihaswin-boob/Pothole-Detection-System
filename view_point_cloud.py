"""
view_point_cloud.py - open a saved .ply point cloud in the Open3D desktop viewer.
Usage:  python view_point_cloud.py outputs/point_clouds/your_file.ply
"""
import sys
import numpy as np
import open3d as o3d

if len(sys.argv) < 2:
    print("Usage: python view_point_cloud.py <file.ply>")
    sys.exit(1)

pcd = o3d.io.read_point_cloud(sys.argv[1])
print(pcd)
# Camera coordinates have Y pointing down; flip so the road looks upright.
pcd.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]))
o3d.visualization.draw_geometries([pcd], window_name="Pothole point cloud (estimated)")
