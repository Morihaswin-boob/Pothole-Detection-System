"""
reconstruction/point_cloud.py - Module 4: 3D point cloud from camera image + depth.

HONESTY: with only a camera, the depth comes from Depth Anything V2 (an AI estimate).
The cloud is labelled "estimated from monocular depth" and is NEVER called LiDAR data.
Only if the user uploads a real reference/LiDAR depth file is it labelled as such.
"""
import numpy as np

import config

LABEL_MONO = "Estimated from monocular depth (Depth Anything V2) - NOT LiDAR data"
LABEL_METRIC = "Built from user-supplied metric/reference depth data"


def build_point_cloud(rgb, depth, intr, bbox, metric=False, exaggeration=1.0,
                      margin=0.8, max_points=config.MAX_POINTS_3D):
    """
    Back-project pixels around the pothole into 3D (pinhole camera model).
      X = (u - cx) * Z / fx ,  Y = (v - cy) * Z / fy ,  Z = depth
    metric=False: Z = 1 + relative_depth (arbitrary units, shape only, NOT real size).
    exaggeration: multiplies depth differences so shallow potholes are visible.
    Returns (points Nx3 float32, colors Nx3 uint8).
    """
    H, W = depth.shape
    x1, y1, x2, y2 = [int(v) for v in bbox]
    mx, my = int(margin * (x2 - x1)) + 5, int(margin * (y2 - y1)) + 5
    rx1, ry1, rx2, ry2 = max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my)

    area = (rx2 - rx1) * (ry2 - ry1)
    stride = max(1, int(np.sqrt(area / float(max_points))))
    vs, us = np.mgrid[ry1:ry2:stride, rx1:rx2:stride]
    z = depth[vs, us].astype(np.float64)
    if not metric:
        z = 1.0 + z
    ok = np.isfinite(z) & (z > 0)
    us, vs, z = us[ok], vs[ok], z[ok]
    if len(z) == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)

    if exaggeration != 1.0:
        zm = np.median(z)
        z = zm + (z - zm) * exaggeration

    X = (us - intr.cx) * z / intr.fx
    Y = (vs - intr.cy) * z / intr.fy
    pts = np.stack([X, Y, z], axis=1).astype(np.float32)
    cols = rgb[vs, us].astype(np.uint8)
    return pts, cols


def clean_with_open3d(points, colors, voxel=None):
    """Create an Open3D point cloud, remove outliers (and optionally down-sample)."""
    import open3d as o3d
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    if voxel:
        pcd = pcd.voxel_down_sample(voxel)
    if len(pcd.points) > 50:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
    return pcd


def save_ply(pcd, path):
    """Save point cloud as .ply (can be opened with view_point_cloud.py, MeshLab, CloudCompare)."""
    import open3d as o3d
    o3d.io.write_point_cloud(str(path), pcd)
    return str(path)


def pcd_to_numpy(pcd):
    pts = np.asarray(pcd.points, dtype=np.float32)
    cols = (np.asarray(pcd.colors) * 255).astype(np.uint8)
    return pts, cols


def make_plotly_figure(points, colors, title="3D point cloud"):
    """Interactive 3D figure for Streamlit. Axes: x = right, y = depth (away), z = up."""
    import plotly.graph_objects as go
    if len(points) > config.MAX_POINTS_PLOT:
        sel = np.random.default_rng(0).choice(len(points), config.MAX_POINTS_PLOT, replace=False)
        points, colors = points[sel], colors[sel]
    rgb = [f"rgb({r},{g},{b})" for r, g, b in colors]
    fig = go.Figure(go.Scatter3d(
        x=points[:, 0], y=points[:, 2], z=-points[:, 1], mode="markers",
        marker=dict(size=1.8, color=rgb)))
    fig.update_layout(
        title=title, margin=dict(l=0, r=0, t=40, b=0), height=560,
        scene=dict(xaxis_title="X (right)", yaxis_title="Z (depth)", zaxis_title="Up", aspectmode="data"))
    return fig


def save_preview_png(points, colors, path, title="3D point cloud"):
    """Save a static Matplotlib 3D picture of the cloud."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if len(points) > 20000:
        sel = np.random.default_rng(0).choice(len(points), 20000, replace=False)
        points, colors = points[sel], colors[sel]
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    x, y, z = points[:, 0], points[:, 2], -points[:, 1]
    ax.scatter(x, y, z, c=colors / 255.0, s=1)
    ax.set_box_aspect((max(np.ptp(x), 1e-6), max(np.ptp(y), 1e-6), max(np.ptp(z), 1e-6)))
    ax.set_xlabel("X"); ax.set_ylabel("Z (depth)"); ax.set_zlabel("Up")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)
