"""
tests/test_synthetic.py - tests the measurement, point cloud, GPS and mapping logic
WITHOUT any AI model, using artificial (synthetic) depth maps with a known pothole.
Run:  python tests/test_synthetic.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from measurement.pothole_measurement import (intrinsics_from_fov, measure_pothole,
                                             classify_severity, assign_priority)
from reconstruction.point_cloud import build_point_cloud
from mapping.road_mapping import make_record, summarize, display_table, build_report_text, empty_df
import pandas as pd

W, H = 640, 480
intr = intrinsics_from_fov(W, H, 70)
rng = np.random.default_rng(1)
yy, xx = np.mgrid[0:H, 0:W]
cx0, cy0, rad = 320, 330, 45
bbox = (cx0 - rad - 5, cy0 - rad - 5, cx0 + rad + 5, cy0 + rad + 5)
blob = np.exp(-(((xx - cx0) / 30.0) ** 2 + ((yy - cy0) / 30.0) ** 2))  # smooth round dip


def test_relative():
    depth = 0.3 + 0.0004 * (yy - H / 2) + 0.0001 * (xx - W / 2)      # tilted road
    depth = depth + 0.08 * blob + rng.normal(0, 0.002, depth.shape)  # pothole is "farther"
    m = measure_pothole(depth.astype(np.float32), bbox, intr, metric=False)
    assert m["depression_found"], m["notes"]
    assert m["basis"] == "uncalibrated_relative" and m["depth_cm_p95"] is None and m["volume_cm3"] is None
    assert 0.04 < m["depth_rel_p95"] < 0.10, m["depth_rel_p95"]
    m2 = measure_pothole(depth.astype(np.float32), bbox, intr, metric=False, cm_per_px=0.5)
    assert m2["basis"] == "estimated_scale_reference" and m2["width_cm"] is not None
    assert m2["volume_cm3"] is None  # volume must NOT appear without metric depth
    print("relative OK  depth_rel_p95=%.3f  width_px=%.0f" % (m["depth_rel_p95"], m["width_px"]))


def test_metric():
    # fronto-parallel road 5 m away with a 5 cm deep Gaussian pothole (sigma=0.12 m)
    z0 = 5.0
    px_m = z0 / intr.fx
    sig_px = 0.12 / px_m
    blob_m = np.exp(-(((xx - cx0) ** 2 + (yy - cy0) ** 2) / (2 * sig_px ** 2)))
    depth = z0 + 0.05 * blob_m + rng.normal(0, 0.001, (H, W))
    big = (cx0 - 90, cy0 - 90, cx0 + 90, cy0 + 90)
    m = measure_pothole(depth.astype(np.float32), big, intr, metric=True)
    assert m["depression_found"], m["notes"]
    assert m["basis"] == "measured_reference_depth"
    assert 3.5 < m["depth_cm_p95"] < 5.5, m["depth_cm_p95"]
    # analytic volume of a Gaussian bowl = depth*2*pi*sigma^2 (only the thresholded part counts)
    full_l = 0.05 * 2 * np.pi * 0.12 ** 2 * 1000
    assert 0.4 * full_l < m["volume_litres"] < 1.2 * full_l, (m["volume_litres"], full_l)
    assert classify_severity(m) in ("Medium", "High")
    print("metric OK  depth=%.2f cm  vol=%.3f L (full bowl %.3f L)  size=%.0fx%.0f cm"
          % (m["depth_cm_p95"], m["volume_litres"], full_l, m["length_cm"], m["width_cm"]))
    return m


def test_no_pothole():
    depth = (0.3 + 0.0004 * (yy - H / 2) + rng.normal(0, 0.003, (H, W))).astype(np.float32)
    m = measure_pothole(depth, bbox, intr, metric=False)
    print("flat road ->", "depression_found =", m["depression_found"], "| confidence:", m["confidence"])


def test_point_cloud():
    rgb = np.full((H, W, 3), 128, np.uint8)
    depth = (0.3 + 0.05 * blob).astype(np.float32)
    pts, cols = build_point_cloud(rgb, depth, intr, bbox, metric=False, exaggeration=3.0)
    assert pts.shape[1] == 3 and len(pts) > 1000 and len(pts) == len(cols)
    print("point cloud OK  points =", len(pts))


def test_mapping(m):
    det = {"source": "yolo", "confidence": 0.9, "bbox": bbox}
    rec = make_record("P-test-001", "test", "x.jpg", 0, 0.0, det, m, classify_severity(m), 100.0, (13.0827, 80.2707))
    df = pd.DataFrame([rec])
    s = summarize(df)
    assert s["total"] == 1 and s["with_gps"] == 1
    print(display_table(df).to_string(index=False))
    print(build_report_text(df, "x.jpg", "test-model", "reference depth")[:300], "...")
    assert summarize(empty_df())["total"] == 0
    print("mapping OK")


if __name__ == "__main__":
    test_relative()
    mm = test_metric()
    test_no_pothole()
    test_point_cloud()
    test_mapping(mm)
    print("\nALL SYNTHETIC TESTS PASSED")
