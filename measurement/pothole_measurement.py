"""
measurement/pothole_measurement.py - Module 5: pothole size estimation.

Three possible "measurement bases" (always reported, never hidden):

  1. "measured_reference_depth"  - the user supplied a metric depth map (real LiDAR or other
                                  reference depth, in metres). Depth, width, length and volume
                                  come from that data (still subject to sensor accuracy).
  2. "estimated_scale_reference" - only monocular depth + a known scale reference (e.g. a 30 cm
                                  ruler in the photo). Width/length in cm are ESTIMATES.
                                  Depth stays RELATIVE and volume is NOT computed.
  3. "uncalibrated_relative"    - only monocular depth. Everything is in pixels / relative units.

Idea used for depth: fit a smooth "road surface" to the pixels around the pothole, then the pothole
depth is how far the pothole pixels lie below that fitted surface.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import config

BASIS_METRIC = "measured_reference_depth"
BASIS_SCALE = "estimated_scale_reference"
BASIS_RELATIVE = "uncalibrated_relative"

BASIS_TEXT = {
    BASIS_METRIC: "Measured from user-supplied metric/reference depth (e.g. LiDAR)",
    BASIS_SCALE: "ESTIMATE: monocular depth + scale reference (depth is relative only)",
    BASIS_RELATIVE: "ESTIMATE: monocular depth only (no calibration; relative units)",
}


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def intrinsics_from_fov(width: int, height: int, hfov_deg: float) -> Intrinsics:
    """Camera intrinsics from an (assumed) horizontal field of view."""
    fx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return Intrinsics(fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0)


# ------------------------------------------------------------------ plane fitting
def _mad_sigma(x):
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med)) + 1e-12


def _fit_plane_2d(xs, ys, zs, iters=3, k=2.5):
    """z = a*x + b*y + c (x,y normalised). Robust (outliers removed). Returns coef, sigma."""
    A = np.c_[xs, ys, np.ones_like(xs)]
    keep = np.ones(len(zs), bool)
    coef = np.zeros(3)
    sigma = 1e-6
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A[keep], zs[keep], rcond=None)
        res = zs - A @ coef
        sigma = _mad_sigma(res[keep])
        new_keep = np.abs(res - np.median(res[keep])) < k * sigma
        if new_keep.sum() < 50:
            break
        keep = new_keep
    return coef, sigma


def _fit_plane_3d(P, iters=3, k=2.5):
    """Robust 3D plane n.P = kk (unit normal, kk>0). Returns n, kk, sigma (metres)."""
    keep = np.ones(len(P), bool)
    n, kk, sigma = np.array([0, 0, 1.0]), float(np.median(P[:, 2])), 1e-4
    for _ in range(iters):
        c = P[keep].mean(axis=0)
        _, _, vt = np.linalg.svd(P[keep] - c, full_matrices=False)
        n = vt[-1]
        d = (P - c) @ n
        sigma = _mad_sigma(d[keep])
        new_keep = np.abs(d - np.median(d[keep])) < k * sigma
        if new_keep.sum() < 50:
            break
        keep = new_keep
    c = P[keep].mean(axis=0)
    kk = float(n @ c)
    if kk < 0:
        n, kk = -n, -kk
    return n, kk, sigma


# ------------------------------------------------------------------ main function
def _empty_result(bbox, reason):
    return {
        "bbox": tuple(bbox), "depression_found": False, "basis": BASIS_RELATIVE,
        "basis_text": BASIS_TEXT[BASIS_RELATIVE], "width_px": None, "length_px": None,
        "area_px": None, "width_cm": None, "length_cm": None, "area_cm2": None,
        "depth_rel_p95": None, "depth_rel_mean": None, "depth_cm_p95": None, "depth_cm_mean": None,
        "volume_cm3": None, "volume_litres": None, "snr": None, "confidence": "Low",
        "mask": None, "mask_origin": (0, 0), "notes": [reason],
    }


def measure_pothole(depth: np.ndarray, bbox, intr: Intrinsics, metric: bool = False, cm_per_px=None):
    """
    depth   : HxW float32 map. metric=True -> metres; metric=False -> relative (0 near .. 1 far).
    bbox    : (x1, y1, x2, y2) in pixels.
    cm_per_px : optional scale from a known reference object (monocular mode only).
    """
    H, W = depth.shape
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    bw, bh = x2 - x1, y2 - y1
    notes = []
    if bw < 10 or bh < 10:
        return _empty_result((x1, y1, x2, y2), "Bounding box too small to analyse.")

    # --- ring of "road surface" pixels around the pothole
    padx, pady = max(int(0.6 * bw), 12), max(int(0.6 * bh), 12)
    ex1, ey1 = max(0, x1 - padx), max(0, y1 - pady)
    ex2, ey2 = min(W, x2 + padx), min(H, y2 + pady)
    valid = np.isfinite(depth) & (depth > 0) if metric else np.isfinite(depth)
    ring = np.zeros((H, W), bool)
    ring[ey1:ey2, ex1:ex2] = True
    ring[y1:y2, x1:x2] = False
    ring &= valid
    ys, xs = np.nonzero(ring)
    if len(xs) < 100:
        return _empty_result((x1, y1, x2, y2), "Not enough surrounding road pixels to fit a road surface.")
    if len(xs) > 8000:
        sel = np.random.default_rng(0).choice(len(xs), 8000, replace=False)
        xs, ys = xs[sel], ys[sel]

    yy, xx = np.mgrid[y1:y2, x1:x2]
    crop_valid = valid[y1:y2, x1:x2]

    if metric:
        fx, fy, cx, cy = intr.fx, intr.fy, intr.cx, intr.cy
        z = depth[ys, xs].astype(np.float64)
        P = np.c_[(xs - cx) * z / fx, (ys - cy) * z / fy, z]
        n, kk, sigma = _fit_plane_3d(P)
        qx, qy = (xx - cx) / fx, (yy - cy) / fy
        nq = n[0] * qx + n[1] * qy + n[2]
        nq = np.where(np.abs(nq) < 1e-3, np.nan, nq)
        zc = depth[y1:y2, x1:x2].astype(np.float64)
        res = zc * nq - kk                      # metres below (+) the fitted road plane
        s = kk / nq                             # depth of the road plane along each pixel ray
        pix_area = s ** 2 / (fx * fy * np.abs(nq))  # real area (m2) of each pixel on the road plane
        plane_pts = np.stack([s * qx, s * qy, s], axis=-1)
        crop_valid = crop_valid & np.isfinite(res)
        res = np.where(crop_valid, res, 0.0)
    else:
        coef, sigma = _fit_plane_2d(xs / W, ys / H, depth[ys, xs].astype(np.float64))
        plane = coef[0] * xx / W + coef[1] * yy / H + coef[2]
        res = depth[y1:y2, x1:x2] - plane       # relative units; + = farther than the road = deeper
        res = np.where(crop_valid, res, 0.0)
        pix_area, plane_pts = None, None

    res_s = cv2.GaussianBlur(res.astype(np.float32), (0, 0), 1.5)

    # --- segment the depression
    pos = res_s[res_s > 0]
    p98 = np.percentile(pos, 98) if pos.size else 0.0
    thr = max(3.0 * sigma, 0.30 * p98)
    mask = (res_s > thr) & crop_valid
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m8 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k3)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, k5)
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n_lab > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m8 = (labels == biggest).astype(np.uint8)
    area_px = int(m8.sum())

    if area_px < max(30, 0.02 * bw * bh):
        r = _empty_result((x1, y1, x2, y2),
                          "No clear depression found below the surrounding road surface in the depth map "
                          "(depth map too smooth/noisy, or the detection is a false positive). "
                          "Showing bounding-box size in pixels only.")
        r["width_px"], r["length_px"], r["area_px"] = float(min(bw, bh)), float(max(bw, bh)), float(bw * bh)
        return r
    mask = m8.astype(bool)

    # --- depth statistics
    d_vals = res_s[mask]
    d95, dmean = float(np.percentile(d_vals, 95)), float(d_vals.mean())
    snr = d95 / max(sigma, 1e-12)
    confidence = "High" if snr >= 6 else ("Medium" if snr >= 3 else "Low")
    if confidence == "Low":
        notes.append("Depression is close to the noise level of the depth map: treat as low confidence.")

    # --- size in pixels (rotated rectangle around the mask)
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cnts, key=cv2.contourArea)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    length_px, width_px = float(max(rw, rh)), float(min(rw, rh))

    out = _empty_result((x1, y1, x2, y2), "")
    out.update({"depression_found": True, "mask": mask, "mask_origin": (x1, y1),
                "width_px": width_px, "length_px": length_px, "area_px": float(area_px),
                "snr": float(snr), "confidence": confidence, "notes": notes})

    if metric:
        out["basis"], out["basis_text"] = BASIS_METRIC, BASIS_TEXT[BASIS_METRIC]
        pts = plane_pts[mask].reshape(-1, 3)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        proj = (pts - c) @ vt[:2].T
        ext = np.sort(np.ptp(proj, axis=0))[::-1]
        out["length_cm"], out["width_cm"] = float(ext[0] * 100), float(ext[1] * 100)
        out["area_cm2"] = float(np.sum(pix_area[mask]) * 1e4)
        out["depth_cm_p95"], out["depth_cm_mean"] = d95 * 100, dmean * 100
        vol_m3 = float(np.sum(np.clip(res[mask], 0, None) * pix_area[mask]))
        out["volume_cm3"], out["volume_litres"] = vol_m3 * 1e6, vol_m3 * 1e3
        notes.append("Accuracy is limited by the accuracy of the supplied depth data and the assumed camera field of view.")
    else:
        out["depth_rel_p95"], out["depth_rel_mean"] = d95, dmean
        if cm_per_px:
            out["basis"], out["basis_text"] = BASIS_SCALE, BASIS_TEXT[BASIS_SCALE]
            out["width_cm"], out["length_cm"] = width_px * cm_per_px, length_px * cm_per_px
            out["area_cm2"] = area_px * cm_per_px ** 2
            notes.append("Width/length assume the reference object is at the same distance as the pothole, "
                         "on the same flat road, and ignore perspective foreshortening.")
        else:
            out["basis"], out["basis_text"] = BASIS_RELATIVE, BASIS_TEXT[BASIS_RELATIVE]
        notes.append("Depth is RELATIVE (not cm). Depth in cm and volume need metric/reference depth data.")
    return out


# ------------------------------------------------------------------ severity / priority
def classify_severity(m: dict) -> str:
    """Illustrative severity. Only possible with metric depth."""
    if not m.get("depression_found"):
        return "Not rated (no depression found)"
    d = m.get("depth_cm_p95")
    if d is None:
        return "Not rated (needs calibration)"
    if d < config.SEVERITY_LOW_CM:
        return "Low"
    if d < config.SEVERITY_HIGH_CM:
        return "Medium"
    return "High"


def assign_priority(measurements: list) -> list:
    """
    Relative priority index 0-100 INSIDE one analysis run (bigger and deeper = higher).
    Not a physical quantity; just helps to rank potholes when there is no calibration.
    """
    scores = []
    for m in measurements:
        if m.get("depression_found"):
            depth = m["depth_cm_p95"] if m.get("depth_cm_p95") is not None else m["depth_rel_p95"]
            scores.append(float(depth) * np.sqrt(m["area_px"]))
        else:
            scores.append(0.0)
    top = max(scores) if scores and max(scores) > 0 else 1.0
    return [round(100.0 * s / top, 1) for s in scores]
