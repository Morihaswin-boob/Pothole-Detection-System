"""
depth/depth_estimator.py - Module 3: Depth Anything V2 (monocular depth).

RELATIVE vs METRIC depth (very important):
  * Depth Anything V2 (this code) outputs RELATIVE depth: it tells which pixels are
    nearer/farther, but its numbers are NOT centimetres. The scale changes per image.
  * METRIC depth = real distances (metres/cm). It needs calibration, a known scale
    reference, or a real depth sensor (LiDAR / stereo / reference depth file).

Convention used in this project for relative depth:  0.0 = nearest, 1.0 = farthest
(normalised per image using the 1st and 99th percentile).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2


class DepthEstimator:
    def __init__(self, model_id: str):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()
        self.model_id = model_id

    def estimate(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return relative depth map (float32, HxW, 0=near ... 1=far)."""
        from PIL import Image

        h, w = img_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        pred = out.predicted_depth.unsqueeze(1)  # (1,1,h',w')
        pred = self.torch.nn.functional.interpolate(pred, size=(h, w), mode="bicubic", align_corners=False)
        disparity = pred.squeeze().float().cpu().numpy()  # larger = NEARER (inverse depth)

        lo, hi = np.percentile(disparity, [1, 99])
        norm = np.clip((disparity - lo) / max(hi - lo, 1e-6), 0, 1)
        return (1.0 - norm).astype(np.float32)  # flip: 0 = near, 1 = far


def colorize_depth(depth: np.ndarray, cmap: str = "inferno") -> np.ndarray:
    """Depth (any units) -> RGB uint8 image using a Matplotlib colormap."""
    d = depth.astype(np.float32)
    valid = np.isfinite(d)
    if valid.sum() == 0:
        return np.zeros((*d.shape, 3), np.uint8)
    lo, hi = np.percentile(d[valid], [1, 99])
    norm = np.clip((np.nan_to_num(d, nan=lo) - lo) / max(hi - lo, 1e-9), 0, 1)
    rgba = plt.get_cmap(cmap)(norm)
    return (rgba[..., :3] * 255).astype(np.uint8)


def save_depth_figure(depth, path, detections=None, masks=None, title="Depth map", metric=False):
    """Save a depth map picture with colour bar, boxes and pothole outlines."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(depth, cmap="inferno")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Depth (metres, measured/reference)" if metric else "Relative depth (0 = near, 1 = far; NOT cm)")
    for i, d in enumerate(detections or [], start=1):
        x1, y1, x2, y2 = d["bbox"]
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="cyan", linewidth=1.5))
        ax.text(x1, max(y1 - 4, 8), f"#{i}", color="cyan", fontsize=9, weight="bold")
    for (m, origin) in (masks or []):
        if m is None:
            continue
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            c = c.reshape(-1, 2) + np.array(origin)
            ax.plot(c[:, 0], c[:, 1], color="lime", linewidth=1.2)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)
