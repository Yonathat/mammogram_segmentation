"""Rendering of the images shown in the UI (original, mask overlay with boxes, probability heatmap)."""
from __future__ import annotations

import cv2
import numpy as np

from .config import BENIGN_COLOR, MALIGNANT_COLOR, MASK_COLOR, MAX_DISPLAY_SIDE, NEUTRAL_COLOR
from .inference import Region


def _display_gray(image: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image.shape
    f = min(1.0, max_side / max(h, w))
    return image if f == 1.0 else cv2.resize(image, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)


def render_original(image: np.ndarray, max_side: int = MAX_DISPLAY_SIDE) -> np.ndarray:
    return cv2.cvtColor(_display_gray(image, max_side), cv2.COLOR_GRAY2RGB)


def render_overlay(image: np.ndarray, mask: np.ndarray | None, regions: list[Region],
                   max_side: int = MAX_DISPLAY_SIDE) -> np.ndarray:
    """Original image + translucent mask + one labelled box per region (red = malignant, green = benign)."""
    rgb = render_original(image, max_side)
    hd, wd = rgb.shape[:2]
    if mask is not None and mask.any():
        m = cv2.resize(mask.astype(np.uint8), (wd, hd), interpolation=cv2.INTER_NEAREST)
        rgb[m > 0] = (0.6 * rgb[m > 0] + 0.4 * np.asarray(MASK_COLOR, np.float32)).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, contours, -1, MASK_COLOR, max(1, wd // 800))

    fx, fy = wd / image.shape[1], hd / image.shape[0]
    thick, scale = max(2, wd // 600), max(0.5, wd / 1800)
    for r in regions:
        color = NEUTRAL_COLOR if r.label is None else (MALIGNANT_COLOR if r.label == "malignant" else BENIGN_COLOR)
        x0, y0, x1, y1 = r.bbox
        p0, p1 = (int(x0 * fx), int(y0 * fy)), (int(x1 * fx), int(y1 * fy))
        cv2.rectangle(rgb, p0, p1, color, thick)
        text = f"#{r.index}" + ("" if r.malignancy_prob is None else f" {r.malignancy_prob:.0%}")
        cv2.putText(rgb, text, (p0[0], max(p0[1] - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)
    return rgb


def render_heatmap(image: np.ndarray, prob: np.ndarray, max_side: int = MAX_DISPLAY_SIDE) -> np.ndarray:
    """Segmentation probability as a color map blended with the image (stronger where probability is higher)."""
    rgb = render_original(image, max_side).astype(np.float32)
    hd, wd = rgb.shape[:2]
    p = cv2.resize(prob.astype(np.float32), (wd, hd), interpolation=cv2.INTER_LINEAR).clip(0, 1)
    color = cv2.applyColorMap((p * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1].astype(np.float32)
    w = (p * 0.8)[..., None]
    return (rgb * (1 - w) + color * w).astype(np.uint8)