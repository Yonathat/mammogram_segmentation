"""Image cleaning utilities for removing isolated background annotations/artifacts."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class CleaningResult:
    image: np.ndarray
    breast_mask: np.ndarray  # boolean mask (H, W) of valid breast/tissue region
    removed_components: int = 0


def _to_2d_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        # Handle (H, W, C) or (C, H, W)
        if image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
            image = np.moveaxis(image, 0, -1)
        if image.shape[-1] == 1:
            return image[..., 0]
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _normalize_uint8_for_mask(gray: np.ndarray) -> np.ndarray:
    arr = gray.astype(np.float32, copy=False)
    min_val = float(np.nanmin(arr))
    max_val = float(np.nanmax(arr))
    if max_val <= min_val:
        return np.zeros(gray.shape, dtype=np.uint8)
    # Clip extreme top/bottom percentiles slightly to reduce outlier impact
    p_low, p_high = np.percentile(arr, [0.5, 99.5])
    if p_high > p_low:
        arr = np.clip(arr, p_low, p_high)
        norm = (arr - p_low) / (p_high - p_low)
    else:
        norm = (arr - min_val) / (max_val - min_val)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


def clean_mammogram(
    image: np.ndarray,
    *,
    min_area_ratio: float = 0.02,
    dilate_px: int = 12,
    bg_value: int | float = 0,
) -> CleaningResult:
    """Zero out isolated background annotations/markers by keeping the largest component.

    Preserves original pixel intensities inside the retained breast region without
    inpainting or modifying internal tissue texture.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot clean an empty image.")

    gray = _to_2d_gray(image)
    h, w = gray.shape[:2]
    total_area = h * w

    u8 = _normalize_uint8_for_mask(gray)

    # Low threshold separates black background from tissue and bright labels like "LMI"
    # Using a conservative floor + Otsu avoids losing faint peripheral breast tissue
    otsu_thr, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(8, min(int(otsu_thr * 0.35), 40))
    _, binary = cv2.threshold(u8, thr, 255, cv2.THRESH_BINARY)

    # Light closing to bridge minor gaps inside breast parenchyma
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        full_mask = np.ones((h, w), dtype=bool)
        return CleaningResult(image=image.copy(), breast_mask=full_mask, removed_components=0)

    # Label 0 is background; find largest connected component among foreground components
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = int(np.argmax(areas)) + 1
    best_area = int(stats[best_idx, cv2.CC_STAT_AREA])

    # Fallback if image has almost no foreground
    if best_area < total_area * min_area_ratio:
        log.warning("Largest component area (%d) below threshold; skipping aggressive mask.", best_area)
        full_mask = np.ones((h, w), dtype=bool)
        return CleaningResult(image=image.copy(), breast_mask=full_mask, removed_components=0)

    mask_u8 = np.where(labels == best_idx, 255, 0).astype(np.uint8)

    if dilate_px > 0:
        k_size = max(1, int(dilate_px) * 2 + 1)
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        mask_u8 = cv2.dilate(mask_u8, dilate_kernel, iterations=1)

    breast_mask = mask_u8 > 0
    cleaned = image.copy()
    fill = np.asarray(bg_value, dtype=cleaned.dtype)

    if cleaned.ndim == 2:
        cleaned[~breast_mask] = fill
    elif cleaned.ndim == 3:
        if cleaned.shape[0] in (1, 3) and cleaned.shape[-1] not in (1, 3):
            cleaned[:, ~breast_mask] = fill
        else:
            cleaned[~breast_mask, :] = fill

    removed = max(0, (num_labels - 1) - 1)
    return CleaningResult(image=cleaned, breast_mask=breast_mask, removed_components=removed)


def filter_regions_outside_mask(regions: list, breast_mask: np.ndarray) -> list:
    """Optionally drop candidate regions whose center falls outside the valid breast mask."""
    if not regions or breast_mask is None:
        return regions
    h, w = breast_mask.shape[:2]
    filtered = []
    for r in regions:
        if not hasattr(r, "bbox") or len(r.bbox) != 4:
            filtered.append(r)
            continue
        x0, y0, x1, y1 = r.bbox
        cx = int(np.clip((x0 + x1) // 2, 0, w - 1))
        cy = int(np.clip((y0 + y1) // 2, 0, h - 1))
        if breast_mask[cy, cx]:
            filtered.append(r)
    return filtered