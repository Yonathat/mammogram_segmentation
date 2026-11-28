"""Model-agnostic inference logic (tiling, post-processing, region extraction, classification).

Models are used only through `model.predict(batch)`, so this module needs no torch.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import (BACKGROUND_LEVEL, BACKGROUND_TILE_FRACTION, LESION_MARGIN, MAX_REGIONS, SEG_BATCH_SIZE,
                     SEG_SIZE)
from .preprocessing import prepare_classification_input, prepare_segmentation_batch


@dataclass
class SegmentationOutput:
    """Probability map in the model's native resolution, and how to map it back to the original image."""
    prob: np.ndarray        # (h, w) float32
    sx: float               # original_width  / w
    sy: float               # original_height / h


@dataclass
class Region:
    index: int
    bbox: tuple[int, int, int, int]            # (x0, y0, x1, y1) in original pixels
    area_px: int                               # area of the component in model-resolution pixels
    seg_confidence: float | None = None        # mean segmentation probability inside the component
    malignancy_prob: float | None = None
    label: str | None = None                   # "malignant" | "benign"


# ----------------------------------------------------------------------------- segmentation
def segment_full_image(model, image: np.ndarray, window: int, overlap: float) -> SegmentationOutput:
    """Sliding-window segmentation of a full mammogram at the scale used in training.

    During training a `window`-px region of the mammogram was resized to SEG_SIZE. Here the whole image is
    downscaled by the same factor, and SEG_SIZE tiles are slid over it (overlapping predictions are averaged).
    """
    h, w = image.shape
    factor = window / SEG_SIZE
    small = cv2.resize(image, (max(1, round(w / factor)), max(1, round(h / factor))), interpolation=cv2.INTER_AREA)
    hs, ws = small.shape
    pad_h, pad_w = max(SEG_SIZE - hs, 0), max(SEG_SIZE - ws, 0)
    padded = cv2.copyMakeBorder(small, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0) if pad_h or pad_w else small

    H, W = padded.shape
    stride = max(1, int(SEG_SIZE * (1.0 - overlap)))
    tiles, coords = [], []
    for y in _positions(H, SEG_SIZE, stride):
        for x in _positions(W, SEG_SIZE, stride):
            tile = padded[y:y + SEG_SIZE, x:x + SEG_SIZE]
            if (tile > BACKGROUND_LEVEL).mean() < BACKGROUND_TILE_FRACTION:    # empty background: nothing to segment
                continue
            tiles.append(tile)
            coords.append((y, x))

    acc, cnt = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for i in range(0, len(tiles), SEG_BATCH_SIZE):
        probs = model.predict(prepare_segmentation_batch(tiles[i:i + SEG_BATCH_SIZE]))
        for (y, x), p in zip(coords[i:i + SEG_BATCH_SIZE], probs):
            acc[y:y + SEG_SIZE, x:x + SEG_SIZE] += p
            cnt[y:y + SEG_SIZE, x:x + SEG_SIZE] += 1
    prob = np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)[:hs, :ws]
    return SegmentationOutput(prob, w / ws, h / hs)


def segment_single_patch(model, image: np.ndarray) -> SegmentationOutput:
    """The whole image is treated as one patch: resized to SEG_SIZE and segmented once."""
    h, w = image.shape
    interp = cv2.INTER_AREA if max(h, w) > SEG_SIZE else cv2.INTER_LINEAR
    patch = cv2.resize(image, (SEG_SIZE, SEG_SIZE), interpolation=interp)
    prob = model.predict(prepare_segmentation_batch([patch]))[0].astype(np.float32)
    return SegmentationOutput(prob, w / SEG_SIZE, h / SEG_SIZE)


def _positions(total: int, size: int, stride: int) -> list[int]:
    pos = list(range(0, max(total - size, 0) + 1, stride))
    if pos[-1] != max(total - size, 0):
        pos.append(max(total - size, 0))                     # make sure the last tile touches the border
    return pos


def binarize(prob: np.ndarray, threshold: float, min_area: int) -> np.ndarray:
    """Threshold a probability map and drop connected components smaller than `min_area` pixels."""
    mask = (prob > threshold).astype(np.uint8)
    if min_area > 0 and mask.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros_like(mask)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] >= min_area:
                keep[labels == k] = 1
        mask = keep
    return mask.astype(bool)


# ----------------------------------------------------------------------------- regions and classification
def find_regions(mask: np.ndarray, prob: np.ndarray, sx: float, sy: float, image_shape: tuple[int, int],
                 margin: float = LESION_MARGIN, max_regions: int = MAX_REGIONS) -> list[Region]:
    """Connected components of the mask -> bounding boxes in original pixels (largest first)."""
    H, W = image_shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    order = sorted(range(1, n), key=lambda k: stats[k, cv2.CC_STAT_AREA], reverse=True)[:max_regions]
    regions = []
    for rank, k in enumerate(order, start=1):
        x, y, w, h, area = (int(v) for v in stats[k])
        x0, x1, y0, y1 = x * sx, (x + w) * sx, y * sy, (y + h) * sy
        mx, my = margin * (x1 - x0), margin * (y1 - y0)
        bbox = (int(max(x0 - mx, 0)), int(max(y0 - my, 0)), int(min(x1 + mx, W)), int(min(y1 + my, H)))
        regions.append(Region(rank, bbox, area, float(prob[labels == k].mean())))
    return regions


def whole_image_region(image_shape: tuple[int, int]) -> Region:
    h, w = image_shape
    return Region(1, (0, 0, w, h), h * w)


def classify_regions(model, image: np.ndarray, regions: list[Region], threshold: float) -> None:
    """Fill `malignancy_prob` and `label` of every region (the crop is taken from the original image)."""
    for region in regions:
        x0, y0, x1, y1 = region.bbox
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        prob = float(model.predict(prepare_classification_input(crop))[0])
        region.malignancy_prob = prob
        region.label = "malignant" if prob >= threshold else "benign"