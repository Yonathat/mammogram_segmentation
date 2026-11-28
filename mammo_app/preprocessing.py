"""Preprocessing identical to the training notebook. Pure numpy (no torch)."""
from __future__ import annotations

import cv2
import numpy as np

from .config import CLS_SIZE, IMAGENET_MEAN, IMAGENET_STD

_MEAN = np.asarray(IMAGENET_MEAN, np.float32).reshape(1, 3, 1, 1)
_STD = np.asarray(IMAGENET_STD, np.float32).reshape(1, 3, 1, 1)


def pad_to_square(img: np.ndarray) -> np.ndarray:
    """Pad a grayscale crop with black borders so resizing does not distort the lesion shape."""
    h, w = img.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=0)


def normalize_batch(images: list[np.ndarray]) -> np.ndarray:
    """List of (H, W) uint8 images of the same size -> (N, 3, H, W) float32 with ImageNet normalization."""
    arr = np.stack(images).astype(np.float32) / 255.0
    return ((arr[:, None] - _MEAN) / _STD).astype(np.float32)      # grayscale replicated to 3 channels


def prepare_classification_input(crop: np.ndarray, size: int = CLS_SIZE) -> np.ndarray:
    """Lesion crop -> (1, 3, size, size): pad to a square, resize, normalize."""
    sq = cv2.resize(pad_to_square(crop), (size, size), interpolation=cv2.INTER_LINEAR)
    return normalize_batch([sq])


def prepare_segmentation_batch(tiles: list[np.ndarray]) -> np.ndarray:
    """List of (SEG_SIZE, SEG_SIZE) uint8 tiles -> (N, 3, SEG_SIZE, SEG_SIZE) float32."""
    return normalize_batch(tiles)