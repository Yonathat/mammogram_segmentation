"""Reading of DICOM (pydicom) and regular image files into an 8-bit grayscale array."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pydicom

try:                                              # pydicom >= 3
    from pydicom.pixels import apply_modality_lut
except ImportError:                               # pydicom < 3
    from pydicom.pixel_data_handlers.util import apply_modality_lut

from .errors import ImageLoadError

DICOM_EXTENSIONS = {".dcm", ".dicom"}
# Only technical fields are exposed: no patient identifiers
METADATA_FIELDS = ("Modality", "PhotometricInterpretation", "Rows", "Columns", "BitsStored",
                   "ImageLaterality", "ViewPosition", "PixelSpacing", "ImagerPixelSpacing")


@dataclass
class LoadedImage:
    image: np.ndarray                 # uint8, 2D (H, W)
    source: str                       # "dicom" | "image"
    metadata: dict = field(default_factory=dict)


def is_dicom(path: Path) -> bool:
    """DICOM by extension, or by the 'DICM' magic bytes (many DICOM files have no extension)."""
    if path.suffix.lower() in DICOM_EXTENSIONS:
        return True
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def to_uint8(arr: np.ndarray, low_pct: float = 0.0, high_pct: float = 99.99) -> np.ndarray:
    """Rescale any numeric array to uint8 (min-max). The top 0.01% of pixels is clipped so that a few
    hot pixels (e.g. burned-in markers) do not flatten the contrast, while small bright lesions such as
    calcifications are preserved."""
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, (low_pct, high_pct))
    if hi - lo < 1e-6:
        lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return np.zeros(arr.shape, np.uint8)
    return (np.clip((arr - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def load_image(path) -> LoadedImage:
    """Entry point: read a DICOM or a JPEG/PNG file and return a grayscale uint8 image."""
    path = Path(path)
    if not path.exists():
        raise ImageLoadError(f"File not found: {path.name}")
    return _read_dicom(path) if is_dicom(path) else _read_raster(path)


# ----------------------------------------------------------------------------- DICOM
def _read_dicom(path: Path) -> LoadedImage:
    try:
        ds = pydicom.dcmread(str(path), force=True)
    except Exception as exc:
        raise ImageLoadError(f"Not a valid DICOM file: {exc}") from exc
    if "PixelData" not in ds:
        raise ImageLoadError("The DICOM file contains no pixel data.")
    try:
        arr = ds.pixel_array
    except Exception as exc:
        raise ImageLoadError(
            "Could not decode the DICOM pixel data (probably a compressed transfer syntax). "
            f"Try: pip install pylibjpeg pylibjpeg-libjpeg python-gdcm. Details: {exc}") from exc

    arr = _to_gray_2d(arr, ds)
    arr = np.asarray(apply_modality_lut(arr, ds), dtype=np.float32)       # rescale slope / intercept
    if str(getattr(ds, "PhotometricInterpretation", "")).strip() == "MONOCHROME1":
        arr = arr.max() + arr.min() - arr                                  # MONOCHROME1 is stored inverted
    return LoadedImage(to_uint8(arr), "dicom", _dicom_metadata(ds))


def _to_gray_2d(arr: np.ndarray, ds) -> np.ndarray:
    if int(getattr(ds, "SamplesPerPixel", 1)) >= 3:                        # RGB -> gray
        if arr.ndim == 4:
            arr = arr[0]
        return arr[..., :3].astype(np.float32).mean(axis=-1)
    if arr.ndim == 3:                                                      # multi-frame: first frame
        arr = arr[0]
    return arr


def _dicom_metadata(ds) -> dict:
    meta = {}
    for name in METADATA_FIELDS:
        value = getattr(ds, name, None)
        if value is not None and str(value).strip():
            meta[name] = str(value)
    return meta


# ----------------------------------------------------------------------------- JPEG / PNG / ...
def _read_raster(path: Path) -> LoadedImage:
    data = np.fromfile(str(path), dtype=np.uint8)           # np.fromfile + imdecode: works with any path encoding
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageLoadError(f"'{path.name}' is neither a DICOM file nor a readable image (JPEG/PNG).")
    if img.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        img = cv2.cvtColor(img, code)
    if img.dtype != np.uint8:                                # e.g. 16-bit PNG
        img = to_uint8(img)
    return LoadedImage(img, "image", {"Rows": str(img.shape[0]), "Columns": str(img.shape[1])})