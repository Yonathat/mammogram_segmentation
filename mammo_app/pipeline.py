"""Orchestration: file -> image -> models -> images, table and summary for the UI. No UI code here."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DISCLAIMER, MODE_FULL, TASK_CLS, TASK_SEG
from .cleaning import clean_mammogram, filter_regions_outside_mask
from .dicom_io import load_image
from .errors import MammoAppError
from .inference import (Region, binarize, classify_regions, find_regions, segment_full_image,
                        segment_single_patch, whole_image_region)
from .model_registry import ModelRegistry
from .visualization import render_heatmap, render_original, render_overlay

TABLE_COLUMNS = ["Region", "Bounding box (x0, y0, x1, y1)", "Segmentation confidence",
                 "Malignancy probability", "Prediction"]



@dataclass
class AnalysisOptions:
    mode: str = MODE_FULL
    cls_label: str | None = None          # None -> no classification
    seg_label: str | None = None          # None -> no segmentation
    window: int = 1024
    overlap: float = 0.5
    cls_threshold: float | None = None    # None or 0 -> use the threshold saved in the checkpoint
    seg_threshold: float | None = None
    clean_annotations: bool = True


@dataclass
class AnalysisOutput:
    original: np.ndarray
    overlay: np.ndarray
    heatmap: np.ndarray | None
    status_banner: str
    summary: str
    table_rows: list[list] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def run_analysis(path, options: AnalysisOptions, registry: ModelRegistry) -> AnalysisOutput:
    loaded = load_image(path)
    image = loaded.image
    full_mode = options.mode == MODE_FULL

    notes: list[str] = []
    breast_mask = None

    if options.clean_annotations and full_mode:
        cleaned_res = clean_mammogram(image)
        image = cleaned_res.image
        breast_mask = cleaned_res.breast_mask
        if cleaned_res.removed_components > 0:
            notes.append(f"Removed {cleaned_res.removed_components} isolated background component(s).")

    cls_model = registry.get(TASK_CLS, options.cls_label) if options.cls_label else None
    seg_model = registry.get(TASK_SEG, options.seg_label) if options.seg_label else None
    if cls_model is None and seg_model is None:
        raise MammoAppError("Select at least one model (classification and/or segmentation).")

    seg_out, mask, regions = None, None, []

    if seg_model is not None:
        seg_out = (segment_full_image(seg_model, image, options.window, options.overlap) if full_mode
                   else segment_single_patch(seg_model, image))
        mask = binarize(seg_out.prob, options.seg_threshold or seg_model.threshold, seg_model.min_area)
        if full_mode:
            regions = find_regions(mask, seg_out.prob, seg_out.sx, seg_out.sy, image.shape)
            # Mask and filter
            if breast_mask is not None:
                regions = filter_regions_outside_mask(regions, breast_mask)
    elif full_mode:
        notes.append("A full mammogram cannot be classified without a segmentation model: it is the segmenter "
                     "that finds the lesion candidates to classify. Select a segmentation model, or switch the "
                     "input type to *Lesion crop / patch*.")

    if cls_model is not None:
        if not full_mode:
            regions = [whole_image_region(image.shape)]              # the uploaded image is the lesion crop
        classify_regions(cls_model, image, regions, options.cls_threshold or cls_model.threshold)

    table_rows = [_row(r) for r in regions]
    if not table_rows and seg_model is not None and full_mode:
        table_rows = [["-", "No lesion candidates detected", "-", "-", "no findings"]]

    status_banner = _build_status_banner(options, cls_model, seg_model, regions)

    return AnalysisOutput(
        original=render_original(image),
        overlay=render_overlay(image, mask, regions if full_mode else []),
        heatmap=None if seg_out is None else render_heatmap(image, seg_out.prob),
        status_banner=status_banner,
        summary=_summary(loaded, options, cls_model, seg_model, regions, mask, notes),
        table_rows=table_rows,
        metadata=loaded.metadata)


def _build_status_banner(options: AnalysisOptions, cls_model, seg_model, regions: list[Region]) -> str:
    scored = [r for r in regions if r.malignancy_prob is not None]
    if scored:
        top = max(scored, key=lambda r: r.malignancy_prob)
        return (
            f"### Result: {len(regions)} lesion candidate(s) · "
            f"Highest malignancy probability: **{top.malignancy_prob:.1%}** (`{top.label}`)"
        )
    if seg_model is not None and options.mode == MODE_FULL and not regions:
        return "### Result: No lesion candidates detected (malignancy probability: N/A — no region to evaluate)"
    if regions:
        return f"### Result: {len(regions)} region(s) found"
    return "### Result: Analysis completed"


def _row(r: Region) -> list:
    return [f"#{r.index}", str(r.bbox),
            "-" if r.seg_confidence is None else f"{r.seg_confidence:.2f}",
            "-" if r.malignancy_prob is None else f"{r.malignancy_prob:.3f}",
            "-" if r.label is None else r.label]


def _summary(loaded, options, cls_model, seg_model, regions, mask, notes) -> str:
    h, w = loaded.image.shape
    lines = [f"**Input:** {loaded.source.upper()} · {w}×{h} px · {options.mode}"]
    if seg_model is not None:
        lines.append(f"**Segmentation model:** {seg_model.describe()}, minimum component {seg_model.min_area} px")
    if cls_model is not None:
        lines.append(f"**Classification model:** {cls_model.describe()}")

    if seg_model is not None:
        if options.mode == MODE_FULL:
            lines.append(f"**Lesion candidates found:** {len(regions)}" if regions
                         else "**Lesion candidates found:** 0 (no suspicious regions above threshold)")
        else:
            lines.append("**Segmented area:** " + ("none (empty mask)" if not mask.any()
                                                   else f"{mask.mean():.1%} of the patch"))
    scored = [r for r in regions if r.malignancy_prob is not None]
    if scored:
        top = max(scored, key=lambda r: r.malignancy_prob)
        lines.append(f"**Highest malignancy probability:** {top.malignancy_prob:.1%} "
                     f"(region #{top.index}, predicted *{top.label}*)")
    elif cls_model is not None and seg_model is not None and options.mode == MODE_FULL:
        lines.append("**Highest malignancy probability:** N/A (classification runs only on segmented lesion candidates)")
    lines += [f"> {n}" for n in notes]
    lines.append(f"\n*{DISCLAIMER}*")
    return "\n\n".join(lines)