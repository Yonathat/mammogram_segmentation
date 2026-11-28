"""Gradio interface. Only layout and event wiring: all the logic lives in the other modules."""
from __future__ import annotations

import logging

import gradio as gr
import pandas as pd

from .config import (APP_TITLE, DEFAULT_WINDOW, DISCLAIMER, MODE_CROP, MODE_FULL, NONE_LABEL, TASK_CLS, TASK_SEG)
from .errors import MammoAppError
from .model_registry import ModelRegistry
from .pipeline import TABLE_COLUMNS, AnalysisOptions, run_analysis

log = logging.getLogger(__name__)


def build_ui(models_dir=None) -> gr.Blocks:
    registry = ModelRegistry(models_dir)

    def choices(task):
        return [NONE_LABEL] + registry.labels(task)

    def default(task):
        found = registry.labels(task)
        return found[0] if found else NONE_LABEL

    def analyze(path, mode, cls_label, seg_label, clean_annotations, window, overlap, cls_thr, seg_thr):
        if not path:
            raise gr.Error("Please upload a DICOM, JPEG or PNG file first.")
        options = AnalysisOptions(
            mode=mode,
            cls_label=None if cls_label == NONE_LABEL else cls_label,
            seg_label=None if seg_label == NONE_LABEL else seg_label,
            window=int(window),
            overlap=float(overlap),
            cls_threshold=cls_thr or None,
            seg_threshold=seg_thr or None,
            clean_annotations=bool(clean_annotations),
        )
        try:
            out = run_analysis(path, options, registry)
        except MammoAppError as exc:
            raise gr.Error(str(exc))
        except Exception as exc:                                   # unexpected: log it, show a short message
            log.exception("Analysis failed")
            raise gr.Error(f"Unexpected error: {exc}")

        table = pd.DataFrame(out.table_rows, columns=TABLE_COLUMNS)
        return out.status_banner, out.original, out.overlay, out.heatmap, out.summary, table, out.metadata

    def refresh():
        registry.refresh()
        return (gr.update(choices=choices(TASK_CLS), value=default(TASK_CLS)),
                gr.update(choices=choices(TASK_SEG), value=default(TASK_SEG)))

    with gr.Blocks(title=APP_TITLE) as demo:
        gr.Markdown(f"# {APP_TITLE}\n{DISCLAIMER}")
        with gr.Row():
            with gr.Column(scale=1):
                file_in = gr.File(label="Mammogram (DICOM, JPEG or PNG)", type="filepath")
                mode = gr.Radio([MODE_FULL, MODE_CROP], value=MODE_FULL, label="Input type",
                                info="Full mammogram: the segmenter finds lesions and each one is classified. "
                                     "Lesion crop / patch: the image is analysed as a single lesion crop / patch.")
                cls_dd = gr.Dropdown(choices(TASK_CLS), value=default(TASK_CLS), label="Classification model")
                seg_dd = gr.Dropdown(choices(TASK_SEG), value=default(TASK_SEG), label="Segmentation model")
                refresh_btn = gr.Button("Refresh model list")
                with gr.Accordion("Advanced", open=False):
                    clean_chk = gr.Checkbox(
                        value=True,
                        label="Clean background annotations",
                        info="Removes isolated background text/markers (e.g. 'LMI') in full-mammogram mode.",
                    )
                    window = gr.Slider(512, 2048, value=DEFAULT_WINDOW, step=64, label="Tile size (px of the original image)",
                                       info="1024 matches the training scale; change it for images with other resolutions.")
                    overlap = gr.Slider(0.0, 0.75, value=0.5, step=0.05, label="Tile overlap")
                    cls_thr = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Classification threshold (0 = saved)")
                    seg_thr = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Segmentation threshold (0 = saved)")
                run_btn = gr.Button("Analyze", variant="primary")
            with gr.Column(scale=3):
                status_banner = gr.Markdown()
                with gr.Row():
                    img_original = gr.Image(label="Image", interactive=False)
                    img_overlay = gr.Image(label="Segmentation and regions", interactive=False)
                    img_heat = gr.Image(label="Segmentation probability", interactive=False)
                summary = gr.Markdown()
                table = gr.Dataframe(headers=TABLE_COLUMNS, interactive=False, wrap=True, label="Regions")
                with gr.Accordion("File metadata", open=False):
                    meta = gr.JSON()

        run_btn.click(
            analyze,
            [file_in, mode, cls_dd, seg_dd, clean_chk, window, overlap, cls_thr, seg_thr],
            [status_banner, img_original, img_overlay, img_heat, summary, table, meta],
        )
        refresh_btn.click(refresh, None, [cls_dd, seg_dd])
    return demo