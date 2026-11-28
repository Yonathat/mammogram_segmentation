"""Discovery and loading of the trained models stored in `models/`.

The registry only looks at file names (cheap) and loads a checkpoint the first time it is requested.
Torch is imported lazily, so the rest of the app can be imported and tested without it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import (CLS_ARCH, CLS_DROP_RATE, CLS_PATTERN, CLS_PREFIX, MODELS_DIR, SEG_ENCODER, SEG_PATTERN,
                     SEG_PREFIX, STRATEGY_LABELS, TASK_CLS, TASK_SEG)
from .errors import ModelLoadError


def get_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class LoadedModel:
    """A network ready for inference, plus what the checkpoint says about how to use it."""
    task: str
    label: str
    path: Path
    network: Any
    threshold: float                 # decision threshold (classification) or binarization threshold (segmentation)
    min_area: int = 0                # segmentation post-processing: smallest component kept (tile pixels)
    device: str = "cpu"
    extra: dict = field(default_factory=dict)

    def predict(self, batch: np.ndarray) -> np.ndarray:
        """(N, 3, H, W) float32 -> probabilities: (N,) for classification, (N, H, W) for segmentation."""
        import torch
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(self.device)
            return torch.sigmoid(self.network(x))[:, 0].cpu().numpy()

    def describe(self) -> str:
        return f"{self.label} (threshold {self.threshold:.3f})"


class ModelRegistry:
    def __init__(self, models_dir: str | Path | None = None):
        self.models_dir = Path(models_dir) if models_dir else MODELS_DIR
        self._paths: dict[str, dict[str, Path]] = {TASK_CLS: {}, TASK_SEG: {}}
        self._cache: dict[tuple[str, str], LoadedModel] = {}
        self.refresh()

    # ------------------------------------------------------------------ discovery
    def refresh(self) -> None:
        """Re-scan the models folder (call it after training new models)."""
        self._paths = {TASK_CLS: self._scan(CLS_PATTERN, CLS_PREFIX), TASK_SEG: self._scan(SEG_PATTERN, SEG_PREFIX)}
        self._cache.clear()

    def _scan(self, pattern: str, prefix: str) -> dict[str, Path]:
        found = {}
        for path in sorted(self.models_dir.glob(pattern)):
            tag = path.stem[len(prefix):]
            found[STRATEGY_LABELS.get(tag, tag.replace("_", " ").title())] = path
        return found

    def labels(self, task: str) -> list[str]:
        return list(self._paths[task])

    # ------------------------------------------------------------------ loading
    def get(self, task: str, label: str) -> LoadedModel:
        key = (task, label)
        if key not in self._cache:
            path = self._paths[task].get(label)
            if path is None:
                raise ModelLoadError(f"No {task} model called '{label}' in {self.models_dir}.")
            self._cache[key] = self._load(task, label, path)
        return self._cache[key]

    def _load(self, task: str, label: str, path: Path) -> LoadedModel:
        import torch
        device = get_device()
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
            network = _build_network(task)
            network.load_state_dict(ckpt["state_dict"])
        except Exception as exc:
            raise ModelLoadError(f"Could not load '{path.name}': {exc}") from exc
        network.to(device).eval()
        return LoadedModel(task=task, label=label, path=path, network=network,
                           threshold=float(ckpt.get("threshold", 0.5)), min_area=int(ckpt.get("min_area", 0)),
                           device=device, extra={"strategy": ckpt.get("strategy"), "arch": ckpt.get("arch")})


def _build_network(task: str):
    """Same architectures as in the notebook, without downloading pretrained weights."""
    if task == TASK_CLS:
        import timm
        return timm.create_model(CLS_ARCH, pretrained=False, num_classes=1, drop_rate=CLS_DROP_RATE)
    import segmentation_models_pytorch as smp
    return smp.Unet(SEG_ENCODER, encoder_weights=None, in_channels=3, classes=1)