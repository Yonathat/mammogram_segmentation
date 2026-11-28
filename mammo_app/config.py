"""Paths and constants shared by every module. Keep this file free of heavy imports."""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# Checkpoint naming produced by the training notebook: <prefix>_<strategy tag>.pt
CLS_PATTERN, CLS_PREFIX = "mobilenetv3_cls_*.pt", "mobilenetv3_cls_"
SEG_PATTERN, SEG_PREFIX = "mobileunet_seg_*.pt", "mobileunet_seg_"
STRATEGY_LABELS = {"head_only": "Head only", "partial": "Partial unfreezing", "best": "Best (legacy)"}

# ----------------------------------------------------------------------------- architectures (same as the notebook)
CLS_ARCH = "mobilenetv3_large_100"
CLS_DROP_RATE = 0.3
SEG_ENCODER = "tu-mobilenetv3_large_100"

# ----------------------------------------------------------------------------- preprocessing (same as the notebook)
CLS_SIZE = 224            # classifier input (lesion crop, padded to a square)
SEG_SIZE = 256            # segmentation tile
DEFAULT_WINDOW = 1024     # px of the original image represented by one SEG_SIZE tile during training
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ----------------------------------------------------------------------------- inference
SEG_BATCH_SIZE = 16
BACKGROUND_LEVEL = 15            # gray level below which a pixel counts as background
BACKGROUND_TILE_FRACTION = 0.05  # tiles with less tissue than this are skipped
LESION_MARGIN = 0.10             # extra margin around a detected region before classifying it
MAX_REGIONS = 10                 # classify at most this many candidate regions

# ----------------------------------------------------------------------------- UI / display
TASK_CLS, TASK_SEG = "classification", "segmentation"
NONE_LABEL = "None"
MODE_FULL = "Full mammogram"
MODE_CROP = "Lesion crop / patch"

MAX_DISPLAY_SIDE = 1600
MASK_COLOR = (255, 215, 0)
MALIGNANT_COLOR = (255, 0, 0)
BENIGN_COLOR = (0, 200, 0)
NEUTRAL_COLOR = (255, 255, 255)

APP_TITLE = "Mammography analysis · MobileNetV3 + Mobile-UNet (CBIS-DDSM)"
DISCLAIMER = ("Academic project. Not a medical device: results must not be used for diagnosis "
              "or any clinical decision.")