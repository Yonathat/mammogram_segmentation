# Mammography Classification and Segmentation with Lightweight Models (CBIS-DDSM): Head-Only vs. Partial Unfreezing

Comparison of two fine-tuning strategies applied to two ImageNet-pretrained lightweight models on mammograms from the
[CBIS-DDSM dataset](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset):

| Task | Model | Library |
|---|---|---|
| Classification (benign vs. malignant) | `mobilenetv3_large_100` | `timm` |
| Lesion segmentation | Mobile-UNet (U-Net with a MobileNetV3-Large encoder) | `segmentation_models_pytorch` |

Both models are fine-tuned with two strategies, starting from the same pretrained weights, data, splits, epoch budget and seed:

| Strategy | What is trained |
|---|---|
| **1. Head only** | Backbone frozen. Classification: only the new last layer. Segmentation: decoder + output convolution. |
| **2. Partial unfreezing** | Same as 1, plus the last blocks of the backbone (with a lower learning rate). |

> **Academic project. Not a medical device and not intended for clinical use.**

## Repository structure

```
cbis-ddsm-mobile/
├── README.md
├── requirements.txt
├── .gitignore
├── finetuning_cbis_ddsm.ipynb   # data, training and evaluation (main file)
├── app.py                       # entry point of the Gradio app (only launches the UI)
├── mammo_app/                   # app modules (see "Gradio app" below)
├── data/                        # NOT tracked (Kaggle download, patches, checkpoints)
└── models/
    ├── mobilenetv3_cls_head_only.pt   # classifier, Strategy 1 (+ decision threshold)
    ├── mobilenetv3_cls_partial.pt     # classifier, Strategy 2 (+ decision threshold)
    ├── mobileunet_seg_head_only.pt    # segmenter, Strategy 1 (+ post-processing params)
    └── mobileunet_seg_partial.pt      # segmenter, Strategy 2 (+ post-processing params)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The dataset (~6 GB) is downloaded from Kaggle inside the notebook. It requires Kaggle credentials:
either `~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.

## Usage

1. Open `finetuning_cbis_ddsm.ipynb` and run all cells in order. All hyperparameters live in the `CFG` cell.
2. Patch generation for segmentation takes a few minutes and is resumable.
3. Both strategies are trained and compared inside the notebook. Final weights of every model are saved to `models/`. The last section of the notebook shows how to load them and run inference.

## Gradio app

Graphical interface to analyze mammograms with the trained models. It accepts **DICOM** (read with `pydicom`),
**JPEG** and **PNG** files, and lets you choose the classification and the segmentation model independently
(the dropdowns list every checkpoint found in `models/`).

```bash
python app.py                 # http://127.0.0.1:7860
python app.py --share         # temporary public link
python app.py --models-dir /path/to/models
```

**Input types**
- **Full mammogram:** the segmenter slides over the image at the training scale (a 1024 px window is resized to 256 px,
  overlapping tiles are averaged). Each connected region of the mask is cropped from the original image and
  classified by the MobileNetV3 model.
- **Lesion crop / patch:** the uploaded image is classified as a single lesion crop and segmented as a single patch.

**Modules** (`app.py` contains no logic; every module has one responsibility)

| Module | Responsibility |
|---|---|
| `mammo_app/config.py` | Paths, constants and colors. Must match the notebook (sizes, normalization, architectures). |
| `mammo_app/dicom_io.py` | Reads DICOM / JPEG / PNG into an 8-bit grayscale image (modality LUT, MONOCHROME1 inversion, multi-frame). Exposes only technical metadata, no patient identifiers. |
| `mammo_app/model_registry.py` | Finds the checkpoints in `models/`, loads them on demand and caches them. |
| `mammo_app/preprocessing.py` | Padding, resizing and normalization identical to the notebook. |
| `mammo_app/inference.py` | Tiling, post-processing (threshold + minimum component size), region extraction and classification. |
| `mammo_app/visualization.py` | Overlay, boxes and probability heatmap. |
| `mammo_app/pipeline.py` | Orchestrates a whole analysis and returns images, table and summary. |
| `mammo_app/ui.py` | Gradio layout and event wiring only. |

**Adding a model:** train it in the notebook (it saves `mobilenetv3_cls_<tag>.pt` or `mobileunet_seg_<tag>.pt`) and
press *Refresh model list* in the app.

**Caveats**
- The app inherits the limitations of the models (see *Limitations*): lesion candidates come from the segmenter, so
  a missed lesion is never classified.
- The 1024 px tile size matches the resolution of CBIS-DDSM. Images with a different resolution or pixel spacing may
  need another value in *Advanced > Tile size*.
- DICOM to 8-bit conversion (min-max with the top 0.01% clipped) may differ slightly from the one used to create the
  Kaggle JPEGs used for training. Compare DICOM vs. JPEG results on the same case before trusting small differences.
- Some DICOM files use compressed transfer syntaxes. `pylibjpeg` is included in `requirements.txt`; if a file still fails
  to decode, try `pip install python-gdcm`.

## Method

**Data**
- Both lesion types (masses and calcifications) are used, with a `lesion_type` column for subgroup analysis.
- Label: `MALIGNANT = 1`; `BENIGN` and `BENIGN_WITHOUT_CALLBACK = 0`.
- The official train/test split is respected, with one adjustment: some patients have lesions in both the official train and test sets (the split was made per lesion type), so those patients are moved entirely to test. Validation is carved out of the remaining train patients **grouped by patient**, so no patient appears in more than one partition.
- The cropped images and ROI masks are mixed up in this Kaggle version, so they are identified through
  `dicom_info.csv` (`SeriesDescription`).
- Classification uses the lesion crops, padded to a square (black borders) and resized to 224×224 so the lesion shape is not distorted. Segmentation uses 1024 px windows around lesions, resized to
  256×256, plus negative patches without lesions so the model learns to output empty masks.

**Fine tuning (two strategies, for both models)**
- **Strategy 1 – Head only:** backbone frozen; only the new classification layer (or the decoder and output convolution, which have no pretrained weights) is trained.
- **Strategy 2 – Partial unfreezing:** the last backbone blocks are also unfrozen, with a lower learning rate than the new layers.
- All BatchNorm layers of the pretrained backbone are kept in eval mode (also in stage B), so ImageNet statistics are preserved. The model used in the demo is chosen on validation, never on test.
- Classification loss: weighted BCE (class imbalance). Segmentation loss: BCE + Dice.

## Evaluation

**Classification:** AUC-ROC, sensitivity, specificity, F1, confusion matrix, PR curve, 95% bootstrap
confidence intervals and per-lesion-type results. The decision threshold is chosen on validation to reach a
target sensitivity of 90%, since missing malignant cases is the costliest error. Other operating points (80% and 85% sensitivity) are also reported. Accuracy is not used as a
main metric because of class imbalance.

**Segmentation:** the binarization threshold and the minimum component size are tuned on validation. Dice, IoU and HD95 on lesion patches, plus the false positive rate on lesion-free patches
(empty masks are reported separately).

**Strategy comparison:** both strategies are evaluated on the same test set. Confidence intervals and the paired
differences (AUC for classification; Dice, IoU and HD95 for segmentation) are computed with a bootstrap that
resamples **patients**, so lesions of the same patient are not treated as independent. Training cost
(trainable parameters, time) is reported as well.

**Qualitative inspection:** severe false negatives, over-expanded masks and false positives.

## Results

Fill in after running the notebook (last cell prints the summary). Metrics are on the held-out test set.

**Classification** (threshold chosen on validation for 90% sensitivity)

| Strategy | AUC | Sensitivity | Specificity | F1 | Trainable params |
|---|---|---|---|---|---|
| Head only | `__` | `__` | `__` | `__` | `__` |
| Partial unfreezing | `__` | `__` | `__` | `__` | `__` |

AUC difference (Strategy 2 − Strategy 1), 95% CI: `__`

**Segmentation**

| Strategy | Dice | IoU | HD95 (px) | Lesion detection | FP rate (empty patches) | Trainable params |
|---|---|---|---|---|---|---|
| Head only | `__` | `__` | `__` | `__` | `__` | `__` |
| Partial unfreezing | `__` | `__` | `__` | `__` | `__` | `__` |

Dice difference (Strategy 2 − Strategy 1), 95% CI: `__`

## Limitations

- The classifier works on **lesion crops**, so it assumes the lesion location is already known. There is no
  detection step for full mammograms.
- The segmenter works on fixed-size patches, not on full-resolution mammograms. HD95 is measured in pixels of
  the 256 px patch (about 4× in original pixels).
- Lesions larger than the sampling window may be cut off in the patches.
- Single dataset, single split: no external validation. Results may not generalize to other scanners or populations.
- Segmentation masks in CBIS-DDSM are region-level annotations, so Dice on calcification clusters is not directly
  comparable to Dice on masses.

## Dataset and references

- Kaggle version: [awsaf49/cbis-ddsm-breast-cancer-image-dataset](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset)
- Original dataset: CBIS-DDSM, The Cancer Imaging Archive. Lee, R.S. et al., *A curated mammography data set for use
  in computer-aided detection and diagnosis research*, Scientific Data, 2017.
- Check the dataset's terms of use before redistributing any data or derived images.