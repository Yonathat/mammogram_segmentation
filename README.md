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
├── predict.py                   # optional: inference script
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