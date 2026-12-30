# Pneumonia detection on chest X-rays with YOLOv8

Detects lung opacities (pneumonia) on chest X-rays and draws a bounding box around each one. Built on the
[RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) dataset:
26,684 labelled training DICOMs and 3,000 unlabelled test DICOMs, all 1024 × 1024.

**Final Kaggle score: 0.1702** (stage 2 test set, late submission).

Everything lives in one notebook: [`rsna-pneumonia-detection-challenge/nb1.ipynb`](rsna-pneumonia-detection-challenge/nb1.ipynb).

## Pipeline

1. **Explore the data:** label and class counts, box sizes and positions, DICOM header metadata (age, sex, view position).
2. **Preprocess:** DICOM → min-max normalised 512 × 512 grayscale PNG.
3. **Split:** 80 / 10 / 10 train / val / mini-test, with a fixed seed, saved to `data/split.csv`.
4. **Convert to YOLO format:** one label file per image (`class cx cy w h`, as 0–1 fractions) plus `data.yaml`.
5. **Train YOLOv8:** compare no augmentation with X-ray-specific augmentation, then train on the full data.
6. **Evaluate with the competition metric:** TP / (TP + FP + FN) averaged over IoU 0.40–0.75. Tune the confidence threshold on val.
7. **Optional classifier filter:** a whole-image normal / not normal / opacity classifier that can veto boxes.
8. **Make a submission:** shrink boxes to 87.5% and lower the confidence threshold.

## Results

| Model | Val mAP50-95 | Val competition score | Kaggle test score |
|---|---|---|---|
| YOLOv8n, 50% data, no augmentation | 0.096 | | |
| YOLOv8n, 50% data, X-ray augmentation | 0.125 | 0.194 | |
| YOLOv8n, full data, X-ray augmentation | 0.134 | 0.197 | 0.129 |
| + boxes shrunk to 87.5%, lower threshold | | | 0.1654 |
| **YOLOv8m, same settings + shrunk boxes, lower threshold (final submission)** | 0.141 | | **0.1702** |

The main findings:
- **Augmentation mostly fights overfitting.** Without it the model overfits from about epoch 11.
- **The Kaggle test score is much lower than val.** The training labels were mostly read by one doctor, while the test set
  was labelled by three, including a radiologist. Post-processing (thresholds, box size) helped most on the test set; a bigger model helped only slightly, and a classifier filter not at all.
- **View position is a strong shortcut feature.** 38% of AP films show pneumonia, against 9% of PA films, because AP is used for patients too sick to stand.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install ultralytics pydicom pandas numpy pillow matplotlib tqdm jupyter
```

Download the competition data with the [Kaggle CLI](https://github.com/Kaggle/kaggle-api). You need to accept the competition rules on Kaggle first.

```bash
cd rsna-pneumonia-detection-challenge
kaggle competitions download -c rsna-pneumonia-detection-challenge
unzip rsna-pneumonia-detection-challenge.zip
```

The notebook expects `stage_2_train_images/`, `stage_2_test_images/`, `stage_2_train_labels.csv` and
`stage_2_detailed_class_info.csv` next to `nb1.ipynb`, and it should be run from that folder. Generated files
(`data/`, `runs/`) are created there too.

Trained on an Apple M3 Pro (`device="mps"`). On an NVIDIA GPU use `device=0`. The YOLOv8m model was trained on a Kaggle GPU.

## Repository layout

```
pneumonia-obj-detection/
├── README.md
└── rsna-pneumonia-detection-challenge/
    └── nb1.ipynb        # the full pipeline
```

The dataset, generated PNGs, training runs and model weights are not included; they're too large for git.
