# Pneumonia detection on chest X-rays with YOLOv8

Detects lung opacities (pneumonia) on chest X-rays and draws a bounding box around each one. Built on the
[RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) dataset:
26,684 labelled training DICOMs and 3,000 unlabelled test DICOMs, all 1024 × 1024.

**Final Kaggle score: 0.1702** (stage 2 test set, late submission).

**Main notebook: [`nb1.ipynb`](rsna-pneumonia-detection-challenge/nb1.ipynb).** All the work happens here, run locally on an Apple M3 Pro:
data exploration, preprocessing, every training experiment (augmentation comparisons, YOLOv8n), evaluation with the
competition metric, the classifier filter, and the submission post-processing.

[`yolov8m_kaggle.ipynb`](rsna-pneumonia-detection-challenge/yolov8m_kaggle.ipynb) comes after all of that. It's the same
pipeline with the same settings, with the only change being a stronger model: YOLOv8m instead of YOLOv8n, and YOLOv8s-cls instead of YOLOv8n-cls.
It runs on Kaggle because local GPU power was limited (about 5.6 min per epoch for even the smallest model), and Kaggle's free GPU trained YOLOv8m in 5.4 h.
That's why the best model and the final score come from this notebook, even though `nb1.ipynb` is the main one.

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
| YOLOv8n, full data, X-ray augmentation | 0.134 | 0.197 | 0.129 (with classifier filter) |
| + boxes shrunk to 87.5%, lower threshold | | | 0.1654 |
| YOLOv8m, full data, X-ray augmentation | 0.141 | 0.208 | |
| **+ boxes shrunk to 87.5%, lower threshold (final submission)** | | | **0.1702** |

The main findings:
- **Augmentation mostly fights overfitting.** Without it the model overfits from about epoch 11.
- **The Kaggle test score is much lower than val.** The training labels were mostly read by one doctor, while the test set
  was labelled by three, including a radiologist. Post-processing (thresholds, box size) helped most on the test set; a bigger model helped only slightly, and a classifier filter not at all
  (val 0.208 → 0.210 for YOLOv8m, and slightly worse on the mini-test).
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

`nb1.ipynb` was run on an Apple M3 Pro (`device="mps"`); on an NVIDIA GPU use `device=0`. Because local GPU power was limited, the YOLOv8m model
was trained in `yolov8m_kaggle.ipynb` on a Kaggle GPU. That notebook reads the data from `/kaggle/input` and needs the competition dataset attached, a GPU accelerator and internet turned on.

## Repository layout

```
pneumonia-obj-detection/
├── README.md
└── rsna-pneumonia-detection-challenge/
    ├── nb1.ipynb              # main notebook: full pipeline and all experiments (local)
    └── yolov8m_kaggle.ipynb   # final run, same pipeline with a stronger model (Kaggle GPU)
```

The dataset, generated PNGs, training runs and model weights are not included; they're too large for git.
