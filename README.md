# Liquid Level Estimation from Images

Two deep-learning approaches to estimate the volume of liquid (in mL) in a cup from a single photo, built and trained in Google Colab (NVIDIA A100).

| Approach | Notebook | Task | Model |
|---|---|---|---|
| 1. Regression | [`EfficientNetB3_Final.ipynb`](notebooks/EfficientNetB3_Final.ipynb) | Predict the volume directly as a number | EfficientNet-B3 (`timm`, pretrained) |
| 2. Segmentation | [`yolov8l_Final.ipynb`](notebooks/yolov8l_Final.ipynb) | Detect/segment the cup, hand and the liquid-level class (20–280 mL) | YOLOv8l-seg (`ultralytics`) |

## 1. EfficientNet-B3 regression

- **Data:** 773 images in folders named `data<volume>` (the folder name is the label in mL). Stratified split: 540 train / 155 val / 78 test (70/20/10, seed 42).
- **Model:** `efficientnet_b3` from `timm`, 1 output, dropout 0.3. Input resized to 224×224.
- **Training:** L1 loss (MAE), Adam (lr 5e-5), batch size 32, up to 80 epochs, early stopping (patience 15) on validation accuracy at ±10 mL.
- **Test results:**

| Metric | Value |
|---|---|
| MAE | **4.26 mL** |
| Accuracy @ ±10 mL | **91.03 %** |
| Accuracy @ ±5 mL | **71.79 %** |

The notebook also prints predicted vs. actual volumes and shows 30 test images with their predictions.

## 2. YOLOv8l instance segmentation

- **Data:** 804 images with polygon annotations (COCO JSON, converted to YOLO format). Random split: 562 train / 158 val / 84 test.
- **Classes (16):** `cup`, `hand`, `20mL`, `40mL`, … `280mL` (steps of 20 mL).
- **Training:** `yolov8l-seg.pt`, 50 epochs, image size 640, batch 16, Ultralytics 8.3.166 (~8 minutes on an A100).
- **Test results (84 images):**

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.747 | 0.609 | 0.631 | 0.517 |
| Mask | 0.760 | 0.616 | 0.649 | 0.505 |

- Strongest classes: `hand`, `200mL`, `280mL`, `60mL`. Weakest: `80mL`, `220mL`, `140mL` (few test instances per class, so per-class numbers are noisy).
- Mean mask mAP50 over the 14 mL classes: 0.613.

## Repository layout

```
.
├── notebooks/
│   ├── EfficientNetB3_Final.ipynb
│   └── yolov8l_Final.ipynb
├── requirements.txt
└── README.md
```

## How to run

The notebooks were written for Google Colab with a GPU runtime:

1. Open a notebook in Colab (or upload it).
2. Upload your dataset zip to Google Drive and update the paths (`/content/drive/MyDrive/...`) in the first cells.
3. Run the cells in order.

To run locally instead:

```bash
pip install -r requirements.txt
jupyter notebook
```

## Dataset

The dataset is **not included** in this repository. The notebooks expect one folder per volume (`data20`, `data40`, …, `data280`), each containing an `images/` folder (and an `annotations.json` in COCO format for the YOLO notebook).

## Limitations

- Small dataset (a few hundred images); per-class results for the YOLO model are based on very few instances.
- Images are split randomly; if several frames come from the same recording, near-duplicates can end up in both train and test and make results look better than they would on new scenes.
- Results are for the specific cup, background and lighting conditions in the dataset and may not generalize elsewhere.

## Tech stack

Python, PyTorch, timm, Ultralytics YOLOv8, scikit-learn, pandas, matplotlib, Google Colab.
