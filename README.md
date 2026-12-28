# Liquid Level Estimation from Images

Two deep-learning approaches to estimate the volume of liquid (in mL) in a cup from a single photo, trained in Google Colab (NVIDIA A100).

| Approach | Notebook | Task | Model |
|---|---|---|---|
| 1. Regression | [`EfficientNetB3.ipynb`](notebooks/EfficientNetB3.ipynb) | Predict the volume directly as a number | EfficientNet-B3 (`timm`, pretrained) |
| 2. Segmentation | [`yolov8.ipynb`](notebooks/yolov8.ipynb) | Detect and segment the cup, the hand and the liquid-level class (20–280 mL) | YOLOv8l-seg (`ultralytics`) |

---

## 1. EfficientNet-B3 regression

**Setup**
- **Data:** 773 images in folders named `data<volume>` (the folder name is the label in mL). Stratified split: 540 train / 155 val / 78 test (70/20/10, seed 42).
- **Model:** `efficientnet_b3` from `timm`, 1 output, dropout 0.3, input resized to 224×224.
- **Training:** L1 loss (MAE), Adam (lr 5e-5), batch size 32, up to 80 epochs, early stopping (patience 15) on validation accuracy at ±10 mL.

**Test results (78 images)**

| Metric | Value |
|---|---|
| MAE | **4.26 mL** |
| Accuracy @ ±10 mL | **91.03 %** |
| Accuracy @ ±5 mL | **71.79 %** |

### Training curve

![Loss curve](results/efficient/loss_curve.png)

- The loss drops quickly in the first ~10 epochs (from ~90 mL to under 10 mL of average error), then slowly improves to about 3–4 mL on training data and 4–5 mL on validation data.
- Train and validation curves stay close together, so there is no strong overfitting.
- Validation accuracy at ±10 mL is noisy from epoch to epoch (roughly 83–93 % late in training, best 92.9 %). The validation set is small (155 images), so single epochs vary.

### Example predictions

![Predictions](results/efficient/predictions_grid.png)

- Most predictions are within 1–3 mL of the true value, including when the cup is held in one or both hands.
- The largest errors appear when the cup is small and far from the camera (bottom right: 151.65 mL predicted vs 169 mL actual), where the liquid covers only a few pixels at 224×224.
- About 9 out of 10 test images are within ±10 mL, but only about 7 out of 10 are within ±5 mL, so the model is good for a rough estimate and less reliable for precise measurement.

---

## 2. YOLOv8l instance segmentation

**Setup**
- **Data:** 804 images with polygon annotations (COCO JSON converted to YOLO format). Random split: 562 train / 158 val / 84 test.
- **Classes (16):** `cup`, `hand`, `20mL`, `40mL`, … `280mL` (steps of 20 mL).
- **Training:** `yolov8l-seg.pt`, 50 epochs, image size 640, batch 16, Ultralytics 8.3.166 (about 8 minutes on an A100).

**Test results (84 images)**

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.747 | 0.609 | 0.631 | 0.517 |
| Mask | 0.760 | 0.616 | 0.649 | 0.505 |

Mean mask mAP50 over the 14 mL classes: 0.613.

### Training curves

![Training curves](results/yolo/training_curves.png)

- All training losses (box, segmentation, classification, DFL) decrease steadily.
- Precision, recall and mAP are still rising at epoch 50. The model has not converged yet, so longer training would probably improve the results.
- Validation segmentation and DFL losses flatten out around epoch 20–30, with a slight rise in DFL loss. This is a mild sign that gains from more epochs may be limited without more data or stronger augmentation.

### Example predictions

![Predictions](results/yolo/predictions_grid.png)

- The model reliably finds the cup and the hand (`hand` has the best score, mAP50 0.84).
- When the volume class is right, the mask follows the liquid well. The class is often right or one step (20 mL) away, for example 100 mL vs 120 mL.
- Some images contain a second, low-confidence wrong volume on the same cup (for example `260mL 0.41` next to `120mL 0.84`).

More examples:

![Example 1](results/yolo/prediction_example_1.png)
![Example 2](results/yolo/prediction_example_2.png)
![Example 3](results/yolo/prediction_example_3.png)

### Per-class observations
- **Strongest:** `hand`, `200mL`, `280mL`, `60mL`.
- **Weakest:** `80mL` (mask mAP50 ≈ 0.09, recall ≈ 0.06), then `220mL` and `140mL`.
- Each volume class has only 3–16 test instances, so per-class numbers are noisy. A weak class can reflect a handful of images rather than a real failure.

---

## Comparing the two approaches

- **EfficientNet-B3** outputs a continuous value and reaches an average error of 4.26 mL. It is simple, fast to train and the more direct fit for "how many mL?".
- **YOLOv8l-seg** treats each 20 mL level as a class and also localizes the cup and hand. It is more informative visually, but the metrics (mAP) are not comparable to MAE, and fine-grained neighbouring classes are hard to separate with this amount of data.

## Repository layout

```
.
├── notebooks/
│   ├── EfficientNetB3.ipynb
│   └── yolov8.ipynb
├── results/
│   ├── efficient/
│   └── yolo/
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

- Small dataset (a few hundred images); per-class results for the YOLO model rest on very few instances.
- Images are split randomly. If several frames come from the same recording, near-duplicates can end up in both train and test and make results look better than they would on new scenes.
- The EfficientNet test results come from the model at the last epoch, not from the best validation checkpoint.
- Results are specific to the cup, background and lighting of this dataset and may not generalize elsewhere.

## Tech stack

Python, PyTorch, timm, Ultralytics YOLOv8, scikit-learn, pandas, matplotlib, Google Colab.

