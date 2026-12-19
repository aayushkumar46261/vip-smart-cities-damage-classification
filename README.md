# VIP Smart Cities — Building Damage Classification

Final project for **VIP Smart Cities for Data Science (Fall 2026)**: 4-class RGB building damage classification (`224 × 224` images) progressing from a MobileNetV2 transfer learning baseline (**66.67%**) to a multi-family ensemble combining a fine-tuned **ConvNeXt-Tiny** CNN (with horizontal-flip TTA) and a **5-fold RBF SVM** trained on frozen **DINOv2-base** embeddings (**78.62%**, **+11.95 percentage points**).

> **Note on data & evaluation:** All validation metrics are reported on a single fixed stratified 80/20 split (`3,310` training / `828` validation images, `seed=42`). Five-fold cross-validation was run exclusively on the `3,310` training images with SHA-256 duplicate checking. Competition datasets, model checkpoints, and generated submission CSVs are excluded from version control via `.gitignore`.

---

## Results Summary

| Stage / Method | Model Family | Val Accuracy | Correct / 828 | Notes |
|---|---|---:|---:|---|
| MobileNetV2 (head only) | CNN | 63.53% | 526 | Stage 1 baseline before fine-tuning |
| MobileNetV2 (fine-tuned) | CNN | 66.67% | 552 | Top 30 layers unfrozen, `lr=1e-5` |
| EfficientNetB0 (initial FT) | CNN | 71.62% | 593 | Class-weighted, gentle augmentation, `lr=2e-5` |
| EfficientNetB0 (continued FT) | CNN | 72.71% | 602 | Unweighted loss, top 100 layers, `clipnorm=1.0` |
| DINOv2-base (LogReg 5-fold CV) | Frozen ViT + Linear | 72.71% | 602 | 5-fold OOF CV: 72.54% (`C=1.0`, flip TTA) |
| ConvNeXt-Tiny (fine-tuned) | CNN | 73.91% | 612 | Mixed precision, `AdamW` (`lr=1e-5, wd=1e-4`) |
| EfficientNetB0 + ConvNeXt-Tiny (TTA) | CNN Ensemble | 74.40% | 616 | Equal probability average |
| ConvNeXt-Tiny + horizontal flip TTA | CNN | 74.76% | 619 | 2-view TTA (original + mirrored) |
| DINOv2 LogReg + ConvNeXt + EfficientNet | Multi-Family | 76.69% | 635 | Equal 3-way probability average |
| DINOv2 LogReg + ConvNeXt (TTA) | Multi-Family | 77.78% | 644 | Equal 2-way probability average |
| DINOv2 LogReg + SVM + 2× ConvNeXt (TTA) | Multi-Family | 78.50% | 650 | Weighted probability average |
| **DINOv2 RBF SVM (5-fold) + ConvNeXt (TTA)** | **Multi-Family** | **78.62%** | **651** | **Selected final ensemble (equal average)** |
| DINOv2 Global+Patch SVM + ConvNeXt (TTA) | Multi-Family | 78.62% | 651 | Higher 5-fold CV (74.74%), tied holdout |

### Five-Fold Cross-Validation on Frozen DINOv2-base Features

| Classifier | Features | `C` | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Overall OOF |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | Global (CLS) | 1.0 | 72.81% | 69.64% | 74.62% | 72.81% | 72.81% | 72.54% |
| LogisticRegression | Global (CLS) | 10.0 | 71.75% | 69.03% | 72.96% | 71.45% | 72.51% | 71.54% |
| LogisticRegression | Global (CLS) | 100.0 | 66.92% | 67.37% | 70.24% | 67.67% | 68.58% | 68.16% |
| RBF SVM | Global (CLS) | 1.0 | 74.02% | 72.51% | 74.47% | 73.72% | 74.32% | 73.81% |
| RBF SVM | Global (CLS) | 10.0 | 74.62% | 70.54% | 74.17% | 72.81% | 72.96% | 73.02% |
| **RBF SVM** | **Global + Patch** | **1.0** | **75.53%** | **73.11%** | **75.53%** | **75.08%** | **74.47%** | **74.74%** |

---

## Dataset & Class Distribution

- **Total training images:** `4,138` (`3,310` train split / `828` stratified validation split)
- **Test images:** `498` (unlabeled; verified against `sample_submission.csv`)
- **Majority-class baseline:** ~`37.44%` (`UD`)

| Label | Code | Description | Full Train | Train Split | Class Weight |
|---:|---|---|---:|---:|---:|
| 0 | `HvD` | Heavy Damage | 919 | 735 | 1.1259 |
| 1 | `MiD` | Minor Damage | 869 | 695 | 1.1906 |
| 2 | `MoD` | Moderate Damage | 799 | 639 | 1.2950 |
| 3 | `UD` | Undamaged | 1,551 | 1,241 | 0.6668 |

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Raw Dataset<br/>(4,138 train / 498 test)"] --> B["Stratified 80/20 Split<br/>(seed=42, SHA-256 dedup)"]
    B --> C["MobileNetV2 Baseline<br/>(66.67%)"]
    B --> D["EfficientNetB0<br/>(71.62% → 72.71%)"]
    B --> E["ConvNeXt-Tiny + Flip TTA<br/>(73.91% → 74.76%)"]
    B --> F["Frozen DINOv2-base<br/>(CLS & Patch + Flip TTA)"]
    F --> G["5-Fold CV<br/>LogReg / RBF SVM"]
    E --> H["Final Ensemble<br/>ConvNeXt TTA + DINOv2 SVM<br/>(78.62% / 651 of 828)"]
    G --> H
```

---

## Figures

### Model Comparison: Baseline vs. EfficientNetB0
![MobileNetV2 vs EfficientNetB0 Comparison](figures/efficientnet_vs_mobilenet.png)

### Confusion Matrices
| MobileNetV2 Baseline (66.67%) | EfficientNetB0 Initial FT (71.62%) |
| :---: | :---: |
| ![MobileNetV2 Confusion Matrix](figures/mobilenet_confusion_matrix.png) | ![EfficientNetB0 Confusion Matrix](figures/efficientnet_confusion_matrix.png) |

### Training Curves
| MobileNetV2 Accuracy | EfficientNetB0 Accuracy | EfficientNetB0 Loss |
| :---: | :---: | :---: |
| ![MobileNetV2 Accuracy Curves](figures/mobilenet_accuracy_curves.png) | ![EfficientNetB0 Accuracy Curves](figures/efficientnet_accuracy_curves.png) | ![EfficientNetB0 Loss Curves](figures/efficientnet_loss_curves.png) |

### EfficientNetB0 Qualitative Prediction Examples
**Correctly Classified Examples**
![EfficientNetB0 Correct Predictions](figures/efficientnet_correct_predictions.png)

**Misclassified Examples**
![EfficientNetB0 Incorrect Predictions](figures/efficientnet_incorrect_predictions.png)

---

## Repository Structure

```text
vip-smart-cities-damage-classification/
├── configs/
│   └── config.py                  # Paths, seeds, class mappings, and hyperparameters
├── src/
│   ├── __init__.py
│   ├── data.py                    # ZIP extraction, stratified split, tf.data pipeline, checks
│   ├── train_cnn.py               # MobileNetV2, EfficientNetB0, and ConvNeXt-Tiny training
│   ├── extract_dinov2.py          # Frozen DINOv2-base CLS & patch feature extraction
│   ├── train_cv_ensemble.py       # 5-fold CV (LogReg, RBF SVM) & multi-family ensembling
│   └── make_figures.py            # Regenerate summary/progression plots from results/*.csv
├── notebooks/
│   └── 01_building_damage_classification.ipynb  # Original Colab notebook with outputs
├── figures/                       # Formatted figures referenced in this README
├── results/                       # Exact epoch logs, CV scores, reports, and summary JSON
├── pyproject.toml                 # Project metadata & Ruff linting/formatting config
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How to Reproduce

### 1. Environment Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Place Dataset
Extract `vip-smart-cities-fall-2026-final-project.zip` into `data/` so it contains `train/`, `test/`, and `sample_submission.csv`.

### 3. Run Pipeline Stages
```bash
# Train CNN backbones (MobileNetV2, EfficientNetB0, ConvNeXt-Tiny)
python -m src.train_cnn --data-dir data --output-dir artifacts --model all

# Extract frozen DINOv2-base global + local patch embeddings (run in fresh GPU process)
python -m src.extract_dinov2 --data-dir data --artifacts-dir artifacts --include-patch

# Run 5-fold CV classifiers, ensemble comparison, and verified submission export
python -m src.train_cv_ensemble --data-dir data --artifacts-dir artifacts

# Regenerate additional summary figures (progression chart, ConvNeXt curves, CV bar chart)
python -m src.make_figures
```
