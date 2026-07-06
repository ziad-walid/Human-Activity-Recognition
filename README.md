# Human Activity Recognition (HAR)

> Classifying six human activities from smartphone inertial sensors using classical
> machine learning, deep learning, and sequence models — on the UCI HAR dataset.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg">
</p>

---

## Overview

This project predicts one of six physical activities — **walking, walking upstairs,
walking downstairs, sitting, standing,** and **laying** — from accelerometer and
gyroscope signals collected by a waist-mounted smartphone. It is organized into three
progressive phases, each building on the last:

| Phase | Focus | Best model | Headline result |
| :---: | --- | --- | --- |
| **1** | EDA & classical ML | Gradient Boosting | **93.3%** accuracy · 0.997 ROC AUC |
| **2** | Deep learning on raw signals | Fine-tuned Transfer CNN | **93.8%** accuracy · 0.943 macro-F1 |
| **3** | Sequence & attention models | BiLSTM + Attention | **~91%** accuracy · ~0.91 macro-F1 |

**Full write-up with all figures and tables → [docs/RESULTS.md](docs/RESULTS.md)**
&nbsp;·&nbsp; **Project report (PDF) → [docs/HAR_Project_Report.pdf](docs/HAR_Project_Report.pdf)**

<p align="center">
  <img src="assets/images/activity-distribution.png" width="45%" alt="Activity distribution">
  <img src="assets/images/bilstm-attention-confusion-matrix.png" width="45%" alt="BiLSTM+Attention confusion matrix">
</p>

---

## What each phase covers

### Phase 1 — Exploratory analysis & classical baselines
- Dataset inspection, summary statistics, and activity-distribution plots
- PCA and LDA projections for dimensionality reduction / separability
- Models: **Naive Bayes, KNN, Random Forest, HistGradientBoosting**
- Stratified k-fold cross-validation, `GridSearchCV` tuning, and cross-subject
  (`GroupKFold`) evaluation

### Phase 2 — Deep learning on inertial signals
- **1D-CNN** baseline over the raw time-series signals
- **Convolutional autoencoder** for reconstruction and anomaly detection (96% acc)
- **Transfer learning** across subjects: no adaptation vs. frozen backbone vs. fine-tuning
- **Optimizer study**: Adam vs. SGD + Momentum

### Phase 3 — Sequence modeling & attention
- **SimpleRNN**, **GRU**, and **BiLSTM + additive attention**
- **Transformer encoder** with multi-head self-attention
- Masked pretraining followed by classification fine-tuning
- Comparison against the Phase 2 CNN baseline

---

## Project structure

```
Human-Activity-Recognition/
├── notebooks/
│   └── HAR_Project.ipynb        # Main notebook (all three phases, top-to-bottom)
├── scripts/
│   └── download_dataset.py      # Downloads the dataset into ./UCI HAR Dataset/
├── assets/
│   └── images/                  # Figures exported from the notebook
├── docs/
│   ├── RESULTS.md               # Full results report with all figures & metrics
│   └── HAR_Project_Report.pdf   # Written project report
├── requirements.txt             # Python dependencies
├── LICENSE
└── README.md
```

> The dataset itself is **not** committed. Running the setup script fetches it into a
> git-ignored `UCI HAR Dataset/` folder (~270 MB) at the project root — where the
> notebook looks for it (see [Getting started](#getting-started)).

---

## Getting started

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/Human-Activity-Recognition.git
cd Human-Activity-Recognition

python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

### 2. Download the dataset

Fetch and extract the UCI HAR dataset into a `UCI HAR Dataset/` folder at the project
root — where the notebook looks for it — with:

```bash
python scripts/download_dataset.py
```

This downloads the archive from the [UCI repository](https://archive.ics.uci.edu/dataset/240/)
and extracts it. (If you already have a copy of the zip, drop it at
`data/UCI_HAR_Dataset.zip` and the script will use it instead of downloading. You can
also unzip it into the project root manually.)

### 3. Run the notebook

```bash
jupyter notebook notebooks/HAR_Project.ipynb
```

Run the cells from top to bottom. The notebook automatically locates the dataset by
searching the current directory and its parents. If you only want the Phase 3 results,
run the Phase 2 data-loading cells first, then the Phase 3 cells.

---

## Dataset

The [**UCI Human Activity Recognition Using Smartphones**](https://archive.ics.uci.edu/dataset/240/)
dataset contains recordings of 30 subjects performing six activities while wearing a
Samsung Galaxy S II on the waist. Each 2.56 s window (128 readings) is described by
**561 engineered time- and frequency-domain features**, and the corresponding raw
tri-axial inertial signals are also provided.

| | Samples | Features |
| --- | ---: | ---: |
| Train | 7,352 | 561 |
| Test | 2,947 | 561 |
| **Total** | **10,299** | **561** |

---

## Tech stack

**Python** · **NumPy** · **pandas** · **scikit-learn** · **TensorFlow / Keras** ·
**Matplotlib** · **Seaborn** · **Jupyter**

---

## Citation

If you use this dataset, please cite the original authors:

> Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013).
> *A Public Domain Dataset for Human Activity Recognition Using Smartphones.*
> 21st European Symposium on Artificial Neural Networks (ESANN).
> UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K

---

## License

This project is released under the [MIT License](LICENSE). The UCI HAR dataset is
distributed by its authors under its own terms; please refer to the dataset page for
details.

---

<p align="center"><sub>Built by Ziad Walid</sub></p>
