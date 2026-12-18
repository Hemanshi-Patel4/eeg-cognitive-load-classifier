# Dynamic Functional Brain Network Reconfiguration During Learning

Automated EEG cognitive workload & mental state classification using functional connectivity graph theory metrics and machine learning.

## 📌 Project Overview
This project analyzes how human brain networks dynamically reconfigure when transitioning from an eyes-closed **Resting State** to an active **Mathematical Learning State** using scalp EEG recordings and Graph Theory.

## 📊 Dataset
* **Source:** OpenNeuro `ds004148` (BrainVision format)
* **Channels:** 64 scalp electrodes (Standard 10-20 montage)
* **Cohort:** 4 subjects (`sub-57` to `sub-60`)
* **Samples:** 598 clean, non-overlapping 10-second epochs

## ⚙️ Methodology Pipeline
1. **Preprocessing:** 1–45 Hz bandpass filtering & 10-20 montage alignment using `MNE-Python`.
2. **Artifact Removal:** FastICA decomposition to isolate and remove ocular blink artifacts (Component 04).
3. **Graph Construction:** Pairwise Pearson cross-channel correlation matrices thresholded at `r >= 0.70`.
4. **Feature Extraction:** Global Network Density, Clustering Coefficient, Hub Connections, and Regional Sensor Degrees (`Oz`, `POz`).
5. **Machine Learning:** Tuned Random Forest & SVM (RBF kernel) evaluated with cross-validation.
6. **Dashboard:** Interactive Explainable AI (XAI) web app built with Streamlit.

## 📈 Results
| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned)** | **69.56%** | **69.00%** | **70.11%** | **69.44%** |
| **SVM (RBF Kernel)** | **68.89%** | **67.86%** | **69.79%** | **68.77%** |

* **Top Biomarker:** Clustering Coefficient (**32.13%** relative feature importance).
* **Key Finding:** Mental arithmetic increases network density and recruits parieto-occipital hubs (`POz`, `Oz`) with up to 28 active connections.

## 🛠️ Tech Stack
* Python (`MNE-Python`, `NetworkX`, `SciPy`, `Scikit-Learn`, `Pandas`, `NumPy`)
* Visualization & UI (`Streamlit`, `Plotly`, `Matplotlib`)
