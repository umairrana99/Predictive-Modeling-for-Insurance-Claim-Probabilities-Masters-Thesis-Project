# 🛡️ Insurance Claim Prediction

> Predicting the probability that a policyholder files a claim, using and benchmarking
> seven machine-learning classifiers on a 58,592-record dataset. **MSc Data Science thesis project.**

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189A4C)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Overview

Insurers need to know *which* policies are likely to result in a claim so they can price
risk and allocate resources. This project frames that as a **binary classification** problem
and compares seven algorithms — from a Logistic Regression baseline to tree ensembles and
XGBoost — across multiple train/test splits, with class-imbalance handling and a full
precision / recall / F1 evaluation (not accuracy alone).

---

## 📦 Dataset

| Property | Value |
|---|---|
| Source | Kaggle — insurance claims dataset |
| Records | 58,592 |
| Features | 41 (customer demographics, policy details, claim history) |
| Target | Claim filed (yes / no) — **imbalanced** |
| Preprocessing | Cleaning, label encoding, feature scaling |

---

## ⚙️ Approach

1. **Cleaning & encoding** — handle missing values, label-encode categoricals, scale features.
2. **Class-imbalance handling** — the target is skewed (few claims), so **random oversampling**
   balances the classes before training.
3. **Modelling** — train seven classifiers and compare them across 60/40, 70/30, 80/20 and 90/10 splits.
4. **Validation** — K-Fold cross-validation to check robustness and guard against overfitting.

---

## 📊 Results

Performance on the held-out test set (balanced via oversampling), ranked by F1:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| **Random Forest** | **0.977** | 0.956 | 1.000 | **0.977** |
| Ensemble (Voting) | 0.966 | 0.936 | 1.000 | 0.967 |
| Decision Tree | 0.952 | 0.911 | 1.000 | 0.954 |
| K-Nearest Neighbors | 0.880 | 0.806 | 0.998 | 0.892 |
| XGBoost | 0.769 | 0.728 | 0.855 | 0.786 |
| Gaussian Naïve Bayes | 0.568 | 0.557 | 0.628 | 0.590 |
| Logistic Regression | 0.569 | 0.563 | 0.589 | 0.576 |

**Random Forest** was the strongest and most consistent model across every split (≈97–98% accuracy).

### Reading these numbers honestly

The training data was **class-imbalanced**, so oversampling was applied to balance it before
training — which is why the tree-based models reach near-perfect recall on the balanced test set.
On the original distribution, accuracy alone would be misleading, so precision, recall and F1 are
reported together. The natural next step (below) is to evaluate on the **original imbalanced
distribution** with **ROC-AUC / PR-AUC** and cost-sensitive thresholds.

---

## ▶️ How to Run

```bash
git clone https://github.com/umairrana99/Predictive-Modeling-for-Insurance-Claim-Probabilities-Masters-Thesis-Project.git
cd Predictive-Modeling-for-Insurance-Claim-Probabilities-Masters-Thesis-Project
pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn
jupyter notebook "Predictive Modeling for Insurance Claim Probability.ipynb"
```

---

## 🚀 Next Steps

- Evaluate on the **original imbalanced distribution** with **ROC-AUC / PR-AUC** and a confusion matrix.
- Add **cost-sensitive** learning and threshold tuning to reflect real claim costs.
- Deploy the best model as a small **Streamlit / FastAPI** web app.

---

## 🧑‍🎓 Author

**Umair Ali** — MSc Data Science, University of South Wales, UK
📧 ranaumairali.official@gmail.com · 💼 [LinkedIn](https://www.linkedin.com/in/umair-ali99/)
