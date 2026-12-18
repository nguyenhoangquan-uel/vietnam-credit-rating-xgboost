# Vietnam Commercial Bank Credit Rating & Debt Classification (XGBoost)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20SMOTE-1E8449)](#2-model-benchmark--key-results)
[![Credit Risk](https://img.shields.io/badge/Domain-Credit%20Risk%20%26%20Debt%20Groups-1F4E79)](#1-business-problem--regulatory-context)
[![AUC](https://img.shields.io/badge/Macro%20AUC-0.954%20(Gini%200.909)-E67E22)](#2-model-benchmark--key-results)

> **Multi-Class Credit Risk Modeling (`NHOMNO` & `NHOMNOMOI`, Debt Groups 1–5) on 27,001 Vietnamese Commercial Bank Loan Accounts + 25,000 Out-of-Sample Predictions with Business-Rule Post-Processing**

---

## 1. Business Problem & Regulatory Context

Under Vietnamese commercial banking regulations (State Bank of Vietnam debt classification), retail and corporate loans are classified into **5 debt groups (`Group 1` Standard → `Group 5` Potentially Irrecoverable / Loss)** across two coupled targets:
- **`NHOMNO`**: Primary loan-level debt group classification.
- **`NHOMNOMOI`**: Adjusted / consolidated customer-level debt group classification (which must satisfy domain consistency relative to `NHOMNO`).

The dataset exhibits **severe multi-class imbalance**: `Group 1` accounts for **79.06%** (`NHOMNO`) and **77.65%** (`NHOMNOMOI`), while intermediate delinquency tiers (`Groups 2–4`) represent only **2.06%–4.77%** each, and `Group 5` accounts for **~12.1%–12.4%**. Accurate minority-class detection is critical for loan-loss provisioning, risk-weighted asset (RWA) capital allocation, and early-warning collections.

![Class Distributions](credit_rating_outputs/class_distributions.png)

---

## 2. Model Benchmark & Key Results

Four supervised classification families (**Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost**) were benchmarked inside a leak-free preprocessing + **SMOTE oversampling (`ratio = 0.08`, `floor = 700`)** pipeline using stratified cross-validation and held-out test evaluation.

### Held-Out Test Set Performance

| Target | Model | Accuracy | Macro F1 | Weighted F1 | Macro AUC (OvR) | Macro Gini | Log Loss |
|---|---|---:|---:|---:|---:|---:|---:|
| **`NHOMNO`** | Logistic Regression | 89.82% | 0.5186 | 0.8828 | 0.9193 | 0.8386 | 0.3491 |
| **`NHOMNO`** | Decision Tree | 92.43% | 0.6787 | 0.9176 | 0.8931 | 0.7862 | 1.0545 |
| **`NHOMNO`** | Random Forest | 92.63% | 0.6656 | 0.9169 | 0.9498 | 0.8995 | 0.2968 |
| **`NHOMNO`** | **XGBoost (Selected)** | **93.20%** | **0.6832** | **0.9215** | **0.9543** | **0.9086** | **0.2384** |
| **`NHOMNOMOI`** | Logistic Regression | 88.06% | 0.4813 | 0.8585 | 0.8940 | 0.7881 | 0.4036 |
| **`NHOMNOMOI`** | Decision Tree | 89.69% | 0.6122 | 0.8878 | 0.8482 | 0.6965 | 1.3400 |
| **`NHOMNOMOI`** | Random Forest | 91.06% | 0.6353 | 0.8958 | 0.9116 | 0.8233 | 0.4505 |
| **`NHOMNOMOI`** | **XGBoost (Selected)** | **91.56%** | **0.6418** | **0.9001** | **0.9315** | **0.8630** | **0.2993** |

- **XGBoost** achieved the strongest ranking discrimination (**Macro AUC `0.9543` / Gini `0.9086`** on `NHOMNO`; **Macro AUC `0.9315` / Gini `0.8630`** on `NHOMNOMOI`), highest Macro F1, and lowest Log Loss (best probability calibration).
- **Out-of-Sample Domain Constraint Enforcement:** On the **25,000-row out-of-sample (OOS)** portfolio, raw independent predictions produced **979 cross-target constraint violations**; a deterministic post-processing layer resolved 100% of violations so `NHOMNOMOI` remains risk-consistent with `NHOMNO`.

![Cross-Validation Model Comparison](credit_rating_outputs/cv_model_comparison.png)

![Selected XGBoost Confusion Matrices](credit_rating_outputs/selected_confusion_matrices.png)

---

## 3. Feature Importance & Credit Risk Drivers

Permutation importance on the selected XGBoost pipelines identifies clear economic and banking risk drivers:
1. **`NGAYDENHAN` (Loan Maturity Date — `0.359`)**: Dominant driver capturing overdue maturity horizon and repayment schedule stress.
2. **`OPEN_DATE` (Account Origination Date — `0.087`)**: Loan vintage / seasoning effect.
3. **`BASE_BAL` & `CURR_BAL` (Original vs. Current Principal Balance — `0.043` / `0.036`)**: Exposure at Default (EAD) and amortization progress.
4. **`MIACCTTYPDESC` & `CURRMIACCTTYPCD` (Loan Product / Account Type — `0.035` / `0.009`)**: Product-level risk segmentation.
5. **`LAISUAT` (Contractual Interest Rate — `0.014`)**: Risk-based pricing signal.

![Permutation Feature Importance](credit_rating_outputs/selected_feature_importance.png)

---

## 4. Repository Structure

| Path | Description |
|---|---|
| `K234131618_Nguyen_Hoang_Quan_Credit_Rating.ipynb` | End-to-end modeling notebook (EDA, missingness audit, SMOTE, 4-model CV benchmark, XGBoost evaluation, OOS inference & constraint enforcement) |
| `K234131618_Nguyen_Hoang_Quan_Credit_Rating_Report.docx` | Full analytical & methodology report |
| `credit_rating_outputs/project_summary.json` | Machine-readable run metadata & headline KPIs |
| `credit_rating_outputs/cv_summary.csv`, `test_metrics.csv`, `model_selection.csv` | Cross-validation and held-out test benchmarks across all 4 models |
| `credit_rating_outputs/*_permutation_importance.csv` | Permutation feature importance tables for `NHOMNO` & `NHOMNOMOI` |
| `credit_rating_outputs/*.png` | High-resolution diagnostic & evaluation visuals |

---

## 5. Tech Stack

- **Data & Modeling**: Python, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `imbalanced-learn` (SMOTE)
- **Evaluation & Diagnostics**: Stratified K-Fold CV, Multi-class OvR AUC / Gini, Macro & Weighted F1, Log Loss, Permutation Importance, Confusion Matrices
- **Visualization**: `matplotlib`, `seaborn`

---

## Author

**Nguyen Hoang Quan** — Applied Mathematics in Economics, Management & Finance @ University of Economics and Law (VNU-HCM)  
[GitHub](https://github.com/nguyenhoangquan-uel) • [LinkedIn](https://www.linkedin.com/in/qu%C3%A2n-nguy%E1%BB%85n-ho%C3%A0ng-12b776358) • `nguyenhoangquanfa@gmail.com`
