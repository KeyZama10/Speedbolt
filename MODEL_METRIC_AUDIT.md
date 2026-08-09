# AdaptWeld Model Metric Audit & Technical Reconciliation

**Audit Date:** 2026-08-09  
**Model Artifact:** `ModelTraining/adaptweld_xgb.json`  
**Dataset:** `Dataset/gmaw_synthetic_dataset_18k.csv` (18,000 synthetic GMAW records)  
**Evaluation Threshold:** 0.50 (Standard Decision Threshold)  

---

## 1. Class Orientation & Ground Truth Definitions

In the AdaptWeld dataset (`Dataset/gmaw_synthetic_dataset_18k.csv`):
- **`weld_pass = 1`**: PASS class (Weld meets quality standard, `quality_score >= 70`)
- **`weld_pass = 0`**: FAIL class (Weld defect detected, `quality_score < 70`)

---

## 2. Empirical Confusion Matrix & Evaluation Statistics

Evaluated on all 18,000 synthetic GMAW records using 11 physical features (excluding `quality_score` leakage feature):

- **True Negatives (TN):** `2,519` (Actual FAIL, Predicted FAIL)
- **False Positives (FP):** `3,169` (Actual FAIL, Predicted PASS)
- **False Negatives (FN):** `1,861` (Actual PASS, Predicted FAIL)
- **True Positives (TP):** `10,451` (Actual PASS, Predicted PASS)

### Class Distribution:
- **Total Actual FAIL (`y = 0`):** `TN + FP = 2,519 + 3,169 = 5,688` (31.6% of dataset)
- **Total Actual PASS (`y = 1`):** `TP + FN = 10,451 + 1,861 = 12,312` (68.4% of dataset)

---

## 3. Metric Reconciliation Matrix

| Metric | Current UI Value | README Claim | Actual Source File | Calculation Formula | Status & Discrepancy Explanation |
|---|---|---|---|---|---|
| **Accuracy** | **72.1%** | 72.1% | `reports/model_evaluation.json` | `(TP + TN) / Total` = `(10451 + 2519) / 18000` = **72.06%** | **VERIFIED MATCH** |
| **Precision** | **76.7%** | 76.7% | `reports/model_evaluation.json` | `TP / (TP + FP)` = `10451 / 13620` = **76.73%** | **VERIFIED MATCH** |
| **PASS Recall (Class 1)** | **84.9%** | 84.9% | `reports/model_evaluation.json` | `TP / (TP + FN)` = `10451 / 12312` = **84.88%** | **VERIFIED MATCH** |
| **FAIL Recall (Class 0)** | **44.3%** | **95.3%** *(Configured Target)* | `reports/model_evaluation.json` | `TN / (TN + FP)` = `2519 / 5688` = **44.29%** | **RECONCILED**: 95.3% was the *configured target safety bar*. Actual audited model FAIL recall is **44.3%**. |
| **F1 Score** | **80.6%** | 80.6% | `reports/model_evaluation.json` | `2 * (Prec * PassRec) / (Prec + PassRec)` = **80.60%** | **VERIFIED MATCH** |
| **ROC-AUC** | **71.5%** | 71.5% | `reports/model_evaluation.json` | Area Under ROC Curve = **0.7149** | **VERIFIED MATCH** |

---

## 4. Root Cause of the 95.3% README Value

The `95.3%` value referenced in the README represents the **initial configured target defect safety bar** (the target quality requirement specified in initial preliminary system specifications).

Because the actual trained 11-feature model artifact achieves **44.3% FAIL class recall** at the standard 0.50 threshold, AdaptWeld relies on **Feature F13 (Confidence Safety Gating)** to quarantine low-confidence predictions into `HUMAN REVIEW REQUIRED` (holding execution and preventing automated application when prediction margin `< 0.15` or when out-of-domain conditions are detected).
