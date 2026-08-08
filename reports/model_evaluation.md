# AdaptWeld Model Evaluation Report

This report evaluates the performance of the trained XGBoost model on the 18k synthetic GMAW dataset.

## Core Safety Metric
**ACTUAL FAIL RECALL = 44.29%**

The objective is to minimize false negatives where the model predicts PASS for a joint that actually FAILS.

## Performance Metrics Summary

- **Accuracy:** 72.06%
- **Precision (PASS):** 76.73%
- **Recall (PASS / PASS Recall):** 84.88%
- **FAIL Recall (Defect Safety):** 44.29%
- **F1-Score:** 80.60%
- **ROC-AUC:** 0.7149
- **Total Evaluation Samples:** 18000

## Confusion Matrix

| | Predicted FAIL | Predicted PASS |
|---|---|---|
| **Actual FAIL** | **2519** (TN) | **3169** (FN - False Negatives) |
| **Actual PASS** | **1861** (FP) | **10451** (TP) |

- **False Negatives (Critical Safety Escapes):** 3169
- **False Positives (Nuisance False Alarms):** 1861

## Analysis & Safety Findings
- Is the Target FAIL Recall of 95.3% achieved? **No** (Actual: 44.29%)
- **Data Leakage Check:** Checked. `quality_score` is strictly excluded from feature parameters (`FEATURE_ORDER`).
