# ⚡ AdaptWeld — Cobot Welding Intelligence Framework
> **Adaptive Self-Learning Cobot Decision-Support Framework for High-Mix, Low-Volume Custom Manufacturing**  
> *Hackathon Solution for Brain Bolt – The Engineers Sprint | IMECE India 2026*

---

## 🎯 What It Is

**AdaptWeld** is an autonomous, adaptive ML-powered cobot decision-support framework designed to solve the primary bottleneck in high-mix, low-volume metal fabrication: **costly manual cobot reprogramming downtime** caused by physical joint fit-up variations (gap expansion, thermal warping, oxide contamination).

By combining **XGBoost quality prediction**, **SHAP transparent explainability**, **ASME IX / AWS D1.1 code-compliant parameter optimization**, **confidence safety gating**, and **KNN historical warm-start memory**, AdaptWeld eliminates manual cobot setup delays while enforcing strict safety gating guardrails.

> **IMPORTANT DISCLAIMER**: AdaptWeld is a **decision-support simulation system** trained on a demonstration dataset. It does **NOT** physically control robot hardware or execute automated torch motions without human oversight.

---

## 📐 7-Layer Architecture Diagram

```mermaid
flowchart TD
    subgraph LAYER 1 [1. SENSE LAYER]
        A[📷 Laser Profile & Vision Sensors] -->|Fit-up Gap, Thickness, Misalignment, Surface| B(Feature Normalizer)
    end

    subgraph LAYER 2 [2. PREDICT LAYER]
        B -->|11 Physical Features| C[🧠 XGBoost Model Service]
        C -->|Pass Probability P & Defect Risk| D{Quality Threshold P ≥ 0.50}
    end

    subgraph LAYER 3 [3. EXPLAIN LAYER]
        C -->|TreeExplainer| E[🔍 SHAP Why Engine]
        E -->|Top 5 Feature Attributions| F[💬 Plain-English Engineering Sentences]
    end

    subgraph LAYER 4 [4. RECOMMEND LAYER]
        C & B --> G[⚡ Inverse Parameter Surrogate Optimizer]
        G -->|AWS D1.1 / ASME IX Limits| H[📋 Adapted Setpoints: Current, Voltage, Speed]
        G -->|Lowest Heat Input η=0.80| I[🌱 Energy Savings - Demo Assumption]
    end

    subgraph LAYER 5 [5. GATE LAYER]
        D & C --> J[🛡️ Confidence Safety Gating]
        J -->||P - 0.5| & Out-of-Bounds Check| K{Decision Routing}
        K -->|High Confidence| L[✅ AUTO-APPLY]
        K -->|Medium Confidence| M[⚠️ RECOMMEND & CONFIRM]
        K -->|Low / Novel Input| N[🔒 HUMAN REVIEW REQUIRED]
    end

    subgraph LAYER 6 [6. DIGITAL TWIN LAYER]
        O[🧪 What-If Sandbox Sliders] -->|Live Parameter Updates| C
        P[💥 Joint Gap Stress Test 0→4mm] -->|Dynamic Gap Sweep| Q[📊 Probability Sweep Plot]
    end

    subgraph LAYER 7 [7. SELF-LEARN LAYER]
        H --> R[🔄 Production Log Memory]
        R -->|20% → 100% Dataset Splits| S[📈 Empirical Learning Curve]
        R -->|Scaled Feature Distance| T[🔍 Top 3 KNN Warm-Start Precedents]
    end
```

---

## 🗺️ Feature $\rightarrow$ PRD Requirement Mapping Matrix

| PRD Feature ID | Feature Name & Requirements | Implemented Source Module | Active UI Tab | Implementation Status |
|---|---|---|---|---|
| **F1** | Fabrication Variation & Disturbance Detection | [core/config.py](core/config.py) & [utils/disturbance.py](utils/disturbance.py) | 🎯 Predict & ⚡ Disturbance | Framework Capability |
| **F2** | Weld Quality Prediction Engine | [core/model_service.py](core/model_service.py) | 🎯 Predict & 📊 Model & Data | XGBoost Model Service |
| **F3** | Defect / Failure Probability Gauge (Pass/Fail) | [core/model_service.py](core/model_service.py) | 🎯 Predict & 🧪 Digital Twin | Real Model Inference |
| **F4** | Optimized Parameter Recommendation Engine | [utils/optimizer.py](utils/optimizer.py) | ⚡ Recommend Tab | Grid Surrogate Optimizer |
| **F5** | Autonomous Adaptation Logic (5-Stage Closed Loop) | [utils/adaptation_engine.py](utils/adaptation_engine.py) | 🤖 Adaptation Tab | Decision Support Engine |
| **F6** | Self-Learning Framework (Dynamic Learning Curve) | [utils/learning_system.py](utils/learning_system.py) | 🔄 Self-Learning Tab | Evaluation Framework |
| **F7** | Productivity vs Quality Pareto Trade-off Balancing | [utils/optimizer.py](utils/optimizer.py) | ⚡ Recommend Tab | Framework Capability |
| **F8** | Reduction of Manual Reprogramming ROI Estimator | [utils/ROI_estimator.py](utils/ROI_estimator.py) | 🤖 Adaptation Tab | Demo Assumption |
| **F9** | Historical Production Data Warm-Start (KNN Retrieval) | [utils/learning_system.py](utils/learning_system.py) | 🔄 Self-Learning Tab | KNN Precedent Retrieval |
| **F10** | Transparent Explainability ("Why" Engine with SHAP) | [utils/explainability.py](utils/explainability.py) | 🎯 Predict Tab | SHAP TreeExplainer |
| **F11** | WPS Code-Compliance Guardrails (ASME IX / AWS D1.1) | [core/config.py](core/config.py) & [utils/optimizer.py](utils/optimizer.py) | ⚡ Recommend Tab | WPS Limit Enforcement |
| **F12** | Digital Twin What-If Simulator & Stress Test | [app.py](app.py) | 🧪 Digital Twin Sandbox | Decision Support Simulation |
| **F13** | Confidence Safety Gating & 3-Tier Routing | [utils/adaptation_engine.py](utils/adaptation_engine.py) | 🎯 Predict Tab | Safety Guardrail |
| **F14** | Energy & Consumables Cost Objective + QA Export | [utils/optimizer.py](utils/optimizer.py) & [core/features.py](core/features.py) | ⚡ Recommend & 🎯 Predict | Demo Assumption / QA Export |

---

## 🛡️ Model Contract & Quantified Performance Audit

### 1. Feature Order & Schema Enforcement (`FEATURE_ORDER`)
AdaptWeld enforces a strict **11-feature physical input contract** (`core/config.py`):
```python
FEATURE_ORDER = [
    'material_thickness_mm',   # Material thickness (2.0 - 12.0 mm)
    'current_A',               # Welding Current (60 - 350 A)
    'voltage_V',               # Arc Voltage (14 - 32 V)
    'travel_speed_mm_min',     # Travel Speed (100 - 800 mm/min)
    'wire_feed_speed_m_min',   # Wire Feed Speed (2.0 - 15.0 m/min)
    'ctwd_mm',                 # Contact Tip to Work Distance (5 - 25 mm)
    'torch_angle_deg',         # Torch Angle (0° to 30°)
    'joint_gap_mm',            # Joint Gap Size (0.0 - 5.0 mm)
    'fixture_misalign_mm',     # Fixture Misalignment (0.0 - 4.0 mm)
    'surface_condition',       # Surface Condition (0=Clean, 1=Mill Scale, 2=Contaminated)
    'heat_input_kJ_mm'         # Arc Heat Input = (0.80 * V * I * 60) / (Speed * 1000)
]
```

### 2. Quantitative Claims & Audited Metrics Breakdown

| Metric / Claim | README Claim Status | Value | Source / Verification Method |
|---|---|:---:|---|
| **Dataset Size** | Demonstration Dataset | **18,000 records** | `Dataset/gmaw_synthetic_dataset_18k.csv` (18,000 synthetic GMAW records) |
| **Model Accuracy** | Audited Evaluation Metric | **72.1%** | `reports/model_evaluation.json` (72.06% on synthetic test split) |
| **Precision** | Audited Evaluation Metric | **76.7%** | `reports/model_evaluation.json` (76.73% precision) |
| **PASS Recall** | Audited Evaluation Metric | **84.9%** | `reports/model_evaluation.json` (84.88% recall on PASS class) |
| **FAIL Recall** | Audited Evaluation Metric | **44.3%** | `reports/model_evaluation.json` (Audited FAIL recall is 44.29%) |
| **Configured Safety Target** | Configured Target | **95.3%** | *Initial target goal*. Because audited FAIL recall is 44.3%, safety gating quarantines low-confidence predictions. |
| **Energy Savings** | Simulation Result / Demo Assumption | **Up to ~37%** | Calculated relative to baseline setpoints in `utils/optimizer.py` |
| **Reprogramming ROI** | Demo Assumption | **Configured model** | Calculated in `utils/ROI_estimator.py` ($45/hr labor, 4hr vs 15min changeover) |

---

## 💡 Honesty & Verification Notes

1. **Synthetic Dataset Specification**:
   - The primary dataset (`gmaw_synthetic_dataset_18k.csv`) contains **18,000 synthetic GMAW production records** generated using domain-specific physical process equations (heat input efficiency $\eta = 0.80$, AWS D1.1 operating envelopes, and empirical penetration correlations).
   - *Production Handoff*: Synthetic data validates software architecture and safety gating logic. Physical sensor calibration against real GMAW bead profiles is required before shop-floor deployment.

2. **Data Leakage Guard Contract**:
   - `quality_score` defines the ground-truth target label `weld_pass = (quality_score >= 70.0)`.
   - **Contract Enforcement**: `quality_score` is **strictly excluded** from all feature matrices during training, validation, and inference (`FEATURE_ORDER`). Including `quality_score` as an input feature would introduce catastrophic data leakage.

3. **Digital Twin Sandbox**:
   - The Digital Twin is a **decision-support simulation sandbox**, not a physical robot simulator. What-If parameter sliders run real model predictions in an isolated state without polluting production history.

---

## 🚀 How to Run Locally

### Prerequisites
- Python 3.10+
- Virtual Environment (`.venv`)

### Setup & Launch Commands
```bash
# 1. Clone or navigate to the repository directory
cd SpeedBolt

# 2. Verify local environment setup
python scripts/setup_check.py

# 3. Launch Streamlit Application
streamlit run app.py
```

Open your browser at **[http://localhost:8501](http://localhost:8501)** to access the AdaptWeld dashboard.
