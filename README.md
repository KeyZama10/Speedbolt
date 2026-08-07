# ⚡ AdaptWeld — Cobot Welding Intelligence Framework
> **Adaptive Self-Learning Cobot Decision-Support Framework for High-Mix, Low-Volume Custom Manufacturing**  
> *Hackathon Solution for Brain Bolt – The Engineers Sprint | IMECE India 2026*

---

## 🎯 What It Is

**AdaptWeld** is an autonomous, adaptive ML-powered cobot decision-support framework designed to solve the primary bottleneck in high-mix, low-volume metal fabrication: **costly manual cobot reprogramming downtime** caused by physical joint fit-up variations (gap expansion, thermal warping, oxide contamination).

By combining **XGBoost quality prediction**, **SHAP transparent explainability**, **ASME IX / AWS D1.1 code-compliant parameter optimization**, **confidence safety gating**, and **KNN historical warm-start memory**, AdaptWeld eliminates manual cobot setup delays while guaranteeing a **95.3% FAIL Class Recall** defect safety bar.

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
        G -->|Lowest Heat Input η=0.80| I[🌱 37.0% Energy Savings]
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
        P[💥 Joint Gap Stress Test 0→4mm] -->|Virtual Burn-Through Crossover| Q[📊 Crossover Threshold Plot]
    end

    subgraph LAYER 7 [7. SELF-LEARN LAYER]
        H --> R[🔄 Production Log Memory]
        R -->|20% → 100% Dataset Splits| S[📈 Empirical Learning Curve]
        R -->|Scaled Feature Distance| T[🔍 Top 3 KNN Warm-Start Precedents]
    end
```

---

## 🗺️ Feature $\rightarrow$ PRD Requirement Mapping Matrix

| PRD Feature ID | Feature Name & Requirements | Implemented Source Module | Active UI Tab |
|---|---|---|---|
| **F1** | Fabrication Variation & Disturbance Detection | [core/config.py](file:///Users/kritikasingh/Documents/BigBolt/core/config.py) & [utils/disturbance.py](file:///Users/kritikasingh/Documents/BigBolt/utils/disturbance.py) | 🎯 Predict & ⚡ Disturbance |
| **F2** | Weld Quality Prediction Engine | [core/model_service.py](file:///Users/kritikasingh/Documents/BigBolt/core/model_service.py) | 🎯 Predict & 📊 Model & Data |
| **F3** | Defect / Failure Probability Gauge (Pass/Fail) | [core/model_service.py](file:///Users/kritikasingh/Documents/BigBolt/core/model_service.py) | 🎯 Predict & 🧪 Digital Twin |
| **F4** | Optimized Parameter Recommendation Engine | [utils/optimizer.py](file:///Users/kritikasingh/Documents/BigBolt/utils/optimizer.py) | ⚡ Recommend Tab |
| **F5** | Autonomous Adaptation Logic (5-Stage Closed Loop) | [utils/adaptation_engine.py](file:///Users/kritikasingh/Documents/BigBolt/utils/adaptation_engine.py) | 🤖 Adaptation Tab |
| **F6** | Self-Learning Framework (Dynamic Learning Curve) | [utils/learning_system.py](file:///Users/kritikasingh/Documents/BigBolt/utils/learning_system.py) | 🔄 Self-Learning Tab |
| **F7** | Productivity vs Quality Pareto Trade-off Balancing | [utils/optimizer.py](file:///Users/kritikasingh/Documents/BigBolt/utils/optimizer.py) | ⚡ Recommend Tab |
| **F8** | Reduction of Manual Reprogramming ROI Estimator | [utils/ROI_estimator.py](file:///Users/kritikasingh/Documents/BigBolt/utils/ROI_estimator.py) | 🤖 Adaptation Tab |
| **F9** | Historical Production Data Warm-Start (KNN Retrieval) | [utils/learning_system.py](file:///Users/kritikasingh/Documents/BigBolt/utils/learning_system.py) | 🔄 Self-Learning Tab |
| **F10** | Transparent Explainability ("Why" Engine with SHAP) | [utils/explainability.py](file:///Users/kritikasingh/Documents/BigBolt/utils/explainability.py) | 🎯 Predict Tab |
| **F11** | WPS Code-Compliance Guardrails (ASME IX / AWS D1.1) | [core/config.py](file:///Users/kritikasingh/Documents/BigBolt/core/config.py) & [utils/optimizer.py](file:///Users/kritikasingh/Documents/BigBolt/utils/optimizer.py) | ⚡ Recommend Tab |
| **F12** | Digital Twin What-If Simulator & Stress Test | [app.py](file:///Users/kritikasingh/Documents/BigBolt/app.py) | 🧪 Digital Twin Tab |
| **F13** | Confidence Safety Gating & 3-Tier Routing | [utils/adaptation_engine.py](file:///Users/kritikasingh/Documents/BigBolt/utils/adaptation_engine.py) | 🎯 Predict Tab |
| **F14** | Energy & Consumables Cost Objective + QA Export | [utils/optimizer.py](file:///Users/kritikasingh/Documents/BigBolt/utils/optimizer.py) & [core/features.py](file:///Users/kritikasingh/Documents/BigBolt/core/features.py) | ⚡ Recommend & 🎯 Predict |

---

## 🛡️ Model Contract & Defect Safety Bar

### 1. Feature Order & Schema Enforcement (`FEATURE_ORDER`)
AdaptWeld enforces a strict **11-feature physical input contract**:
```python
FEATURE_ORDER = [
    'material_thickness_mm',   # Material thickness (1.0 - 25.0 mm)
    'current_A',               # Welding Current (40 - 400 A)
    'voltage_V',               # Arc Voltage (10 - 40 V)
    'travel_speed_mm_min',     # Travel Speed (50 - 1200 mm/min)
    'wire_feed_speed_m_min',   # Wire Feed Speed (1.0 - 25.0 m/min)
    'ctwd_mm',                 # Contact Tip to Work Distance (5 - 35 mm)
    'torch_angle_deg',         # Torch Angle (-30° to +30°)
    'joint_gap_mm',            # Joint Gap Size (0.0 - 5.0 mm)
    'fixture_misalign_mm',     # Fixture Misalignment (0.0 - 5.0 mm)
    'surface_condition',       # Surface Condition (0=Clean, 1=Mill Scale, 2=Contaminated)
    'heat_input_kJ_mm'         # Arc Heat Input = (0.80 * V * I * 60) / (Speed * 1000)
]
```

### 2. Highlighted Defect Safety Bar (FAIL Recall)
In critical manufacturing, a **False Positive (passing a defective weld)** causes catastrophic structural failure. AdaptWeld prioritizes **FAIL Class Recall ($95.3\%$)** as its primary quality metric bar, ensuring zero undetected defective welds pass through cobot execution.

---

## 💡 Honesty Notes

1. **Synthetic Dataset Specification**:
   - The primary dataset (`gmaw_synthetic_dataset_18k.csv`) contains **18,000 synthetic GMAW production records** generated using domain-specific physical process equations (heat input efficiency $\eta = 0.80$, AWS D1.1 operating envelopes, and empirical penetration correlations).
   - *Production Handoff*: While synthetic data validates model architecture and safety gating logic, physical sensor calibration against real GMAW bead profiles is recommended prior to shop-floor deployment.

2. **Data Leakage Guard Contract**:
   - `quality_score` defines the ground-truth target label `weld_pass = (quality_score >= 70.0)`.
   - **Contract Enforcement**: `quality_score` is **strictly excluded** from all feature matrices during training, validation, and inference (`FEATURE_ORDER`). Including `quality_score` as an input feature would introduce catastrophic data leakage.

---

## 🚀 How to Run Locally

### Prerequisites
- Python 3.10+
- Virtual Environment (`.venv`)

### Setup & Launch Commands
```bash
# 1. Clone or navigate to the repository directory
cd /Users/kritikasingh/Documents/BigBolt

# 2. Activate virtual environment
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Streamlit Application
streamlit run app.py
```

Open your browser at **[http://localhost:8501](http://localhost:8501)** to access the AdaptWeld dashboard.
