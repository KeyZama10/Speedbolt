# 🎬 AdaptWeld — Hackathon Live Demonstration Guide

> **Adaptive Self-Learning Cobot Decision-Support Framework for High-Mix, Low-Volume Custom Manufacturing**  
> *Brain Bolt – The Engineers Sprint | IMECE India 2026*

---

## 📌 Prerequisites & Local Setup

### System Requirements
- **OS**: macOS, Linux, or Windows (WSL / PowerShell)
- **Python**: Version 3.10, 3.11, 3.12, or 3.13
- **Browser**: Chrome, Edge, Firefox, or Safari

### 🚀 One-Command Local Launch
Run the automated local startup script from the repository root:

```bash
bash scripts/run_local.sh
```

Or step-by-step manually:
```bash
# 1. Activate virtual environment
source .venv/bin/activate

# 2. Run environment check
python scripts/setup_check.py

# 3. Launch Streamlit Application
streamlit run app.py
```

### 🌐 Local Dashboard URL
Open your browser at **[http://localhost:8501](http://localhost:8501)**.

---

## ⏱️ Recommended 2-Minute Demonstration Flow

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. OPEN DEMO EXPANDER  ──>  Click "🎬 Hackathon 2-Minute Guided Demo"   │
│ 2. SCENARIO 1 (NOMINAL)──>  Click 🟢 Scenario 1 (PASS, AUTO-APPLY)     │
│ 3. SCENARIO 2 (DISTURBED)─> Click 🟡 Scenario 2 (OPT, RECOMMEND & CONFIRM)│
│ 4. SCENARIO 3 (HIGH-RISK) ─> Click 🔴 Scenario 3 (FAIL, HUMAN REVIEW)    │
│ 5. TABS WALKTHROUGH    ──>  Briefly click 🤖 Adaptation & 🧪 Digital Twin│
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🎬 3 Predefined Live Scenarios & Presenter Scripts

---

### 🟢 SCENARIO 1: Healthy / Nominal Weld

- **Fit-Up Input**: Thickness = 6.0 mm, Gap = 0.5 mm, Misalignment = 0.0 mm, Clean surface, 220 A, 24 V, 400 mm/min.
- **Real Backend Outcome**: High-confidence PASS (PASS Prob = 99.6%).
- **Safety Gate**: **`✅ AUTO-APPLY`**

#### 🗣️ Presenter Script (30 seconds):
> *"Here in Scenario 1, the optical seam tracking sensor measures a nominal joint gap of 0.5mm. The XGBoost model evaluates the 11 physical features and predicts a 99.6% PASS probability. The SHAP explainability engine confirms that arc heat input is well within optimal margins. Because the confidence level exceeds our safety bar, the Confidence Safety Gate routes the decision to **AUTO-APPLY**, authorizing cobot parameter execution."*

---

### 🟡 SCENARIO 2: Disturbed Weld (Joint Gap Expansion & Misalignment)

- **Fit-Up Input**: Thickness = 6.0 mm, Gap = 2.5 mm, Misalignment = 1.2 mm, 220 A, 24 V.
- **Real Backend Outcome**: Disturbance detected (Gap expansion). Optimizer recalculates setpoints (Current = 150 A, Voltage = 21 V, Speed = 450 mm/min).
- **Safety Gate**: **`⚠️ RECOMMEND & CONFIRM`**

#### 🗣️ Presenter Script (45 seconds):
> *"Now observe Scenario 2: Thermal distortion causes the joint gap to expand to 2.5mm midway through the seam. The Disturbance Monitor flags fit-up variation. Instead of stopping production or causing burn-through, the Inverse Parameter Optimizer recalculates setpoints—lowering current to 150A to control heat. The Safety Gate routes this adaptation as **RECOMMEND & CONFIRM**, requiring the cobot operator to approve the change before welding proceeds."*

---

### 🔴 SCENARIO 3: High-Risk / Low-Confidence Weld

- **Fit-Up Input**: Thickness = 2.0 mm (thin plate), Gap = 3.8 mm, Misalignment = 2.8 mm, Current = 310 A, Contaminated.
- **Real Backend Outcome**: Severe burn-through risk and out-of-bounds fit-up.
- **Safety Gate**: **`🔒 HUMAN REVIEW REQUIRED`**

#### 🗣️ Presenter Script (45 seconds):
> *"Finally, Scenario 3 presents an extreme edge case: a 3.8mm gap on a 2.0mm thin plate combined with severe contamination. The model detects high burn-through probability. Crucially, rather than guessing an unsafe parameter, AdaptWeld’s Safety Gate quarantines the execution and mandates **HUMAN REVIEW REQUIRED**. Welding is strictly blocked until a welding engineer reviews the joint."*

---

## 🗺️ Dashboard Tabs Overview (for Q&A)

1. **🎯 Predict**: PASS/FAIL probability, 3-tier Safety Gate, SHAP explainability attributions, and QA export.
2. **⚡ Recommend**: Comparative parameter table (Current, Voltage, Speed, Heat Input) with WPS compliance check.
3. **🤖 Adaptation**: 5-stage closed-loop adaptation flow (`SENSE → PREDICT → EXPLAIN → RECOMMEND → GATE / ADAPT`) and labor ROI calculator.
4. **🧪 Digital Twin Sandbox**: Live What-If sliders and joint gap stress test sweep (0 → 4mm).
5. **📈 Self-Learning**: Dataset learning curve (20% → 100%) and top 3 KNN historical precedents.
6. **📊 Model & Data**: Audited evaluation metrics (Accuracy 72.1%, Precision 76.7%, PASS Recall 84.9%, FAIL Recall 44.3%) and dataset breakdown.
7. **⚠️ Disturbance Monitor**: Seam gap expansion, fixture misalignment, and surface cleanliness monitoring.

---

## 💡 Known Limitations & Disclaimers

1. **Synthetic Demonstration Dataset**: The application is trained on 18,000 synthetic GMAW production records generated using physical arc process equations ($\eta = 0.80$, AWS D1.1 limits).
2. **Decision-Support Software Disclaimer**:
   > *"AdaptWeld provides intelligent decision support and parameter optimization. It does NOT physically actuate robot motors or execute torch motions without operator authorization."*
3. **Physical Shop-Floor Handoff**: Industrial deployment requires physical sensor calibration against shop bead profiles.
