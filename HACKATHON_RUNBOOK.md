# AdaptWeld Local Hackathon Runbook

**System:** AdaptWeld — Adaptive Cobot Welding Intelligence  
**Version:** 1.0 (Hackathon Release)  
**Local Host URL:** **[http://localhost:8501](http://localhost:8501)**  

---

## 1. Prerequisites

- **Operating System:** macOS, Linux, or Windows (WSL2 / PowerShell)
- **Python Version:** Python `3.10` or higher (Tested on Python `3.13.9`)
- **Web Browser:** Chrome, Edge, Safari, or Firefox
- **Port:** Port `8501` available locally

---

## 2. Installation

Clone or navigate to the repository directory and set up your virtual environment:

```bash
# 1. Navigate to project root
cd SpeedBolt

# 2. (Optional) Create virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 3. Install required package dependencies
pip install -r requirements.txt
```

---

## 3. Setup Check

Before running the application, verify system readiness using the automated setup check script:

```bash
python scripts/setup_check.py
```

**Checks Performed:**
- Python version compatibility (`>= 3.10`)
- Required package installations (`streamlit`, `xgboost`, `scikit-learn`, `pandas`, `numpy`, `plotly`, `shap`)
- Dataset artifact availability (`Dataset/gmaw_synthetic_dataset_18k.csv`)
- XGBoost model file availability (`ModelTraining/adaptweld_xgb.json`)
- 11-feature contract schema & data leakage guard
- Directory write permissions (`data/`, `reports/`)
- AdaptWeld core module imports

---

## 4. Launch Command

Launch the application using either the automated launcher or standard Streamlit command:

### Option A: Portable Launch Script (Recommended)
```bash
bash scripts/run_local.sh
```

### Option B: Standard Streamlit Command
```bash
streamlit run app.py
```

---

## 5. Local Host URL

Access the live AdaptWeld Industrial AI Dashboard in your browser at:

👉 **[http://localhost:8501](http://localhost:8501)**

---

## 6. Page Overview & Demonstration Flow

| # | Page | Key Feature & Purpose |
|---|---|---|
| **1** | `📊 Overview` | Mission Control overview: system readiness, key metrics, live telemetry, 5-stage pipeline, recent analyses. |
| **2** | `🎯 Predict` | Weld Quality Prediction (F2) & Defect Probability (F3): 10 process sliders, `🚀 Run Prediction` action, and F10 SHAP attribution panel. |
| **3** | `⚠️ Disturbance` | Fabrication Variation Monitor (F1): fit-up variation sliders, `🔍 Analyze Disturbance` action, severity badges (`NORMAL`/`WARNING`/`HIGH`), anomaly progress bar. |
| **4** | `⚡ Recommend` | Parameter Recommendation (F4), Productivity vs Quality Trade-off (F7), WPS Guardrails (F11): native `st.dataframe` parameter & WPS constraint tables. |
| **5** | `🤖 Adaptation` | Autonomous Closed-Loop Adaptation (F5) & Confidence Safety Gating (F13): 5-stage pipeline tracker, dominant gate banner (`🟢 AUTO-APPLY` / `🟡 RECOMMEND & CONFIRM` / `🔴 HUMAN REVIEW REQUIRED`), `⚡ SIMULATED APPLY` action button. |
| **6** | `🧪 Digital Twin` | Isolated What-If Simulator (F12): read-only sandbox isolation banner, `🧪 Run Simulation` on-demand button, Plotly 41-point Joint Gap stress test sweep with real crossover detection. |
| **7** | `🧠 Self-Learning` | Empirical Evaluation Curve (F6) & KNN Precedent Memory (F9): top metrics (`HISTORICAL RECORDS`, `AVAILABLE PRECEDENTS`, `LATEST OUTCOME`), `Historical Learning / Evaluation Curve` (20% → 100% splits), KNN `Find Similar Welds` button, production log history table. |
| **8** | `🗂️ Model & Data` | Technical Transparency & Feature Catalogue: XGBoost Model Card (`weld_pass` target, `quality_score >= 70` definition, quality score inference exclusion warning), 18,000 synthetic GMAW records dataset card, JSON-driven evaluation metrics, 11-feature native `st.dataframe` catalogue. |
| **9** | `📑 Reports` | Financial ROI Estimator (F8) & AdaptWeld QA Record (F14): `DEMO ASSUMPTIONS` branding, `calculate_reprogramming_roi` backend integration, minimal `MANUAL ↓ ADAPTWELD` comparison, printable QA inspection record, dual CSV (`📥 Export CSV`) and JSON (`📄 Export JSON`) export buttons. |

---

## 7. Hackathon Demo Mode

The application includes a **`🎬 Hackathon Demo Control`** in the left sidebar:

- **Dropdown Selector:**
  - `Custom / Manual Input` (Default manual mode)
  - `Scenario 1: Nominal Weld` (Prepopulates inputs for nominal PASS weld)
  - `Scenario 2: Joint Gap Disturbance` (Prepopulates fit-up shift from 0.5 mm → 2.5 mm joint gap)
  - `Scenario 3: Novel / High Risk` (Prepopulates boundary condition; safety gate evaluates dynamically)

> **Important Note:** Selecting a scenario pre-populates input sliders only. All predictions, probabilities, SHAP values, recommendations, safety gating decisions, and KNN precedents are **computed 100% live by the real XGBoost backend**.

---

## 8. Known Limitations

- **Simulated Cobot Actuation:** AdaptWeld provides safety-gated AI decision support. The `⚡ SIMULATED APPLY` button logs decisions to local memory but does not actuate physical industrial cobot hardware.
- **WPS Profile Boundaries:** WPS limit guardrails check configured parameter envelopes (`Structural Steel (AWS D1.1 / ASME IX)`). They do not replace formal third-party code qualification certification.

---

## 9. Synthetic Data Disclaimer

> *"Synthetic data validates the software framework. Physical sensor calibration, WPS qualification and shop-floor validation are required before production deployment."*

---

## 10. Troubleshooting

| Issue | Solution |
|---|---|
| **`ModuleNotFoundError: No module named 'core'`** | Run `export PYTHONPATH=.` or launch using `bash scripts/run_local.sh`. |
| **Port 8501 is busy** | Run `streamlit run app.py --server.port 8502` to use an alternate port. |
| **Model fail-safe warning** | Run `python scripts/setup_check.py` to confirm `ModelTraining/adaptweld_xgb.json` exists. |
