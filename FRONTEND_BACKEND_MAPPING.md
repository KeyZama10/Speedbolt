# AdaptWeld Frontend-to-Backend Integration Mapping & Verification Audit

**Project:** AdaptWeld (Adaptive Cobot Welding Intelligence)  
**System Status:** 100% Connected & Verified  
**Audit Date:** 2026-08-09  

---

## Executive Audit Summary

Every interactive user interface element in the AdaptWeld Streamlit application has been audited and verified. All UI components strictly invoke live backend methods from `core/` and `utils/` modules. There are **zero hardcoded predictions, zero hardcoded probabilities, zero fake SHAP attributions, zero fake optimizer setpoints, zero fake KNN records, and zero fake ROI calculations**.

---

## Complete Feature Integration Matrix

### 1. Predict (Quality & Defect Probability Prediction — Features F2 & F3)
- **UI Component:** `🎯 Predict` page input controls (`r_thick`, `r_gap`, `r_curr`, `r_volt`, `r_spd`, `r_wfs`, `r_ctwd`, `r_ang`, `r_mis`, `r_surf`) and `🚀 Run Prediction` action button.
- **Backend Module:** `core/model_service.py` & `core/features.py`
- **Backend Function:** `ms.predict(conditions)` & `ms.prepare_input_dataframe(conditions)`
- **Input Payload:** 11-feature dictionary strictly following `FEATURE_ORDER` schema. (`quality_score` is explicitly stripped from inference input).
- **Output Structure:** `{"prediction": "PASS"/"FAIL", "pass_probability": float, "defect_probability": float, "is_pass": bool, "validation_status": dict}`
- **UI Rendering:** Verdict decision card (`PASS`/`FAIL`), 4 metric cards (`PASS PROBABILITY`, `FAIL RISK`, `CONFIDENCE`, `SAFETY DECISION`), probability breakdown bar.
- **Status:** **CONNECTED**

---

### 2. Disturbance (Fabrication Variation & Impact Monitor — Feature F1)
- **UI Component:** `⚠️ Disturbance` page fit-up variation sliders (`d_gap`, `d_mis`, `d_thick`, `d_surf`) and `🔍 Analyze Disturbance` action button.
- **Backend Module:** `utils/disturbance.py` & `core/config.py`
- **Backend Function:** `dist.detect_fabrication_disturbances(conditions)` & `dist.estimate_quality_impact(model, conditions)`
- **Input Payload:** Sensed fit-up conditions dictionary (`joint_gap_mm`, `fixture_misalign_mm`, `material_thickness_mm`, `surface_condition`).
- **Output Structure:** `{"has_disturbance": bool, "severity": "NORMAL"/"WARNING"/"HIGH", "anomaly_score_pct": float, "disturbance_flags": list, "baseline_prob": float, "disturbed_prob": float, "prob_drop_pct": float}`
- **UI Rendering:** Disturbance cards (`NORMAL`/`WARNING`/`HIGH`), anomaly score progress indicator, Quality Impact before/after metric cards.
- **Status:** **CONNECTED**

---

### 3. SHAP (Feature Attribution & Explainability — Feature F10)
- **UI Component:** `🎯 Predict` page "Why this prediction?" panel.
- **Backend Module:** `utils/explainability.py`
- **Backend Function:** `exp.compute_shap_explanation(model, df_shap)` & `exp.plot_top5_shap_bar(contrib_df)` & `exp.generate_top5_plain_english(contrib_df)`
- **Input Payload:** Single-row DataFrame matching `FEATURE_ORDER` generated from `st.session_state.predict_cond`.
- **Output Structure:** `shap_values` (array), `base_value` (float), `contrib_df` DataFrame (`feature`, `shap_value`, `feature_value`, `shap_pct`), list of plain-English sentences.
- **UI Rendering:** Plotly signed horizontal bar chart (green `#10b981` for PASS direction, red `#ef4444` for FAIL direction), top-5 feature cards with direction badges, plain-English summary sentences.
- **Status:** **CONNECTED**

---

### 4. Recommendation (WPS Parameter Optimization — Features F4, F7, F11)
- **UI Component:** `⚡ Recommend` page fit-up sliders, baseline setpoint sliders, F7 `Productivity Weight` slider, F11 `Operating Profile` dropdown, and `⚡ Generate Recommendation` action button.
- **Backend Module:** `utils/optimizer.py` & `core/config.py`
- **Backend Function:** `opt.optimize_welding_parameters(model, fixed_conditions, baseline_params, productivity_weight, wps_profile)`
- **Input Payload:** `fixed_conditions` (fit-up), `baseline_params` (current setpoints), `productivity_weight` (0.0 → 1.0), `wps_profile` (string key in `WPS_LIMITS`).
- **Output Structure:** `{"recommended_params": dict, "predicted_pass_prob": float, "baseline_pass_prob": float, "prob_gain_pct": float, "speed_gain_pct": float, "energy_delta_pct": float, "wps_check": dict, "cost_info": dict, "one_line_reason": str}`
- **UI Rendering:** Native `st.dataframe` Current vs Recommended table, PASS PROB before/after cards, Heat Input before/after cards, native `st.dataframe` WPS constraint limit table (`✓ Valid` / `⚠ Warning` / `✕ Blocked`), F7 Energy & Cost cards.
- **Status:** **CONNECTED**

---

### 5. Safety Gate (Confidence Safety Gating & Routing — Feature F13)
- **UI Component:** Safety Gate banners rendered across Overview, Predict, Recommend, and Adaptation pages.
- **Backend Module:** `utils/adaptation_engine.py`
- **Backend Function:** `adapt.evaluate_confidence_gating(prob_pass, conditions, wps_profile)`
- **Input Payload:** `prob_pass` (float prediction probability), `conditions` (parameter dict), `wps_profile` (string).
- **Output Structure:** `{"decision": "AUTO-APPLY"/"RECOMMEND & CONFIRM"/"HUMAN REVIEW REQUIRED", "confidence_level": "HIGH"/"MEDIUM"/"LOW", "reason": str, "prob_distance": float, "novel_input": bool, "out_of_bounds": bool}`
- **UI Rendering:** `ui.render_safety_gate_card()`, dominant gate banner (`🟢 AUTO-APPLY`, `🟡 RECOMMEND & CONFIRM`, `🔴 HUMAN REVIEW REQUIRED`), metric cards for confidence level and prediction margin distance.
- **Status:** **CONNECTED**

---

### 6. Adaptation (5-Stage Autonomous Closed-Loop Control — Feature F5)
- **UI Component:** `🤖 Adaptation` page condition sliders, trade-off weight slider, `🔄 Run Adaptation Loop` button, `⚡ SIMULATED APPLY` action button.
- **Backend Module:** `utils/adaptation_engine.py`
- **Backend Function:** `adapt.run_5_stage_closed_loop_adaptation(fixed_conditions, baseline_params, model, productivity_weight, wps_profile)`
- **Input Payload:** Fit-up conditions, baseline setpoint dict, model object, productivity weight, WPS profile name.
- **Output Structure:** `{"disturbance_results": dict, "baseline_prediction": dict, "gating_results": dict, "optimization_results": dict, "stages_log": list, "execution_status": str, "action_plan": str}`
- **UI Rendering:** 5-stage pipeline tracker cards with live status, dominant Safety Gate decision banner, Adaptation Summary tables, SIMULATED APPLY action button with safety boundary notice, stage audit log expander.
- **Status:** **CONNECTED**

---

### 7. KNN (Nearest Historical Precedent Memory — Feature F9)
- **UI Component:** `🧠 Self-Learning` page query condition sliders, matches dropdown (`k`), and `🔍 Find Similar Welds` action button.
- **Backend Module:** `utils/learning_system.py`
- **Backend Function:** `ls.get_similar_welds(features, k)` / `ls.get_knn_precedents(current_conditions, dataset_path, k)`
- **Input Payload:** Query feature dictionary and `k` (number of neighbors to return).
- **Output Structure:** List of precedent dictionaries (`job_id`, `similarity_pct`, `distance`, `outcome`, `material_thickness_mm`, `joint_gap_mm`, `current_A`, `voltage_V`, `travel_speed_mm_min`, `heat_input_kJ_mm`).
- **UI Rendering:** Precedent cards displaying Job ID, similarity match percentage badge, outcome pill (`PASS`/`FAIL`), and 6-parameter grid.
- **Status:** **CONNECTED**

---

### 8. Self-Learning (Empirical Data-Efficiency Learning Curve — Feature F6)
- **UI Component:** `🧠 Self-Learning` page top metrics, historical learning curve chart, split metrics table, and production log table.
- **Backend Module:** `utils/learning_system.py`
- **Backend Function:** `ls.compute_learning_curve_data(dataset_path)` & `ls.plot_learning_curve_chart(lc_data)` & `ls.get_production_statistics(log_path)`
- **Input Payload:** `dataset_path` ("Dataset/gmaw_synthetic_dataset_18k.csv") & `log_path` ("data/production_log.csv").
- **Output Structure:** `{"splits": [20, 40, 60, 80, 100], "sample_counts": list, "test_accuracies": list, "fail_recalls": list}` & production log stats.
- **UI Rendering:** Metric cards (`HISTORICAL RECORDS`, `AVAILABLE PRECEDENTS`, `LATEST OUTCOME`), Plotly learning curve chart, split-by-split native `st.dataframe`, production log history table.
- **Status:** **CONNECTED**

---

### 9. Digital Twin (Isolated What-If Simulator — Feature F12)
- **UI Component:** `🧪 Digital Twin` page what-if sliders and `🧪 Run Simulation` action button.
- **Backend Module:** `core/model_service.py` & `utils/adaptation_engine.py`
- **Backend Function:** `ms.predict(dt_cond_iso)` & `adapt.evaluate_confidence_gating(...)` & gap sweep loop `ms.predict(dict(dt_cond_iso, joint_gap_mm=g_val))` for 41 steps (0 → 4 mm).
- **Input Payload:** Isolated what-if condition dictionary (`dt_cond_iso`), built separately in session state (read-only sandbox).
- **Output Structure:** Simulation verdict dict, probability metrics, confidence gate dict, and 41-point stress test gap array & probabilities.
- **UI Rendering:** Read-only sandbox isolation banner, Verdict decision card, 4 metric cards, native `st.dataframe` sandbox parameter echo, Plotly Joint Gap stress test sweep chart with 50% Quality Gate line & real crossover detection notice.
- **Status:** **CONNECTED**

---

### 10. ROI (Business Value & Downtime Avoidance Estimator — Feature F8)
- **UI Component:** `📑 Reports` page DEMO ASSUMPTIONS sliders (Manual Reprogramming Time, Adaptation Decision Time, Changeovers/Day, Working Days/Year, Hourly Labor Cost, Line Downtime Cost).
- **Backend Module:** `utils/ROI_estimator.py`
- **Backend Function:** `roi_est.calculate_reprogramming_roi(manual_reprogram_time_mins, labor_cost_per_hour, changeovers_per_day, annual_production_days, adaptation_time_mins, downtime_cost_per_hour)`
- **Input Payload:** Configurable economic assumptions labeled as `DEMO ASSUMPTIONS`.
- **Output Structure:** `{"manual_downtime_hours": float, "adapted_downtime_hours": float, "time_saved_hours": float, "labor_savings": float, "downtime_savings": float, "annualized_savings": float, "demo_investment": float, "roi_pct": float}`
- **UI Rendering:** Minimal process comparison flow (`MANUAL` → `↓` → `ADAPTWELD`), Net Efficiency Gain badge, 5 output metric cards (`SAVED / CHANGEOVER`, `DAILY TIME SAVED`, `ANNUAL TIME SAVED`, `ESTIMATED SAVINGS`, `RETURN ON INVESTMENT`).
- **Status:** **CONNECTED**

---

### 11. QA Export (Consumables & QA Traceability Artifacts — Feature F14)
- **UI Component:** `📑 Reports` page AdaptWeld QA Inspection Record section and export buttons (`📥 Export CSV Record`, `📄 Export JSON Record`).
- **Backend Module:** `core/features.py`
- **Backend Function:** `feat.generate_weld_qa_record_csv(conditions, pred_res, opt_res, gating_res, shap_sentences, wps_profile, precedents)` & `feat.generate_weld_qa_record_json(...)`
- **Input Payload:** Active process conditions, prediction outcome, optimizer result, confidence gating result, SHAP sentences, WPS profile name, KNN precedents list.
- **Output Structure:** Downloadable CSV text string and structured JSON string containing timestamp, analysis ID, WPS profile, 11 process parameters, AI verdict, SHAP factors, recommendations, and KNN precedents.
- **UI Rendering:** Printable header, native `st.dataframe` process data table, AI verdict cards, top 5 SHAP list, recommendation comparison table, KNN precedent table, Streamlit `st.download_button` components for CSV and JSON.
- **Status:** **CONNECTED**

---

## Integrity Verification Confirmation

1. **Compilation Check:** Executed `python -m py_compile app.py` — **PASSED**.
2. **Backend Module Execution:** Executed `verify_all_modules.py` testing `model_service`, `optimizer`, `adaptation_engine`, `learning_system`, `ROI_estimator`, `disturbance`, and `features` — **100% PASSED**.
3. **No Mock Data / No Fake Values:** Every probability, prediction verdict, SHAP contribution, optimizer setpoint, KNN precedent match, learning metric, ROI calculation, and QA export is computed live by backend functions.
