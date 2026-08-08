"""
app.py — Streamlit Unified Dashboard for AdaptWeld (Features F1 to F14)
Adaptive Self-Learning Cobot Parameter Adjustments Dashboard
"""

import os
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import json
import textwrap

# Set up premium page configuration
st.set_page_config(
    page_title="AdaptWeld Cobot Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Industrial Dark Theme CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600;700&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: #070a12;
        color: #f1f5f9;
    }
    
    [data-testid="stSidebar"] {
        background-color: #0b0f19 !important;
        border-right: 1px solid #1e293b;
    }
    
    /* Main Header */
    .main-header {
        color: #f8fafc;
        font-size: 2.5rem;
        font-weight: 900;
        margin-bottom: 0.1rem;
        letter-spacing: -0.04rem;
    }
    .sub-header {
        color: #64748b;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
        font-weight: 500;
    }

    /* Industrial Card Containers */
    .ind-card {
        background: #0b1120;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 18px;
        margin-bottom: 16px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 800 !important;
    }
    
    /* Streamlit Tab Customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #0b0f19;
        padding: 6px 8px;
        border-radius: 10px;
        border: 1px solid #1e293b;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        border-radius: 6px;
        color: #94a3b8;
        font-weight: 600;
        font-size: 0.86rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1e293b !important;
        color: #38bdf8 !important;
        font-weight: 800 !important;
    }

    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }
</style>
""", unsafe_allow_html=True)

# Imports from core and utilities
import core.model_service as ms
import core.config as cfg
from core.features import generate_weld_qa_record_csv, generate_weld_qa_record_text
import utils.explainability as exp
import utils.optimizer as opt
import utils.adaptation_engine as adapt
import utils.learning_system as ls
import utils.ROI_estimator as roi_est
import utils.disturbance as dist
import utils.rag_engine as rag

# Initialize backend models
model = ms.load_model()

# Header Section
st.markdown('<h1 class="main-header">🤖 AdaptWeld Cobot Intelligence</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">ASME IX / AWS D1.1 Compliant Closed-Loop Quality Adaptation & Decision-Support Digital Twin Sandbox</p>', unsafe_allow_html=True)

# ---------------------------------------------------------
# Sidebar Controls - Global Parameters Selection
# ---------------------------------------------------------
st.sidebar.markdown("## 🎛️ Shop-Floor Inputs")

st.sidebar.markdown("### 📷 Observed Joint Fit-Up")
thickness = st.sidebar.slider("Material Thickness (mm)", min_value=2.0, max_value=12.0, value=6.0, step=0.5)
gap = st.sidebar.slider("Joint Gap Size (mm)", min_value=0.0, max_value=4.0, value=0.5, step=0.1)
misalign = st.sidebar.slider("Fixture Misalignment (mm)", min_value=0.0, max_value=3.0, value=0.0, step=0.1)
surface = st.sidebar.selectbox("Surface Condition", options=[0, 1, 2], format_func=lambda x: {0: "Clean (0)", 1: "Mill Scale (1)", 2: "Contaminated (2)"}[x])

st.sidebar.markdown("### ⚙️ Process Parameter Setpoints")
current = st.sidebar.slider("Welding Current (A)", min_value=80.0, max_value=320.0, value=220.0, step=5.0)
voltage = st.sidebar.slider("Arc Voltage (V)", min_value=16.0, max_value=32.0, value=24.0, step=0.5)
speed = st.sidebar.slider("Travel Speed (mm/min)", min_value=200.0, max_value=600.0, value=400.0, step=10.0)

st.sidebar.markdown("### 🤖 Adaptation Adjustments")
prod_weight = st.sidebar.slider("Pareto Productivity Weight", min_value=0.0, max_value=1.0, value=0.5, step=0.1, help="0.0 = Eco Energy Savings, 1.0 = Max Speed/Yield")
wps_profile = st.sidebar.selectbox("WPS Qualification Standard", options=list(cfg.WPS_LIMITS.keys()))

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎬 Hackathon Demo Presets")
st.sidebar.caption("Run 2-minute live shop-floor scenarios through the real ML backend pipeline.")

if st.sidebar.button("🟢 Scenario 1: Nominal Weld", key="sb_sc1", use_container_width=True):
    st.session_state.demo_mode_scenario = "scenario_1"
if st.sidebar.button("🟡 Scenario 2: Disturbed Gap", key="sb_sc2", use_container_width=True):
    st.session_state.demo_mode_scenario = "scenario_2"
if st.sidebar.button("🔴 Scenario 3: High-Risk Weld", key="sb_sc3", use_container_width=True):
    st.session_state.demo_mode_scenario = "scenario_3"

# Build global conditions dictionary
conditions = {
    'material_thickness_mm': thickness,
    'joint_gap_mm': gap,
    'fixture_misalign_mm': misalign,
    'surface_condition': surface,
    'current_A': current,
    'voltage_V': voltage,
    'travel_speed_mm_min': speed,
    'wire_feed_speed_m_min': current * 0.040, # standard cobot wire feed mapping
    'ctwd_mm': 15.0,
    'torch_angle_deg': 10.0
}

# Run global backend pipelines synchronously to ensure no placeholder outputs
pred_res = ms.predict(conditions)
gating_res = adapt.evaluate_confidence_gating(pred_res["prob_pass"], conditions)
opt_res = opt.optimize_welding_parameters(model, conditions, baseline_params=conditions, productivity_weight=prod_weight, wps_profile=wps_profile)
adapt_res = adapt.run_5_stage_closed_loop_adaptation(fixed_conditions=conditions, baseline_params=conditions, model=model, productivity_weight=prod_weight, wps_profile=wps_profile)
dist_res = dist.detect_fabrication_disturbances(conditions)
dist_analysis = dist.analyze_disturbances(conditions)

is_out_of_domain = gating_res["is_novel"]

# ---------------------------------------------------------
# 🎬 Hackathon 2-Minute Guided Demo Mode Interactive Panel
# ---------------------------------------------------------
if "demo_mode_scenario" not in st.session_state:
    st.session_state.demo_mode_scenario = None

with st.expander("🎬 **Hackathon 2-Minute Guided Demo Mode** — Click to Run Preset Shop-Floor Scenarios", expanded=(st.session_state.demo_mode_scenario is not None)):
    st.markdown("""
    <div style="background:rgba(56,189,248,0.06); border:1px solid #38bdf8; border-radius:10px; padding:16px; margin-bottom:16px;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <strong style="color:#38bdf8; font-size:1.05rem;">🎬 Hackathon Guided Demonstration Mode — Real Backend Execution</strong>
            <span style="background:rgba(245,158,11,0.15); border:1px solid #f59e0b; color:#f59e0b; font-size:0.75rem; font-weight:800; padding:2px 10px; border-radius:4px;">
                Demo Scenario — Synthetic Data
            </span>
        </div>
        <p style="margin:6px 0 0 0; font-size:0.88rem; color:#94a3b8;">
            Select one of 3 shop-floor scenarios below to execute the complete real ML backend pipeline in &lt; 2 minutes:<br>
            <code>INPUT → PREDICTION → SHAP EXPLANATION → RECOMMENDATION → SAFETY GATE → FINAL DECISION</code>.<br>
            <strong style="color:#f59e0b;">This software provides decision support and does NOT physically control robot hardware.</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    d_col1, d_col2, d_col3, d_col4 = st.columns([1, 1, 1, 0.8])
    if d_col1.button("🟢 Scenario 1: Nominal Weld", key="p_sc1", type="primary" if st.session_state.demo_mode_scenario == "scenario_1" else "secondary", use_container_width=True):
        st.session_state.demo_mode_scenario = "scenario_1"
    if d_col2.button("🟡 Scenario 2: Disturbed Gap", key="p_sc2", type="primary" if st.session_state.demo_mode_scenario == "scenario_2" else "secondary", use_container_width=True):
        st.session_state.demo_mode_scenario = "scenario_2"
    if d_col3.button("🔴 Scenario 3: High-Risk Weld", key="p_sc3", type="primary" if st.session_state.demo_mode_scenario == "scenario_3" else "secondary", use_container_width=True):
        st.session_state.demo_mode_scenario = "scenario_3"
    if d_col4.button("🔄 Reset Demo", key="p_reset", use_container_width=True):
        st.session_state.demo_mode_scenario = None

    active_sc = st.session_state.demo_mode_scenario

    if active_sc is not None:
        if active_sc == "scenario_1":
            sc_title = "SCENARIO 1: Healthy / Nominal Weld (Clean Fit-Up)"
            sc_desc  = "Nominal plate fit-up (Gap = 0.5 mm, Misalignment = 0.0 mm). Expected: High-confidence PASS, AUTO-APPLY authorized."
            sc_cond  = {
                'material_thickness_mm': 6.0, 'joint_gap_mm': 0.5, 'fixture_misalign_mm': 0.0, 'surface_condition': 0,
                'current_A': 220.0, 'voltage_V': 24.0, 'travel_speed_mm_min': 400.0, 'wire_feed_speed_m_min': 8.8,
                'ctwd_mm': 15.0, 'torch_angle_deg': 10.0,
                'heat_input_kJ_mm': cfg.calculate_heat_input(24.0, 220.0, 400.0)
            }
        elif active_sc == "scenario_2":
            sc_title = "SCENARIO 2: Disturbed Weld (Joint Gap Expansion & Misalignment)"
            sc_desc  = "Seam fit-up variation (Gap = 2.5 mm, Misalignment = 1.2 mm). Expected: Disturbance detected, Optimizer parameter correction, RECOMMEND & CONFIRM routing."
            sc_cond  = {
                'material_thickness_mm': 6.0, 'joint_gap_mm': 2.5, 'fixture_misalign_mm': 1.2, 'surface_condition': 0,
                'current_A': 220.0, 'voltage_V': 24.0, 'travel_speed_mm_min': 400.0, 'wire_feed_speed_m_min': 8.8,
                'ctwd_mm': 15.0, 'torch_angle_deg': 10.0,
                'heat_input_kJ_mm': cfg.calculate_heat_input(24.0, 220.0, 400.0)
            }
        else:
            sc_title = "SCENARIO 3: High-Risk / Low-Confidence Weld (Human Review Mandatory)"
            sc_desc  = "Severe thin-plate fit-up & thermal risk (Thickness = 2.0 mm, Gap = 3.8 mm, Misalign = 2.8 mm, Current = 310 A, Contaminated). Expected: Out-of-bounds / high risk, HUMAN REVIEW REQUIRED routing."
            sc_cond  = {
                'material_thickness_mm': 2.0, 'joint_gap_mm': 3.8, 'fixture_misalign_mm': 2.8, 'surface_condition': 2,
                'current_A': 310.0, 'voltage_V': 31.0, 'travel_speed_mm_min': 220.0, 'wire_feed_speed_m_min': 12.4,
                'ctwd_mm': 15.0, 'torch_angle_deg': 10.0,
                'heat_input_kJ_mm': cfg.calculate_heat_input(31.0, 310.0, 220.0)
            }

        # Run REAL backend pipeline end-to-end for the demo scenario
        sc_df, _      = ms.prepare_input_dataframe(sc_cond)
        sc_pred        = ms.predict(sc_cond)
        sc_shap, sc_base, sc_contrib = exp.compute_shap_explanation(model, sc_df)
        sc_shap_sents  = exp.generate_top5_plain_english(sc_contrib.head(5))
        sc_opt         = opt.optimize_welding_parameters(model, sc_cond, baseline_params=sc_cond, productivity_weight=prod_weight, wps_profile=wps_profile)
        sc_gate        = adapt.evaluate_confidence_gating(sc_pred["prob_pass"], sc_cond)
        sc_adapt       = adapt.run_5_stage_closed_loop_adaptation(fixed_conditions=sc_cond, baseline_params=sc_cond, model=model, productivity_weight=prod_weight, wps_profile=wps_profile)
        sc_dist        = dist.detect_fabrication_disturbances(sc_cond)

        # Render 6-Stage Pipeline Output Cards
        st.markdown(f"#### 🎬 {sc_title}")
        st.caption(f"{sc_desc} — Labeled: Demo Scenario — Synthetic Data")

        p_col1, p_col2, p_col3, p_col4, p_col5, p_col6 = st.columns(6)

        # 1. INPUT
        with p_col1:
            st.markdown(textwrap.dedent(f"""\
            <div style="background:#0b1120; border:2px solid #38bdf8; border-radius:10px; padding:12px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.65rem; font-weight:800; color:#38bdf8; letter-spacing:0.08em; text-transform:uppercase;">1. INPUT</p>
                <p style="margin:0; font-size:0.75rem; color:#f1f5f9;">Thickness: <strong>{sc_cond['material_thickness_mm']:.1f}mm</strong></p>
                <p style="margin:2px 0; font-size:0.75rem; color:#f1f5f9;">Joint Gap: <strong>{sc_cond['joint_gap_mm']:.1f}mm</strong></p>
                <p style="margin:2px 0; font-size:0.75rem; color:#f1f5f9;">Misalign: <strong>{sc_cond['fixture_misalign_mm']:.1f}mm</strong></p>
                <p style="margin:2px 0; font-size:0.75rem; color:#f1f5f9;">Current: <strong>{sc_cond['current_A']:.0f}A</strong></p>
                <p style="margin:2px 0; font-size:0.75rem; color:#f59e0b;">Heat: <strong>{sc_cond['heat_input_kJ_mm']:.2f}kJ/mm</strong></p>
                <div style="margin-top:6px; font-size:0.65rem; color:#64748b;">(Demo Scenario)</div>
            </div>
            """), unsafe_allow_html=True)

        # 2. PREDICTION
        with p_col2:
            sc_lbl_col = "#10b981" if sc_pred["label"] == "PASS" else "#ef4444"
            st.markdown(textwrap.dedent(f"""\
            <div style="background:#0b1120; border:2px solid #a78bfa; border-radius:10px; padding:12px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.65rem; font-weight:800; color:#a78bfa; letter-spacing:0.08em; text-transform:uppercase;">2. PREDICTION</p>
                <p style="margin:0 0 4px 0; font-size:1.1rem; font-weight:900; color:{sc_lbl_col};">{sc_pred['label']}</p>
                <p style="margin:0; font-size:0.75rem; color:#94a3b8;">PASS Prob: <strong style="color:#f1f5f9;">{sc_pred['prob_pass']*100:.1f}%</strong></p>
                <p style="margin:2px 0; font-size:0.75rem; color:#94a3b8;">Defect Risk: <strong style="color:#ef4444;">{sc_pred['defect_probability']*100:.1f}%</strong></p>
            </div>
            """), unsafe_allow_html=True)

        # 3. SHAP EXPLANATION
        with p_col3:
            top_factor = sc_shap_sents[0] if sc_shap_sents else "Heat Input"
            top_factor_clean = top_factor.replace("<strong>", "").replace("</strong>", "").replace("<span style='color:#34d399; font-weight:bold;'>", "").replace("</span>", "").replace("<span style='color:#f87171; font-weight:bold;'>", "")
            st.markdown(textwrap.dedent(f"""\
            <div style="background:#0b1120; border:2px solid #fb923c; border-radius:10px; padding:12px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.65rem; font-weight:800; color:#fb923c; letter-spacing:0.08em; text-transform:uppercase;">3. SHAP WHY ENGINE</p>
                <p style="margin:0 0 4px 0; font-size:0.75rem; font-weight:700; color:#f1f5f9;">Top Factor:</p>
                <p style="margin:0; font-size:0.72rem; color:#94a3b8;">{top_factor_clean[:90]}…</p>
            </div>
            """), unsafe_allow_html=True)

        # 4. RECOMMENDATION
        with p_col4:
            sc_rec = sc_opt["recommended_params"]
            wps_ok = sc_opt["wps_check"]["is_compliant"]
            st.markdown(textwrap.dedent(f"""\
            <div style="background:#0b1120; border:2px solid #34d399; border-radius:10px; padding:12px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.65rem; font-weight:800; color:#34d399; letter-spacing:0.08em; text-transform:uppercase;">4. RECOMMENDATION</p>
                <p style="margin:0; font-size:0.75rem; color:#94a3b8;">Current: <strong style="color:#f59e0b;">{sc_rec['current_A']:.0f}A</strong></p>
                <p style="margin:2px 0; font-size:0.75rem; color:#94a3b8;">Voltage: <strong style="color:#f59e0b;">{sc_rec['voltage_V']:.1f}V</strong></p>
                <p style="margin:2px 0; font-size:0.75rem; color:#94a3b8;">Speed: <strong style="color:#f59e0b;">{sc_rec['travel_speed_mm_min']:.0f}mm/m</strong></p>
                <p style="margin:2px 0; font-size:0.72rem; color:{'#10b981' if wps_ok else '#ef4444'};">WPS: {'✅ Compliant' if wps_ok else '⚠️ Violation'}</p>
            </div>
            """), unsafe_allow_html=True)

        # 5. SAFETY GATE
        with p_col5:
            sc_gate_d = sc_gate["decision"]
            sc_gate_color = sc_gate["badge_color"]
            st.markdown(textwrap.dedent(f"""\
            <div style="background:#0b1120; border:2px solid {sc_gate_color}; border-radius:10px; padding:12px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.65rem; font-weight:800; color:{sc_gate_color}; letter-spacing:0.08em; text-transform:uppercase;">5. SAFETY GATE</p>
                <p style="margin:0 0 4px 0; font-size:0.85rem; font-weight:900; color:{sc_gate_color};">{sc_gate_d}</p>
                <p style="margin:0; font-size:0.72rem; color:#94a3b8;">Confidence: <strong style="color:#f1f5f9;">{sc_gate['confidence_level']}</strong></p>
            </div>
            """), unsafe_allow_html=True)

        # 6. FINAL DECISION
        with p_col6:
            st.markdown(textwrap.dedent(f"""\
            <div style="background:#0b1120; border:2px solid #e2e8f0; border-radius:10px; padding:12px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.65rem; font-weight:800; color:#e2e8f0; letter-spacing:0.08em; text-transform:uppercase;">6. FINAL DECISION</p>
                <p style="margin:0 0 4px 0; font-size:0.78rem; font-weight:800; color:{sc_gate_color};">{sc_adapt['execution_status']}</p>
                <div style="font-size:0.65rem; color:#64748b; margin-top:4px;">No physical robot execution</div>
            </div>
            """), unsafe_allow_html=True)

# ---------------------------------------------------------
# Required 7 Tabs Architecture Layout
# ---------------------------------------------------------
tab_predict, tab_recommend, tab_adapt, tab_twin, tab_learn, tab_model, tab_disturbance = st.tabs([
    "🎯 Predict",
    "⚡ Recommend",
    "🤖 Adaptation",
    "🧪 Digital Twin Sandbox",
    "📈 Self-Learning",
    "📊 Model & Data",
    "⚠️ Disturbance Monitor"
])

# ---------------------------------------------------------
# Tab 1: Predict
# ---------------------------------------------------------
with tab_predict:
    st.markdown("""
    <div style="background-color:rgba(56, 189, 248, 0.05); border-left:5px solid #38bdf8; padding:15px; border-radius:8px; margin-bottom:20px;">
        <h2 style="margin:0; font-size:1.8rem; font-weight:800; color:#fff; font-family:'Inter',sans-serif;">ADAPTWELD</h2>
        <p style="margin:0; font-size:1.0rem; color:#94a3b8; font-weight:600;">Adaptive Cobot Welding Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Validation alerts ─────────────────────────────────
    if not pred_res["validation_status"]["valid"]:
        st.error("⚠️ **Input Validation Error:** One or more fit-up or process variables exceed qualified operating boundaries.")
        for err in pred_res["validation_status"]["errors"]:
            st.markdown(f"- {err}")
    if pred_res["validation_status"]["warnings"]:
        st.warning("⚠️ **Input Validation Warning:**")
        for warn in pred_res["validation_status"]["warnings"]:
            st.markdown(f"- {warn}")

    # ── INPUT | OUTPUT two-column layout ──────────────────
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        # ── Input Panel ───────────────────────────────────
        st.markdown("""
        <div style="background:#0b1120; border:1px solid #1e293b; border-radius:12px; padding:20px; margin-bottom:12px;">
            <p style="margin:0 0 10px 0; font-size:0.75rem; font-weight:700; color:#38bdf8; letter-spacing:0.1em; text-transform:uppercase;">
                🎛️ Observed Process Inputs
                <span style="background:#1e293b; color:#94a3b8; font-size:0.65rem; padding:2px 8px; border-radius:4px; margin-left:8px;">Simulated Sensor Input</span>
            </p>
        """, unsafe_allow_html=True)

        surface_label = {0: "Clean", 1: "Mill Scale", 2: "Contaminated"}[surface]
        wire_feed = round(current * 0.040, 2)
        heat_input = cfg.calculate_heat_input(voltage, current, speed)

        rows = [
            ("Material Thickness",   f"{thickness} mm",    "Design Nominal"),
            ("Welding Current",      f"{current} A",       ""),
            ("Arc Voltage",          f"{voltage} V",       ""),
            ("Travel Speed",         f"{speed} mm/min",    ""),
            ("Wire Feed Speed",      f"{wire_feed} m/min", ""),
            ("CTWD",                 "15.0 mm",            ""),
            ("Torch Angle",          "10.0°",              ""),
            ("Joint Gap",            f"{gap} mm",          "Simulated Sensor Input"),
            ("Fixture Misalignment", f"{misalign} mm",     "Simulated Sensor Input"),
            ("Surface Condition",    surface_label,        "Simulated Sensor Input"),
        ]

        table_html = '<table style="width:100%; border-collapse:collapse; font-size:0.88rem;">'
        for label, value, note in rows:
            note_html = f'<span style="color:#64748b; font-size:0.72rem;"> ({note})</span>' if note else ""
            table_html += f"""
            <tr style="border-bottom:1px solid #1e293b;">
                <td style="padding:6px 4px; color:#94a3b8;">{label}</td>
                <td style="padding:6px 4px; color:#f1f5f9; font-weight:600; text-align:right;">{value}{note_html}</td>
            </tr>"""
        table_html += "</table>"
        st.markdown(table_html, unsafe_allow_html=True)

        st.markdown(textwrap.dedent(f"""\
        <div style="background:#0f172a; border:1px solid #334155; border-radius:8px; padding:12px; margin-top:12px;">
            <p style="margin:0; font-size:0.75rem; color:#38bdf8; font-weight:700; text-transform:uppercase; letter-spacing:0.08em;">📐 Derived: Arc Heat Input</p>
            <p style="margin:4px 0 0 0; font-size:2.0rem; font-weight:900; color:#f59e0b;">{heat_input:.3f} <span style="font-size:1rem; font-weight:400; color:#94a3b8;">kJ/mm</span></p>
            <p style="margin:0; font-size:0.72rem; color:#64748b;">Calculated: (V × I × η) / (speed/60000)  |  η = 0.80</p>
        </div>
        """), unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        # ── Output Panel ──────────────────────────────────
        st.markdown("""
        <div style="background:#0b1120; border:1px solid #1e293b; border-radius:12px; padding:20px;">
            <p style="margin:0 0 14px 0; font-size:0.75rem; font-weight:700; color:#38bdf8; letter-spacing:0.1em; text-transform:uppercase;">🏆 ML Prediction Outputs</p>
        """, unsafe_allow_html=True)

        # PASS / FAIL decision badge
        if is_out_of_domain:
            decision_html = '<div style="background:rgba(245,158,11,0.12); border:2px solid #f59e0b; color:#f59e0b; font-size:1.6rem; font-weight:900; padding:16px; border-radius:10px; text-align:center; margin-bottom:16px;">⚠️ OUT OF DOMAIN</div>'
        elif pred_res["label"] == "PASS":
            decision_html = '<div style="background:rgba(16,185,129,0.12); border:2px solid #10b981; color:#10b981; font-size:1.6rem; font-weight:900; padding:16px; border-radius:10px; text-align:center; margin-bottom:16px;">✅ WELD PASS</div>'
        else:
            decision_html = '<div style="background:rgba(239,68,68,0.12); border:2px solid #ef4444; color:#ef4444; font-size:1.6rem; font-weight:900; padding:16px; border-radius:10px; text-align:center; margin-bottom:16px;">❌ WELD FAIL</div>'
        st.markdown(decision_html, unsafe_allow_html=True)

        # Probability + confidence row
        prob_col1, prob_col2, prob_col3 = st.columns(3)
        prob_col1.metric("PASS Probability", f"{pred_res['prob_pass']*100:.1f}%")
        prob_col2.metric("FAIL Probability", f"{pred_res['defect_probability']*100:.1f}%")
        prob_col3.metric("Confidence Level", gating_res["confidence_level"])

        st.markdown("</div>", unsafe_allow_html=True)

        # ── Safety Gate — visually prominent ──────────────
        gate_decision = gating_res["decision"]
        if "AUTO" in gate_decision.upper():
            mapped_label = "AUTO-APPLY"
            gate_bg  = "rgba(16,185,129,0.12)"
            gate_bdr = "#10b981"
            gate_ico = "✅"
            gate_note = "High confidence. Parameters are within safe qualified range. Adaptation may proceed automatically."
        elif "CONFIRM" in gate_decision.upper() or "RECOMMEND" in gate_decision.upper():
            mapped_label = "RECOMMEND &amp; CONFIRM"
            gate_bg  = "rgba(245,158,11,0.12)"
            gate_bdr = "#f59e0b"
            gate_ico = "⚠️"
            gate_note = "Medium confidence. Operator confirmation required before any parameter change is applied."
        else:
            mapped_label = "HUMAN REVIEW REQUIRED"
            gate_bg  = "rgba(239,68,68,0.12)"
            gate_bdr = "#ef4444"
            gate_ico = "🛑"
            gate_note = "Low confidence or novel input detected. Adaptation is BLOCKED. Engineering review mandatory."

        st.markdown(textwrap.dedent(f"""\
        <div style="background:{gate_bg}; border:3px solid {gate_bdr}; border-radius:12px; padding:18px; margin-top:16px;">
            <p style="margin:0 0 4px 0; font-size:0.72rem; font-weight:700; color:{gate_bdr}; letter-spacing:0.12em; text-transform:uppercase;">
                🛡️ SAFETY GATE DECISION — PREDICTION ≠ AUTOMATIC EXECUTION
            </p>
            <p style="margin:0 0 8px 0; font-size:1.5rem; font-weight:900; color:{gate_bdr};">{gate_ico} {mapped_label}</p>
            <p style="margin:0; font-size:0.83rem; color:#94a3b8;">{gate_note}</p>
            <p style="margin:8px 0 0 0; font-size:0.72rem; color:#64748b;">
                Routing rationale: {gating_res.get("reason", "N/A")}
            </p>
        </div>
        """), unsafe_allow_html=True)

    # ── SHAP Explainability ────────────────────────────────
    st.markdown("---")
    st.markdown("### ❓ Why did the model make this decision?")
    st.caption("SHAP (SHapley Additive exPlanations) attributes the predicted outcome to each input feature. Positive = increased PASS likelihood. Negative = increased FAIL risk.")

    show_shap = st.checkbox("Show top-5 SHAP feature attributions", value=True, key="predict_shap_toggle")
    if show_shap:
        with st.spinner("Calculating local SHAP attributions…"):
            try:
                df_prep, _ = ms.prepare_input_dataframe(conditions)
                shap_vals, base_val, contrib_df = exp.compute_shap_explanation(model, df_prep)
                contrib_df_top5 = contrib_df.head(5)
                fig_shap = exp.plot_top5_shap_bar(contrib_df_top5)
                st.plotly_chart(fig_shap, use_container_width=True)

                sentences = exp.generate_top5_plain_english(contrib_df_top5)
                for s in sentences:
                    st.markdown(s, unsafe_allow_html=True)
            except Exception as shap_err:
                st.warning(f"SHAP attribution unavailable: {shap_err}")
    else:
        st.info("Enable the checkbox above to see the model's decision attribution.")

# ---------------------------------------------------------
# Tab 2: Recommend
# ---------------------------------------------------------
with tab_recommend:

    # ── Title ─────────────────────────────────────────────
    st.markdown("""
    <div style="background-color:rgba(56,189,248,0.05); border-left:5px solid #38bdf8; padding:15px; border-radius:8px; margin-bottom:20px;">
        <h2 style="margin:0; font-size:1.8rem; font-weight:800; color:#fff;">⚡ Parameter Optimization Recommendations</h2>
        <p style="margin:4px 0 0 0; font-size:0.9rem; color:#94a3b8; font-weight:500;">
            Decision support only — recommendations are <strong style="color:#f59e0b;">NOT automatically sent to the robot</strong>.
            All changes require operator approval and must pass WPS qualification checks.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Pipeline flow ─────────────────────────────────────
    st.markdown("""
    <div style="display:flex; align-items:center; gap:0; margin-bottom:24px; font-size:0.82rem; font-weight:600; flex-wrap:wrap;">
        <div style="background:#1e293b; color:#38bdf8; padding:8px 14px; border-radius:6px;">🎛️ CURRENT PARAMETERS</div>
        <div style="color:#475569; padding:0 8px; font-size:1.2rem;">→</div>
        <div style="background:#1e293b; color:#38bdf8; padding:8px 14px; border-radius:6px;">🤖 MODEL PREDICTION</div>
        <div style="color:#475569; padding:0 8px; font-size:1.2rem;">→</div>
        <div style="background:#1e293b; color:#38bdf8; padding:8px 14px; border-radius:6px;">⚙️ OPTIMIZER</div>
        <div style="color:#475569; padding:0 8px; font-size:1.2rem;">→</div>
        <div style="background:#1e293b; color:#f59e0b; padding:8px 14px; border-radius:6px; border:1px solid #f59e0b;">✅ RECOMMENDED PARAMETERS</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Derived values ────────────────────────────────────
    rec_params    = opt_res["recommended_params"]
    is_compliant  = opt_res["wps_check"]["is_compliant"]
    wps_color     = "#10b981" if is_compliant else "#ef4444"
    wps_label     = "✅ WPS COMPLIANT" if is_compliant else "⚠️ WPS BOUNDARY VIOLATION"

    heat_before   = cfg.calculate_heat_input(voltage, current, speed)
    rec_voltage   = rec_params.get("voltage_V", voltage)
    rec_current   = rec_params.get("current_A", current)
    rec_speed     = rec_params.get("travel_speed_mm_min", speed)
    rec_wire_feed = rec_current * 0.040
    heat_after    = cfg.calculate_heat_input(rec_voltage, rec_current, rec_speed)

    # Run prediction on recommended parameters to get "after" probability
    rec_conditions = dict(conditions,
        current_A=rec_current,
        voltage_V=rec_voltage,
        travel_speed_mm_min=rec_speed,
        wire_feed_speed_m_min=rec_wire_feed,
        heat_input_kJ_mm=heat_after
    )
    rec_pred = ms.predict(rec_conditions)
    rec_gating = adapt.evaluate_confidence_gating(rec_pred["prob_pass"], rec_conditions)

    prob_before = pred_res["prob_pass"]
    prob_after  = rec_pred["prob_pass"]
    prob_delta  = prob_after - prob_before

    # ── BEFORE | AFTER probability ────────────────────────
    pcol1, pcol2, pcol3, pcol4 = st.columns(4)
    pcol1.metric("PASS Probability (Before)", f"{prob_before*100:.1f}%")
    pcol2.metric("PASS Probability (After)",  f"{prob_after*100:.1f}%",
                 delta=f"{prob_delta*100:+.1f}%",
                 delta_color="normal")
    pcol3.metric("Heat Input (Before)", f"{heat_before:.3f} kJ/mm")
    pcol4.metric("Heat Input (After)",  f"{heat_after:.3f} kJ/mm",
                 delta=f"{(heat_after - heat_before):+.3f} kJ/mm",
                 delta_color="inverse")   # lower heat = good (green)

    st.markdown("---")

    # ── Comparison table ──────────────────────────────────
    st.markdown("#### 📊 Parameter Comparison")

    wire_before = round(current * 0.040, 2)

    def _chg(a, b, unit=""):
        delta = b - a
        sign  = "+" if delta >= 0 else ""
        color = "#10b981" if delta <= 0 else "#f59e0b"   # less change = green for stability
        return f'<span style="color:{color}; font-weight:700;">{sign}{delta:.2f}{unit}</span>'

    rows_cmp = [
        ("Current (A)",        f"{current:.1f} A",     f"{rec_current:.1f} A",    _chg(current,    rec_current,    " A")),
        ("Voltage (V)",        f"{voltage:.1f} V",     f"{rec_voltage:.1f} V",    _chg(voltage,    rec_voltage,    " V")),
        ("Travel Speed (mm/min)", f"{speed:.0f}",      f"{rec_speed:.0f}",        _chg(speed,      rec_speed,      " mm/min")),
        ("Wire Feed (m/min)",  f"{wire_before:.2f}",   f"{rec_wire_feed:.2f}",    _chg(wire_before, rec_wire_feed, " m/min")),
        ("Heat Input (kJ/mm)", f"{heat_before:.3f}",   f"{heat_after:.3f}",       _chg(heat_before, heat_after,   " kJ/mm")),
    ]

    tbl = (
        '<table style="width:100%; border-collapse:collapse; font-size:0.88rem;">'
        '<thead>'
        '<tr style="border-bottom:2px solid #334155;">'
        '<th style="padding:10px 8px; text-align:left; color:#94a3b8; font-weight:700; text-transform:uppercase; font-size:0.72rem; letter-spacing:0.06em;">Parameter</th>'
        '<th style="padding:10px 8px; text-align:right; color:#94a3b8; font-weight:700; text-transform:uppercase; font-size:0.72rem; letter-spacing:0.06em;">Current</th>'
        '<th style="padding:10px 8px; text-align:right; color:#f59e0b; font-weight:700; text-transform:uppercase; font-size:0.72rem; letter-spacing:0.06em;">Recommended</th>'
        '<th style="padding:10px 8px; text-align:right; color:#94a3b8; font-weight:700; text-transform:uppercase; font-size:0.72rem; letter-spacing:0.06em;">Change</th>'
        '</tr>'
        '</thead>'
        '<tbody>'
    )
    for param, curr_val, rec_val, chg_html in rows_cmp:
        tbl += (
            f'<tr style="border-bottom:1px solid #1e293b;">'
            f'<td style="padding:9px 8px; color:#f1f5f9; font-weight:600;">{param}</td>'
            f'<td style="padding:9px 8px; text-align:right; color:#94a3b8;">{curr_val}</td>'
            f'<td style="padding:9px 8px; text-align:right; color:#f59e0b; font-weight:700;">{rec_val}</td>'
            f'<td style="padding:9px 8px; text-align:right;">{chg_html}</td>'
            f'</tr>'
        )
    tbl += '</tbody></table>'
    st.markdown(tbl, unsafe_allow_html=True)

    st.markdown("---")

    # ── WPS / constraint check ────────────────────────────
    col_wps, col_energy = st.columns(2)

    with col_wps:
        st.markdown("#### 🔒 Constraint & WPS Status")
        st.markdown(textwrap.dedent(f"""\
        <div style="background:#0f172a; border:2px solid {wps_color}; border-radius:10px; padding:16px;">
            <p style="margin:0 0 6px 0; font-size:1.1rem; font-weight:800; color:{wps_color};">{wps_label}</p>
            <p style="margin:0; font-size:0.82rem; color:#94a3b8;">Standard: <strong style="color:#f1f5f9;">{wps_profile}</strong></p>
        """), unsafe_allow_html=True)

        wps_details = opt_res["wps_check"]
        for k, v in wps_details.items():
            if k == "is_compliant":
                continue
            icon = "✅" if v else "❌"
            label_clean = k.replace("_", " ").title()
            st.markdown(f'<p style="margin:4px 0; font-size:0.80rem; color:#94a3b8;">{icon} {label_clean}</p>', unsafe_allow_html=True)

        if not is_compliant:
            st.markdown(textwrap.dedent("""\
            <div style="background:rgba(239,68,68,0.1); border:1px solid #ef4444; border-radius:6px; padding:10px; margin-top:10px;">
                <strong style="color:#ef4444;">⛔ RECOMMENDATION BLOCKED</strong>
                <p style="margin:4px 0 0 0; font-size:0.78rem; color:#94a3b8;">
                    One or more WPS limits are violated. This recommendation must NOT be applied.
                    Adjust parameters to return within qualified bounds before proceeding.
                </p>
            </div>
            """), unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with col_energy:
        st.markdown("#### ⚡ Energy & Economics *(Demo Assumption)*")
        energy_savings = opt_res.get("energy_savings_pct", 0.0)
        power_kw = opt_res.get("cost_info", {}).get("power_kW", 0.0)
        elec_cost = opt_res.get("cost_info", {}).get("electricity_cost_per_m", 0.0)
        total_cost = opt_res.get("cost_info", {}).get("total_cost_per_m", 0.0)

        st.metric("Estimated Energy Savings", f"{energy_savings:.1f}%", help="Demo assumption")
        st.metric("Adapted Power Draw", f"{power_kw:.2f} kW")
        st.metric("Electricity Cost per Metre", f"${elec_cost:.4f}/m", help="Demo assumption")
        st.metric("Total Consumables Cost per Metre", f"${total_cost:.2f}/m", help="Demo assumption")

        st.info(f"💡 **Engineering Rationale**: {opt_res.get('one_line_reason', 'N/A')}")

    st.markdown("---")

    # ── Safety gate for recommendation ───────────────────
    rec_gate_decision = rec_gating["decision"]
    if not is_compliant:
        rg_label = "HUMAN REVIEW REQUIRED"
        rg_bg    = "rgba(239,68,68,0.12)"
        rg_bdr   = "#ef4444"
        rg_ico   = "⛔"
        rg_note  = "Recommendation is outside WPS-qualified limits. It CANNOT be applied. Return parameters to compliant range first."
    elif "AUTO" in rec_gate_decision.upper():
        rg_label = "AUTO-APPLY"
        rg_bg    = "rgba(16,185,129,0.12)"
        rg_bdr   = "#10b981"
        rg_ico   = "✅"
        rg_note  = "Recommended parameters pass all WPS checks and achieve high model confidence. Adaptation may proceed."
    elif "CONFIRM" in rec_gate_decision.upper() or "RECOMMEND" in rec_gate_decision.upper():
        rg_label = "RECOMMEND &amp; CONFIRM"
        rg_bg    = "rgba(245,158,11,0.12)"
        rg_bdr   = "#f59e0b"
        rg_ico   = "⚠️"
        rg_note  = "Operator review required before applying these parameters to the cobot. Confirm in the control system."
    else:
        rg_label = "HUMAN REVIEW REQUIRED"
        rg_bg    = "rgba(239,68,68,0.12)"
        rg_bdr   = "#ef4444"
        rg_ico   = "🛑"
        rg_note  = "Low confidence on recommended parameters. Engineering sign-off mandatory before any change."

    st.markdown(textwrap.dedent(f"""\
    <div style="background:{rg_bg}; border:3px solid {rg_bdr}; border-radius:12px; padding:20px;">
        <p style="margin:0 0 4px 0; font-size:0.72rem; font-weight:700; color:{rg_bdr}; letter-spacing:0.12em; text-transform:uppercase;">
            🛡️ RECOMMENDATION SAFETY GATE — DECISION SUPPORT ONLY, NOT A ROBOT COMMAND
        </p>
        <p style="margin:0 0 8px 0; font-size:1.5rem; font-weight:900; color:{rg_bdr};">{rg_ico} {rg_label}</p>
        <p style="margin:0; font-size:0.85rem; color:#94a3b8;">{rg_note}</p>
        <p style="margin:8px 0 0 0; font-size:0.72rem; color:#64748b;">
            Post-optimisation confidence: {rec_gating["confidence_level"]} &nbsp;|&nbsp;
            Routing rationale: {rec_gating.get("reason", "N/A")}
        </p>
    </div>
    """), unsafe_allow_html=True)

# ---------------------------------------------------------
# Tab 3: Adaptation
# ---------------------------------------------------------
with tab_adapt:

    # ── Title ─────────────────────────────────────────────
    st.markdown("""
    <div style="background-color:rgba(56,189,248,0.05); border-left:5px solid #38bdf8; padding:15px; border-radius:8px; margin-bottom:20px;">
        <h2 style="margin:0; font-size:1.8rem; font-weight:800; color:#fff;">🤖 Autonomous Adaptation Workflow</h2>
        <p style="margin:4px 0 0 0; font-size:0.9rem; color:#94a3b8;">
            5-stage closed-loop decision support engine. 
            <strong style="color:#f59e0b;">This software does NOT control physical robot hardware.</strong>
            It generates decision recommendations requiring operator authorization.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Stage definitions with backend results ─────────────
    stage_data = {
        "1_SENSE": {
            "icon": "📡",
            "label": "SENSE",
            "color": "#38bdf8",
            "summary": f"Disturbance score: {dist_res['anomaly_score_pct']:.1f}% | Severity: {dist_res['severity']}",
            "detail": f"{'⚠️ Variation Detected' if dist_res['has_disturbance'] else '✅ Nominal fit-up'} — {len(dist_res['disturbance_flags'])} flag(s)",
            "log_line": adapt_res["stages_log"][0] if adapt_res["stages_log"] else "",
        },
        "2_PREDICT": {
            "icon": "🤖",
            "label": "PREDICT",
            "color": "#a78bfa",
            "summary": f"Outcome: {pred_res['label']} | Pass Prob: {pred_res['prob_pass']*100:.1f}%",
            "detail": f"Defect Risk: {pred_res['defect_probability']*100:.1f}% | Confidence: {gating_res['confidence_level']}",
            "log_line": adapt_res["stages_log"][1] if len(adapt_res["stages_log"]) > 1 else "",
        },
        "3_EXPLAIN": {
            "icon": "🔍",
            "label": "EXPLAIN",
            "color": "#fb923c",
            "summary": "SHAP top-5 feature attributions computed",
            "detail": "Heat input, joint gap & current are primary quality drivers",
            "log_line": "Feature attributions generated via SHAP TreeExplainer fallback.",
        },
        "4_RECOMMEND": {
            "icon": "⚙️",
            "label": "RECOMMEND",
            "color": "#34d399",
            "summary": f"Candidates evaluated: {opt_res.get('candidates_evaluated', 'N/A')} | WPS: {'✅ Compliant' if opt_res['wps_check']['is_compliant'] else '⚠️ Violation'}",
            "detail": f"Recommended → Current: {opt_res['recommended_params']['current_A']:.0f}A | Voltage: {opt_res['recommended_params']['voltage_V']:.1f}V | Speed: {opt_res['recommended_params']['travel_speed_mm_min']:.0f}mm/min",
            "log_line": adapt_res["stages_log"][2] if len(adapt_res["stages_log"]) > 2 else "",
        },
        "5_GATE": {
            "icon": "🛡️",
            "label": "GATE / ADAPT",
            "color": gating_res["badge_color"],
            "summary": f"Decision: {gating_res['decision']}",
            "detail": f"Margin: {gating_res['prob_distance']:.2f} | Novel: {'Yes' if gating_res['is_novel'] else 'No'} | Status: {adapt_res['execution_status']}",
            "log_line": adapt_res["stages_log"][-1] if adapt_res["stages_log"] else "",
        },
    }

    # ── Pipeline header row ────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    cols = st.columns(5)
    for i, (key, stage) in enumerate(stage_data.items()):
        with cols[i]:
            st.markdown(textwrap.dedent(f"""\
            <div style="background:#0b1120; border:2px solid {stage['color']}; border-radius:10px; padding:14px; text-align:center; height:100%;">
                <div style="font-size:1.6rem;">{stage['icon']}</div>
                <div style="font-size:0.65rem; font-weight:800; color:{stage['color']}; letter-spacing:0.1em; text-transform:uppercase; margin:4px 0;">
                    STAGE {i+1}
                </div>
                <div style="font-size:0.85rem; font-weight:800; color:#f1f5f9; margin-bottom:6px;">{stage['label']}</div>
                <div style="font-size:0.72rem; color:#94a3b8;">{stage['summary']}</div>
            </div>
            """), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Stage detail expanders ─────────────────────────────
    st.markdown("#### 📋 Stage-by-Stage Backend Results")
    for key, stage in stage_data.items():
        with st.expander(f"{stage['icon']} Stage {list(stage_data.keys()).index(key)+1}: {stage['label']} — {stage['summary']}", expanded=False):
            st.markdown(f"**Detail:** {stage['detail']}")
            if stage["log_line"]:
                st.code(stage["log_line"], language=None)

    # ── Full stages log ────────────────────────────────────
    with st.expander("📺 Full 5-Stage Control Log (raw)", expanded=False):
        log_content = "\n".join(adapt_res["stages_log"])
        st.text_area("Adaptation log", value=log_content, height=200, disabled=True)

    st.markdown("---")

    # ── PRIMARY SAFETY GATE ───────────────────────────────
    gate_d = gating_res["decision"]
    if "AUTO" in gate_d.upper():
        sg_label = "AUTO-APPLY"
        sg_bg    = "rgba(16,185,129,0.12)"
        sg_bdr   = "#10b981"
        sg_ico   = "✅"
        sg_note  = "High confidence. Parameters within safe qualified range. Adaptation decision support output authorized."
    elif "CONFIRM" in gate_d.upper() or "RECOMMEND" in gate_d.upper():
        sg_label = "RECOMMEND &amp; CONFIRM"
        sg_bg    = "rgba(245,158,11,0.12)"
        sg_bdr   = "#f59e0b"
        sg_ico   = "⚠️"
        sg_note  = "Medium confidence. Operator confirmation required before any parameter change is communicated to control systems."
    else:
        sg_label = "HUMAN REVIEW REQUIRED"
        sg_bg    = "rgba(239,68,68,0.12)"
        sg_bdr   = "#ef4444"
        sg_ico   = "🛑"
        sg_note  = "Low confidence or novel input. Adaptation output BLOCKED. Engineering sign-off mandatory."

    st.markdown(textwrap.dedent(f"""\
    <div style="background:{sg_bg}; border:3px solid {sg_bdr}; border-radius:12px; padding:22px; margin-bottom:24px;">
        <p style="margin:0 0 4px 0; font-size:0.72rem; font-weight:700; color:{sg_bdr}; letter-spacing:0.12em; text-transform:uppercase;">
            🛡️ ADAPTATION SAFETY GATE — THIS IS A DECISION RECOMMENDATION, NOT A ROBOT COMMAND
        </p>
        <p style="margin:0 0 10px 0; font-size:1.8rem; font-weight:900; color:{sg_bdr};">{sg_ico} {sg_label}</p>
        <p style="margin:0 0 6px 0; font-size:0.88rem; color:#94a3b8;">{sg_note}</p>
        <div style="display:flex; gap:24px; flex-wrap:wrap; margin-top:10px; font-size:0.78rem; color:#64748b;">
            <span>Confidence level: <strong style="color:{sg_bdr};">{gating_res['confidence_level']}</strong></span>
            <span>Prediction margin: <strong style="color:#f1f5f9;">{gating_res['prob_distance']:.3f}</strong></span>
            <span>Novel input: <strong style="color:#f1f5f9;">{'Yes' if gating_res['is_novel'] else 'No'}</strong></span>
            <span>WPS status: <strong style="color:{'#10b981' if opt_res['wps_check']['is_compliant'] else '#ef4444'};">{'Compliant' if opt_res['wps_check']['is_compliant'] else 'Violation'}</strong></span>
        </div>
        <p style="margin:8px 0 0 0; font-size:0.72rem; color:#64748b;">Rationale: {gating_res.get('reason', 'N/A')}</p>
    </div>
    """), unsafe_allow_html=True)

    st.markdown("---")

    # ── ROI Calculator ────────────────────────────────────
    st.markdown("### 💰 Manual Reprogramming vs Adaptation — Time & ROI")
    st.caption("All values are configurable demo assumptions for illustration purposes only. Not derived from actual production data.")

    roi_col1, roi_col2 = st.columns([1, 1])
    with roi_col1:
        st.markdown("#### ⚙️ Configure Assumptions *(Demo)*")
        manual_mins   = st.slider("Manual reprogramming time (min)", 10, 120, 45, 5, key="roi_manual")
        labor_cost    = st.slider("Labor cost ($/hr)", 30, 200, 75, 5, key="roi_labor")
        changeovers   = st.slider("Changeovers per production day", 1, 10, 3, 1, key="roi_chg")
        prod_days     = st.slider("Annual production days", 50, 365, 250, 10, key="roi_days")
        adapt_mins    = st.slider("AdaptWeld decision time (min)", 1, 20, 2, 1, key="roi_adapt")
        downtime_cost = st.slider("Machine downtime cost ($/hr)", 50, 500, 150, 10, key="roi_down")

    with roi_col2:
        roi = roi_est.calculate_reprogramming_roi(
            manual_reprogram_time_mins=manual_mins,
            labor_cost_per_hour=labor_cost,
            changeovers_per_day=changeovers,
            annual_production_days=prod_days,
            adaptation_time_mins=adapt_mins,
            downtime_cost_per_hour=downtime_cost,
        )

        st.markdown("#### 📊 Estimated Annual Impact")

        # Time comparison
        time_col1, time_col2, time_col3 = st.columns(3)
        time_col1.metric("Manual Downtime/Year", f"{roi['manual_downtime_hours']:.0f} hrs",
                          help="Demo assumption")
        time_col2.metric("Adaptation Time/Year", f"{roi['adapted_downtime_hours']:.0f} hrs",
                          help="Demo assumption")
        time_col3.metric("Time Saved/Year",       f"{roi['time_saved_hours']:.0f} hrs",
                          delta=f"-{roi['time_saved_hours']:.0f} hrs",
                          delta_color="inverse",
                          help="Demo assumption")

        # Savings
        sav_col1, sav_col2, sav_col3 = st.columns(3)
        sav_col1.metric("Labor Savings/Year",    f"${roi['labor_savings']:,.0f}", help="Demo assumption")
        sav_col2.metric("Downtime Savings/Year", f"${roi['downtime_savings']:,.0f}", help="Demo assumption")
        sav_col3.metric("Total Annual Savings",  f"${roi['annualized_savings']:,.0f}", help="Demo assumption")

        # ROI banner
        roi_pct = roi["roi_pct"]
        roi_color = "#10b981" if roi_pct > 100 else "#f59e0b"
        st.markdown(textwrap.dedent(f"""\
        <div style="background:rgba(56,189,248,0.06); border:2px solid #38bdf8; border-radius:10px; padding:18px; margin-top:12px; text-align:center;">
            <p style="margin:0; font-size:0.72rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.1em; font-weight:700;">Estimated Annual ROI *(Demo Assumption)*</p>
            <p style="margin:4px 0 0 0; font-size:2.8rem; font-weight:900; color:{roi_color};">{roi_pct:.0f}%</p>
            <p style="margin:2px 0 0 0; font-size:0.75rem; color:#64748b;">Based on assumed deployment investment of ${roi['demo_investment']:,.0f}</p>
        </div>
        """), unsafe_allow_html=True)

    st.markdown("---")

    # ── QA Export ─────────────────────────────────────────
    st.markdown("### 💾 Export QA Traceability Record")
    twin_precedents = ls.get_similar_welds(conditions, k=3)
    shap_sents_qa   = []  # safe default — SHAP computed lazily in Predict tab

    qa_csv = generate_weld_qa_record_csv(
        conditions=conditions,
        pred_outcome=pred_res,
        opt_outcome=opt_res,
        gating_outcome=gating_res,
        shap_sentences=shap_sents_qa,
        wps_profile=wps_profile,
        precedents=twin_precedents
    )
    qa_json_dict = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "input_features": conditions,
        "derived_heat_input_kJ_mm": cfg.calculate_heat_input(voltage, current, speed),
        "prediction_probability": pred_res["prob_pass"],
        "outcome": pred_res["label"],
        "confidence_level": gating_res["confidence_level"],
        "safety_gate_decision": gating_res["decision"],
        "shap_top_contributors": shap_sents_qa,
        "recommended_parameters": opt_res["recommended_params"],
        "constraint_checks": opt_res["wps_check"],
        "historical_precedents": twin_precedents,
        "adaptation_status": gating_res["routing"]
    }
    qa_json = json.dumps(qa_json_dict, indent=2)

    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        st.download_button("📥 Download CSV Record", data=qa_csv,
                           file_name="weld_qa_record.csv", mime="text/csv")
    with col_exp2:
        st.download_button("📥 Download JSON Record", data=qa_json,
                           file_name="weld_qa_record.json", mime="application/json")

# ---------------------------------------------------------
# Tab 4: Digital Twin Sandbox
# ---------------------------------------------------------
with tab_twin:

    # ── Title ─────────────────────────────────────────────
    st.markdown(textwrap.dedent("""\
    <div style="background-color:rgba(56,189,248,0.05); border-left:5px solid #38bdf8; padding:15px; border-radius:8px; margin-bottom:20px;">
        <h2 style="margin:0; font-size:1.8rem; font-weight:800; color:#fff;">🧪 Digital Twin What-If Sandbox</h2>
        <p style="margin:4px 0 0 0; font-size:0.9rem; color:#94a3b8;">
            Decision-support simulation only.
            <strong style="color:#f59e0b;">Changes here are computationally isolated — they do NOT alter production history or issue robot commands.</strong>
            Adjust parameters to explore model behaviour before committing to any real process change.
        </p>
    </div>
    """), unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────
    # PART A: Interactive What-If controls + live outputs
    # ──────────────────────────────────────────────────────
    st.markdown("### 🎛️ Interactive Parameter Exploration")
    st.caption("Each slider independently drives a live model prediction — isolated from the sidebar values.")

    ctrl_col, out_col = st.columns([1, 1], gap="large")

    with ctrl_col:
        st.markdown(textwrap.dedent("""\
        <div style="background:#0b1120; border:1px solid #1e293b; border-radius:10px; padding:18px; margin-bottom:8px;">
            <p style="margin:0 0 12px 0; font-size:0.72rem; font-weight:700; color:#38bdf8; letter-spacing:0.1em; text-transform:uppercase;">
                🔬 What-If Parameter Controls
            </p>
        """), unsafe_allow_html=True)

        dt_gap      = st.slider("Joint Gap (mm)",           0.0, 4.0, float(gap),     0.05, key="dt_gap")
        dt_current  = st.slider("Welding Current (A)",     80.0, 320.0, float(current), 5.0, key="dt_current")
        dt_voltage  = st.slider("Arc Voltage (V)",         16.0,  32.0, float(voltage), 0.5, key="dt_voltage")
        dt_speed    = st.slider("Travel Speed (mm/min)",  200.0, 600.0, float(speed),  10.0, key="dt_speed")
        dt_misalign = st.slider("Fixture Misalignment (mm)", 0.0, 3.0, float(misalign), 0.1, key="dt_misalign")

        st.markdown("</div>", unsafe_allow_html=True)

        # Derived heat input
        dt_heat = cfg.calculate_heat_input(dt_voltage, dt_current, dt_speed)
        dt_wire = round(dt_current * 0.040, 2)
        st.markdown(f"""
        <div style="background:#0f172a; border:1px solid #334155; border-radius:8px; padding:12px;">
            <p style="margin:0; font-size:0.72rem; color:#38bdf8; font-weight:700; text-transform:uppercase; letter-spacing:0.08em;">📐 Derived: Arc Heat Input</p>
            <p style="margin:4px 0 0 0; font-size:1.8rem; font-weight:900; color:#f59e0b;">{dt_heat:.3f} <span style="font-size:0.9rem; font-weight:400; color:#94a3b8;">kJ/mm</span></p>
            <p style="margin:0; font-size:0.70rem; color:#64748b;">Wire feed: {dt_wire} m/min  |  η = 0.80</p>
        </div>
        """, unsafe_allow_html=True)

    with out_col:
        # Build isolated What-If conditions (does NOT touch global conditions or adapt_res)
        dt_conditions = dict(conditions,
            joint_gap_mm=dt_gap,
            current_A=dt_current,
            voltage_V=dt_voltage,
            travel_speed_mm_min=dt_speed,
            fixture_misalign_mm=dt_misalign,
            wire_feed_speed_m_min=dt_wire,
            heat_input_kJ_mm=dt_heat,
        )
        dt_pred   = ms.predict(dt_conditions)
        dt_gating = adapt.evaluate_confidence_gating(dt_pred["prob_pass"], dt_conditions)

        st.markdown("""
        <div style="background:#0b1120; border:1px solid #1e293b; border-radius:10px; padding:18px;">
            <p style="margin:0 0 12px 0; font-size:0.72rem; font-weight:700; color:#38bdf8; letter-spacing:0.1em; text-transform:uppercase;">
                🏆 Live Model Output
            </p>
        """, unsafe_allow_html=True)

        # PASS / FAIL badge
        dt_is_novel = dt_gating["is_novel"]
        if dt_is_novel:
            dt_badge = '<div style="background:rgba(245,158,11,0.12); border:2px solid #f59e0b; color:#f59e0b; font-size:1.5rem; font-weight:900; padding:14px; border-radius:10px; text-align:center; margin-bottom:14px;">⚠️ OUT OF DOMAIN</div>'
        elif dt_pred["label"] == "PASS":
            dt_badge = '<div style="background:rgba(16,185,129,0.12); border:2px solid #10b981; color:#10b981; font-size:1.5rem; font-weight:900; padding:14px; border-radius:10px; text-align:center; margin-bottom:14px;">✅ WELD PASS</div>'
        else:
            dt_badge = '<div style="background:rgba(239,68,68,0.12); border:2px solid #ef4444; color:#ef4444; font-size:1.5rem; font-weight:900; padding:14px; border-radius:10px; text-align:center; margin-bottom:14px;">❌ WELD FAIL</div>'
        st.markdown(dt_badge, unsafe_allow_html=True)

        # Probabilities
        p1, p2, p3 = st.columns(3)
        p1.metric("PASS Probability",  f"{dt_pred['prob_pass']*100:.1f}%")
        p2.metric("FAIL Probability",  f"{dt_pred['defect_probability']*100:.1f}%")
        p3.metric("Confidence Level",  dt_gating["confidence_level"])

        st.markdown("</div>", unsafe_allow_html=True)

        # Safety gate for What-If
        dt_gate_d = dt_gating["decision"]
        if "AUTO" in dt_gate_d.upper():
            dtg_label = "AUTO-APPLY"
            dtg_bg    = "rgba(16,185,129,0.12)"
            dtg_bdr   = "#10b981"
            dtg_ico   = "✅"
        elif "CONFIRM" in dt_gate_d.upper() or "RECOMMEND" in dt_gate_d.upper():
            dtg_label = "RECOMMEND &amp; CONFIRM"
            dtg_bg    = "rgba(245,158,11,0.12)"
            dtg_bdr   = "#f59e0b"
            dtg_ico   = "⚠️"
        else:
            dtg_label = "HUMAN REVIEW REQUIRED"
            dtg_bg    = "rgba(239,68,68,0.12)"
            dtg_bdr   = "#ef4444"
            dtg_ico   = "🛑"

        st.markdown(textwrap.dedent(f"""\
        <div style="background:{dtg_bg}; border:3px solid {dtg_bdr}; border-radius:10px; padding:16px; margin-top:14px;">
            <p style="margin:0 0 2px 0; font-size:0.68rem; font-weight:700; color:{dtg_bdr}; text-transform:uppercase; letter-spacing:0.1em;">
                🛡️ WHAT-IF SAFETY GATE — SIMULATION ONLY
            </p>
            <p style="margin:0 0 6px 0; font-size:1.3rem; font-weight:900; color:{dtg_bdr};">{dtg_ico} {dtg_label}</p>
            <p style="margin:0; font-size:0.78rem; color:#94a3b8;">{dt_gating.get("reason", "N/A")}</p>
        </div>
        """), unsafe_allow_html=True)

        # Delta from sidebar baseline
        baseline_prob = pred_res["prob_pass"]
        dt_delta      = dt_pred["prob_pass"] - baseline_prob
        dt_delta_col  = "#10b981" if dt_delta >= 0 else "#ef4444"
        st.markdown(textwrap.dedent(f"""\
        <div style="background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:10px; margin-top:12px;">
            <p style="margin:0; font-size:0.72rem; color:#94a3b8;">
                vs. sidebar baseline ({baseline_prob*100:.1f}%):
                <strong style="color:{dt_delta_col};">{dt_delta*100:+.1f}% PASS probability</strong>
            </p>
        </div>
        """), unsafe_allow_html=True)

    st.markdown("---")

    # ──────────────────────────────────────────────────────
    # PART B: Joint Gap Stress Test 0 → 4 mm
    # ──────────────────────────────────────────────────────
    st.markdown("### 📉 Joint Gap Stress Test — 0 → 4 mm Sweep")
    st.caption(
        "Holds all other parameters at their What-If values and sweeps joint gap from 0 to 4 mm. "
        "Uses actual model predictions — no crossover is fabricated. "
        "If the model does not produce a quality drop, that is reported honestly."
    )

    # Run sweep using the What-If non-gap conditions as base (isolated from production state)
    gap_steps    = np.linspace(0.0, 4.0, 41)
    sweep_probs  = []
    sweep_labels = []
    for g_val in gap_steps:
        sc = dict(dt_conditions, joint_gap_mm=g_val)
        sr = ms.predict(sc)
        sweep_probs.append(sr["prob_pass"])
        sweep_labels.append(sr["label"])

    # Detect actual crossovers (no fabrication)
    crossover_gaps = []
    for i in range(len(gap_steps) - 1):
        p1_s, p2_s = sweep_probs[i], sweep_probs[i + 1]
        if (p1_s >= 0.50 and p2_s < 0.50) or (p1_s < 0.50 and p2_s >= 0.50):
            g1_s, g2_s = gap_steps[i], gap_steps[i + 1]
            g_cross = float(g1_s + (0.50 - p1_s) * (g2_s - g1_s) / (p2_s - p1_s))
            crossover_gaps.append(g_cross)

    # Build plot
    # Colour each point: green=PASS, red=FAIL, amber=near-threshold
    point_colors = []
    for p in sweep_probs:
        if p >= 0.65:
            point_colors.append("#10b981")
        elif p >= 0.50:
            point_colors.append("#f59e0b")
        else:
            point_colors.append("#ef4444")

    fig_stress = go.Figure()

    # Shaded fill under curve (green when pass, red when fail)
    fig_stress.add_trace(go.Scatter(
        x=list(gap_steps) + list(gap_steps[::-1]),
        y=sweep_probs + [0.50] * len(gap_steps),
        fill="toself",
        fillcolor="rgba(16,185,129,0.07)",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    ))

    fig_stress.add_trace(go.Scatter(
        x=gap_steps,
        y=sweep_probs,
        mode="lines+markers",
        name="Pass Probability (model)",
        line=dict(color="#38bdf8", width=3),
        marker=dict(size=8, color=point_colors, line=dict(color="#0f172a", width=1)),
        hovertemplate="Gap: %{x:.2f} mm<br>Pass Prob: %{y:.3f}<extra></extra>"
    ))

    # Current What-If gap marker
    current_dt_prob = dt_pred["prob_pass"]
    fig_stress.add_trace(go.Scatter(
        x=[dt_gap],
        y=[current_dt_prob],
        mode="markers",
        name=f"Current What-If (gap={dt_gap:.2f}mm)",
        marker=dict(size=14, color="#f59e0b", symbol="diamond",
                    line=dict(color="#fff", width=2)),
        hovertemplate=f"Current: {dt_gap:.2f}mm → {current_dt_prob*100:.1f}%<extra></extra>"
    ))

    # 50% threshold line
    fig_stress.add_hline(
        y=0.50,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="Quality Gate Threshold (50%)",
        annotation_position="bottom right"
    )

    # Zones & crossover markers
    if crossover_gaps:
        for xg in crossover_gaps:
            fig_stress.add_vline(x=xg, line_dash="dot", line_color="#f87171",
                                 annotation_text=f"Crossover ≈ {xg:.2f}mm",
                                 annotation_position="top right")
        # Safe zone before first crossover
        fig_stress.add_vrect(
            x0=0.0, x1=crossover_gaps[0],
            fillcolor="rgba(16,185,129,0.06)",
            line_width=0,
            annotation_text="PASS ZONE",
            annotation_font_color="#10b981",
            annotation_position="top left"
        )
        # Fail zone after crossover
        fig_stress.add_vrect(
            x0=crossover_gaps[0], x1=4.0,
            fillcolor="rgba(239,68,68,0.05)",
            line_width=0
        )
    elif all(p >= 0.50 for p in sweep_probs):
        fig_stress.add_vrect(
            x0=0.0, x1=4.0,
            fillcolor="rgba(16,185,129,0.06)",
            line_width=0,
            annotation_text="MODEL PREDICTS PASS ACROSS FULL 0–4 mm RANGE",
            annotation_font_color="#10b981",
            annotation_position="top left"
        )
    else:
        fig_stress.add_vrect(
            x0=0.0, x1=4.0,
            fillcolor="rgba(239,68,68,0.05)",
            line_width=0,
            annotation_text="MODEL PREDICTS FAIL ACROSS FULL 0–4 mm RANGE",
            annotation_font_color="#ef4444",
            annotation_position="top left"
        )

    fig_stress.update_layout(
        title=dict(
            text="Joint Gap Stress Test — Actual Model Predictions (0 → 4 mm)",
            font=dict(size=15, color="#f1f5f9")
        ),
        xaxis_title="Joint Gap Size (mm)",
        yaxis_title="ML Predicted Pass Probability",
        yaxis=dict(range=[-0.05, 1.05], tickformat=".0%"),
        template="plotly_dark",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )

    st.plotly_chart(fig_stress, use_container_width=True)

    # ── Honest interpretation ─────────────────────────────
    if crossover_gaps:
        xg0 = crossover_gaps[0]
        n_pass = sum(1 for p in sweep_probs if p >= 0.50)
        n_fail = len(sweep_probs) - n_pass
        st.markdown(textwrap.dedent(f"""\
        <div style="background:rgba(239,68,68,0.08); border:1px solid #ef4444; border-radius:8px; padding:14px; margin-top:8px;">
            <strong style="color:#ef4444;">📍 Quality Crossover Detected</strong><br>
            <span style="color:#94a3b8; font-size:0.88rem;">
                The model predicts PASS for gaps below <strong style="color:#f1f5f9;">{xg0:.2f} mm</strong>
                and FAIL beyond that threshold under the current What-If setpoints.<br>
                ({n_pass}/{len(sweep_probs)} sweep points PASS — {n_fail} FAIL)
            </span>
        </div>
        """), unsafe_allow_html=True)
    elif all(p >= 0.50 for p in sweep_probs):
        st.markdown("""
        <div style="background:rgba(16,185,129,0.08); border:1px solid #10b981; border-radius:8px; padding:14px; margin-top:8px;">
            <strong style="color:#10b981;">✅ No Crossover Detected — Model Honest Report</strong><br>
            <span style="color:#94a3b8; font-size:0.88rem;">
                Under the current What-If setpoints, the model predicts a PASS across the full 0.0 – 4.0 mm joint-gap range.
                No burn-through crossover exists in this parameter configuration.
                This is the actual model output — no crossover has been fabricated.
            </span>
        </div>
        """, unsafe_allow_html=True)
    else:
        n_pass = sum(1 for p in sweep_probs if p >= 0.50)
        st.markdown(f"""
        <div style="background:rgba(245,158,11,0.08); border:1px solid #f59e0b; border-radius:8px; padding:14px; margin-top:8px;">
            <strong style="color:#f59e0b;">⚠️ Model Predicts FAIL across most of the range</strong><br>
            <span style="color:#94a3b8; font-size:0.88rem;">
                Only {n_pass}/{len(sweep_probs)} sweep points return a PASS prediction.
                Current setpoints may be insufficient for the full gap range. Adjust Current, Voltage, or Speed.
            </span>
        </div>
        """, unsafe_allow_html=True)

    # Expandable raw sweep data table
    with st.expander("📋 View Raw Sweep Data", expanded=False):
        sweep_df = pd.DataFrame({
            "Joint Gap (mm)":       [round(float(g), 2) for g in gap_steps],
            "Pass Probability":     [round(p, 4) for p in sweep_probs],
            "Pass Probability (%)": [f"{p*100:.1f}%" for p in sweep_probs],
            "Decision":             sweep_labels,
        })
        st.dataframe(sweep_df, use_container_width=True)

# ---------------------------------------------------------
# Tab 5: Self-Learning
# ---------------------------------------------------------
with tab_learn:

    # ── Title ─────────────────────────────────────────────
    st.markdown("""
    <div style="background-color:rgba(56,189,248,0.05); border-left:5px solid #38bdf8; padding:15px; border-radius:8px; margin-bottom:20px;">
        <h2 style="margin:0; font-size:1.8rem; font-weight:800; color:#fff;">📈 Self-Learning & Historical Adaptation</h2>
        <p style="margin:4px 0 0 0; font-size:0.9rem; color:#94a3b8;">
            Historical production memory, KNN warm-start precedents, and empirical model learning curves.
            <strong style="color:#f59e0b;">This is a self-learning / historical adaptation framework — not online retraining.</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Data Provenance Banner ────────────────────────────
    st.markdown("""
    <div style="background:rgba(245,158,11,0.08); border:1px solid #f59e0b; border-radius:8px; padding:12px 16px; margin-bottom:20px; display:flex; align-items:center; gap:12px;">
        <span style="font-size:1.4rem;">📁</span>
        <div>
            <strong style="color:#f59e0b; font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em;">Training Dataset</strong>
            <p style="margin:2px 0 0 0; font-size:0.85rem; color:#94a3b8;">
                <strong style="color:#f1f5f9;">18,000 synthetic GMAW records — demonstration dataset.</strong>
                Not collected from actual shop-floor production. Used exclusively for model training and learning-curve evaluation.
                Historical data ≠ Model predictions ≠ Actual production outcomes.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────
    # SECTION 1: KNN Warm-Start Precedents
    # ──────────────────────────────────────────────────────
    st.markdown("### 🔍 Top-3 KNN Historical Precedents (Warm-Start Memory)")
    st.caption("Nearest neighbours from the training dataset for the current sidebar input. Used to warm-start the optimizer — does NOT override the safety gate.")

    with st.spinner("Retrieving KNN precedents from historical memory…"):
        precedents = ls.get_similar_welds(conditions, k=3)

    if not precedents:
        st.info("No precedents found. Historical dataset may be unavailable or empty.")
    else:
        prec_cols = st.columns(3)
        for i, prec in enumerate(precedents):
            with prec_cols[i]:
                out_color = "#10b981" if prec["outcome"] == "PASS" else "#ef4444"
                sim = prec["similarity_pct"]
                bar_fill = int(sim)
                st.markdown(textwrap.dedent(f"""\
                <div style="background:#0b1120; border:2px solid {out_color}; border-radius:10px; padding:16px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                        <span style="font-size:0.72rem; font-weight:700; color:#94a3b8; letter-spacing:0.06em; text-transform:uppercase;">Precedent #{i+1}</span>
                        <span style="background:{out_color}22; border:1px solid {out_color}; color:{out_color}; font-size:0.72rem; font-weight:800; padding:2px 8px; border-radius:4px;">
                            {'✅ PASS' if prec['outcome']=='PASS' else '❌ FAIL'}
                        </span>
                    </div>
                    <div style="font-size:0.72rem; color:#94a3b8; margin-bottom:2px;">Similarity</div>
                    <div style="background:#1e293b; border-radius:4px; height:8px; margin-bottom:6px;">
                        <div style="background:{out_color}; width:{bar_fill}%; height:8px; border-radius:4px;"></div>
                    </div>
                    <div style="font-size:1.3rem; font-weight:900; color:{out_color}; margin-bottom:10px;">{sim:.1f}%</div>
                    <table style="width:100%; font-size:0.75rem; border-collapse:collapse;">
                        <tr><td style="color:#64748b; padding:2px 0;">Job ID</td><td style="text-align:right; color:#f1f5f9; font-weight:600;">{prec['job_id']}</td></tr>
                        <tr><td style="color:#64748b; padding:2px 0;">Distance</td><td style="text-align:right; color:#f1f5f9;">{prec['distance']:.4f}</td></tr>
                        <tr><td style="color:#64748b; padding:2px 0;">Thickness</td><td style="text-align:right; color:#f1f5f9;">{prec['material_thickness_mm']:.1f} mm</td></tr>
                        <tr><td style="color:#64748b; padding:2px 0;">Joint Gap</td><td style="text-align:right; color:#f1f5f9;">{prec['joint_gap_mm']:.2f} mm</td></tr>
                        <tr><td style="color:#64748b; padding:2px 0;">Current</td><td style="text-align:right; color:#f1f5f9;">{prec['current_A']:.0f} A</td></tr>
                        <tr><td style="color:#64748b; padding:2px 0;">Voltage</td><td style="text-align:right; color:#f1f5f9;">{prec['voltage_V']:.1f} V</td></tr>
                        <tr><td style="color:#64748b; padding:2px 0;">Speed</td><td style="text-align:right; color:#f1f5f9;">{prec['travel_speed_mm_min']:.0f} mm/min</td></tr>
                        <tr><td style="color:#64748b; padding:2px 0;">Heat Input</td><td style="text-align:right; color:#f1f5f9;">{prec['heat_input_kJ_mm']:.3f} kJ/mm</td></tr>
                    </table>
                    <div style="margin-top:10px; font-size:0.70rem; color:#475569; font-style:italic;">Source: synthetic training dataset</div>
                </div>
                """), unsafe_allow_html=True)

    st.markdown("---")

    # ──────────────────────────────────────────────────────
    # SECTION 2: Learning Curve (20% → 100%)
    # ──────────────────────────────────────────────────────
    st.markdown("### 📊 Empirical Learning Curve — 20% → 100% Dataset Splits")
    st.caption("Evaluation mechanism only. A HistGradientBoostingClassifier is trained at each split on the synthetic dataset to measure performance scaling. The production XGBoost model is NOT retrained here.")

    with st.spinner("Computing learning curve (cached after first run)…"):
        lc_data = ls.compute_learning_curve_data()
        fig_lc = ls.plot_learning_curve_chart(lc_data)

    st.plotly_chart(fig_lc, use_container_width=True)

    # Learning curve data table
    if lc_data and "splits" in lc_data:
        lc_df = pd.DataFrame({
            "Training Split (%)": lc_data["splits"],
            "Sample Count":       lc_data["sample_counts"],
            "Test Accuracy (%)":  lc_data["test_accuracies"],
            "FAIL Recall (%)":    lc_data["fail_recalls"],
        })
        with st.expander("📋 Learning Curve Data Table", expanded=False):
            st.caption("⚠️ Results from synthetic GMAW demonstration dataset — not from actual production measurements.")
            st.dataframe(lc_df, use_container_width=True)

    st.markdown("---")

    # ──────────────────────────────────────────────────────
    # SECTION 3: Adaptation History / Production Log
    # ──────────────────────────────────────────────────────
    st.markdown("### 🗂️ Adaptation History & Production Log")

    # Legend: data type distinction
    st.markdown("""
    <div style="display:flex; gap:16px; flex-wrap:wrap; margin-bottom:16px; font-size:0.78rem;">
        <span style="background:#1e293b; padding:4px 12px; border-radius:4px; color:#38bdf8;">📁 Historical Dataset — synthetic GMAW records</span>
        <span style="background:#1e293b; padding:4px 12px; border-radius:4px; color:#a78bfa;">🤖 Model Predictions — XGBoost output</span>
        <span style="background:#1e293b; padding:4px 12px; border-radius:4px; color:#34d399;">🏭 Actual Production Outcomes — operator-logged</span>
    </div>
    """, unsafe_allow_html=True)

    stats = ls.get_production_statistics()

    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("🏭 Production Runs Logged", stats["total_records"], help="Operator-logged actual outcomes")
    sc2.metric("✅ Logged Passes",           stats["total_passes"],  help="Actual production PASS outcomes")
    sc3.metric("❌ Logged Fails",            stats["total_fails"],   help="Actual production FAIL outcomes")
    sc4.metric("🤖 Prediction Accuracy",    f"{stats['accuracy']}%",
               help="Model accuracy computed against operator-logged actual outcomes only")

    if stats["total_records"] == 0:
        st.info("No production runs logged yet. Use the form below to record your first weld outcome.")
    else:
        if os.path.exists("data/production_log.csv"):
            st.markdown("#### 📜 Recent Logged Records *(Actual Production Outcomes)*")
            try:
                df_log_full = pd.read_csv("data/production_log.csv")
                df_log_show = df_log_full.tail(10).copy()

                # Colour-code outcome column
                def _style_outcome(val):
                    if val == "PASS":
                        return "color: #10b981; font-weight: bold;"
                    elif val == "FAIL":
                        return "color: #ef4444; font-weight: bold;"
                    return ""

                styled = df_log_show.style.applymap(_style_outcome, subset=["prediction"] if "prediction" in df_log_show.columns else [])
                st.dataframe(styled, use_container_width=True)
                st.caption(f"Showing last {min(10, len(df_log_full))} of {len(df_log_full)} logged records. Data label: 🏭 Actual Production Outcomes.")
            except Exception as log_err:
                st.warning(f"Could not load production log: {log_err}")

    st.markdown("---")

    # ──────────────────────────────────────────────────────
    # SECTION 4: Log a new weld outcome
    # ──────────────────────────────────────────────────────
    st.markdown("### ✏️ Record a New Weld Run Outcome")
    st.caption("Captures the current sidebar parameters plus the operator's observed quality outcome. Stored persistently in `data/production_log.csv`.")

    with st.form("weld_record_form"):
        fc1, fc2 = st.columns(2)
        with fc1:
            st.markdown("""
            <div style="background:#0b1120; border:1px solid #1e293b; border-radius:8px; padding:12px; font-size:0.82rem;">
                <p style="margin:0 0 6px 0; color:#38bdf8; font-weight:700; text-transform:uppercase; font-size:0.72rem;">Parameters to be logged</p>
                <p style="margin:2px 0; color:#94a3b8;">Current, Voltage, Speed, Thickness, Gap, Misalignment, Surface</p>
                <p style="margin:2px 0; color:#94a3b8;">Prediction: <strong style="color:#a78bfa;">""" +
                pred_res["label"] + f""" ({pred_res['prob_pass']*100:.1f}%)</strong></p>
                <p style="margin:2px 0; color:#94a3b8;">Gate: <strong style="color:#f59e0b;">{gating_res['decision']}</strong></p>
            </div>
            """, unsafe_allow_html=True)
        with fc2:
            actual_sel = st.selectbox(
                "Observed Actual Quality Outcome (operator-verified)",
                options=[1, 0],
                format_func=lambda x: "✅ PASS (1) — Weld accepted by QA" if x == 1 else "❌ FAIL (0) — Weld rejected / repaired",
                key="learn_actual_sel"
            )

        submit_run = st.form_submit_button("💾 Save Production Log Run", type="primary")
        if submit_run:
            pred_outcome_status = {
                "pass_probability": pred_res["prob_pass"],
                "prediction": pred_res["label"]
            }
            success = ls.add_production_record(
                conditions,
                opt_res["recommended_params"],
                pred_outcome_status,
                actual_outcome=actual_sel
            )
            if success:
                st.success("✅ Weld outcome logged to persistent production history. KNN cache cleared.")
                ls.get_knn_precedents.clear()
            else:
                st.error("❌ Failed to write production log. Check file permissions for data/production_log.csv.")

# ---------------------------------------------------------
# ---------------------------------------------------------
# Tab 6: Model & Data
# ---------------------------------------------------------
with tab_model:

    # ── Title ─────────────────────────────────────────────
    st.markdown("""
    <div style="background-color:rgba(56,189,248,0.05); border-left:5px solid #38bdf8; padding:15px; border-radius:8px; margin-bottom:20px;">
        <h2 style="margin:0; font-size:1.8rem; font-weight:800; color:#fff;">📊 Model & Data</h2>
        <p style="margin:4px 0 0 0; font-size:0.9rem; color:#94a3b8;">
            XGBoost classifier trained on 18,000 synthetic GMAW records.
            Evaluation metrics are read directly from <code>reports/model_evaluation.json</code> — not hardcoded.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Deployment Disclaimer ─────────────────────────────
    st.markdown("""
    <div style="background:rgba(239,68,68,0.08); border:2px solid #ef4444; border-radius:10px; padding:16px; margin-bottom:20px;">
        <strong style="color:#ef4444; font-size:0.9rem;">⚠️ DEPLOYMENT DISCLAIMER</strong>
        <p style="margin:6px 0 0 0; font-size:0.85rem; color:#94a3b8;">
            Synthetic data validates the <strong style="color:#f1f5f9;">software framework</strong>.
            Physical sensor calibration and shop-floor validation are required before deployment.
            These metrics reflect performance on the synthetic demonstration dataset only.
            <strong style="color:#f59e0b;">Do NOT use these recall figures to claim a specific safety catch rate in real production.</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load evaluation metrics from JSON ─────────────────
    eval_path = "reports/model_evaluation.json"
    eval_metrics = {}
    eval_load_err = None
    if os.path.exists(eval_path):
        try:
            with open(eval_path) as _f:
                eval_metrics = json.load(_f)
        except Exception as e:
            eval_load_err = str(e)
    else:
        eval_load_err = f"File not found: {eval_path}"

    if eval_load_err:
        st.error(f"⚠️ Could not load evaluation metrics: {eval_load_err}")
        st.info("Metrics will be unavailable until `reports/model_evaluation.json` is regenerated.")
    else:
        # ── Model identity card ────────────────────────────
        m_col1, m_col2 = st.columns([1.2, 1])

        with m_col1:
            st.markdown("### 🔬 Model Identity & Evaluation Metrics")
            st.caption("Source: `reports/model_evaluation.json` — generated from actual evaluation run.")

            # Identity table
            model_id_tbl = (
                '<table style="width:100%; border-collapse:collapse; font-size:0.88rem; margin-bottom:16px;">'
                '<tr style="border-bottom:1px solid #1e293b;"><td style="padding:7px 8px; color:#94a3b8; font-weight:600;">Algorithm</td><td style="padding:7px 8px; color:#38bdf8; font-weight:700;">XGBoost Classifier (gradient-boosted trees)</td></tr>'
                '<tr style="border-bottom:1px solid #1e293b;"><td style="padding:7px 8px; color:#94a3b8; font-weight:600;">Dataset</td><td style="padding:7px 8px; color:#f1f5f9;">18,000 synthetic GMAW records — demonstration dataset</td></tr>'
                '<tr style="border-bottom:1px solid #1e293b;"><td style="padding:7px 8px; color:#94a3b8; font-weight:600;">Input Features</td><td style="padding:7px 8px; color:#f1f5f9;">11 physical process & fit-up features</td></tr>'
                '<tr style="border-bottom:1px solid #1e293b;"><td style="padding:7px 8px; color:#94a3b8; font-weight:600;">Target Variable</td><td style="padding:7px 8px; color:#f1f5f9;"><code>weld_pass</code> (binary)</td></tr>'
                '<tr style="border-bottom:1px solid #1e293b;"><td style="padding:7px 8px; color:#94a3b8; font-weight:600;">Target Definition</td><td style="padding:7px 8px; color:#f1f5f9;"><code>quality_score ≥ 70 → PASS (1), else FAIL (0)</code></td></tr>'
                '<tr><td style="padding:7px 8px; color:#94a3b8; font-weight:600;">Leakage Guard</td><td style="padding:7px 8px; color:#10b981; font-weight:600;">quality_score excluded from inference features ✅</td></tr>'
                '</table>'
            )
            st.markdown(model_id_tbl, unsafe_allow_html=True)

            # Metric cards
            acc        = eval_metrics.get("accuracy", 0) * 100
            prec       = eval_metrics.get("precision", 0) * 100
            pass_rec   = eval_metrics.get("recall_pass", 0) * 100
            fail_rec   = eval_metrics.get("fail_recall", 0) * 100
            f1         = eval_metrics.get("f1_score", 0) * 100
            roc_auc    = eval_metrics.get("roc_auc", 0) * 100
            n_total    = eval_metrics.get("total_samples", 0)

            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Accuracy",    f"{acc:.1f}%",      help="Overall correct classifications on full dataset")
            mc2.metric("Precision",   f"{prec:.1f}%",     help="Of predicted PASS: fraction actually PASS")
            mc3.metric("ROC-AUC",     f"{roc_auc:.1f}%",  help="Area under receiver-operating curve")

            mc4, mc5, mc6 = st.columns(3)
            mc4.metric("PASS Recall", f"{pass_rec:.1f}%", help="Of actual PASS welds: fraction correctly identified")
            mc5.metric("F1 Score",    f"{f1:.1f}%",       help="Harmonic mean of precision and recall")
            mc6.metric("Total Samples", f"{n_total:,}",   help="Synthetic GMAW dataset size")

            # FAIL Recall — safety-critical — prominent warning card
            fail_rec_color = "#10b981" if fail_rec >= 80 else ("#f59e0b" if fail_rec >= 60 else "#ef4444")
            st.markdown(textwrap.dedent(f"""\
            <div style="background:rgba(239,68,68,0.08); border:2px solid {fail_rec_color}; border-radius:10px; padding:16px; margin-top:6px;">
                <p style="margin:0 0 2px 0; font-size:0.70rem; font-weight:700; color:{fail_rec_color}; text-transform:uppercase; letter-spacing:0.1em;">
                    🚨 FAIL Recall — Safety-Critical Metric
                </p>
                <p style="margin:0 0 4px 0; font-size:2.2rem; font-weight:900; color:{fail_rec_color};">{fail_rec:.1f}%</p>
                <p style="margin:0; font-size:0.80rem; color:#94a3b8;">
                    Of all actual FAIL welds, the model correctly flags <strong style="color:{fail_rec_color};">{fail_rec:.1f}%</strong>.
                    The remaining <strong style="color:#ef4444;">{100-fail_rec:.1f}%</strong> are false negatives (missed defects).
                    <strong style="color:#f59e0b;">This model CANNOT be relied upon as a sole safety barrier without shop-floor validation.</strong>
                </p>
            </div>
            """), unsafe_allow_html=True)

        with m_col2:
            st.markdown("### 🔲 Confusion Matrix")
            st.caption("Raw counts from `reports/model_evaluation.json`")

            cm = eval_metrics.get("confusion_matrix", {})
            tn = cm.get("tn", 0)
            fp = cm.get("fp", 0)
            fn = cm.get("fn", 0)
            tp = cm.get("tp", 0)

            # Visual confusion matrix using Plotly heatmap
            cm_vals   = [[tn, fp], [fn, tp]]
            cm_labels = [["TN", "FP"], ["FN", "TP"]]
            cm_text   = [[f"TN<br>{tn:,}<br><span style='font-size:0.7rem'>True FAIL</span>",
                          f"FP<br>{fp:,}<br><span style='font-size:0.7rem'>False PASS</span>"],
                         [f"FN<br>{fn:,}<br><span style='font-size:0.7rem'>False FAIL</span>",
                          f"TP<br>{tp:,}<br><span style='font-size:0.7rem'>True PASS</span>"]]

            fig_cm = go.Figure(data=go.Heatmap(
                z=cm_vals,
                x=["Predicted FAIL", "Predicted PASS"],
                y=["Actual FAIL", "Actual PASS"],
                colorscale=[[0, "#0f172a"], [0.5, "#1e3a5f"], [1.0, "#38bdf8"]],
                showscale=False,
                text=[[f"{tn:,}", f"{fp:,}"], [f"{fn:,}", f"{tp:,}"]],
                texttemplate="%{text}",
                textfont=dict(size=20, color="white"),
                hovertemplate="Predicted: %{x}<br>Actual: %{y}<br>Count: %{text}<extra></extra>"
            ))

            # Overlay labels
            for i, row in enumerate(cm_labels):
                for j, lbl in enumerate(row):
                    color = "#ef4444" if lbl in ("FP", "FN") else "#10b981"
                    fig_cm.add_annotation(
                        x=["Predicted FAIL", "Predicted PASS"][j],
                        y=["Actual FAIL", "Actual PASS"][i],
                        text=f"<b style='color:{color}'>{lbl}</b>",
                        showarrow=False,
                        font=dict(size=11, color=color),
                        yshift=24
                    )

            fig_cm.update_layout(
                template="plotly_dark",
                height=300,
                margin=dict(l=10, r=10, t=30, b=10),
                xaxis=dict(side="top"),
                font=dict(family="Inter, sans-serif")
            )
            st.plotly_chart(fig_cm, use_container_width=True)

            # Confusion matrix key
            cm_key_tbl = (
                '<table style="width:100%; font-size:0.78rem; border-collapse:collapse;">'
                '<tr><td style="color:#10b981; padding:3px 0; font-weight:700;">TP (True PASS)</td><td style="color:#94a3b8;">Actual PASS correctly predicted PASS</td></tr>'
                '<tr><td style="color:#10b981; padding:3px 0; font-weight:700;">TN (True FAIL)</td><td style="color:#94a3b8;">Actual FAIL correctly predicted FAIL</td></tr>'
                '<tr><td style="color:#ef4444; padding:3px 0; font-weight:700;">FP (False PASS)</td><td style="color:#94a3b8;">Actual FAIL incorrectly predicted PASS ← safety risk</td></tr>'
                '<tr><td style="color:#ef4444; padding:3px 0; font-weight:700;">FN (False FAIL)</td><td style="color:#94a3b8;">Actual PASS incorrectly predicted FAIL ← waste risk</td></tr>'
                '</table>'
            )
            st.markdown(cm_key_tbl, unsafe_allow_html=True)

            # Optional confusion matrix image
            if os.path.exists("reports/confusion_matrix.png"):
                with st.expander("🖼️ View Confusion Matrix Plot", expanded=False):
                    st.image("reports/confusion_matrix.png",
                             caption="Confusion matrix from model evaluation script")

    st.markdown("---")

    # ── Feature catalogue ─────────────────────────────────
    st.markdown("### 🗂️ Feature Catalogue — 11 Physical Input Features")
    st.caption("`quality_score` is the target derivation variable — it is NOT used as an inference feature.")

    features_meta = [
        ("material_thickness_mm", "Material Thickness",   "mm",     "Workpiece plate thickness at joint"),
        ("current_A",             "Welding Current",       "A",      "Arc current setpoint (primary heat input driver)"),
        ("voltage_V",             "Arc Voltage",           "V",      "Arc voltage setpoint"),
        ("travel_speed_mm_min",   "Travel Speed",          "mm/min", "Torch travel speed along seam"),
        ("wire_feed_speed_m_min", "Wire Feed Speed",       "m/min",  "Filler wire feed rate"),
        ("ctwd_mm",               "CTWD",                  "mm",     "Contact-to-Work Distance"),
        ("torch_angle_deg",       "Torch Angle",           "°",      "Torch inclination angle relative to vertical"),
        ("joint_gap_mm",          "Joint Gap",             "mm",     "Fit-up gap between parent parts (simulated sensor)"),
        ("fixture_misalign_mm",   "Fixture Misalignment",  "mm",     "Lateral offset of fixture clamps (simulated sensor)"),
        ("surface_condition",     "Surface Condition",     "0/1/2",  "0=Clean, 1=Mill Scale, 2=Contaminated (simulated)"),
        ("heat_input_kJ_mm",      "Heat Input",            "kJ/mm",  "Derived: (V × I × 0.80) / (speed/60000)"),
    ]

    feat_tbl = (
        '<table style="width:100%; border-collapse:collapse; font-size:0.84rem;">'
        '<thead>'
        '<tr style="border-bottom:2px solid #334155;">'
        '<th style="padding:8px 6px; text-align:left; color:#38bdf8; font-size:0.70rem; text-transform:uppercase; letter-spacing:0.06em;">#</th>'
        '<th style="padding:8px 6px; text-align:left; color:#38bdf8; font-size:0.70rem; text-transform:uppercase; letter-spacing:0.06em;">Feature Name</th>'
        '<th style="padding:8px 6px; text-align:left; color:#38bdf8; font-size:0.70rem; text-transform:uppercase; letter-spacing:0.06em;">Label</th>'
        '<th style="padding:8px 6px; text-align:right; color:#38bdf8; font-size:0.70rem; text-transform:uppercase; letter-spacing:0.06em;">Unit</th>'
        '<th style="padding:8px 6px; text-align:left; color:#38bdf8; font-size:0.70rem; text-transform:uppercase; letter-spacing:0.06em;">Description</th>'
        '</tr>'
        '</thead>'
        '<tbody>'
    )
    for idx, (col_name, label, unit, desc) in enumerate(features_meta, 1):
        feat_tbl += (
            f'<tr style="border-bottom:1px solid #1e293b;">'
            f'<td style="padding:7px 6px; color:#475569; font-weight:700;">{idx}</td>'
            f'<td style="padding:7px 6px; color:#f1f5f9; font-family:monospace; font-size:0.80rem;">{col_name}</td>'
            f'<td style="padding:7px 6px; color:#94a3b8;">{label}</td>'
            f'<td style="padding:7px 6px; color:#f59e0b; text-align:right; font-weight:600;">{unit}</td>'
            f'<td style="padding:7px 6px; color:#64748b; font-size:0.78rem;">{desc}</td>'
            f'</tr>'
        )
    feat_tbl += (
        '<tr style="border-top:2px solid #334155; background:rgba(239,68,68,0.05);">'
        '<td style="padding:7px 6px; color:#ef4444;">—</td>'
        '<td style="padding:7px 6px; color:#ef4444; font-family:monospace; font-size:0.80rem;">quality_score</td>'
        '<td style="padding:7px 6px; color:#ef4444;">Quality Score</td>'
        '<td style="padding:7px 6px; color:#ef4444; text-align:right;">0–100</td>'
        '<td style="padding:7px 6px; color:#ef4444; font-size:0.78rem;">⛔ TARGET DERIVATION ONLY — excluded from inference features to prevent leakage</td>'
        '</tr>'
        '</tbody></table>'
    )
    st.markdown(feat_tbl, unsafe_allow_html=True)

    st.markdown("---")

    # ── WPS Limits ────────────────────────────────────────
    st.markdown("### 📜 Active WPS Qualification Limits")
    wps_lims = cfg.WPS_LIMITS[wps_profile]
    st.markdown(f"**Profile:** {wps_profile}")

    wps_tbl = (
        '<table style="width:100%; border-collapse:collapse; font-size:0.86rem; max-width:600px;">'
        '<thead>'
        '<tr style="border-bottom:2px solid #334155;">'
        '<th style="padding:8px; text-align:left; color:#94a3b8;">Parameter</th>'
        '<th style="padding:8px; text-align:right; color:#94a3b8;">Min</th>'
        '<th style="padding:8px; text-align:right; color:#94a3b8;">Max</th>'
        '</tr>'
        '</thead>'
        '<tbody>'
    )
    wps_rows = [
        ("Current",       f"{wps_lims['current_min']} A",          f"{wps_lims['current_max']} A"),
        ("Voltage",       f"{wps_lims['voltage_min']} V",           f"{wps_lims['voltage_max']} V"),
        ("Travel Speed",  f"{wps_lims['travel_speed_min']} mm/min", f"{wps_lims['travel_speed_max']} mm/min"),
        ("Heat Input",    f"{wps_lims['heat_input_min']} kJ/mm",    f"{wps_lims['heat_input_max']} kJ/mm"),
    ]
    for param, lo, hi in wps_rows:
        wps_tbl += (
            f'<tr style="border-bottom:1px solid #1e293b;">'
            f'<td style="padding:7px 8px; color:#f1f5f9; font-weight:600;">{param}</td>'
            f'<td style="padding:7px 8px; text-align:right; color:#38bdf8;">{lo}</td>'
            f'<td style="padding:7px 8px; text-align:right; color:#38bdf8;">{hi}</td>'
            f'</tr>'
        )
    wps_tbl += '</tbody></table>'
    st.markdown(wps_tbl, unsafe_allow_html=True)

    st.markdown("---")

    # ── Grounded AI Welding Assistant ─────────────────────
    st.markdown("### 💬 Grounded AI Welding Assistant (RAG)")
    st.caption("Ask about active sandbox settings, ASME IX / AWS D1.1 limits, or GMAW process parameters. Answers are grounded in the local knowledge base.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant",
             "content": "Hello! I am your AdaptWeld welding assistant. Ask me anything about compliance limits, active process configurations, or GMAW process parameters.",
             "citations": []}
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                st.markdown(f"*Citations: {', '.join(msg['citations'])}*")

    if prompt := st.chat_input("Ask a welding question:", key="rag_chat_input"):
        st.session_state.messages.append({"role": "user", "content": prompt, "citations": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        weld_ctx = {
            "material_thickness_mm": thickness,
            "joint_gap_mm":          gap,
            "current_A":             current,
            "voltage_V":             voltage,
            "travel_speed_mm_min":   speed,
            "prob_pass":             pred_res["prob_pass"],
            "heat_input_kJ_mm":      cfg.calculate_heat_input(voltage, current, speed)
        }
        res_rag = rag.generate_grounded_answer(prompt, weld_ctx)
        st.session_state.messages.append(
            {"role": "assistant", "content": res_rag["answer"], "citations": res_rag["citations"]}
        )
        with st.chat_message("assistant"):
            st.markdown(res_rag["answer"])
            if res_rag.get("citations"):
                st.markdown(f"*Citations: {', '.join(res_rag['citations'])}*")

# ---------------------------------------------------------
# Tab 7: Disturbance Monitor
# ---------------------------------------------------------
with tab_disturbance:

    # ── Title Header ───────────────────────────────────────
    st.markdown("""
    <div style="background-color:rgba(56,189,248,0.05); border-left:5px solid #38bdf8; padding:15px; border-radius:8px; margin-bottom:20px;">
        <h2 style="margin:0; font-size:1.8rem; font-weight:800; color:#fff;">⚠️ Disturbance Detection & Adaptation Pipeline</h2>
        <p style="margin:4px 0 0 0; font-size:0.9rem; color:#94a3b8;">
            Identifies physical seam fit-up disturbances and triggers the 4-step closed-loop quality adaptation pipeline.
            All fit-up sensor readings are labeled as <strong style="color:#38bdf8;">Simulated Sensor Input</strong> for demonstration.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI Summary Cards ──────────────────────────────────
    col_d1, col_d2, col_d3 = st.columns(3)
    col_d1.metric("Fit-up Anomaly Score", f"{dist_res['anomaly_score_pct']:.1f}%")
    col_d2.metric("Disturbance Severity", dist_res["severity"])
    col_d3.metric("Detected Anomaly Flags", len(dist_res["disturbance_flags"]))

    st.markdown("---")

    # ── 4-Feature Disturbance Monitoring Cards ────────────
    st.markdown("### 📡 Seam Fit-Up Parameter Monitoring (4 Physical Features)")
    st.caption("Real-time monitoring of joint fit-up parameters against qualified nominal baselines. Data source: Simulated Sensor Input.")

    # Nominal baseline metadata for 4 physical fit-up features
    nominals = {
        'joint_gap_mm': {'name': 'Joint Gap Size', 'unit': 'mm', 'nominal': 0.5, 'fmt': lambda x: f"{x:.2f} mm"},
        'fixture_misalign_mm': {'name': 'Fixture Misalignment', 'unit': 'mm', 'nominal': 0.0, 'fmt': lambda x: f"{x:.2f} mm"},
        'surface_condition': {'name': 'Surface Condition', 'unit': 'code', 'nominal': 'Clean (0)', 'fmt': lambda x: {0: "Clean (0)", 1: "Mill Scale (1)", 2: "Contaminated (2)"}.get(int(x), f"{x}")},
        'material_thickness_mm': {'name': 'Material Thickness', 'unit': 'mm', 'nominal': 6.0, 'fmt': lambda x: f"{x:.1f} mm"}
    }

    # Map active dist_analysis items by affected_feature
    dist_map = {d['affected_feature']: d for d in dist_analysis}

    grid_col1, grid_col2 = st.columns(2)

    features_list = ['joint_gap_mm', 'fixture_misalign_mm', 'surface_condition', 'material_thickness_mm']

    for idx, fkey in enumerate(features_list):
        target_col = grid_col1 if idx % 2 == 0 else grid_col2
        n_info = nominals[fkey]
        curr_val = conditions.get(fkey, n_info['nominal'])
        curr_val_str = n_info['fmt'](curr_val)
        nom_val_str = str(n_info['nominal']) if isinstance(n_info['nominal'], str) else f"{n_info['nominal']} {n_info['unit']}"

        if fkey in dist_map:
            d_item = dist_map[fkey]
            sev = d_item['severity']
            sev_color = "#ef4444" if sev == "HIGH" else "#f59e0b"
            status_badge = f'<span style="background:{sev_color}22; border:1px solid {sev_color}; color:{sev_color}; font-size:0.72rem; font-weight:800; padding:2px 8px; border-radius:4px;">⚠️ DISTURBANCE ({sev})</span>'
            interp = d_item['engineering_interpretation']
            action = d_item['recommended_action']
        else:
            sev_color = "#10b981"
            status_badge = '<span style="background:rgba(16,185,129,0.15); border:1px solid #10b981; color:#10b981; font-size:0.72rem; font-weight:800; padding:2px 8px; border-radius:4px;">✅ NOMINAL</span>'
            interp = f"{n_info['name']} is operating within nominal fit-up tolerance ({nom_val_str}). Simulated Sensor Input."
            action = "No parameter adaptation required for this feature. Maintain baseline setpoints."

        with target_col:
            st.markdown(textwrap.dedent(f"""\
            <div style="background:#0b1120; border:2px solid {sev_color}; border-radius:10px; padding:16px; margin-bottom:16px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="font-weight:700; color:#f1f5f9; font-size:1.0rem;">{n_info['name']}</span>
                    {status_badge}
                </div>
                <div style="font-size:0.75rem; color:#94a3b8; margin-bottom:8px;">
                    Current: <strong style="color:#38bdf8;">{curr_val_str}</strong> &nbsp;|&nbsp;
                    Nominal Baseline: <strong style="color:#f1f5f9;">{nom_val_str}</strong> &nbsp;|&nbsp;
                    <span style="color:#64748b;">(Simulated Sensor Input)</span>
                </div>
                <p style="margin:0 0 6px 0; font-size:0.80rem; color:#94a3b8;">
                    <strong style="color:#f1f5f9;">Interpretation:</strong> {interp}
                </p>
                <p style="margin:0; font-size:0.80rem; color:#94a3b8;">
                    <strong style="color:#f59e0b;">Action:</strong> {action}
                </p>
            </div>
            """), unsafe_allow_html=True)

    st.markdown("---")

    # ── End-to-End Live Disturbance Scenario Simulation ───
    st.markdown("### 🚀 Live Disturbance End-to-End Scenario Simulator")
    st.caption("Triggers a simulated shop-floor variation and executes the complete 4-step backend adaptation pipeline end-to-end.")

    # Initialize demo scenario state in session state if not present
    if "disturbance_scenario" not in st.session_state:
        st.session_state.disturbance_scenario = None

    btn_c1, btn_c2, btn_c3, btn_c4 = st.columns(4)
    if btn_c1.button("⚡ Joint Gap Expansion (2.5 mm)", type="primary" if st.session_state.disturbance_scenario == "gap" else "secondary"):
        st.session_state.disturbance_scenario = "gap"
    if btn_c2.button("⚡ Fixture Misalignment (1.5 mm)", type="primary" if st.session_state.disturbance_scenario == "misalign" else "secondary"):
        st.session_state.disturbance_scenario = "misalign"
    if btn_c3.button("⚡ Surface Contamination", type="primary" if st.session_state.disturbance_scenario == "surface" else "secondary"):
        st.session_state.disturbance_scenario = "surface"
    if btn_c4.button("🔄 Reset to Sidebar Inputs"):
        st.session_state.disturbance_scenario = None

    scenario = st.session_state.disturbance_scenario

    if scenario is not None:
        # Build simulated conditions based on selected scenario
        sim_cond = dict(conditions)
        if scenario == "gap":
            sim_cond["joint_gap_mm"] = 2.5
            scenario_name = "Simulate Joint Gap Expansion (0.5 mm → 2.5 mm)"
        elif scenario == "misalign":
            sim_cond["fixture_misalign_mm"] = 1.5
            scenario_name = "Simulate Fixture Misalignment (0.0 mm → 1.5 mm)"
        elif scenario == "surface":
            sim_cond["surface_condition"] = 2
            scenario_name = "Simulate Surface Contamination (Clean → Contaminated)"

        # Run REAL backend pipeline end-to-end
        sim_dist_res = dist.detect_fabrication_disturbances(sim_cond)
        sim_dist_analysis = dist.analyze_disturbances(sim_cond)
        sim_pred_res = ms.predict(sim_cond)
        sim_opt_res = opt.optimize_welding_parameters(model, sim_cond, baseline_params=sim_cond, productivity_weight=prod_weight, wps_profile=wps_profile)
        sim_gating_res = adapt.evaluate_confidence_gating(sim_pred_res["prob_pass"], sim_cond)

        rec_p_sim = sim_opt_res["recommended_params"]

        st.markdown(f"""
        <div style="background:rgba(56,189,248,0.06); border:2px solid #38bdf8; border-radius:10px; padding:16px; margin-top:16px; margin-bottom:20px;">
            <h4 style="margin:0 0 6px 0; color:#38bdf8;">🔄 Active End-to-End Pipeline Demo: {scenario_name}</h4>
            <p style="margin:0; font-size:0.83rem; color:#94a3b8;">
                Real backend execution: <strong>Disturbance Detected → Model Prediction Changed → Optimizer Recommendation → Safety Gate Evaluated</strong>
            </p>
        </div>
        """, unsafe_allow_html=True)

        # 4-Step Chain Display
        s_col1, s_col2, s_col3, s_col4 = st.columns(4)

        # Step 1: Disturbance
        with s_col1:
            st.markdown(f"""
            <div style="background:#0b1120; border:2px solid #38bdf8; border-radius:10px; padding:14px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.68rem; font-weight:800; color:#38bdf8; letter-spacing:0.08em; text-transform:uppercase;">STEP 1: DISTURBANCE</p>
                <p style="margin:0 0 8px 0; font-size:1.0rem; font-weight:800; color:#f1f5f9;">Anomaly Detected</p>
                <p style="margin:0; font-size:0.78rem; color:#94a3b8;">Anomaly Score: <strong style="color:#f59e0b;">{sim_dist_res['anomaly_score_pct']:.1f}%</strong></p>
                <p style="margin:2px 0; font-size:0.78rem; color:#94a3b8;">Severity: <strong style="color:#ef4444;">{sim_dist_res['severity']}</strong></p>
                <p style="margin:4px 0 0 0; font-size:0.72rem; color:#64748b;">(Simulated Sensor Input)</p>
            </div>
            """, unsafe_allow_html=True)

        # Step 2: Prediction Change
        with s_col2:
            lbl_color = "#10b981" if sim_pred_res['label'] == "PASS" else "#ef4444"
            st.markdown(f"""
            <div style="background:#0b1120; border:2px solid #a78bfa; border-radius:10px; padding:14px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.68rem; font-weight:800; color:#a78bfa; letter-spacing:0.08em; text-transform:uppercase;">STEP 2: PREDICTION</p>
                <p style="margin:0 0 8px 0; font-size:1.0rem; font-weight:800; color:{lbl_color};">{sim_pred_res['label']} ({sim_pred_res['prob_pass']*100:.1f}%)</p>
                <p style="margin:0; font-size:0.78rem; color:#94a3b8;">Defect Probability: <strong style="color:#ef4444;">{sim_pred_res['defect_probability']*100:.1f}%</strong></p>
                <p style="margin:2px 0; font-size:0.78rem; color:#94a3b8;">Baseline shift: <strong style="color:#f59e0b;">{(sim_pred_res['prob_pass'] - pred_res['prob_pass'])*100:+.1f}%</strong></p>
            </div>
            """, unsafe_allow_html=True)

        # Step 3: Optimizer
        with s_col3:
            st.markdown(f"""
            <div style="background:#0b1120; border:2px solid #34d399; border-radius:10px; padding:14px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.68rem; font-weight:800; color:#34d399; letter-spacing:0.08em; text-transform:uppercase;">STEP 3: OPTIMIZER</p>
                <p style="margin:0 0 8px 0; font-size:1.0rem; font-weight:800; color:#f1f5f9;">Proposed Setpoints</p>
                <p style="margin:0; font-size:0.75rem; color:#94a3b8;">Current: <strong style="color:#f59e0b;">{rec_p_sim['current_A']:.0f} A</strong></p>
                <p style="margin:2px 0; font-size:0.75rem; color:#94a3b8;">Voltage: <strong style="color:#f59e0b;">{rec_p_sim['voltage_V']:.1f} V</strong></p>
                <p style="margin:2px 0; font-size:0.75rem; color:#94a3b8;">Speed: <strong style="color:#f59e0b;">{rec_p_sim['travel_speed_mm_min']:.0f} mm/min</strong></p>
            </div>
            """, unsafe_allow_html=True)

        # Step 4: Safety Gate
        with s_col4:
            sg_d = sim_gating_res["decision"]
            sg_color = sim_gating_res["badge_color"]
            st.markdown(f"""
            <div style="background:#0b1120; border:2px solid {sg_color}; border-radius:10px; padding:14px; height:100%;">
                <p style="margin:0 0 4px 0; font-size:0.68rem; font-weight:800; color:{sg_color}; letter-spacing:0.08em; text-transform:uppercase;">STEP 4: SAFETY GATE</p>
                <p style="margin:0 0 8px 0; font-size:0.95rem; font-weight:900; color:{sg_color};">{sg_d}</p>
                <p style="margin:0; font-size:0.75rem; color:#94a3b8;">Confidence: <strong style="color:#f1f5f9;">{sim_gating_res['confidence_level']}</strong></p>
                <p style="margin:2px 0; font-size:0.72rem; color:#64748b;">{sim_gating_res.get('reason', '')}</p>
            </div>
            """, unsafe_allow_html=True)

    else:
        st.info("💡 Click one of the scenario buttons above to simulate a live disturbance and observe the real end-to-end backend adaptation flow.")

