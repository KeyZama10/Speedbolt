"""
core/features.py
Feature Validation, Physical Parameter Checks & QA Traceability Report Generator.
"""

import json
import datetime
import pandas as pd
import numpy as np
from core.config import FEATURE_ORDER, calculate_heat_input


def validate_physical_ranges(conditions: dict) -> list:
    """
    Validates physical parameters against realistic domain boundaries.
    """
    warnings = []
    
    speed = float(conditions.get('travel_speed_mm_min', 350.0))
    current = float(conditions.get('current_A', 180.0))
    voltage = float(conditions.get('voltage_V', 22.0))
    
    if speed <= 0:
        warnings.append("Travel speed must be greater than zero (> 0 mm/min).")
    if current < 40 or current > 400:
        warnings.append(f"Current ({current:.0f} A) is outside expected welding range [40 - 400 A].")
    if voltage < 10 or voltage > 40:
        warnings.append(f"Voltage ({voltage:.1f} V) is outside expected arc voltage range [10 - 40 V].")
        
    return warnings


def format_feature_dataframe(conditions: dict) -> pd.DataFrame:
    """
    Formated 11-feature DataFrame strictly following FEATURE_ORDER.
    Calculates heat_input_kJ_mm and strips quality_score if present.
    """
    d = dict(conditions)
    if 'quality_score' in d:
        del d['quality_score']
        
    surf = d.get('surface_condition', 0)
    if isinstance(surf, str):
        if "Clean" in surf:
            d['surface_condition'] = 0
        elif "Mill" in surf:
            d['surface_condition'] = 1
        elif "Contam" in surf:
            d['surface_condition'] = 2
        else:
            d['surface_condition'] = 0
            
    v = float(d.get('voltage_V', 22.0))
    i = float(d.get('current_A', 180.0))
    s = float(d.get('travel_speed_mm_min', 380.0))
    d['heat_input_kJ_mm'] = calculate_heat_input(v, i, s)
    
    df = pd.DataFrame([d])
    for col in FEATURE_ORDER:
        if col not in df.columns:
            df[col] = 0.0
            
    return df[FEATURE_ORDER]


def validate_and_prepare_features(conditions: dict) -> pd.DataFrame:
    """
    Alias for format_feature_dataframe ensuring backward compatibility with model_service.py.
    """
    return format_feature_dataframe(conditions)


def generate_weld_qa_record_csv(conditions: dict, pred_outcome: dict, opt_outcome: dict, gating_outcome: dict, shap_sentences: list, wps_profile: str = "Structural Steel (AWS D1.1 / ASME IX)", precedents: list = None) -> str:
    """
    Generates a clean downloadable CSV string for QA Traceability (Inputs, Heat Input, Prediction, WPS, Gating, SHAP).
    """
    rec_p = opt_outcome.get('recommended_params', opt_outcome.get('recommended_parameters', {}))
    
    precedents_str = ""
    if precedents:
        precedents_str = "|".join([f"{p.get('job_id','JOB')}(Sim:{p.get('similarity_pct',0)}%,{p.get('outcome','PASS')})" for p in precedents])
        
    row_data = {
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "WPS_Profile": wps_profile,
        "Material_Thickness_mm": conditions.get('material_thickness_mm', 6.0),
        "Joint_Gap_mm": conditions.get('joint_gap_mm', 0.5),
        "Fixture_Misalign_mm": conditions.get('fixture_misalign_mm', 0.0),
        "Surface_Condition": conditions.get('surface_condition', 0),
        "Current_A": conditions.get('current_A', 180.0),
        "Voltage_V": conditions.get('voltage_V', 22.0),
        "Travel_Speed_mm_min": conditions.get('travel_speed_mm_min', 380.0),
        "Wire_Feed_Speed_m_min": conditions.get('wire_feed_speed_m_min', 7.2),
        "CTWD_mm": conditions.get('ctwd_mm', 15.0),
        "Torch_Angle_deg": conditions.get('torch_angle_deg', 0.0),
        "Arc_Heat_Input_kJ_mm": calculate_heat_input(conditions.get('voltage_V', 22.0), conditions.get('current_A', 180.0), conditions.get('travel_speed_mm_min', 380.0)),
        "Prediction_Outcome": pred_outcome.get('label', pred_outcome.get('prediction', 'PASS')),
        "Pass_Probability_Pct": round(pred_outcome.get('prob_pass', pred_outcome.get('pass_probability', 0.95)) * 100.0, 2),
        "Defect_Probability_Pct": round(pred_outcome.get('prob_fail', pred_outcome.get('defect_probability', 0.05)) * 100.0, 2),
        "Confidence_Level": gating_outcome.get('confidence_level', gating_outcome.get('level', 'HIGH')),
        "Safety_Gate_Decision": gating_outcome.get('decision', gating_outcome.get('routing', 'AUTO-APPLY')),
        "Adaptation_Status": gating_outcome.get('routing', 'AUTO-APPLY'),
        "Recommended_Current_A": rec_p.get('current_A', 180.0),
        "Recommended_Voltage_V": rec_p.get('voltage_V', 22.0),
        "Recommended_Speed_mm_min": rec_p.get('travel_speed_mm_min', 380.0),
        "WPS_Compliance": "COMPLIANT" if opt_outcome.get('wps_check', opt_outcome.get('constraint_checks', {})).get('is_compliant', True) else "NON-COMPLIANT",
        "Probability_Boundary_Distance": round(gating_outcome.get('prob_distance', 0.48), 3),
        "Novelty_Status": "NOVEL" if gating_outcome.get('is_novel', gating_outcome.get('novel_input', False)) else "IN-DISTRIBUTION",
        "SHAP_Top_Factor_1": shap_sentences[0] if len(shap_sentences) > 0 else "",
        "SHAP_Top_Factor_2": shap_sentences[1] if len(shap_sentences) > 1 else "",
        "SHAP_Top_Factor_3": shap_sentences[2] if len(shap_sentences) > 2 else "",
        "Historical_Precedents": precedents_str
    }
    
    df = pd.DataFrame([row_data])
    return df.to_csv(index=False)


def generate_weld_qa_record_text(conditions: dict, pred_outcome: dict, opt_outcome: dict, gating_outcome: dict, shap_sentences: list, wps_profile: str = "Structural Steel (AWS D1.1 / ASME IX)", precedents: list = None) -> str:
    """
    Generates a formatted text QA Inspection & Traceability Report.
    """
    rec_p = opt_outcome.get('recommended_params', opt_outcome.get('recommended_parameters', {}))
    hi = calculate_heat_input(conditions.get('voltage_V', 22.0), conditions.get('current_A', 180.0), conditions.get('travel_speed_mm_min', 380.0))
    
    report = f"""================================================================================
                    ADAPTWELD QA TRACEABILITY INSPECTION REPORT
================================================================================
Timestamp: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Active WPS Profile: {wps_profile}

--------------------------------------------------------------------------------
1. OBSERVED FIT-UP & PROCESS INPUTS
--------------------------------------------------------------------------------
• Material Thickness : {conditions.get('material_thickness_mm', 6.0)} mm
• Joint Gap Size     : {conditions.get('joint_gap_mm', 0.5)} mm
• Fixture Misalign   : {conditions.get('fixture_misalign_mm', 0.0)} mm
• Surface Condition  : {conditions.get('surface_condition', 0)} (0=Clean, 1=Mill Scale, 2=Contaminated)
• Welding Current    : {conditions.get('current_A', 180.0)} A
• Arc Voltage        : {conditions.get('voltage_V', 22.0)} V
• Travel Speed       : {conditions.get('travel_speed_mm_min', 380.0)} mm/min
• Wire Feed Speed    : {conditions.get('wire_feed_speed_m_min', 7.2)} m/min
• Arc Heat Input     : {hi:.3f} kJ/mm (Efficiency η = 0.80)

--------------------------------------------------------------------------------
2. ML PREDICTION & QUALITY OUTCOME
--------------------------------------------------------------------------------
• Quality Label      : {pred_outcome.get('label', pred_outcome.get('prediction', 'PASS'))}
• Pass Probability   : {pred_outcome.get('prob_pass', pred_outcome.get('pass_probability', 0.95))*100:.2f}%
• Defect Risk        : {pred_outcome.get('prob_fail', pred_outcome.get('defect_probability', 0.05))*100:.2f}%

--------------------------------------------------------------------------------
3. RECOMMENDED ADAPTED SETPOINTS (SURROGATE OPTIMIZER)
--------------------------------------------------------------------------------
• Adapted Current    : {rec_p.get('current_A', 180.0):.0f} A
• Adapted Voltage    : {rec_p.get('voltage_V', 22.0):.1f} V
• Adapted Speed      : {rec_p.get('travel_speed_mm_min', 380.0):.0f} mm/min
• WPS Compliance     : {"✅ 100% COMPLIANT" if opt_outcome.get('wps_check', opt_outcome.get('constraint_checks', {})).get('is_compliant', True) else "⚠️ NON-COMPLIANT"}
• Energy Savings     : {opt_outcome.get('energy_savings_pct', 0.0):.1f}% vs baseline

--------------------------------------------------------------------------------
4. CONFIDENCE SAFETY GATING & ROUTING
--------------------------------------------------------------------------------
• Decision Routing   : {gating_outcome.get('routing', gating_outcome.get('decision', 'AUTO-APPLY'))}
• Confidence Level   : {gating_outcome.get('confidence_level', gating_outcome.get('level', 'HIGH'))}
• Adaptation Status  : {gating_outcome.get('routing', gating_outcome.get('decision', 'AUTO-APPLY'))}
• Boundary Distance  : {gating_outcome.get('prob_distance', 0.48):.3f}
• Novelty Status     : {"NOVEL OUT-OF-DISTRIBUTION" if gating_outcome.get('is_novel', gating_outcome.get('novel_input', False)) else "IN-DISTRIBUTION"}
• Gating Rationale   : {gating_outcome.get('reason', '')}

--------------------------------------------------------------------------------
5. SHAP EXPLAINABILITY TOP FACTORS
--------------------------------------------------------------------------------
"""
    for s in shap_sentences:
        report += f"{s}\n"
        
    if precedents:
        report += """
--------------------------------------------------------------------------------
6. HISTORICAL PRECEDENTS RETRIEVED (KNN SIMILARITY SEARCH)
--------------------------------------------------------------------------------
"""
        for p in precedents[:3]:
            report += f"• Precedent Job: {p.get('job_id','JOB')} | Similarity: {p.get('similarity_pct',0)}% | Outcome: {p.get('outcome','PASS')}\n"
            
    report += "================================================================================\n"
    return report


def generate_weld_qa_record_json(conditions: dict, pred_outcome: dict, opt_outcome: dict, gating_outcome: dict, shap_sentences: list, wps_profile: str = "Structural Steel (AWS D1.1 / ASME IX)", precedents: list = None) -> str:
    """
    Generates a structured JSON string for QA Traceability export.
    """
    rec_p = opt_outcome.get('recommended_params', opt_outcome.get('recommended_parameters', {}))
    hi = calculate_heat_input(conditions.get('voltage_V', 22.0), conditions.get('current_A', 180.0), conditions.get('travel_speed_mm_min', 380.0))
    
    record = {
        "header": {
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "analysis_id": f"ANALYSIS-QA-{int(datetime.datetime.now().timestamp())}",
            "wps_profile": wps_profile
        },
        "process_data": {
            "material_thickness_mm": conditions.get('material_thickness_mm', 6.0),
            "current_A": conditions.get('current_A', 180.0),
            "voltage_V": conditions.get('voltage_V', 22.0),
            "travel_speed_mm_min": conditions.get('travel_speed_mm_min', 380.0),
            "wire_feed_speed_m_min": conditions.get('wire_feed_speed_m_min', 7.2),
            "ctwd_mm": conditions.get('ctwd_mm', 15.0),
            "torch_angle_deg": conditions.get('torch_angle_deg', 0.0),
            "joint_gap_mm": conditions.get('joint_gap_mm', 0.5),
            "fixture_misalign_mm": conditions.get('fixture_misalign_mm', 0.0),
            "surface_condition": conditions.get('surface_condition', 0),
            "heat_input_kJ_mm": round(hi, 3)
        },
        "ai_result": {
            "prediction": pred_outcome.get('label', pred_outcome.get('prediction', 'PASS')),
            "pass_probability": round(float(pred_outcome.get('prob_pass', pred_outcome.get('pass_probability', 0.95))), 4),
            "fail_probability": round(float(pred_outcome.get('prob_fail', pred_outcome.get('defect_probability', 0.05))), 4),
            "confidence_level": gating_outcome.get('confidence_level', gating_outcome.get('level', 'HIGH')),
            "safety_gate": gating_outcome.get('decision', gating_outcome.get('routing', 'AUTO-APPLY'))
        },
        "explanation": {
            "top_shap_factors": shap_sentences[:5]
        },
        "recommendation": {
            "current_parameters": {
                "current_A": conditions.get('current_A', 180.0),
                "voltage_V": conditions.get('voltage_V', 22.0),
                "travel_speed_mm_min": conditions.get('travel_speed_mm_min', 380.0)
            },
            "recommended_parameters": {
                "current_A": rec_p.get('current_A', 180.0),
                "voltage_V": rec_p.get('voltage_V', 22.0),
                "travel_speed_mm_min": rec_p.get('travel_speed_mm_min', 380.0)
            },
            "wps_compliance": "COMPLIANT" if opt_outcome.get('wps_check', opt_outcome.get('constraint_checks', {})).get('is_compliant', True) else "NON-COMPLIANT"
        },
        "historical_precedents": precedents[:3] if precedents else []
    }
    
    return json.dumps(record, indent=2)

