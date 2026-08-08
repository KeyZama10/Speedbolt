import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from utils.model_contract import load_xgb_model, FEATURE_ORDER, compute_heat_input

REQUIRED_INPUTS = [
    'material_thickness_mm',
    'current_A',
    'voltage_V',
    'travel_speed_mm_min',
    'wire_feed_speed_m_min',
    'ctwd_mm',
    'torch_angle_deg',
    'joint_gap_mm',
    'fixture_misalign_mm',
    'surface_condition'
]

PHYSICAL_RANGES = {
    'material_thickness_mm': (2.0, 12.0),
    'current_A': (60.0, 350.0),
    'voltage_V': (14.0, 32.0),
    'travel_speed_mm_min': (100.0, 800.0),
    'wire_feed_speed_m_min': (2.0, 15.0),
    'ctwd_mm': (5.0, 25.0),
    'torch_angle_deg': (0.0, 30.0),
    'joint_gap_mm': (0.0, 5.0),
    'fixture_misalign_mm': (0.0, 4.0),
    'surface_condition': (0, 2)
}

@st.cache_resource
def load_model(model_path: str = "ModelTraining/adaptweld_xgb.json"):
    """
    Loads pre-trained XGBoost model once with cached resource decorator.
    Includes try/except fallback.
    """
    try:
        if model_path and os.path.exists(model_path):
            return load_xgb_model(model_path)
        else:
            return load_xgb_model()
    except Exception as e:
        print(f"[AdaptWeld Model Service] Fallback model loaded due to: {e}")
        return load_xgb_model()

def prepare_input_dataframe(conditions: dict) -> tuple:
    """
    Strips leakage columns (quality_score), validates features,
    and returns (DataFrame in FEATURE_ORDER, validation_status).
    Never throws - returns error details in validation_status on failure.
    """
    errors = []
    warnings = []
    
    # 1. Never accept quality_score as an input feature
    d = dict(conditions)
    if 'quality_score' in d:
        warnings.append("Stripped forbidden feature 'quality_score' (leakage guard active)")
        del d['quality_score']
        
    # 2. Reject missing features
    for col in REQUIRED_INPUTS:
        if col not in d:
            errors.append(f"Missing required input feature: {col}")
        elif d[col] is None:
            errors.append(f"Feature '{col}' value cannot be None")
            
    # 3. Reject unexpected features where appropriate
    for key in d.keys():
        if key not in REQUIRED_INPUTS and key not in ['fail_threshold', 'productivity_weight', 'wps_profile']:
            warnings.append(f"Unexpected parameter ignored: {key}")
            
    # 4. Validate physical ranges & NaNs
    for col in REQUIRED_INPUTS:
        if col in d and d[col] is not None:
            try:
                val = float(d[col])
                if np.isnan(val):
                    errors.append(f"Feature '{col}' value cannot be NaN")
                else:
                    min_val, max_val = PHYSICAL_RANGES[col]
                    if val < min_val or val > max_val:
                        errors.append(f"Feature '{col}' value {val} is out of physical range [{min_val}, {max_val}]")
            except (ValueError, TypeError):
                errors.append(f"Feature '{col}' value '{d[col]}' must be a valid number")
                
    validation_status = {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings
    }
    
    # If invalid, prepare a safe fallback DataFrame
    if not validation_status["valid"]:
        fallback_data = {col: [0.0] for col in FEATURE_ORDER}
        fallback_data['material_thickness_mm'] = [6.0]
        fallback_data['current_A'] = [220.0]
        fallback_data['voltage_V'] = [24.0]
        fallback_data['travel_speed_mm_min'] = [400.0]
        fallback_data['wire_feed_speed_m_min'] = [8.8]
        fallback_data['ctwd_mm'] = [15.0]
        fallback_data['torch_angle_deg'] = [10.0]
        fallback_data['joint_gap_mm'] = [1.0]
        fallback_data['fixture_misalign_mm'] = [0.3]
        fallback_data['surface_condition'] = [0.0]
        fallback_data['heat_input_kJ_mm'] = [compute_heat_input(24.0, 220.0, 400.0)]
        return pd.DataFrame(fallback_data)[FEATURE_ORDER], validation_status

    # Get floats safely
    clean_d = {}
    for col in REQUIRED_INPUTS:
        clean_d[col] = float(d[col])
        
    # 5. Calculate heat_input_kJ_mm consistently
    clean_d['heat_input_kJ_mm'] = compute_heat_input(
        clean_d['voltage_V'],
        clean_d['current_A'],
        clean_d['travel_speed_mm_min']
    )
    
    # 6. Enforce FEATURE_ORDER exactly
    df = pd.DataFrame([clean_d])[FEATURE_ORDER]
    return df, validation_status

def predict(conditions: dict, fail_threshold: float = 0.50) -> dict:
    """
    Harnessed prediction entry point. Evaluates model prediction for single condition set.
    Returns structured results + validation status. Never crashes Streamlit on malformed inputs.
    """
    try:
        df, validation_status = prepare_input_dataframe(conditions)
        
        if not validation_status["valid"]:
            return {
                "pass_probability": 0.50,
                "defect_probability": 0.50,
                "prediction": "FAIL",
                "threshold": fail_threshold,
                "confidence": 0.0,
                "feature_values": conditions,
                "validation_status": validation_status,
                "label": "FAIL",
                "prob_pass": 0.50,
                "prob_fail": 0.50,
                "is_pass": False
            }

        # Load model and handle load errors cleanly
        try:
            model = load_model()
            model_loaded = True
        except Exception as e:
            validation_status["errors"].append(f"Model load failed: {str(e)}")
            validation_status["valid"] = False
            model_loaded = False
            
        if not model_loaded:
            # Safe dummy fallback predictions
            return {
                "pass_probability": 0.50,
                "defect_probability": 0.50,
                "prediction": "FAIL",
                "threshold": fail_threshold,
                "confidence": 0.0,
                "feature_values": conditions,
                "validation_status": validation_status,
                "label": "FAIL",
                "prob_pass": 0.50,
                "prob_fail": 0.50,
                "is_pass": False
            }
            
        # Run inference
        if hasattr(model, 'predict_proba'):
            prob_pass = float(model.predict_proba(df)[0, 1])
        else:
            import xgboost as xgb
            dmatrix = xgb.DMatrix(df)
            prob_pass = float(model.predict(dmatrix)[0])
            
        prob_pass = float(np.clip(prob_pass, 0.0, 1.0))
        prob_fail = 1.0 - prob_pass
        
        quality_thresh = 1.0 - fail_threshold
        prediction_label = "PASS" if prob_pass >= quality_thresh else "FAIL"
        confidence_val = float(abs(prob_pass - 0.50) / 0.50)
        
        return {
            "pass_probability": prob_pass,
            "defect_probability": prob_fail,
            "prediction": prediction_label,
            "threshold": fail_threshold,
            "confidence": confidence_val,
            "feature_values": conditions,
            "validation_status": validation_status,
            # Backward compatibility keys:
            "label": prediction_label,
            "prob_pass": prob_pass,
            "prob_fail": prob_fail,
            "is_pass": prediction_label == "PASS"
        }
        
    except Exception as e:
        print(f"[AdaptWeld Predict Exception caught]: {e}")
        # Safe fallback result for Streamlit stability
        return {
            "pass_probability": 0.50,
            "defect_probability": 0.50,
            "prediction": "FAIL",
            "threshold": fail_threshold,
            "confidence": 0.0,
            "feature_values": conditions,
            "validation_status": {
                "valid": False,
                "errors": [f"Runtime exception: {str(e)}"],
                "warnings": []
            },
            "label": "FAIL",
            "prob_pass": 0.50,
            "prob_fail": 0.50,
            "is_pass": False
        }

def predict_batch(conditions_list: list, fail_threshold: float = 0.50) -> list:
    """
    Batch prediction wrapper. Returns list of structured results.
    """
    try:
        if not conditions_list:
            return []
            
        results = []
        for c in conditions_list:
            res = predict(c, fail_threshold=fail_threshold)
            results.append(res)
            
        return results
    except Exception as e:
        print(f"[AdaptWeld Batch Predict Exception caught]: {e}")
        return [{
            "pass_probability": 0.50,
            "defect_probability": 0.50,
            "prediction": "FAIL",
            "threshold": fail_threshold,
            "confidence": 0.0,
            "feature_values": {},
            "validation_status": {"valid": False, "errors": [str(e)], "warnings": []},
            "label": "FAIL",
            "prob_pass": 0.50,
            "prob_fail": 0.50,
            "is_pass": False
        } for _ in conditions_list]

def explain(conditions: dict) -> dict:
    """
    Computes SHAP feature attribution values and returns top 5 plain English engineering explanation factors.
    Gracefully handles missing packages or model errors.
    """
    try:
        df, validation_status = prepare_input_dataframe(conditions)
        
        if not validation_status["valid"]:
            # Fallback plain English explanations on validation failure
            return {
                "shap_values": {},
                "base_value": 0.50,
                "top_5_contributors": [],
                "plain_english_sentences": ["⚠️ Input validation failed. Cannot compute SHAP explanation."],
                "validation_status": validation_status
            }
            
        model = load_model()
        from utils.explainability import compute_shap_explanation, generate_top5_plain_english
        
        vals, base_val, contrib_df = compute_shap_explanation(model, df)
        top5_sentences = generate_top5_plain_english(contrib_df)
        
        # Build top 5 contributors list
        top5_list = []
        for _, row in contrib_df.head(5).iterrows():
            top5_list.append({
                "feature": row["feature"],
                "shap_value": float(row["shap_value"]),
                "feature_value": float(row["feature_value"]),
                "shap_pct": float(row["shap_pct"])
            })
            
        return {
            "shap_values": {feat: float(val) for feat, val in zip(FEATURE_ORDER, vals)},
            "base_value": float(base_val),
            "top_5_contributors": top5_list,
            "plain_english_sentences": top5_sentences,
            "validation_status": validation_status
        }
    except Exception as e:
        print(f"[AdaptWeld explain exception caught]: {e}")
        return {
            "shap_values": {},
            "base_value": 0.50,
            "top_5_contributors": [],
            "plain_english_sentences": [f"⚠️ Explainability computation failed: {str(e)}"],
            "validation_status": {"valid": False, "errors": [str(e)], "warnings": []}
        }
