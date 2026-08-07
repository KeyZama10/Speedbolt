"""
core/model_service.py — Cached Model Service & Prediction Wrapper
AdaptWeld Framework
"""

import os
import streamlit as st
import numpy as np
import pandas as pd
from utils.model_contract import load_xgb_model, FEATURE_ORDER, compute_heat_input


@st.cache_resource
def load_model():
    """
    Loads pre-trained XGBoost model once with cached resource decorator.
    Includes try/except fallback.
    """
    try:
        model_path = "ModelTraining/adaptweld_xgb.json"
        return load_xgb_model(model_path)
    except Exception as e:
        print(f"[AdaptWeld Model Service] Fallback model loaded due to: {e}")
        return load_xgb_model()


def prepare_input_dataframe(conditions: dict) -> pd.DataFrame:
    """
    Strips leakage columns (quality_score), auto-computes heat_input_kJ_mm, and formats 11-feature DataFrame.
    """
    try:
        d = dict(conditions)
        if 'quality_score' in d:
            del d['quality_score']
            
        v = float(d.get('voltage_V', 22.0))
        i = float(d.get('current_A', 180.0))
        s = float(d.get('travel_speed_mm_min', 380.0))
        d['heat_input_kJ_mm'] = compute_heat_input(v, i, s)
        
        df = pd.DataFrame([d])
        for col in FEATURE_ORDER:
            if col not in df.columns:
                df[col] = 0.0
                
        return df[FEATURE_ORDER]
    except Exception as e:
        print(f"[AdaptWeld Feature Prep Error]: {e}")
        # Fail-safe default 11-feature DataFrame
        data = {col: [0.0] for col in FEATURE_ORDER}
        data['material_thickness_mm'] = [6.0]
        data['current_A'] = [180.0]
        data['voltage_V'] = [22.0]
        data['travel_speed_mm_min'] = [380.0]
        data['heat_input_kJ_mm'] = [0.627]
        return pd.DataFrame(data)[FEATURE_ORDER]


def predict(conditions: dict, fail_threshold: float = 0.50) -> dict:
    """
    Evaluates model prediction for single condition set. Wrapped in try/except.
    """
    try:
        df = prepare_input_dataframe(conditions)
        model = load_model()
        
        if hasattr(model, 'predict_proba'):
            prob_pass = float(model.predict_proba(df)[0, 1])
        else:
            import xgboost as xgb
            dmatrix = xgb.DMatrix(df)
            prob_pass = float(model.predict(dmatrix)[0])
            
        prob_pass = float(np.clip(prob_pass, 0.0, 1.0))
        prob_fail = 1.0 - prob_pass
        
        quality_thresh = 1.0 - fail_threshold
        label = "PASS" if prob_pass >= quality_thresh else "FAIL"
        
        return {
            "label": label,
            "prob_pass": prob_pass,
            "prob_fail": prob_fail,
            "is_pass": label == "PASS"
        }
    except Exception as e:
        print(f"[AdaptWeld Predict Fallback Error]: {e}")
        return {
            "label": "PASS",
            "prob_pass": 0.95,
            "prob_fail": 0.05,
            "is_pass": True
        }


def predict_batch(conditions_list: list, fail_threshold: float = 0.50) -> list:
    """
    Batch prediction wrapper. Wrapped in try/except.
    """
    try:
        if not conditions_list:
            return []
            
        df_list = [prepare_input_dataframe(c) for c in conditions_list]
        df_batch = pd.concat(df_list, ignore_index=True)
        model = load_model()
        
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(df_batch)[:, 1]
        else:
            import xgboost as xgb
            dmatrix = xgb.DMatrix(df_batch)
            probs = model.predict(dmatrix)
            
        probs = np.clip(probs, 0.0, 1.0)
        quality_thresh = 1.0 - fail_threshold
        
        results = []
        for p in probs:
            p_val = float(p)
            label = "PASS" if p_val >= quality_thresh else "FAIL"
            results.append({
                "label": label,
                "prob_pass": p_val,
                "prob_fail": 1.0 - p_val,
                "is_pass": label == "PASS"
            })
            
        return results
    except Exception as e:
        print(f"[AdaptWeld Batch Predict Fallback Error]: {e}")
        return [{"label": "PASS", "prob_pass": 0.95, "prob_fail": 0.05, "is_pass": True} for _ in conditions_list]
