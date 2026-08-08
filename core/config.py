"""
core/config.py — Physical Parameters, Heat Input & Training Domain Boundaries
AdaptWeld Framework
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Dynamic Project Root & Path Resolution (Portable across environments)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "ModelTraining"
DATASET_DIR = PROJECT_ROOT / "Dataset"

MODEL_PATH = MODEL_DIR / "adaptweld_xgb.json"
DATASET_PATH = DATASET_DIR / "gmaw_synthetic_dataset_18k.csv"
PRODUCTION_LOG_PATH = DATA_DIR / "production_log.csv"
EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation.json"

# Ensure required runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Strict 11-feature input order expected by the model contract
FEATURE_ORDER = [
    'material_thickness_mm',
    'current_A',
    'voltage_V',
    'travel_speed_mm_min',
    'wire_feed_speed_m_min',
    'ctwd_mm',
    'torch_angle_deg',
    'joint_gap_mm',
    'fixture_misalign_mm',
    'surface_condition',
    'heat_input_kJ_mm'
]

# Real Physical Training Domain Bounds & Sensible Defaults
TRAINING_DOMAIN_RANGES = {
    'material_thickness_mm': {'min': 2.0, 'max': 12.0, 'default': 6.0, 'step': 0.5},
    'joint_gap_mm': {'min': 0.0, 'max': 4.0, 'default': 1.0, 'step': 0.1},
    'fixture_misalign_mm': {'min': 0.0, 'max': 3.0, 'default': 0.0, 'step': 0.1},
    'current_A': {'min': 80.0, 'max': 320.0, 'default': 220.0, 'step': 5.0},
    'voltage_V': {'min': 16.0, 'max': 32.0, 'default': 24.0, 'step': 0.5},
    'travel_speed_mm_min': {'min': 200.0, 'max': 600.0, 'default': 400.0, 'step': 10.0},
    'wire_feed_speed_m_min': {'min': 2.5, 'max': 13.0, 'default': 8.8, 'step': 0.1},
    'ctwd_mm': {'min': 8.0, 'max': 20.0, 'default': 15.0, 'step': 1.0},
    'torch_angle_deg': {'min': 5.0, 'max': 20.0, 'default': 10.0, 'step': 1.0},
    'surface_condition': {'min': 0, 'max': 2, 'default': 0, 'step': 1}
}

# Qualified WPS Operating Limits (ASME IX / AWS D1.1 Code Standards)
WPS_LIMITS = {
    "Structural Steel (AWS D1.1 / ASME IX)": {
        'current_min': 80.0,
        'current_max': 320.0,
        'voltage_min': 16.0,
        'voltage_max': 32.0,
        'travel_speed_min': 200.0,
        'travel_speed_max': 600.0,
        'heat_input_min': 0.30,
        'heat_input_max': 2.20
    },
    "High-Precision Thin Gauge (< 4mm)": {
        'current_min': 60.0,
        'current_max': 160.0,
        'voltage_min': 14.0,
        'voltage_max': 22.0,
        'travel_speed_min': 300.0,
        'travel_speed_max': 800.0,
        'heat_input_min': 0.20,
        'heat_input_max': 1.20
    }
}

# Nominal reference conditions for variation detection
NOMINAL_CONDITIONS = {
    'material_thickness_mm': 6.0,
    'joint_gap_mm': 0.5,
    'fixture_misalign_mm': 0.0,
    'surface_condition': 0
}


def calculate_heat_input(voltage_V: float, current_A: float, travel_speed_mm_min: float, efficiency: float = 0.80) -> float:
    """
    Calculates Arc Heat Input in kJ/mm (Efficiency η = 0.80 for GMAW).
    """
    try:
        speed = float(travel_speed_mm_min)
        if speed <= 0:
            return 0.0
        v = float(voltage_V)
        i = float(current_A)
        return (efficiency * v * i * 60.0) / (speed * 1000.0)
    except Exception:
        return 0.0


def check_domain_out_of_bounds(conditions: dict) -> dict:
    """
    Domain Guard: Checks if ANY feature falls outside the model's training range.
    Returns out-of-bounds flags and violation reasons.
    """
    out_of_bounds_flags = []
    
    for key, bounds in TRAINING_DOMAIN_RANGES.items():
        if key in conditions:
            val = float(conditions[key])
            b_min = bounds['min']
            b_max = bounds['max']
            if val < b_min or val > b_max:
                out_of_bounds_flags.append({
                    'feature': key,
                    'val': val,
                    'min': b_min,
                    'max': b_max,
                    'reason': f"{key} ({val}) is outside valid training domain [{b_min} - {b_max}]."
                })
                
    is_out = len(out_of_bounds_flags) > 0
    return {
        'is_out_of_domain': is_out,
        'violations': out_of_bounds_flags,
        'count': len(out_of_bounds_flags)
    }


def detect_variations(current_conditions: dict) -> dict:
    """
    Compares current fabrication inputs to nominal reference conditions.
    """
    variations = []
    max_severity_val = 0
    
    mapping = [
        ('joint_gap_mm', 'Joint Gap Size', NOMINAL_CONDITIONS['joint_gap_mm'], [0.3, 0.8, 1.5]),
        ('material_thickness_mm', 'Material Thickness', NOMINAL_CONDITIONS['material_thickness_mm'], [0.5, 1.5, 3.0]),
        ('fixture_misalign_mm', 'Fixture Misalignment', NOMINAL_CONDITIONS['fixture_misalign_mm'], [0.2, 0.5, 1.0]),
        ('surface_condition', 'Surface Condition', NOMINAL_CONDITIONS['surface_condition'], [0.5, 1.0, 1.5])
    ]
    
    for key, name, nom, thresholds in mapping:
        if key in current_conditions:
            val = float(current_conditions[key])
            dev = abs(val - nom)
            
            if dev > thresholds[0]:
                if dev <= thresholds[1]:
                    sev = "LOW"
                    sev_val = 1
                    color = "#38bdf8"
                elif dev <= thresholds[2]:
                    sev = "MEDIUM"
                    sev_val = 2
                    color = "#f59e0b"
                else:
                    sev = "HIGH"
                    sev_val = 3
                    color = "#ef4444"
                    
                max_severity_val = max(max_severity_val, sev_val)
                variations.append({
                    'variable': name,
                    'current': val,
                    'nominal': nom,
                    'deviation': f"{dev:+.2f}",
                    'severity': sev,
                    'badge_color': color
                })
                
    overall_sev = "NOMINAL"
    overall_color = "#10b981"
    if max_severity_val == 1:
        overall_sev = "LOW"
        overall_color = "#38bdf8"
    elif max_severity_val == 2:
        overall_sev = "MEDIUM"
        overall_color = "#f59e0b"
    elif max_severity_val == 3:
        overall_sev = "HIGH"
        overall_color = "#ef4444"
        
    return {
        'has_variation': len(variations) > 0,
        'overall_severity': overall_sev,
        'overall_color': overall_color,
        'variations': variations
    }
