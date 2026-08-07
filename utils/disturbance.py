"""
utils/disturbance.py
Fabrication Variation & Disturbance Detection Engine for AdaptWeld (Feature F1).
"""

import numpy as np
import pandas as pd

# Nominal baseline values for custom fabrication joint fit-up
NOMINAL_BASELINES = {
    'material_thickness_mm': {'mean': 6.0, 'std': 2.0, 'tolerance': 1.0},
    'joint_gap_mm': {'mean': 0.5, 'std': 0.5, 'tolerance': 0.5},
    'fixture_misalign_mm': {'mean': 0.0, 'std': 0.5, 'tolerance': 0.5},
    'surface_condition': {'mean': 0.0, 'std': 0.5, 'tolerance': 0.1} # 0 = clean
}


def detect_fabrication_disturbances(current_conditions: dict) -> dict:
    """
    Evaluates current shop-floor fabrication conditions against nominal baselines (Feature F1).
    Returns anomaly distance score (0 to 100%), severity label, and specific disturbance flags.
    """
    flags = []
    z_scores = []
    
    thick = float(current_conditions.get('material_thickness_mm', 6.0))
    gap = float(current_conditions.get('joint_gap_mm', 0.5))
    misalign = float(current_conditions.get('fixture_misalign_mm', 0.0))
    surf = float(current_conditions.get('surface_condition', 0))
    
    # Check joint gap disturbance
    gap_z = abs(gap - NOMINAL_BASELINES['joint_gap_mm']['mean']) / NOMINAL_BASELINES['joint_gap_mm']['std']
    z_scores.append(gap_z)
    if gap > 1.2:
        flags.append({
            "feature": "Joint Gap Size",
            "val": f"{gap:.1f} mm",
            "nominal": "0.5 mm",
            "impact": "High risk of melt-through / burn-through. Requires parameter adaptation (lower current / faster speed)."
        })
        
    # Check fixture misalignment
    mis_z = abs(misalign - NOMINAL_BASELINES['fixture_misalign_mm']['mean']) / NOMINAL_BASELINES['fixture_misalign_mm']['std']
    z_scores.append(mis_z)
    if misalign > 0.8:
        flags.append({
            "feature": "Fixture Misalignment",
            "val": f"{misalign:.1f} mm",
            "nominal": "0.0 mm",
            "impact": "Asymmetric seam gap. Requires torch offset and angle adjustment."
        })
        
    # Check surface condition
    if surf > 0:
        surf_label = {1: 'Mill Scale', 2: 'Contaminated'}.get(int(surf), 'Contaminated')
        z_scores.append(2.0 if surf == 1 else 3.5)
        flags.append({
            "feature": "Surface Condition",
            "val": f"{surf_label} ({int(surf)})",
            "nominal": "Clean (0)",
            "impact": "Oxide/oil contamination destabilizes arc and causes porosity. Requires voltage adjustment or pre-cleaning."
        })
        
    # Check thickness variation
    thick_z = abs(thick - NOMINAL_BASELINES['material_thickness_mm']['mean']) / NOMINAL_BASELINES['material_thickness_mm']['std']
    z_scores.append(thick_z)
    if abs(thick - 6.0) > 2.5:
        flags.append({
            "feature": "Plate Thickness Deviation",
            "val": f"{thick:.1f} mm",
            "nominal": "6.0 mm",
            "impact": "Thermal mass shifted significantly. Heat input setpoint must be recalibrated."
        })
        
    # Overall anomaly magnitude score (0 - 100%)
    mean_z = np.mean(z_scores) if z_scores else 0.0
    anomaly_score = min(100.0, (mean_z / 3.0) * 100.0)
    
    if anomaly_score < 25.0:
        severity = "NORMAL (Nominal Fit-Up)"
        badge_color = "green"
    elif anomaly_score < 60.0:
        severity = "MINOR VARIATION (Auto-Adaptation Recommended)"
        badge_color = "orange"
    else:
        severity = "SEVERE DISTURBANCE (Immediate Parameter Correction Required)"
        badge_color = "red"
        
    return {
        "has_disturbance": len(flags) > 0,
        "anomaly_score_pct": anomaly_score,
        "severity": severity,
        "badge_color": badge_color,
        "disturbance_flags": flags
    }
