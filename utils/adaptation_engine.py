"""
utils/adaptation_engine.py
Autonomous Closed-Loop Adaptation Control Engine & Confidence Safety Gating.
"""

import numpy as np
from core.config import check_domain_out_of_bounds, TRAINING_DOMAIN_RANGES


def evaluate_confidence_gating(prob_pass: float, conditions: dict) -> dict:
    """
    Confidence Safety Gating & 3-Tier Routing Logic.
    Distance to boundary |P - 0.5| + Out-of-bounds Domain Check.
    Routes decision into: AUTO-APPLY, RECOMMEND & CONFIRM, or HUMAN REVIEW REQUIRED.
    """
    try:
        p_dist = float(abs(prob_pass - 0.50))
        
        # Domain Guard Check
        domain_chk = check_domain_out_of_bounds(conditions)
        is_novel = domain_chk['is_out_of_domain']
        
        if is_novel:
            violations_str = ", ".join([v['reason'] for v in domain_chk['violations']])
            routing = "HUMAN REVIEW REQUIRED"
            reason = f"OUT OF MODEL RANGE ({violations_str}) — Prediction unreliable. Forced Human Review."
            color = "#ef4444"
            level = "LOW / UNRELIABLE"
        elif p_dist >= 0.35:
            # High confidence
            routing = "AUTO-APPLY"
            reason = f"High confidence prediction (|P-0.5| = {p_dist:.2f} >= 0.35). Auto-apply authorized."
            color = "#10b981"
            level = "HIGH"
        elif p_dist >= 0.15:
            # Medium confidence
            routing = "RECOMMEND & CONFIRM"
            reason = f"Moderate prediction confidence (|P-0.5| = {p_dist:.2f}). Operator confirmation required."
            color = "#f59e0b"
            level = "MEDIUM"
        else:
            # Low confidence near boundary
            routing = "HUMAN REVIEW REQUIRED"
            reason = f"Low confidence near decision boundary (|P-0.5| = {p_dist:.2f} < 0.15). Human review required."
            color = "#ef4444"
            level = "LOW"
            
        return {
            "routing": routing,
            "level": level,
            "prob_distance": p_dist,
            "is_novel": is_novel,
            "domain_violations": domain_chk['violations'],
            "badge_color": color,
            "reason": reason
        }
    except Exception as e:
        print(f"[AdaptWeld Gating Error]: {e}")
        return {
            "routing": "HUMAN REVIEW REQUIRED",
            "level": "LOW",
            "prob_distance": 0.0,
            "is_novel": True,
            "domain_violations": [],
            "badge_color": "#ef4444",
            "reason": "Exception during safety gating evaluation."
        }
