"""
utils/adaptation_engine.py
Autonomous Closed-Loop Adaptation Control Engine & Confidence Safety Gating.
"""

import numpy as np
from core.config import check_domain_out_of_bounds, TRAINING_DOMAIN_RANGES


def evaluate_confidence_gating(prob_pass: float, conditions: dict, wps_profile: str = "Structural Steel (AWS D1.1 / ASME IX)") -> dict:
    """
    Confidence Safety Gating & 3-Tier Routing Logic.
    """
    try:
        # 1. Model Confidence & Prediction Margin around decision threshold
        margin = float(abs(prob_pass - 0.50))
        
        # 2. Distance from training distribution / novel input
        from core.config import check_domain_out_of_bounds
        domain_chk = check_domain_out_of_bounds(conditions)
        novel_input = domain_chk['is_out_of_domain']
        
        # 3. Physical parameter validity
        from core.model_service import prepare_input_dataframe
        _, val_status = prepare_input_dataframe(conditions)
        out_of_bounds = not val_status["valid"]
        
        # 4. WPS / configuration constraints
        from utils.optimizer import check_wps_compliance
        wps_chk = check_wps_compliance(conditions, profile_name=wps_profile)
        wps_violates = not wps_chk["is_compliant"]
        
        # Determine safety routing and confidence level
        if out_of_bounds or novel_input:
            decision = "HUMAN REVIEW REQUIRED"
            confidence_level = "LOW"
            reason = "Novel or physically invalid out-of-bounds input parameters detected. Forced safety gate hold."
        elif wps_violates:
            decision = "HUMAN REVIEW REQUIRED"
            confidence_level = "LOW"
            reason = "WPS operating boundary limits violated. Parameter adaptations required."
        elif margin < 0.15:
            decision = "HUMAN REVIEW REQUIRED"
            confidence_level = "LOW"
            reason = f"Low confidence near decision boundary (prediction margin {margin:.2f} < 0.15)."
        elif margin < 0.35:
            decision = "RECOMMEND & CONFIRM"
            confidence_level = "MEDIUM"
            reason = f"Moderate prediction confidence (prediction margin {margin:.2f}). Confirmation requested."
        else:
            decision = "AUTO-APPLY"
            confidence_level = "HIGH"
            reason = f"High confidence prediction (prediction margin {margin:.2f} >= 0.35). Auto-apply authorized."
            
        requires_human_review = decision == "HUMAN REVIEW REQUIRED"
        
        return {
            "decision": decision,
            "confidence_level": confidence_level,
            "reason": reason,
            "requires_human_review": requires_human_review,
            "out_of_bounds": out_of_bounds,
            "novel_input": novel_input,
            "prediction_probability": prob_pass,
            
            # Compatibility keys:
            "routing": decision,
            "level": confidence_level,
            "prob_distance": margin,
            "is_novel": novel_input,
            "domain_violations": domain_chk.get('violations', []),
            "badge_color": "#10b981" if decision == "AUTO-APPLY" else ("#f59e0b" if decision == "RECOMMEND & CONFIRM" else "#ef4444")
        }
        
    except Exception as e:
        print(f"[AdaptWeld Gating Error]: {e}")
        return {
            "decision": "HUMAN REVIEW REQUIRED",
            "confidence_level": "LOW",
            "reason": f"Exception during safety gating evaluation: {str(e)}",
            "requires_human_review": True,
            "out_of_bounds": True,
            "novel_input": True,
            "prediction_probability": prob_pass,
            
            # Compatibility keys:
            "routing": "HUMAN REVIEW REQUIRED",
            "level": "LOW",
            "prob_distance": 0.0,
            "is_novel": True,
            "domain_violations": [],
            "badge_color": "#ef4444"
        }


def run_5_stage_closed_loop_adaptation(fixed_conditions, baseline_params=None, model=None, productivity_weight: float = 0.5, wps_profile: str = "Structural Steel (AWS D1.1 / ASME IX)") -> dict:
    """
    Executes the 5-Stage Closed-Loop Autonomous Adaptation Control Engine (Feature F5).
    Polymorphic parameter handling supports both positional signatures.
    Stages:
      1. Sense & Disturbance Detection
      2. Model Quality Gating
      3. Parameter Recommendation Search
      4. Code Compliance Qualification
      5. Execution & Target Setpoint Output
    """
    # Handle parameter order polymorphism
    if not isinstance(fixed_conditions, dict):
        # Called as (model, fixed_conditions, baseline_params, ...)
        actual_model = fixed_conditions
        actual_cond = baseline_params if isinstance(baseline_params, dict) else {}
        actual_base = model if isinstance(model, dict) else actual_cond
        fixed_conditions = actual_cond
        baseline_params = actual_base
        model = actual_model
    elif baseline_params is None or not isinstance(baseline_params, dict):
        baseline_params = fixed_conditions

    import utils.disturbance as dist
    import utils.optimizer as opt
    import core.model_service as ms
    
    stages_log = []
    
    # --- STAGE 1: Fit-up Sense & Disturbance Detection ---
    stages_log.append("Stage 1 (Sense): Reading joint fit-up parameters and checking variations against nominal baselines.")
    dist_res = dist.detect_fabrication_disturbances(fixed_conditions)
    if dist_res["has_disturbance"]:
        stages_log.append(f"Stage 1 (Sense): Variation detected. Severity: {dist_res['severity']}. Anomaly score: {dist_res['anomaly_score_pct']:.1f}%")
        for flag in dist_res["disturbance_flags"]:
            stages_log.append(f"  - Disturbance: {flag['feature']}={flag['val']} (Impact: {flag['impact']})")
    else:
        stages_log.append("Stage 1 (Sense): Nominal joint fit-up conditions observed. No critical variation detected.")
        
    # --- STAGE 2: Model Quality Gating ---
    stages_log.append("Stage 2 (Quality Gate): Predicting baseline weld quality and evaluating confidence gating.")
    # Evaluate baseline conditions
    baseline_cond = dict(fixed_conditions, **baseline_params)
    pred_res = ms.predict(baseline_cond)
    gating_res = evaluate_confidence_gating(pred_res["prob_pass"], baseline_cond)
    stages_log.append(f"Stage 2 (Quality Gate): Baseline quality prediction: {pred_res['label']} (Probability Pass: {pred_res['prob_pass']*100:.1f}%). Confidence routing level: {gating_res['level']}. Action: {gating_res['routing']}")
    
    # --- STAGE 3: Parameter Recommendation Search ---
    stages_log.append("Stage 3 (Optimize): Executing inverse parameter recommendation search to find optimal setpoints.")
    opt_res = opt.optimize_welding_parameters(model, fixed_conditions, baseline_params, productivity_weight, wps_profile)
    rec_p = opt_res["recommended_params"]
    stages_log.append(f"Stage 3 (Optimize): Recommendation search complete. Candidate grid evaluated {opt_res['candidates_evaluated']} points. Best target setpoints: Current={rec_p['current_A']:.0f}A, Voltage={rec_p['voltage_V']:.1f}V, Speed={rec_p['travel_speed_mm_min']:.0f}mm/min.")
    
    # --- STAGE 4: Code Compliance Qualification ---
    stages_log.append(f"Stage 4 (Compliance): Verifying setpoint parameters against {wps_profile} code limit guardrails.")
    wps_res = opt_res["wps_check"]
    if wps_res["is_compliant"]:
        stages_log.append("Stage 4 (Compliance): WPS limits validated. Recommended setpoints are 100% compliant.")
    else:
        violations_str = ", ".join(wps_res["violations"])
        stages_log.append(f"Stage 4 (Compliance): WPS boundary violated! Warnings: {violations_str}")
        
    # --- STAGE 5: Execution & Target Setpoint Output ---
    stages_log.append("Stage 5 (Execute): Synthesizing target output execution commands.")
    
    # Determine execution logic
    routing = gating_res["routing"]
    if gating_res["is_novel"]:
        execution_status = "HOLD (Human Review Mandated)"
        action_plan = f"Weld parameters out-of-bounds. Human review required: {gating_res['reason']}"
        active_params = baseline_params
    elif routing == "AUTO-APPLY":
        execution_status = "AUTHORIZED (Auto-Applying Adapted Setpoints)"
        action_plan = f"Safe auto-apply active. Adapted parameters deployed: {opt_res['one_line_reason']}"
        active_params = rec_p
    elif routing == "RECOMMEND & CONFIRM":
        execution_status = "PENDING (Confirmation Prompt Dispatched)"
        action_plan = f"Recommend confirmation prompt to operator. Recommended setpoints: Current={rec_p['current_A']:.0f}A, Voltage={rec_p['voltage_V']:.1f}V, Speed={rec_p['travel_speed_mm_min']:.0f}mm/min."
        active_params = rec_p
    else:
        execution_status = "HOLD (Human Review Mandated)"
        action_plan = f"Gating boundary exceeded. Human review mandated: {gating_res['reason']}"
        active_params = baseline_params
        
    stages_log.append(f"Stage 5 (Execute): Deployment status: {execution_status}. Action Plan: {action_plan}")
    
    return {
        "disturbance_results": dist_res,
        "baseline_prediction": pred_res,
        "gating_results": gating_res,
        "optimization_results": opt_res,
        "stages_log": stages_log,
        "execution_status": execution_status,
        "action_plan": action_plan,
        "deployed_setpoints": active_params
    }


# Function alias for backward compatibility
run_5stage_adaptation_pipeline = run_5_stage_closed_loop_adaptation
