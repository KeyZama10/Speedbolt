import numpy as np
import pandas as pd
import core.model_service as ms
from core.config import WPS_LIMITS, FEATURE_ORDER, calculate_heat_input

def check_wps_compliance(params: dict, profile_name: str = "Structural Steel (AWS D1.1 / ASME IX)") -> dict:
    """
    Checks if setpoint parameters strictly satisfy WPS qualification limits.
    Labeled as Configured WPS / code-informed operating limits.
    """
    try:
        wps = WPS_LIMITS.get(profile_name, WPS_LIMITS["Structural Steel (AWS D1.1 / ASME IX)"])
        
        curr = float(params.get('current_A', 180.0))
        volt = float(params.get('voltage_V', 22.0))
        speed = float(params.get('travel_speed_mm_min', 380.0))
        hi = calculate_heat_input(volt, curr, speed)
        
        violations = []
        if curr < wps['current_min'] or curr > wps['current_max']:
            violations.append(f"Current ({curr:.0f} A) outside WPS [{wps['current_min']} - {wps['current_max']} A]")
        if volt < wps['voltage_min'] or volt > wps['voltage_max']:
            violations.append(f"Voltage ({volt:.1f} V) outside WPS [{wps['voltage_min']} - {wps['voltage_max']} V]")
        if speed < wps['travel_speed_min'] or speed > wps['travel_speed_max']:
            violations.append(f"Travel speed ({speed:.0f} mm/min) outside WPS [{wps['travel_speed_min']} - {wps['travel_speed_max']} mm/min]")
        if hi < wps['heat_input_min'] or hi > wps['heat_input_max']:
            violations.append(f"Heat input ({hi:.3f} kJ/mm) outside WPS [{wps['heat_input_min']} - {wps['heat_input_max']} kJ/mm]")
            
        return {
            "is_compliant": len(violations) == 0,
            "violations": violations,
            "profile_name": profile_name,
            "label": "Configured WPS / code-informed operating limits",
            "wps_limits": wps
        }
    except Exception as e:
        print(f"[AdaptWeld WPS Check Error]: {e}")
        return {
            "is_compliant": False,
            "violations": [str(e)],
            "profile_name": profile_name,
            "label": "Configured WPS / code-informed operating limits",
            "wps_limits": {}
        }

def compute_energy_and_cost(current_A: float, voltage_V: float, travel_speed_mm_min: float, wire_cost_per_kg: float = 4.5, electricity_cost_per_kWh: float = 0.15) -> dict:
    """
    Calculates power, energy consumption per meter, and cost per meter.
    """
    try:
        power_kW = (float(voltage_V) * float(current_A)) / 1000.0
        
        if travel_speed_mm_min <= 0:
            return {"power_kW": round(power_kW, 3), "energy_kWh_m": 0.0, "total_cost_per_m": 0.0}
            
        speed_m_hr = (float(travel_speed_mm_min) * 60.0) / 1000.0
        energy_kWh_m = power_kW / speed_m_hr
        
        wfr_m_min = float(current_A) * 0.040
        wfr_m_hr = wfr_m_min * 60.0
        wire_kg_m = (wfr_m_hr * 0.015) / speed_m_hr
        
        elec_cost = energy_kWh_m * electricity_cost_per_kWh
        wire_cost = wire_kg_m * wire_cost_per_kg
        
        return {
            "power_kW": round(float(power_kW), 3),
            "energy_kWh_m": round(float(energy_kWh_m), 4),
            "wire_kg_m": round(float(wire_kg_m), 3),
            "electricity_cost_per_m": round(float(elec_cost), 4),
            "wire_cost_per_m": round(float(wire_cost), 4),
            "total_cost_per_m": round(float(elec_cost + wire_cost), 4)
        }
    except Exception as e:
        print(f"[AdaptWeld Energy Cost Calc Error]: {e}")
        return {"power_kW": 3.96, "energy_kWh_m": 0.174, "wire_kg_m": 0.02, "total_cost_per_m": 0.11}

def optimize_welding_parameters(model, fixed_conditions: dict, baseline_params: dict = None, productivity_weight: float = 0.5, wps_profile: str = "Structural Steel (AWS D1.1 / ASME IX)") -> dict:
    """
    Candidate Search Optimization Engine.
    Uses the verified model_service for prediction to recommend safer parameters.
    Returns a standardized result contract separating physical parameters from predictions.
    """
    try:
        wps = WPS_LIMITS.get(wps_profile, WPS_LIMITS["Structural Steel (AWS D1.1 / ASME IX)"])
        
        thick = float(fixed_conditions.get('material_thickness_mm', 6.0))
        gap = float(fixed_conditions.get('joint_gap_mm', 0.5))
        mis = float(fixed_conditions.get('fixture_misalign_mm', 0.0))
        surf = int(fixed_conditions.get('surface_condition', 0))

        # Check baseline parameters validity
        if baseline_params:
            b_curr = baseline_params.get('current_A')
            b_volt = baseline_params.get('voltage_V')
            b_speed = baseline_params.get('travel_speed_mm_min')
        else:
            b_curr = fixed_conditions.get('current_A')
            b_volt = fixed_conditions.get('voltage_V')
            b_speed = fixed_conditions.get('travel_speed_mm_min')
            
        b_curr = float(b_curr if b_curr is not None else 180.0)
        b_volt = float(b_volt if b_volt is not None else 22.0)
        b_speed = float(b_speed if b_speed is not None else 380.0)
        b_hi = calculate_heat_input(b_volt, b_curr, b_speed)

        b_dict = {
            'material_thickness_mm': thick,
            'current_A': b_curr,
            'voltage_V': b_volt,
            'travel_speed_mm_min': b_speed,
            'wire_feed_speed_m_min': float(fixed_conditions.get('wire_feed_speed_m_min', b_curr * 0.040)),
            'ctwd_mm': float(fixed_conditions.get('ctwd_mm', 15.0)),
            'torch_angle_deg': float(fixed_conditions.get('torch_angle_deg', 10.0)),
            'joint_gap_mm': gap,
            'fixture_misalign_mm': mis,
            'surface_condition': surf,
            'heat_input_kJ_mm': b_hi
        }

        # Evaluate baseline prediction safely
        b_pred = ms.predict(b_dict)
        b_prob = float(b_pred.get("pass_probability", 0.50))
        b_pred_dict = {
            "pass_probability": b_prob,
            "defect_probability": float(1.0 - b_prob),
            "prediction": "PASS" if b_prob >= 0.50 else "FAIL"
        }

        fallback_wps_chk = check_wps_compliance(fixed_conditions, profile_name=wps_profile)
        fallback_cost_info = compute_energy_and_cost(b_curr, b_volt, b_speed)

        # Validate baseline inputs physically
        for k, val in [('material_thickness_mm', thick), ('joint_gap_mm', gap), ('fixture_misalign_mm', mis)]:
            from core.model_service import PHYSICAL_RANGES
            min_r, max_r = PHYSICAL_RANGES[k]
            if val < min_r or val > max_r:
                return {
                    "optimization_status": "INVALID_INPUT",
                    "one_line_reason": f"Input condition '{k}' = {val} is outside valid physical range.",
                    "current_parameters": b_dict,
                    "recommended_parameters": fixed_conditions,
                    "recommended_params": fixed_conditions,
                    "current_prediction": b_pred_dict,
                    "recommended_prediction": b_pred_dict,
                    "predicted_pass_prob": b_prob,
                    "predicted_quality": b_prob,
                    "baseline_pass_prob": b_prob,
                    "prob_gain_pct": 0.0,
                    "speed_gain_pct": 0.0,
                    "heat_input": b_hi,
                    "baseline_heat_input_kJ_mm": b_hi,
                    "optimized_heat_input_kJ_mm": b_hi,
                    "energy_delta_pct": 0.0,
                    "energy_savings_pct": 0.0,
                    "constraint_checks": fallback_wps_chk,
                    "wps_check": fallback_wps_chk,
                    "cost_info": fallback_cost_info,
                    "candidates_evaluated": 0
                }

        # Build candidate grid within WPS limits
        current_grid = np.linspace(wps['current_min'], wps['current_max'], 9)
        voltage_grid = np.linspace(wps['voltage_min'], wps['voltage_max'], 7)
        speed_grid = np.linspace(wps['travel_speed_min'], wps['travel_speed_max'], 9)
        ctwd_grid = [12.0, 15.0]
        angle_grid = [10.0, 12.0]

        candidates = []
        for curr in current_grid:
            wfr = curr * 0.040
            for volt in voltage_grid:
                for spd in speed_grid:
                    hi = calculate_heat_input(volt, curr, spd)
                    if hi < wps['heat_input_min'] or hi > wps['heat_input_max']:
                        continue
                    for ctwd in ctwd_grid:
                        for ang in angle_grid:
                            candidates.append({
                                'material_thickness_mm': thick,
                                'current_A': float(curr),
                                'voltage_V': float(volt),
                                'travel_speed_mm_min': float(spd),
                                'wire_feed_speed_m_min': float(wfr),
                                'ctwd_mm': float(ctwd),
                                'torch_angle_deg': float(ang),
                                'joint_gap_mm': gap,
                                'fixture_misalign_mm': mis,
                                'surface_condition': surf,
                                'heat_input_kJ_mm': float(hi)
                            })

        # Warm-start candidate generation using passed historical precedents
        from utils.learning_system import get_similar_welds
        try:
            precedents = get_similar_welds(fixed_conditions, k=3)
            for prec in precedents:
                if prec.get("outcome") == "PASS":
                    p_curr = float(prec.get('current_A', 220.0))
                    p_volt = float(prec.get('voltage_V', 24.0))
                    p_speed = float(prec.get('travel_speed_mm_min', 400.0))
                    p_hi = calculate_heat_input(p_volt, p_curr, p_speed)
                    
                    if wps['current_min'] <= p_curr <= wps['current_max'] and \
                       wps['voltage_min'] <= p_volt <= wps['voltage_max'] and \
                       wps['travel_speed_min'] <= p_speed <= wps['travel_speed_max'] and \
                       wps['heat_input_min'] <= p_hi <= wps['heat_input_max']:
                       
                        candidates.append({
                            'material_thickness_mm': thick,
                            'current_A': p_curr,
                            'voltage_V': p_volt,
                            'travel_speed_mm_min': p_speed,
                            'wire_feed_speed_m_min': float(prec.get('wire_feed_speed_m_min', p_curr * 0.040)),
                            'ctwd_mm': float(prec.get('ctwd_mm', 15.0)),
                            'torch_angle_deg': float(prec.get('torch_angle_deg', 10.0)),
                            'joint_gap_mm': gap,
                            'fixture_misalign_mm': mis,
                            'surface_condition': surf,
                            'heat_input_kJ_mm': p_hi
                        })
        except Exception as ex:
            print(f"[AdaptWeld Warm Start Precedent Loading Error]: {ex}")

        if not candidates:
            return {
                "optimization_status": "IMPOSSIBLE_CONSTRAINTS",
                "one_line_reason": "No candidate combinations satisfy heat input WPS ranges.",
                "current_parameters": b_dict,
                "recommended_parameters": fixed_conditions,
                "recommended_params": fixed_conditions,
                "current_prediction": b_pred_dict,
                "recommended_prediction": b_pred_dict,
                "predicted_pass_prob": b_prob,
                "predicted_quality": b_prob,
                "baseline_pass_prob": b_prob,
                "prob_gain_pct": 0.0,
                "speed_gain_pct": 0.0,
                "heat_input": b_hi,
                "baseline_heat_input_kJ_mm": b_hi,
                "optimized_heat_input_kJ_mm": b_hi,
                "energy_delta_pct": 0.0,
                "energy_savings_pct": 0.0,
                "constraint_checks": fallback_wps_chk,
                "wps_check": fallback_wps_chk,
                "cost_info": fallback_cost_info,
                "candidates_evaluated": 0
            }

        # Evaluate candidate predictions using model_service
        pred_results = ms.predict_batch(candidates)
        
        valid_candidates = []
        for cand, pred in zip(candidates, pred_results):
            if pred["validation_status"]["valid"]:
                valid_candidates.append({
                    "candidate": cand,
                    "prob_pass": pred["pass_probability"],
                    "heat_input": cand["heat_input_kJ_mm"]
                })
                
        if not valid_candidates:
            return {
                "optimization_status": "NO_CANDIDATE",
                "one_line_reason": "All generated candidates failed model service validation checks.",
                "current_parameters": b_dict,
                "recommended_parameters": fixed_conditions,
                "recommended_params": fixed_conditions,
                "current_prediction": b_pred_dict,
                "recommended_prediction": b_pred_dict,
                "predicted_pass_prob": b_prob,
                "predicted_quality": b_prob,
                "baseline_pass_prob": b_prob,
                "prob_gain_pct": 0.0,
                "speed_gain_pct": 0.0,
                "heat_input": b_hi,
                "baseline_heat_input_kJ_mm": b_hi,
                "optimized_heat_input_kJ_mm": b_hi,
                "energy_delta_pct": 0.0,
                "energy_savings_pct": 0.0,
                "constraint_checks": fallback_wps_chk,
                "wps_check": fallback_wps_chk,
                "cost_info": fallback_cost_info,
                "candidates_evaluated": len(candidates)
            }

        # Sort and select best candidate
        safe_candidates = [c for c in valid_candidates if c["prob_pass"] >= 0.50]
        if not safe_candidates:
            best_choice = max(valid_candidates, key=lambda x: x["prob_pass"])
        else:
            scored_candidates = []
            for item in safe_candidates:
                cand = item["candidate"]
                prob = item["prob_pass"]
                spd = cand["travel_speed_mm_min"]
                hi = cand["heat_input_kJ_mm"]
                
                norm_speed = (spd - wps['travel_speed_min']) / (wps['travel_speed_max'] - wps['travel_speed_min']) if wps['travel_speed_max'] > wps['travel_speed_min'] else 0.0
                
                score = (prob * 100.0) + (productivity_weight * norm_speed * 20.0) - ((1.0 - productivity_weight) * hi * 8.0)
                scored_candidates.append((score, item))
                
            best_choice = max(scored_candidates, key=lambda x: x[0])[1]

        best_cand = best_choice["candidate"]
        best_prob = float(best_choice["prob_pass"])
        rec_hi = float(best_cand["heat_input_kJ_mm"])

        rec_pred_dict = {
            "pass_probability": best_prob,
            "defect_probability": float(1.0 - best_prob),
            "prediction": "PASS" if best_prob >= 0.50 else "FAIL"
        }

        energy_delta_pct = float(((b_hi - rec_hi) / b_hi * 100.0)) if b_hi > 0 else 0.0
        speed_gain_pct = float(((best_cand['travel_speed_mm_min'] - b_speed) / b_speed * 100.0)) if b_speed > 0 else 0.0
        prob_gain_pct = float((best_prob - b_prob) * 100.0)

        wps_chk = check_wps_compliance(best_cand, profile_name=wps_profile)
        cost_info = compute_energy_and_cost(best_cand['current_A'], best_cand['voltage_V'], best_cand['travel_speed_mm_min'])

        prob_str = f"+{prob_gain_pct:.1f}%" if prob_gain_pct >= 0 else f"{prob_gain_pct:.1f}%"
        speed_str = f"+{speed_gain_pct:.1f}%" if speed_gain_pct >= 0 else f"{speed_gain_pct:.1f}%"
        
        if energy_delta_pct >= 0:
            reason = f"Gained {prob_str} Pass Prob ({b_prob*100:.1f}% -> {best_prob*100:.1f}%) and {speed_str} Speed ({b_speed:.0f} -> {best_cand['travel_speed_mm_min']:.0f} mm/min) while saving {energy_delta_pct:.1f}% Energy."
        else:
            reason = f"Gained {prob_str} Pass Prob ({b_prob*100:.1f}% -> {best_prob*100:.1f}%) and {speed_str} Speed ({b_speed:.0f} -> {best_cand['travel_speed_mm_min']:.0f} mm/min) with {-energy_delta_pct:.1f}% Energy tradeoff."

        return {
            "current_parameters": b_dict,
            "recommended_parameters": best_cand,
            "recommended_params": best_cand,
            "current_prediction": b_pred_dict,
            "recommended_prediction": rec_pred_dict,
            "predicted_quality": best_prob,
            "predicted_pass_prob": best_prob,
            "baseline_pass_prob": b_prob,
            "prob_gain_pct": round(prob_gain_pct, 1),
            "speed_gain_pct": round(speed_gain_pct, 1),
            "heat_input": rec_hi,
            "baseline_heat_input_kJ_mm": b_hi,
            "optimized_heat_input_kJ_mm": rec_hi,
            "estimated_energy_change": round(energy_delta_pct, 1),
            "energy_delta_pct": round(energy_delta_pct, 1),
            "energy_savings_pct": round(energy_delta_pct, 1),
            "constraint_checks": wps_chk,
            "wps_check": wps_chk,
            "cost_info": cost_info,
            "one_line_reason": reason,
            "optimization_status": "SUCCESS",
            "candidates_evaluated": len(candidates)
        }
    except Exception as e:
        print(f"[AdaptWeld Optimization Error]: {e}")
        b_fallback = dict(fixed_conditions)
        return {
            "optimization_status": "NO_CANDIDATE",
            "one_line_reason": f"Optimization failed due to runtime error: {str(e)}",
            "current_parameters": b_fallback,
            "recommended_parameters": b_fallback,
            "recommended_params": b_fallback,
            "current_prediction": {"pass_probability": 0.50, "defect_probability": 0.50, "prediction": "FAIL"},
            "recommended_prediction": {"pass_probability": 0.50, "defect_probability": 0.50, "prediction": "FAIL"},
            "predicted_pass_prob": 0.50,
            "predicted_quality": 0.50,
            "baseline_pass_prob": 0.50,
            "prob_gain_pct": 0.0,
            "speed_gain_pct": 0.0,
            "heat_input": float(fixed_conditions.get("heat_input_kJ_mm", 0.634)),
            "baseline_heat_input_kJ_mm": float(fixed_conditions.get("heat_input_kJ_mm", 0.634)),
            "optimized_heat_input_kJ_mm": float(fixed_conditions.get("heat_input_kJ_mm", 0.634)),
            "energy_delta_pct": 0.0,
            "energy_savings_pct": 0.0,
            "constraint_checks": check_wps_compliance(fixed_conditions, profile_name=wps_profile),
            "wps_check": check_wps_compliance(fixed_conditions, profile_name=wps_profile),
            "cost_info": {"power_kW": 3.96, "energy_kWh_m": 0.174, "wire_kg_m": 0.02, "total_cost_per_m": 0.11},
            "candidates_evaluated": 0
        }

