import pytest
import core.model_service as ms
import utils.optimizer as opt
import utils.adaptation_engine as adapt

def test_optimizer_result_contract_structure():
    """
    Verifies that optimize_welding_parameters returns a standardized result contract.
    """
    model = ms.load_model()
    conditions = {
        'material_thickness_mm': 6.0,
        'joint_gap_mm': 0.5,
        'fixture_misalign_mm': 0.0,
        'surface_condition': 0,
        'current_A': 180.0,
        'voltage_V': 22.0,
        'travel_speed_mm_min': 380.0,
        'wire_feed_speed_m_min': 7.2,
        'ctwd_mm': 15.0,
        'torch_angle_deg': 10.0,
        'heat_input_kJ_mm': 0.634
    }
    
    opt_res = opt.optimize_welding_parameters(model, conditions, baseline_params=conditions, productivity_weight=0.5)
    
    # 1. Top-level key existence
    assert "current_parameters" in opt_res
    assert "recommended_parameters" in opt_res
    assert "recommended_params" in opt_res
    assert "current_prediction" in opt_res
    assert "recommended_prediction" in opt_res
    assert "constraint_checks" in opt_res
    assert "optimization_status" in opt_res
    
    # 2. Recommended params must contain ONLY physical parameters
    rec_p = opt_res["recommended_params"]
    assert "current_A" in rec_p
    assert "voltage_V" in rec_p
    assert "travel_speed_mm_min" in rec_p
    assert "predicted_pass_prob" not in rec_p # Must NOT be inside physical parameter dictionary!
    
    # 3. Recommended prediction must contain prediction metrics
    rec_pred = opt_res["recommended_prediction"]
    assert "pass_probability" in rec_pred
    assert "defect_probability" in rec_pred
    assert "prediction" in rec_pred
    assert 0.0 <= rec_pred["pass_probability"] <= 1.0
    assert rec_pred["prediction"] in ("PASS", "FAIL")
    
    # 4. Backward compatibility keys
    assert "predicted_pass_prob" in opt_res
    assert 0.0 <= opt_res["predicted_pass_prob"] <= 1.0


def test_confidence_gating_integration_with_optimizer_contract():
    """
    Verifies that confidence gating consumes the optimizer output safely without KeyError.
    """
    model = ms.load_model()
    conditions = {
        'material_thickness_mm': 6.0,
        'joint_gap_mm': 0.5,
        'fixture_misalign_mm': 0.0,
        'surface_condition': 0,
        'current_A': 180.0,
        'voltage_V': 22.0,
        'travel_speed_mm_min': 380.0
    }
    
    opt_res = opt.optimize_welding_parameters(model, conditions, baseline_params=conditions)
    rec_pass_prob = opt_res["recommended_prediction"]["pass_probability"]
    rec_params = opt_res["recommended_params"]
    
    gating_res = adapt.evaluate_confidence_gating(rec_pass_prob, rec_params)
    
    assert "decision" in gating_res
    assert "confidence_level" in gating_res
    assert gating_res["decision"] in ("AUTO-APPLY", "RECOMMEND & CONFIRM", "HUMAN REVIEW REQUIRED")


def test_optimizer_fallback_contract():
    """
    Verifies that fallback/invalid input paths also return the full standardized contract.
    """
    model = ms.load_model()
    invalid_conditions = {
        'material_thickness_mm': 50.0, # Out of physical range
        'current_A': 180.0,
        'voltage_V': 22.0,
        'travel_speed_mm_min': 380.0
    }
    
    opt_res = opt.optimize_welding_parameters(model, invalid_conditions)
    
    assert opt_res["optimization_status"] == "INVALID_INPUT"
    assert "recommended_prediction" in opt_res
    assert "recommended_params" in opt_res
    assert "predicted_pass_prob" in opt_res
    assert 0.0 <= opt_res["recommended_prediction"]["pass_probability"] <= 1.0
