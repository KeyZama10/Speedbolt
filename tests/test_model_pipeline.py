import os
import unittest
import pandas as pd
import numpy as np
import xgboost as xgb
from core.config import FEATURE_ORDER
import core.model_service as ms
from utils.model_contract import load_xgb_model

class TestModelPipeline(unittest.TestCase):
    def setUp(self):
        self.model_path = "ModelTraining/adaptweld_xgb.json"
        self.assertTrue(os.path.exists(self.model_path), f"XGBoost model file {self.model_path} is missing!")
        self.model = load_xgb_model(self.model_path)
        self.assertIsNotNone(self.model, "Failed to load XGBoost model booster!")

    def test_feature_order_schema(self):
        # 1. Verify exact 11 features in the FEATURE_ORDER
        self.assertEqual(len(FEATURE_ORDER), 11, "Feature order must have exactly 11 features.")
        self.assertNotIn("quality_score", FEATURE_ORDER, "quality_score MUST NEVER be an input feature (Data Leakage Guard).")
        
        # 2. Check each required feature is in FEATURE_ORDER
        expected_features = [
            'material_thickness_mm', 'current_A', 'voltage_V', 'travel_speed_mm_min',
            'wire_feed_speed_m_min', 'ctwd_mm', 'torch_angle_deg', 'joint_gap_mm',
            'fixture_misalign_mm', 'surface_condition', 'heat_input_kJ_mm'
        ]
        self.assertEqual(FEATURE_ORDER, expected_features, "FEATURE_ORDER does not match the exact model contract features.")

    def test_valid_inference(self):
        # Create a valid input sample dict
        conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        
        # Format feature dataframe
        df, val_status = ms.prepare_input_dataframe(conditions)
        self.assertTrue(val_status["valid"], "Valid conditions flagged as invalid.")
        
        # Verify schema constraints
        self.assertEqual(list(df.columns), FEATURE_ORDER, "Prepared dataframe columns must match FEATURE_ORDER exactly.")
        self.assertNotIn("quality_score", df.columns, "quality_score found in prepared input dataframe!")
        
        # Run inference
        pred_res = ms.predict(conditions)
        
        # Verify predictions
        self.assertIn("prediction", pred_res)
        self.assertIn("pass_probability", pred_res)
        self.assertIn("defect_probability", pred_res)
        self.assertIn("validation_status", pred_res)
        self.assertTrue(pred_res["validation_status"]["valid"])
        
        prob_pass = pred_res["pass_probability"]
        prob_fail = pred_res["defect_probability"]
        
        self.assertTrue(0.0 <= prob_pass <= 1.0, f"Pass probability {prob_pass} must be between 0 and 1.")
        self.assertTrue(0.0 <= prob_fail <= 1.0, f"Fail probability {prob_fail} must be between 0 and 1.")
        self.assertAlmostEqual(prob_pass + prob_fail, 1.0, places=5, msg="Probabilities must sum to 1.0.")
        
        # Verify threshold logic: pass label maps to >= threshold
        expected_label = "PASS" if prob_pass >= 0.50 else "FAIL"
        self.assertEqual(pred_res["prediction"], expected_label, "Prediction label does not match threshold logic.")

    def test_data_leakage_exclusion(self):
        # Inputs with quality_score included (e.g. data leakage attempt)
        leakage_conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0,
            'quality_score': 95.0 # Leakage feature
        }
        
        df, val_status = ms.prepare_input_dataframe(leakage_conditions)
        self.assertNotIn("quality_score", df.columns, "Model pipeline failed to strip quality_score! Critical data leakage risk.")
        self.assertTrue(any("quality_score" in w for w in val_status["warnings"]), "Warning should be generated for quality_score.")

    def test_nan_handling(self):
        # Input dict containing None/NaN values
        nan_conditions = {
            'material_thickness_mm': 6.0,
            'current_A': None, # NaN value
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        
        pred_res = ms.predict(nan_conditions)
        self.assertIsNotNone(pred_res)
        self.assertFalse(pred_res["validation_status"]["valid"], "NaN value should make validation invalid.")
        self.assertTrue(any("cannot be None" in e or "must be a valid number" in e for e in pred_res["validation_status"]["errors"]))
        self.assertEqual(pred_res["pass_probability"], 0.50, "Invalid inputs should return fallback prob_pass.")

    def test_out_of_range_handling(self):
        out_of_range_conditions = {
            'material_thickness_mm': 99.0, # Physical limits: [2.0, 12.0]
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        
        pred_res = ms.predict(out_of_range_conditions)
        self.assertFalse(pred_res["validation_status"]["valid"], "Out-of-range value should make validation invalid.")
        self.assertTrue(any("out of physical range" in e for e in pred_res["validation_status"]["errors"]))

    def test_missing_feature_rejection(self):
        missing_conditions = {
            'material_thickness_mm': 6.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
            # missing 'current_A'
        }
        
        pred_res = ms.predict(missing_conditions)
        self.assertFalse(pred_res["validation_status"]["valid"], "Missing feature should make validation invalid.")
        self.assertTrue(any("Missing required input feature" in e for e in pred_res["validation_status"]["errors"]))

    def test_explain_generation(self):
        conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        
        explain_res = ms.explain(conditions)
        self.assertIsNotNone(explain_res)
        self.assertIn("shap_values", explain_res)
        self.assertIn("base_value", explain_res)
        self.assertIn("top_5_contributors", explain_res)
        self.assertIn("plain_english_sentences", explain_res)
        self.assertTrue(explain_res["validation_status"]["valid"])
        
        self.assertEqual(len(explain_res["top_5_contributors"]), 5, "Should return exactly 5 top contributors.")
        self.assertEqual(len(explain_res["plain_english_sentences"]), 5, "Should return exactly 5 plain English explanation sentences.")
        
        # Verify sorting
        contribs = explain_res["top_5_contributors"]
        for i in range(len(contribs) - 1):
            self.assertTrue(abs(contribs[i]["shap_pct"]) >= abs(contribs[i+1]["shap_pct"]), "Contributors are not sorted by absolute contribution.")

class TestOptimizerPipeline(unittest.TestCase):
    def test_valid_optimization(self):
        fixed_conditions = {
            'material_thickness_mm': 6.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0
        }
        
        from utils.optimizer import optimize_welding_parameters
        res = optimize_welding_parameters(None, fixed_conditions, productivity_weight=0.5)
        self.assertIsNotNone(res)
        self.assertEqual(res["optimization_status"], "SUCCESS")
        self.assertIn("recommended_parameters", res)
        self.assertIn("predicted_quality", res)
        self.assertIn("constraint_checks", res)
        self.assertTrue(res["constraint_checks"]["is_compliant"])

    def test_out_of_range_input(self):
        out_of_range_conditions = {
            'material_thickness_mm': 99.0, # Physical limit: [2.0, 12.0]
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0
        }
        
        from utils.optimizer import optimize_welding_parameters
        res = optimize_welding_parameters(None, out_of_range_conditions)
        self.assertEqual(res["optimization_status"], "INVALID_INPUT")
        self.assertTrue("outside valid physical range" in res["one_line_reason"])

    def test_impossible_constraints(self):
        from core.config import WPS_LIMITS
        WPS_LIMITS["Impossible Profile"] = {
            'current_min': 80.0,
            'current_max': 320.0,
            'voltage_min': 16.0,
            'voltage_max': 32.0,
            'travel_speed_min': 200.0,
            'travel_speed_max': 600.0,
            'heat_input_min': 999.0, # Impossible to satisfy!
            'heat_input_max': 1000.0
        }
        
        fixed_conditions = {
            'material_thickness_mm': 6.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0
        }
        
        from utils.optimizer import optimize_welding_parameters
        res = optimize_welding_parameters(None, fixed_conditions, wps_profile="Impossible Profile")
        self.assertEqual(res["optimization_status"], "IMPOSSIBLE_CONSTRAINTS")
        self.assertTrue("satisfy heat input" in res["one_line_reason"] or "not configured" in res["one_line_reason"])

    def test_optimizer_returning_no_candidate(self):
        import core.model_service as ms
        orig_predict_batch = ms.predict_batch
        try:
            ms.predict_batch = lambda candidates, **kwargs: [
                {"validation_status": {"valid": False, "errors": ["Mock error"], "warnings": []}}
                for _ in candidates
            ]
            
            fixed_conditions = {
                'material_thickness_mm': 6.0,
                'joint_gap_mm': 1.0,
                'fixture_misalign_mm': 0.3,
                'surface_condition': 0,
                'current_A': 220.0,
                'voltage_V': 24.0,
                'travel_speed_mm_min': 400.0
            }
            
            from utils.optimizer import optimize_welding_parameters
            res = optimize_welding_parameters(None, fixed_conditions)
            self.assertEqual(res["optimization_status"], "NO_CANDIDATE")
        finally:
            ms.predict_batch = orig_predict_batch

class TestConfidenceGatingPipeline(unittest.TestCase):
    def test_auto_apply_routing(self):
        conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        from utils.adaptation_engine import evaluate_confidence_gating
        # prob_pass = 0.95 -> margin = 0.45 >= 0.35 -> AUTO-APPLY
        res = evaluate_confidence_gating(0.95, conditions)
        self.assertEqual(res["decision"], "AUTO-APPLY")
        self.assertEqual(res["confidence_level"], "HIGH")
        self.assertFalse(res["requires_human_review"])
        self.assertFalse(res["out_of_bounds"])
        self.assertFalse(res["novel_input"])
        
    def test_recommend_confirm_routing(self):
        conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        from utils.adaptation_engine import evaluate_confidence_gating
        # prob_pass = 0.75 -> margin = 0.25 (between 0.15 and 0.35) -> RECOMMEND & CONFIRM
        res = evaluate_confidence_gating(0.75, conditions)
        self.assertEqual(res["decision"], "RECOMMEND & CONFIRM")
        self.assertEqual(res["confidence_level"], "MEDIUM")
        self.assertFalse(res["requires_human_review"])

    def test_human_review_low_confidence(self):
        conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        from utils.adaptation_engine import evaluate_confidence_gating
        # prob_pass = 0.55 -> margin = 0.05 < 0.15 -> HUMAN REVIEW REQUIRED
        res = evaluate_confidence_gating(0.55, conditions)
        self.assertEqual(res["decision"], "HUMAN REVIEW REQUIRED")
        self.assertEqual(res["confidence_level"], "LOW")
        self.assertTrue(res["requires_human_review"])

    def test_human_review_novel_or_invalid_input(self):
        invalid_conditions = {
            'material_thickness_mm': 99.0, # Physical limits violation
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        from utils.adaptation_engine import evaluate_confidence_gating
        res = evaluate_confidence_gating(0.95, invalid_conditions)
        self.assertEqual(res["decision"], "HUMAN REVIEW REQUIRED")
        self.assertEqual(res["confidence_level"], "LOW")
        self.assertTrue(res["requires_human_review"])
        self.assertTrue(res["out_of_bounds"])

class TestLearningPrecedentsPipeline(unittest.TestCase):
    def test_get_similar_welds_valid(self):
        conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        from utils.learning_system import get_knn_precedents, get_similar_welds
        get_knn_precedents.clear()
        precedents = get_similar_welds(conditions, k=3)
        self.assertIsNotNone(precedents)
        self.assertEqual(len(precedents), 3)
        for prec in precedents:
            self.assertIn("job_id", prec)
            self.assertIn("similarity_pct", prec)
            self.assertIn("distance", prec)
            self.assertIn("outcome", prec)
            
    def test_get_similar_welds_empty_history(self):
        conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0
        }
        from utils.learning_system import get_knn_precedents, get_similar_welds
        get_knn_precedents.clear()
        import pandas as pd
        orig_read_csv = pd.read_csv
        try:
            pd.read_csv = lambda *args, **kwargs: pd.DataFrame()
            precedents = get_similar_welds(conditions, k=3)
            self.assertEqual(len(precedents), 0)
        finally:
            pd.read_csv = orig_read_csv
            
    def test_get_similar_welds_insufficient_history(self):
        conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0
        }
        from utils.learning_system import get_knn_precedents, get_similar_welds
        get_knn_precedents.clear()
        import pandas as pd
        orig_read_csv = pd.read_csv
        try:
            one_row_df = pd.DataFrame([{
                'material_thickness_mm': 6.0,
                'current_A': 220.0,
                'voltage_V': 24.0,
                'travel_speed_mm_min': 400.0,
                'wire_feed_speed_m_min': 8.8,
                'ctwd_mm': 15.0,
                'torch_angle_deg': 10.0,
                'joint_gap_mm': 1.0,
                'fixture_misalign_mm': 0.3,
                'surface_condition': 0,
                'heat_input_kJ_mm': 0.634,
                'weld_pass': 1
            }])
            pd.read_csv = lambda *args, **kwargs: one_row_df
            precedents = get_similar_welds(conditions, k=3)
            self.assertEqual(len(precedents), 1)
        finally:
            pd.read_csv = orig_read_csv

class TestSelfLearningPipeline(unittest.TestCase):
    def setUp(self):
        self.test_log_path = "data/test_production_log.csv"
        if os.path.exists(self.test_log_path):
            os.remove(self.test_log_path)
            
    def tearDown(self):
        if os.path.exists(self.test_log_path):
            os.remove(self.test_log_path)

    def test_empty_dataset(self):
        from utils.learning_system import get_production_statistics
        stats = get_production_statistics(log_path=self.test_log_path)
        self.assertEqual(stats["total_records"], 0)
        self.assertEqual(stats["accuracy"], 0.0)

    def test_small_dataset_and_new_production_record(self):
        from utils.learning_system import add_production_record, get_production_statistics
        features = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        recommendation = {
            'current_A': 210.0,
            'voltage_V': 23.5,
            'travel_speed_mm_min': 420.0,
            'wire_feed_speed_m_min': 8.4,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'heat_input_kJ_mm': 0.588
        }
        prediction = {
            "pass_probability": 0.88,
            "prediction": "PASS"
        }
        
        success = add_production_record(features, recommendation, prediction, actual_outcome=1, log_path=self.test_log_path)
        self.assertTrue(success)
        
        stats = get_production_statistics(log_path=self.test_log_path)
        self.assertEqual(stats["total_records"], 1)
        self.assertEqual(stats["total_passes"], 1)
        self.assertEqual(stats["accuracy"], 100.0)
        
        prediction_fail = {
            "pass_probability": 0.35,
            "prediction": "FAIL"
        }
        success = add_production_record(features, recommendation, prediction_fail, actual_outcome=1, log_path=self.test_log_path)
        self.assertTrue(success)
        
        stats2 = get_production_statistics(log_path=self.test_log_path)
        self.assertEqual(stats2["total_records"], 2)
        self.assertEqual(stats2["accuracy"], 50.0)

    def test_knn_retrieval_with_production_log(self):
        from utils.learning_system import add_production_record, get_knn_precedents
        get_knn_precedents.clear()
        
        features = {
            'material_thickness_mm': 9.5,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 1.0,
            'fixture_misalign_mm': 0.3,
            'surface_condition': 0
        }
        recommendation = features
        prediction = {"pass_probability": 0.95, "prediction": "PASS"}
        
        add_production_record(features, recommendation, prediction, actual_outcome=1, log_path="data/production_log.csv")
        
        try:
            precedents = get_knn_precedents(features, k=1)
            self.assertEqual(len(precedents), 1)
            self.assertEqual(precedents[0]["material_thickness_mm"], 9.5)
        finally:
            if os.path.exists("data/production_log.csv"):
                os.remove("data/production_log.csv")

    def test_learning_curve_generation(self):
        from utils.learning_system import compute_learning_curve_data
        lc_data = compute_learning_curve_data()
        self.assertIsNotNone(lc_data)
        self.assertIn("splits", lc_data)
        self.assertIn("test_accuracies", lc_data)
        self.assertIn("fail_recalls", lc_data)
        self.assertEqual(len(lc_data["splits"]), 5)

class TestDisturbanceAdaptationEndToEnd(unittest.TestCase):
    def test_disturbance_adaptation_chain(self):
        nominal_conditions = {
            'material_thickness_mm': 6.0,
            'joint_gap_mm': 0.5,
            'fixture_misalign_mm': 0.0,
            'surface_condition': 0
        }
        baseline_params = {
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0
        }
        
        disturbed_conditions = dict(nominal_conditions, joint_gap_mm=1.8)
        
        from utils.disturbance import analyze_disturbances
        dist_analysis = analyze_disturbances(disturbed_conditions)
        self.assertTrue(len(dist_analysis) > 0, "Disturbance detection must identify joint gap expansion.")
        self.assertEqual(dist_analysis[0]["affected_feature"], "joint_gap_mm")
        self.assertTrue(dist_analysis[0]["detected"])
        self.assertIn("Simulated Sensor Input", dist_analysis[0]["engineering_interpretation"])
        
        from utils.adaptation_engine import run_5_stage_closed_loop_adaptation
        import core.model_service as ms
        model = ms.load_model()
        
        res = run_5_stage_closed_loop_adaptation(
            fixed_conditions=disturbed_conditions,
            baseline_params=baseline_params,
            model=model,
            productivity_weight=0.5
        )
        
        self.assertIsNotNone(res)
        self.assertIn("deployed_setpoints", res)
        self.assertIn("execution_status", res)
        self.assertIn("stages_log", res)
        
        stages_str = "".join(res["stages_log"])
        self.assertIn("Stage 1", stages_str)
        self.assertIn("Stage 2", stages_str)
        self.assertIn("Stage 3", stages_str)
        self.assertIn("Stage 4", stages_str)
        self.assertIn("Stage 5", stages_str)

    def test_qa_export_generation(self):
        nominal_conditions = {
            'material_thickness_mm': 6.0,
            'joint_gap_mm': 0.5,
            'fixture_misalign_mm': 0.0,
            'surface_condition': 0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0
        }
        
        import core.model_service as ms
        import utils.optimizer as opt
        import utils.adaptation_engine as adapt
        from core.features import generate_weld_qa_record_csv, generate_weld_qa_record_text
        
        model = ms.load_model()
        pred_res = ms.predict(nominal_conditions)
        gating_res = adapt.evaluate_confidence_gating(pred_res["prob_pass"], nominal_conditions)
        opt_res = opt.optimize_welding_parameters(model, nominal_conditions, baseline_params=nominal_conditions)
        
        shap_sentences = ["Current is nominal", "Voltage is nominal"]
        precedents = [{"job_id": "JOB-12345", "similarity_pct": 98.5, "outcome": "PASS"}]
        
        # Verify CSV export
        csv_out = generate_weld_qa_record_csv(
            conditions=nominal_conditions,
            pred_outcome=pred_res,
            opt_outcome=opt_res,
            gating_outcome=gating_res,
            shap_sentences=shap_sentences,
            precedents=precedents
        )
        self.assertIsNotNone(csv_out)
        self.assertIn("Timestamp", csv_out)
        self.assertIn("WPS_Profile", csv_out)
        self.assertIn("JOB-12345", csv_out)
        self.assertIn("Confidence_Level", csv_out)
        
        # Verify Text report export
        text_out = generate_weld_qa_record_text(
            conditions=nominal_conditions,
            pred_outcome=pred_res,
            opt_outcome=opt_res,
            gating_outcome=gating_res,
            shap_sentences=shap_sentences,
            precedents=precedents
        )
        self.assertIsNotNone(text_out)
        self.assertIn("ADAPTWELD QA TRACEABILITY INSPECTION REPORT", text_out)
        self.assertIn("Confidence Level", text_out)
        self.assertIn("JOB-12345", text_out)

if __name__ == "__main__":
    unittest.main()
