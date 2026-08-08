"""
tests/test_end_to_end.py
Complete 13-Stage End-to-End System Integration & Workflow Test Suite for AdaptWeld.
Verifies that all 13 core steps execute synchronously through actual backend modules:
1. Valid weld configuration setup
2. 11 physical feature preparation & schema validation
3. Arc heat input calculation
4. XGBoost model prediction
5. SHAP feature attribution & plain-English explanation
6. Fabrication disturbance detection
7. Inverse parameter optimization
8. 3-tier confidence safety gating
9. KNN historical precedent retrieval
10. 5-stage closed-loop adaptation synthesis
11. QA traceability record export (CSV & JSON)
12. Digital Twin What-If process simulation sweep (0 -> 4mm joint gap)
13. Production decision logging & statistics update
"""

import os
import json
import unittest
import numpy as np
import pandas as pd

import core.config as cfg
import core.model_service as ms
from core.features import generate_weld_qa_record_csv
import utils.explainability as exp
import utils.disturbance as dist
import utils.optimizer as opt
import utils.adaptation_engine as adapt
import utils.learning_system as ls
import utils.ROI_estimator as roi_est


class TestAdaptWeldEndToEnd(unittest.TestCase):

    def setUp(self):
        """Set up valid test inputs and load backend model."""
        self.model = ms.load_model()
        self.assertIsNotNone(self.model, "XGBoost model failed to load!")

        self.valid_conditions = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0,
            'voltage_V': 24.0,
            'travel_speed_mm_min': 400.0,
            'wire_feed_speed_m_min': 8.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 0.5,
            'fixture_misalign_mm': 0.0,
            'surface_condition': 0
        }
        self.test_log_path = "data/test_e2e_production_log.csv"

    def tearDown(self):
        """Clean up temporary test artifacts."""
        if os.path.exists(self.test_log_path):
            try:
                os.remove(self.test_log_path)
            except Exception:
                pass

    def test_full_13_stage_end_to_end_workflow(self):
        """Executes and validates the 13-stage end-to-end AdaptWeld pipeline."""

        # ── Stage 1: Start with a valid weld configuration ─────────────────
        conditions = dict(self.valid_conditions)
        self.assertIsInstance(conditions, dict, "Stage 1 FAIL: Invalid configuration structure.")
        self.assertEqual(conditions['material_thickness_mm'], 6.0)
        self.assertEqual(conditions['current_A'], 220.0)

        # ── Stage 2: Enter all 11 physical features ────────────────────────
        df_prep, val_status = ms.prepare_input_dataframe(conditions)
        self.assertTrue(val_status["valid"], f"Stage 2 FAIL: Input validation failed: {val_status['errors']}")
        self.assertEqual(len(cfg.FEATURE_ORDER), 11, "Stage 2 FAIL: Must have exactly 11 features.")
        self.assertEqual(list(df_prep.columns), cfg.FEATURE_ORDER, "Stage 2 FAIL: Column order does not match schema.")
        self.assertNotIn("quality_score", df_prep.columns, "Stage 2 FAIL: Data leakage! quality_score in features.")

        # ── Stage 3: Calculate heat input ──────────────────────────────────
        heat_input = cfg.calculate_heat_input(conditions['voltage_V'], conditions['current_A'], conditions['travel_speed_mm_min'])
        expected_heat = (24.0 * 220.0 * 0.80) / (400.0 / 60.0) / 1000.0  # 0.6336 kJ/mm
        self.assertAlmostEqual(heat_input, expected_heat, places=4, msg="Stage 3 FAIL: Heat input calculation mismatch.")
        self.assertGreater(heat_input, 0.0, "Stage 3 FAIL: Heat input must be positive.")
        conditions['heat_input_kJ_mm'] = heat_input

        # ── Stage 4: Run XGBoost prediction ────────────────────────────────
        pred_res = ms.predict(conditions)
        self.assertIn("label", pred_res, "Stage 4 FAIL: Prediction missing label.")
        self.assertIn(pred_res["label"], ["PASS", "FAIL"], "Stage 4 FAIL: Invalid label.")
        self.assertGreaterEqual(pred_res["prob_pass"], 0.0, "Stage 4 FAIL: Pass prob out of bounds.")
        self.assertLessEqual(pred_res["prob_pass"], 1.0, "Stage 4 FAIL: Pass prob out of bounds.")
        self.assertAlmostEqual(pred_res["prob_pass"] + pred_res["defect_probability"], 1.0, places=4,
                               msg="Stage 4 FAIL: Probabilities do not sum to 1.0.")

        # ── Stage 5: Generate SHAP explanation ─────────────────────────────
        shap_vals, base_val, contrib_df = exp.compute_shap_explanation(self.model, df_prep)
        self.assertEqual(len(shap_vals), 11, "Stage 5 FAIL: SHAP values array length must be 11.")
        self.assertIsInstance(float(base_val), float, "Stage 5 FAIL: Base value must be float.")
        self.assertEqual(len(contrib_df), 11, "Stage 5 FAIL: SHAP contributions DataFrame must have 11 rows.")
        sentences = exp.generate_top5_plain_english(contrib_df.head(5))
        self.assertEqual(len(sentences), 5, "Stage 5 FAIL: Must generate 5 plain-English SHAP sentences.")
        for s in sentences:
            self.assertIsInstance(s, str, "Stage 5 FAIL: SHAP sentence must be string.")
            self.assertGreater(len(s), 0, "Stage 5 FAIL: SHAP sentence must be non-empty.")

        # ── Stage 6: Run disturbance detection ─────────────────────────────
        dist_res = dist.detect_fabrication_disturbances(conditions)
        dist_analysis = dist.analyze_disturbances(conditions)
        self.assertIn("anomaly_score_pct", dist_res, "Stage 6 FAIL: Missing anomaly_score_pct.")
        self.assertIn("severity", dist_res, "Stage 6 FAIL: Missing severity.")
        self.assertIn("has_disturbance", dist_res, "Stage 6 FAIL: Missing has_disturbance flag.")
        self.assertIsInstance(dist_analysis, list, "Stage 6 FAIL: Disturbance analysis must be list.")

        # ── Stage 7: Run optimizer ──────────────────────────────────────────
        opt_res = opt.optimize_welding_parameters(
            self.model, conditions, baseline_params=conditions,
            productivity_weight=0.5, wps_profile="Structural Steel (AWS D1.1 / ASME IX)"
        )
        self.assertIn("recommended_params", opt_res, "Stage 7 FAIL: Missing recommended_params.")
        rec_p = opt_res["recommended_params"]
        self.assertIn("current_A", rec_p, "Stage 7 FAIL: Missing current_A in recommendation.")
        self.assertIn("voltage_V", rec_p, "Stage 7 FAIL: Missing voltage_V in recommendation.")
        self.assertIn("travel_speed_mm_min", rec_p, "Stage 7 FAIL: Missing travel_speed_mm_min in recommendation.")
        self.assertIn("wps_check", opt_res, "Stage 7 FAIL: Missing wps_check.")
        self.assertIn("is_compliant", opt_res["wps_check"], "Stage 7 FAIL: Missing is_compliant in WPS check.")

        # ── Stage 8: Run safety gate ───────────────────────────────────────
        gating_res = adapt.evaluate_confidence_gating(pred_res["prob_pass"], conditions)
        self.assertIn("decision", gating_res, "Stage 8 FAIL: Missing decision in safety gate.")
        self.assertIn(gating_res["decision"], ["AUTO-APPLY", "RECOMMEND & CONFIRM", "HUMAN REVIEW REQUIRED"],
                      "Stage 8 FAIL: Invalid gating decision.")
        self.assertIn("confidence_level", gating_res, "Stage 8 FAIL: Missing confidence_level.")
        self.assertIn(gating_res["confidence_level"], ["HIGH", "MEDIUM", "LOW"],
                      "Stage 8 FAIL: Invalid confidence level.")
        self.assertIn("requires_human_review", gating_res, "Stage 8 FAIL: Missing requires_human_review.")
        self.assertIn("out_of_bounds", gating_res, "Stage 8 FAIL: Missing out_of_bounds.")
        self.assertIn("novel_input", gating_res, "Stage 8 FAIL: Missing novel_input.")
        self.assertIn("prediction_probability", gating_res, "Stage 8 FAIL: Missing prediction_probability.")

        # Safety rule assertion: LOW confidence must NEVER route to AUTO-APPLY
        if gating_res["confidence_level"] == "LOW":
            self.assertNotEqual(gating_res["decision"], "AUTO-APPLY", "Stage 8 SAFETY FAIL: LOW confidence reached AUTO-APPLY!")

        # ── Stage 9: Retrieve KNN precedents ──────────────────────────────
        precedents = ls.get_similar_welds(conditions, k=3)
        self.assertIsInstance(precedents, list, "Stage 9 FAIL: KNN precedents must be a list.")
        if len(precedents) > 0:
            for p in precedents:
                self.assertIn("job_id", p, "Stage 9 FAIL: Missing job_id in precedent.")
                self.assertIn("similarity_pct", p, "Stage 9 FAIL: Missing similarity_pct in precedent.")
                self.assertIn("distance", p, "Stage 9 FAIL: Missing distance in precedent.")
                self.assertIn("outcome", p, "Stage 9 FAIL: Missing outcome in precedent.")

        # ── Stage 10: Generate adaptation result ───────────────────────────
        adapt_res = adapt.run_5_stage_closed_loop_adaptation(
            fixed_conditions=conditions, baseline_params=conditions, model=self.model
        )
        self.assertIn("stages_log", adapt_res, "Stage 10 FAIL: Missing stages_log.")
        self.assertGreaterEqual(len(adapt_res["stages_log"]), 5, "Stage 10 FAIL: Adaptation log must contain at least 5 entries.")
        self.assertIn("execution_status", adapt_res, "Stage 10 FAIL: Missing execution_status.")
        self.assertIn("action_plan", adapt_res, "Stage 10 FAIL: Missing action_plan.")

        # ── Stage 11: Generate QA export ────────────────────────────────────
        qa_csv = generate_weld_qa_record_csv(
            conditions=conditions,
            pred_outcome=pred_res,
            opt_outcome=opt_res,
            gating_outcome=gating_res,
            shap_sentences=sentences,
            wps_profile="Structural Steel (AWS D1.1 / ASME IX)",
            precedents=precedents
        )
        self.assertIsInstance(qa_csv, str, "Stage 11 FAIL: QA CSV must be a string.")
        self.assertIn("Timestamp", qa_csv, "Stage 11 FAIL: QA CSV missing Timestamp header.")
        self.assertIn("WPS_Profile", qa_csv, "Stage 11 FAIL: QA CSV missing WPS_Profile header.")

        qa_json_dict = {
            "timestamp": pd.Timestamp.now().isoformat(),
            "input_features": conditions,
            "derived_heat_input_kJ_mm": heat_input,
            "prediction_probability": pred_res["prob_pass"],
            "outcome": pred_res["label"],
            "confidence_level": gating_res["confidence_level"],
            "safety_gate_decision": gating_res["decision"],
            "shap_top_contributors": sentences,
            "recommended_parameters": rec_p,
            "constraint_checks": opt_res["wps_check"],
            "historical_precedents": precedents,
            "adaptation_status": gating_res["routing"]
        }
        qa_json_str = json.dumps(qa_json_dict)
        self.assertIsInstance(qa_json_str, str, "Stage 11 FAIL: QA JSON must be string.")
        parsed_qa = json.loads(qa_json_str)
        self.assertEqual(parsed_qa["outcome"], pred_res["label"], "Stage 11 FAIL: QA JSON outcome mismatch.")

        # ── Stage 12: Run the Digital Twin what-if scenario ────────────────
        gap_steps = np.linspace(0.0, 4.0, 41)
        sweep_results = []
        for g_val in gap_steps:
            dt_cond = dict(conditions, joint_gap_mm=float(g_val))
            dt_pred = ms.predict(dt_cond)
            sweep_results.append(dt_pred["prob_pass"])

        self.assertEqual(len(sweep_results), 41, "Stage 12 FAIL: Digital Twin sweep must contain 41 points.")
        for p in sweep_results:
            self.assertGreaterEqual(p, 0.0, "Stage 12 FAIL: Sweep prob < 0.")
            self.assertLessEqual(p, 1.0, "Stage 12 FAIL: Sweep prob > 1.")

        # ── Stage 13: Record the production decision ──────────────────────
        save_success = ls.add_production_record(
            features=conditions,
            recommendation=rec_p,
            prediction={"pass_probability": pred_res["prob_pass"], "prediction": pred_res["label"]},
            actual_outcome=1,
            log_path=self.test_log_path
        )
        self.assertTrue(save_success, "Stage 13 FAIL: Production record save failed.")
        self.assertTrue(os.path.exists(self.test_log_path), "Stage 13 FAIL: Production log file not created.")

        log_df = pd.read_csv(self.test_log_path)
        self.assertEqual(len(log_df), 1, "Stage 13 FAIL: Production log should contain 1 record.")
        self.assertEqual(log_df.iloc[0]["actual_outcome"], 1, "Stage 13 FAIL: Production log actual outcome mismatch.")

        stats = ls.get_production_statistics(log_path=self.test_log_path)
        self.assertEqual(stats["total_records"], 1, "Stage 13 FAIL: Stats total records mismatch.")
        self.assertEqual(stats["total_passes"], 1, "Stage 13 FAIL: Stats total passes mismatch.")


if __name__ == "__main__":
    unittest.main()
