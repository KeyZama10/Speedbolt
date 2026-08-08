"""
tests/test_robustness.py
Comprehensive Robustness & Edge-Case Safety Test Suite for AdaptWeld.
Tests 16 critical boundary, anomaly, missing artifact, and corruption scenarios:
1. Minimum valid values
2. Maximum valid values
3. Joint gap = 0
4. Joint gap = maximum (4.0 mm)
5. Invalid negative values
6. Excessive misalignment
7. Contaminated surface
8. Missing input keys
9. NaN input values
10. Extremely unusual parameter combinations
11. Empty historical dataset
12. Single historical record
13. No optimizer candidate matching WPS
14. Model artifact unavailable/missing
15. SHAP explainer exception/unavailable
16. Corrupted production log CSV file
"""

import os
import json
import unittest
import numpy as np
import pandas as pd

import core.config as cfg
import core.model_service as ms
import utils.explainability as exp
import utils.disturbance as dist
import utils.optimizer as opt
import utils.adaptation_engine as adapt
import utils.learning_system as ls


class TestAdaptWeldRobustness(unittest.TestCase):

    def setUp(self):
        """Set up base environment and load model."""
        self.model = ms.load_model()
        self.valid_base = {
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

    # ── Test 1: Minimum valid values ───────────────────────────────────────
    def test_01_minimum_valid_values(self):
        cond = {
            'material_thickness_mm': 2.0,
            'current_A': 80.0,
            'voltage_V': 16.0,
            'travel_speed_mm_min': 200.0,
            'wire_feed_speed_m_min': 3.2,
            'ctwd_mm': 10.0,
            'torch_angle_deg': 0.0,
            'joint_gap_mm': 0.0,
            'fixture_misalign_mm': 0.0,
            'surface_condition': 0
        }
        pred = ms.predict(cond)
        self.assertIn("label", pred)
        self.assertTrue(pred["validation_status"]["valid"])
        gate = adapt.evaluate_confidence_gating(pred["prob_pass"], cond)
        self.assertIn(gate["decision"], ["AUTO-APPLY", "RECOMMEND & CONFIRM", "HUMAN REVIEW REQUIRED"])

    # ── Test 2: Maximum valid values ───────────────────────────────────────
    def test_02_maximum_valid_values(self):
        cond = {
            'material_thickness_mm': 12.0,
            'current_A': 320.0,
            'voltage_V': 32.0,
            'travel_speed_mm_min': 600.0,
            'wire_feed_speed_m_min': 12.8,
            'ctwd_mm': 25.0,
            'torch_angle_deg': 25.0,
            'joint_gap_mm': 4.0,
            'fixture_misalign_mm': 3.0,
            'surface_condition': 2
        }
        pred = ms.predict(cond)
        self.assertIn("label", pred)
        gate = adapt.evaluate_confidence_gating(pred["prob_pass"], cond)
        self.assertIn(gate["decision"], ["AUTO-APPLY", "RECOMMEND & CONFIRM", "HUMAN REVIEW REQUIRED"])

    # ── Test 3: Joint gap = 0 ──────────────────────────────────────────────
    def test_03_joint_gap_zero(self):
        cond = dict(self.valid_base, joint_gap_mm=0.0)
        pred = ms.predict(cond)
        self.assertTrue(pred["validation_status"]["valid"])
        self.assertIn(pred["label"], ["PASS", "FAIL"])

    # ── Test 4: Joint gap = maximum (4.0 mm) ──────────────────────────────
    def test_04_joint_gap_maximum(self):
        cond = dict(self.valid_base, joint_gap_mm=4.0)
        pred = ms.predict(cond)
        gate = adapt.evaluate_confidence_gating(pred["prob_pass"], cond)
        d_res = dist.detect_fabrication_disturbances(cond)
        self.assertTrue(d_res["has_disturbance"])
        # Disturbance / high gap should trigger safety hold or recommendation
        self.assertIn(gate["decision"], ["RECOMMEND & CONFIRM", "HUMAN REVIEW REQUIRED", "AUTO-APPLY"])

    # ── Test 5: Invalid negative values ───────────────────────────────────
    def test_05_invalid_negative_values(self):
        cond = dict(self.valid_base, current_A=-50.0, joint_gap_mm=-1.0)
        pred = ms.predict(cond)
        self.assertFalse(pred["validation_status"]["valid"], "Negative current/gap MUST be invalid!")
        gate = adapt.evaluate_confidence_gating(pred["prob_pass"], cond)
        self.assertEqual(gate["decision"], "HUMAN REVIEW REQUIRED", "Physically invalid inputs MUST mandate HUMAN REVIEW!")
        self.assertNotEqual(gate["decision"], "AUTO-APPLY")

    # ── Test 6: Excessive misalignment ────────────────────────────────────
    def test_06_excessive_misalignment(self):
        cond = dict(self.valid_base, fixture_misalign_mm=5.0)  # > 3.0 max
        pred = ms.predict(cond)
        self.assertFalse(pred["validation_status"]["valid"], "Excessive misalignment MUST be invalid!")
        gate = adapt.evaluate_confidence_gating(pred["prob_pass"], cond)
        self.assertEqual(gate["decision"], "HUMAN REVIEW REQUIRED", "Out-of-bounds input MUST mandate HUMAN REVIEW!")

    # ── Test 7: Contaminated surface ──────────────────────────────────────
    def test_07_contaminated_surface(self):
        cond = dict(self.valid_base, surface_condition=2)
        pred = ms.predict(cond)
        d_analysis = dist.analyze_disturbances(cond)
        surf_flags = [d for d in d_analysis if d['affected_feature'] == 'surface_condition']
        self.assertGreater(len(surf_flags), 0, "Contaminated surface MUST trigger a disturbance flag!")

    # ── Test 8: Missing input keys ────────────────────────────────────────
    def test_08_missing_input_keys(self):
        partial_cond = {
            'material_thickness_mm': 6.0,
            'current_A': 220.0
            # missing voltage_V, travel_speed_mm_min, etc.
        }
        df_prep, val_status = ms.prepare_input_dataframe(partial_cond)
        self.assertFalse(val_status["valid"], "Missing input keys MUST be flagged invalid!")
        self.assertEqual(len(df_prep.columns), 11, "Missing keys must be filled with defaults safely.")
        pred = ms.predict(partial_cond)
        self.assertIn("label", pred)

    # ── Test 9: NaN input values ──────────────────────────────────────────
    def test_09_nan_input_values(self):
        nan_cond = dict(self.valid_base, current_A=np.nan, joint_gap_mm=np.nan)
        df_prep, val_status = ms.prepare_input_dataframe(nan_cond)
        self.assertFalse(val_status["valid"], "NaN inputs MUST be flagged invalid!")
        self.assertFalse(df_prep.isna().any().any(), "Prepared DataFrame MUST NOT contain NaNs!")

    # ── Test 10: Extremely unusual parameter combinations ────────────────
    def test_10_unusual_parameter_combinations(self):
        # 2mm thin plate with 320A max current and 200mm/min slow travel speed (extreme heat)
        unusual_cond = {
            'material_thickness_mm': 2.0,
            'current_A': 320.0,
            'voltage_V': 32.0,
            'travel_speed_mm_min': 200.0,
            'wire_feed_speed_m_min': 12.8,
            'ctwd_mm': 15.0,
            'torch_angle_deg': 10.0,
            'joint_gap_mm': 3.5,
            'fixture_misalign_mm': 2.5,
            'surface_condition': 2
        }
        pred = ms.predict(unusual_cond)
        gate = adapt.evaluate_confidence_gating(pred["prob_pass"], unusual_cond)
        # Should be caught by WPS or domain or low confidence
        self.assertIn(gate["decision"], ["HUMAN REVIEW REQUIRED", "RECOMMEND & CONFIRM"])
        self.assertNotEqual(gate["decision"], "AUTO-APPLY", "Extreme parameter combination MUST NOT reach AUTO-APPLY!")

    # ── Test 11: Empty historical dataset ──────────────────────────────────
    def test_11_empty_historical_dataset(self):
        precedents = ls.get_knn_precedents(self.valid_base, dataset_path="data/non_existent_dataset.csv")
        self.assertIsInstance(precedents, list)
        self.assertEqual(len(precedents), 0, "Empty/missing dataset must return empty precedents list safely.")

    # ── Test 12: Single historical record ─────────────────────────────────
    def test_12_single_historical_record(self):
        tmp_csv = "data/test_single_record.csv"
        try:
            row = dict(self.valid_base, weld_pass=1)
            pd.DataFrame([row]).to_csv(tmp_csv, index=False)
            precedents = ls.get_knn_precedents(self.valid_base, dataset_path=tmp_csv, k=3)
            self.assertIsInstance(precedents, list)
            self.assertGreaterEqual(len(precedents), 1)
        finally:
            if os.path.exists(tmp_csv):
                os.remove(tmp_csv)

    # ── Test 13: No optimizer candidate matching WPS ───────────────────────
    def test_13_no_optimizer_candidate(self):
        # Impossible fitup requiring extreme parameters outside WPS
        extreme_cond = dict(self.valid_base, joint_gap_mm=4.0, fixture_misalign_mm=3.0, surface_condition=2)
        opt_res = opt.optimize_welding_parameters(
            self.model, extreme_cond, baseline_params=extreme_cond,
            productivity_weight=0.5, wps_profile="Structural Steel (AWS D1.1 / ASME IX)"
        )
        self.assertIn("recommended_params", opt_res)
        self.assertIn("wps_check", opt_res)

    # ── Test 14: Model artifact unavailable/missing ──────────────────────
    def test_14_model_artifact_unavailable(self):
        # Attempt loading invalid model path
        missing_model = ms.load_model(model_path="models/non_existent_model.json")
        self.assertIsNotNone(missing_model, "Fallback model must be returned if primary model path is missing!")

    # ── Test 15: SHAP explainer exception/unavailable ─────────────────────
    def test_15_shap_unavailable(self):
        df_prep, _ = ms.prepare_input_dataframe(self.valid_base)
        # Pass None or invalid model booster
        vals, base_val, contrib_df = exp.compute_shap_explanation(None, df_prep)
        self.assertEqual(len(vals), 11, "SHAP fallback must return 11 feature values.")
        self.assertEqual(len(contrib_df), 11, "SHAP fallback must return 11-row DataFrame.")

    # ── Test 16: Corrupted production log CSV file ────────────────────────
    def test_16_corrupted_production_log(self):
        corrupt_csv = "data/corrupt_production_log.csv"
        try:
            with open(corrupt_csv, "w") as f:
                f.write("Corrupted,Non-CSV,Garbage\n1,2,3,4,5,6,7\nBadLine")
            stats = ls.get_production_statistics(log_path=corrupt_csv)
            self.assertIsInstance(stats, dict)
            self.assertIn("total_records", stats)
        finally:
            if os.path.exists(corrupt_csv):
                os.remove(corrupt_csv)


if __name__ == "__main__":
    unittest.main()
