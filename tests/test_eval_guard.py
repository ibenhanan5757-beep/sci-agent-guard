"""Offline unit tests for sci_agent_guard.eval_guard."""
from __future__ import annotations

import unittest

from sci_agent_guard.eval_guard import (
    aggregate_judge_panels,
    blind_shuffle,
    decide_loop,
    normalize_score,
    score_pairwise_abba,
)


class TestEvalGuard(unittest.TestCase):
    def test_blind_shuffle_is_deterministic_by_seed(self) -> None:
        ids = [f"I{i:02d}" for i in range(1, 30)]
        a = blind_shuffle(ids, seed=42)
        b = blind_shuffle(ids, seed=42)
        c = blind_shuffle(ids, seed=99)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(a[0]["label"], "A")
        self.assertEqual(a[26]["label"], "AA")

    def test_aggregate_judge_panels_median_and_majority_gate(self) -> None:
        panels = [
            {
                "judge": "J1",
                "defended": "I1",
                "scores": [
                    {"id": "I1", "passed_gate": True, "total": 8.4, "criteria": {"K1": 8, "K2": 9}},
                    {"id": "I2", "passed_gate": False, "total": 9.0, "criteria": {"K1": 9, "K2": 9}},
                ],
            },
            {
                "judge": "J2",
                "scores": [
                    {"id": "I1", "passed_gate": True, "total": 8.6, "criteria": {"K1": 8.5, "K2": 8.5}},
                    {"id": "I2", "passed_gate": False, "total": 8.8, "criteria": {"K1": 8, "K2": 8}},
                ],
            },
            {
                "judge": "J3",
                "scores": [
                    {"id": "I1", "passed_gate": True, "total": 8.0, "criteria": {"K1": 8, "K2": 8}},
                    {"id": "I2", "passed_gate": True, "total": 9.2, "criteria": {"K1": 9, "K2": 9}},
                ],
            },
        ]
        res = aggregate_judge_panels(panels)
        self.assertEqual(res[0]["id"], "I1")
        self.assertEqual(res[0]["median"], 8.4)
        self.assertFalse(res[0]["disqualified"])
        self.assertTrue(res[1]["disqualified"])

    def test_score_pairwise_abba_turns_position_bias_into_tie(self) -> None:
        comps = [
            {"a": "X", "b": "Y", "winner": "X"},
            {"a": "Y", "b": "X", "winner": "Y"},
            {"a": "X", "b": "Z", "winner": "X"},
            {"a": "Z", "b": "X", "winner": "X"},
        ]
        res = score_pairwise_abba(comps)
        self.assertTrue(res["position_bias_warning"])
        pts = {r["id"]: r["points"] for r in res["ranking"]}
        self.assertEqual(pts["X"], 1.5)
        self.assertEqual(pts["Y"], 0.5)
        self.assertEqual(pts["Z"], 0.0)

    def test_normalize_score_scales_hundreds(self) -> None:
        self.assertEqual(normalize_score(84), 8.4)
        self.assertEqual(normalize_score(8.4), 8.4)
        self.assertIsNone(normalize_score("bad"))

    def test_decide_loop_score_drop_triggers_peak_rollback(self) -> None:
        hist = [
            {"round": 1, "score": 7.4, "critical": 1, "major": 3, "new_issues": 4, "resolved_issues": 0},
            {"round": 2, "score": 8.1, "critical": 0, "major": 3, "new_issues": 1, "resolved_issues": 3},
            {"round": 3, "score": 7.7, "critical": 0, "major": 4, "new_issues": 3, "resolved_issues": 2},
        ]
        res = decide_loop(hist, mode="standard")
        self.assertEqual(res["action"], "STOP")
        self.assertEqual(res["best_round"], 2)
        self.assertTrue(res["rollback_needed"])

    def test_decide_loop_oscillation_and_cross_family_guard(self) -> None:
        hist = [
            {"round": 1, "score": 7.6, "critical": 0, "major": 6, "model_family": "Hydrogen"},
            {"round": 2, "score": 7.7, "critical": 0, "major": 6, "model_family": "Neon"},
        ]
        res = decide_loop(hist, mode="standard")
        self.assertTrue(res["history"][1]["cross_family_boundary"])
        self.assertEqual(res["action"], "CONTINUE")

        osc = [
            {"round": 1, "score": 7.1, "critical": 0, "major": 6, "new_issues": 4, "resolved_issues": 0},
            {"round": 2, "score": 7.6, "critical": 0, "major": 6, "new_issues": 4, "resolved_issues": 3},
        ]
        res2 = decide_loop(osc, mode="standard")
        self.assertEqual(res2["action"], "STOP")
        self.assertIn("oscillation", res2["reason"])

    def test_decide_loop_max_mode_strict_exit_and_emergency_round(self) -> None:
        hist = [
            {"round": 1, "score": 7.0, "critical": 1, "major": 3},
            {"round": 2, "score": 7.8, "critical": 1, "major": 2},
            {"round": 3, "score": 8.2, "critical": 1, "major": 1},
        ]
        res = decide_loop(hist, mode="max")
        # cap = 3 + 1 because critical > 0 at round 3
        self.assertEqual(res["action"], "CONTINUE")

        hist.append({"round": 4, "score": 8.5, "critical": 0, "major": 1, "below_floor": 0})
        res2 = decide_loop(hist, mode="max")
        self.assertEqual(res2["action"], "STOP")
        self.assertEqual(res2["best_round"], 4)

    def test_decide_loop_plateau_and_budget_cap(self) -> None:
        plateau = [
            {"round": 1, "score": 7.2, "critical": 0, "major": 6},
            {"round": 2, "score": 7.3, "critical": 0, "major": 6},
        ]
        res = decide_loop(plateau, mode="standard")
        self.assertEqual(res["action"], "STOP")
        self.assertIn("plateau", res["reason"])

        budget = [
            {"round": 1, "score": 6.5, "critical": 0, "major": 7},
            {"round": 2, "score": 7.4, "critical": 0, "major": 6},
        ]
        res2 = decide_loop(budget, mode="budget")
        self.assertEqual(res2["action"], "STOP")
        self.assertIn("cap", res2["reason"])

    def test_decide_loop_invalid_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            decide_loop([{"round": 1, "score": 7.0}], mode="unknown")

    def test_decide_loop_allows_dip_when_critical_resolved(self) -> None:
        hist = [
            {"round": 1, "score": 8.5, "critical": 1, "major": 2, "below_floor": 0},
            {"round": 2, "score": 7.5, "critical": 0, "major": 6, "below_floor": 0},
        ]
        res = decide_loop(hist, mode="standard")
        self.assertEqual(res["action"], "CONTINUE")
        self.assertTrue(res["history"][1]["critical_resolved_boundary"])

    def test_score_pairwise_abba_catches_symmetric_canceling_flips(self) -> None:
        comps = [
            {"a": "A1", "b": "B1", "winner": "A1"},
            {"a": "B1", "b": "A1", "winner": "B1"},
            {"a": "A2", "b": "B2", "winner": "A2"},
            {"a": "B2", "b": "A2", "winner": "B2"},
            {"a": "A3", "b": "B3", "winner": "B3"},
            {"a": "B3", "b": "A3", "winner": "A3"},
            {"a": "A4", "b": "B4", "winner": "B4"},
            {"a": "B4", "b": "A4", "winner": "A4"},
        ]
        res = score_pairwise_abba(comps)
        self.assertEqual(res["consistent_pairs"], 0)
        self.assertEqual(res["consistency_rate"], 0.0)
        self.assertEqual(res["flip_rate"], 1.0)
        self.assertEqual(res["position_bias_rate"], 0.5)
        self.assertFalse(res["position_bias_warning"])
        self.assertTrue(res["order_instability_warning"])

    def test_decide_loop_zero_new_zero_resolved_does_not_oscillate(self) -> None:
        hist = [
            {"round": 1, "score": 7.1, "critical": 0, "major": 6, "new_issues": 0, "resolved_issues": 0},
            {"round": 2, "score": 7.6, "critical": 0, "major": 6, "new_issues": 0, "resolved_issues": 0},
        ]
        res = decide_loop(hist, mode="standard")
        self.assertEqual(res["action"], "CONTINUE")


if __name__ == "__main__":
    unittest.main()
