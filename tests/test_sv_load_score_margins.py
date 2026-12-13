"""Verify the score margin and the identity of both V2V alternatives."""

import unittest

from notebooks.analyze_sv_load_score_margins import _statistics, decision_margin
from experiments.analysis.sv_load_return_calibration import distribution_statistics


def option(action, atoms):
    mean, _, tail, _ = distribution_statistics(atoms)
    return {"action": action, "mean_cost": mean, "upper_cvar_cost": tail,
            "score": .5 * (mean + tail), "quantile_costs": atoms}


class SVLoadScoreMarginTests(unittest.TestCase):
    def test_best_v2v_by_final_score_can_differ_from_displaced_v2v(self):
        rows = [option(0, [1.] * 51), option(1, [.5] * 46 + [2.] * 5), option(2, [1.01] * 51)]
        group, metrics = decision_margin({"action": 0, "valid_actions": rows, "realized_remaining_cost": 1.})
        self.assertEqual(group, "to_mec")
        self.assertAlmostEqual(metrics["margin_against_best_opposite_route"], .01)
        self.assertAlmostEqual(metrics["margin_against_displaced_destination"], rows[1]["score"] - 1.)
        self.assertGreater(metrics["mean_cost_premium_against_displaced"], 0.)
        self.assertFalse(metrics["best_opposite_route_is_displaced_destination"])
        self.assertEqual(_statistics([metrics])["below_margin_threshold"]["0.05"], 1)

    def test_can_switch_away_from_mec(self):
        rows = [option(0, [.5] * 46 + [2.] * 5), option(1, [1.] * 51)]
        group, metrics = decision_margin({"action": 1, "valid_actions": rows, "realized_remaining_cost": 1.})
        self.assertEqual(group, "from_mec")
        self.assertAlmostEqual(metrics["margin_against_best_opposite_route"], rows[0]["score"] - 1.)
        self.assertTrue(metrics["best_opposite_route_is_displaced_destination"])

    def test_mask_forced_mec_has_no_switch_margin(self):
        decision = {"action": 0, "valid_actions": [option(0, [1.] * 51)], "realized_remaining_cost": 1.}
        self.assertEqual(decision_margin(decision), ("unchanged_mec_group", None))
        self.assertEqual(_statistics([]), {"switches": 0})
