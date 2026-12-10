"""Verify selected-action return reconstruction and quantile diagnostics."""

import importlib.util
import unittest
from types import SimpleNamespace

from experiments.analysis.sv_load_return_calibration import distribution_statistics, evaluate_decision
from risk_aware_v2x.agents.transitions import DecisionTransition, EpisodeAccounting

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    from experiments.run_sv_load_return_audit import DecisionReturnAudit


@unittest.skipUnless(HAS_TORCH, "install the optional learning dependencies to test replay")
class SVLoadReturnAuditTests(unittest.TestCase):
    def setUp(self):
        agent = SimpleNamespace(config=SimpleNamespace(gamma_per_slot=1., atom_count=51))
        self.audit = DecisionReturnAudit(agent)
        self.first = self.transition(owner=1, slot=2, duration=4, cost=0.25, terminal=False)
        self.second = self.transition(owner=1, slot=6, duration=4, cost=1.5, terminal=True)
        self.other_owner = self.transition(owner=2, slot=4, duration=6, cost=2.5, terminal=True)
        prefix, closed, total = {1: .1, 2: .4, 3: .2}, {1: 1.75, 2: 2.5, 3: 0.}, {1: 1.85, 2: 2.9, 3: .2}
        self.accounting = EpisodeAccounting(prefix, prefix, closed, closed, total, total)
        for transition in (self.first, self.second, self.other_owner):
            self.audit.decisions[(transition.observation.user_vehicle_id, transition.start_slot)] = {
                "action": transition.action,
            }

    @staticmethod
    def transition(*, owner, slot, duration, cost, terminal):
        obs = SimpleNamespace(user_vehicle_id=owner)
        return DecisionTransition(obs, 0, slot, duration, cost, cost, 0. if terminal else 1.,
                                  None if terminal else obs, terminal)

    def test_return_includes_same_owner_suffix_and_excludes_prefix_and_other_owner(self):
        self.audit.record_transitions((self.first, self.other_owner, self.second))
        self.audit.finish(self.accounting, elapsed_slots=10)
        decisions = self.audit.decisions
        self.assertEqual(decisions[1, 2]["decision_interval_cost"], .25)
        self.assertEqual(decisions[1, 2]["realized_remaining_cost"], 1.75)
        self.assertEqual(decisions[1, 6]["realized_remaining_cost"], 1.5)
        self.assertEqual(decisions[2, 4]["realized_remaining_cost"], 2.5)
        self.assertTrue(decisions[1, 2]["first_owner_decision"])
        self.assertFalse(decisions[1, 6]["first_owner_decision"])
        self.assertTrue(decisions[1, 6]["terminal_interval"])

    def test_incomplete_or_discontinuous_intervals_fail(self):
        self.audit.record_transitions((self.first, self.other_owner))
        with self.assertRaisesRegex(ValueError, "no closed transition"):
            self.audit.finish(self.accounting, elapsed_slots=10)
        short = self.transition(owner=1, slot=6, duration=3, cost=1.5, terminal=True)
        self.audit.record_transitions((short,))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.audit.finish(self.accounting, elapsed_slots=10)


class SVLoadCalibrationTests(unittest.TestCase):
    def test_empirical_var_and_fractional_tail_use_sorted_atoms(self):
        atoms = list(reversed(range(51)))
        prediction, var, tail, loss = distribution_statistics(atoms)
        self.assertEqual((prediction, var, loss), (25., 45, None))
        self.assertAlmostEqual(tail, (50 + 49 + 48 + 47 + 46 + .1 * 45) / 5.1)

    def test_pinball_and_coverage_use_realized_return_of_selected_action(self):
        def option(action, pred):
            return {"action": action, "score": pred, "mean_cost": pred, "upper_cvar_cost": pred,
                    "quantile_costs": [pred] * 51}

        chosen = option(1, 1.)
        decision = {"action": 1, "valid_actions": [option(0, 2.), chosen], "realized_remaining_cost": 3.}
        result = evaluate_decision(decision, weight=.5)
        self.assertEqual(result["underestimation"], 2.)
        self.assertEqual(result["chosen_score_margin"], 1.)
        self.assertAlmostEqual(result["mean_pinball"], 1.)
        self.assertFalse(result["var90_covered"])
        decision["realized_remaining_cost"] = 1.
        self.assertTrue(evaluate_decision(decision, weight=.5)["var90_covered"])
        chosen["score"] = .9
        with self.assertRaisesRegex(ValueError, "stored score"):
            evaluate_decision(decision, weight=.5)
