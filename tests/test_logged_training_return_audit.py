"""By-hand individual returns and read-only historical prediction diagnostics."""
import copy
import hashlib
import importlib.util
import json
import math
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))
if HAS_LEARNING:
    import torch
    from experiments.run_logged_training_return_audit import (
        reconstruct_logged_returns, prediction_return_statistics,
        audit_logged_training_returns, run_logged_training_return_study, _prediction_report,
    )
    from experiments.run_learning_budget_session import run_learning_budget_session
    from experiments.run_return_scope_audit import _same_state
    from experiments.run_training_input_audit import _global_state
    from risk_aware_v2x.agents import EncodedObservation, ObservationEncoder, DecisionTransition, FeatureScales
    from risk_aware_v2x.agents.neural import NeuralCostAgent, AgentConfig
    from risk_aware_v2x.agents.replay import ReplayBuffer
    from risk_aware_v2x.environment import SlottedEnvironment
    from test_learning_budget_session import budget_fixture
    from test_budget_training_input_audit import snapshot


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies")
class LoggedReturnFormulaTests(unittest.TestCase):
    def fixture(self, gamma=1.):
        encoder = ObservationEncoder(max_server_vehicles=1, scales=FeatureScales())
        def obs(uid, task):
            return EncodedObservation(3, (0.,) * encoder.dimension, (True, True), uid, task)
        first, second, other = obs(1, 1), obs(1, 2), obs(2, 1)
        samples = (
            DecisionTransition(first, 0, 2, 3, 1., 1., gamma ** 3, second, False),
            DecisionTransition(second, 1, 5, 1, 2., 2., 0., None, True),
            DecisionTransition(other, 0, 0, 6, 5., 5., 0., None, True),
        )
        discounted = gamma ** 2 + gamma ** 5 * 2.
        accounting = {
            "prefix_cost": {"1": 4., "2": 0.}, "closed_transition_cost": {"1": 3., "2": 5.},
            "total_cost": {"1": 7., "2": 5.},
            "discounted_prefix_cost": {"1": 4., "2": 0.},
            "discounted_closed_transition_cost": {"1": discounted, "2": 5.},
            "discounted_total_cost": {"1": 4. + discounted, "2": 5.},
        }
        cohort = {"episode_indices": [0], "keys": [[0, 1, 1], [0, 1, 2], [0, 2, 1]]}
        episode = {"training": True, "elapsed_slots": 6, "accounting": accounting,
                   "actions": [{"slot": s.start_slot, "user_vehicle_id": s.observation.user_vehicle_id,
                                "task_id": s.observation.task_id, "action": s.action, "epsilon": .05} for s in samples],
                   "metrics": {"total_cost": 12.}}
        return samples, cohort, {0: episode}

    def test_undiscounted_owner_return_excludes_prefix_and_other_user(self):
        samples, cohort, episodes = self.fixture()
        rows, chains = reconstruct_logged_returns(samples, cohort, episodes, gamma_per_slot=1.)
        self.assertEqual([r["logged_behavior_return"] for r in rows], [3., 2., 5.])
        self.assertEqual([r["remaining_owner_decisions"] for r in rows], [2, 1, 1])
        self.assertEqual(chains[0]["first_logged_return"], 7. - 4.)
        self.assertEqual(chains[0]["absolute_discounted_closed_cost"], 3.)

    def test_irregular_semimarkov_discount_and_absolute_ledger(self):
        samples, cohort, episodes = self.fixture(.5)
        rows, chains = reconstruct_logged_returns(samples, cohort, episodes, gamma_per_slot=.5)
        self.assertEqual(rows[0]["logged_behavior_return"], 1.25)
        self.assertEqual(chains[0]["absolute_discounted_closed_cost"], .3125)
        self.assertEqual(.5 ** 2 * rows[0]["logged_behavior_return"], .3125)

    def test_zero_gamma_and_user_without_decisions(self):
        samples, cohort, episodes = self.fixture(0.)
        for name in episodes[0]["accounting"]:
            episodes[0]["accounting"][name]["3"] = 0.
        rows, chains = reconstruct_logged_returns(samples, cohort, episodes, gamma_per_slot=0.)
        self.assertEqual(rows[0]["logged_behavior_return"], 1.)
        self.assertEqual(chains[-1]["decisions"], 0)
        self.assertIsNone(chains[-1]["first_logged_return"])

    def test_chain_gaps_state_mismatch_and_premature_terminal_rejected(self):
        samples, cohort, episodes = self.fixture()
        for changed in (replace(samples[0], duration_slots=2),
                        replace(samples[0], next_observation=replace(samples[1].observation, values=(1.,) * len(samples[1].observation.values))),
                        replace(samples[0], terminated=True, next_observation=None, bootstrap_discount=0.)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                reconstruct_logged_returns((changed, *samples[1:]), cohort, episodes, gamma_per_slot=1.)
        changed = replace(samples[1], terminated=False, next_observation=samples[1].observation, bootstrap_discount=1.)
        with self.assertRaises(ValueError):
            reconstruct_logged_returns((samples[0], changed, samples[2]), cohort, episodes, gamma_per_slot=1.)

    def test_wrong_action_clock_discount_and_incomplete_cohort_rejected(self):
        samples, cohort, episodes = self.fixture()
        for changed in (replace(samples[0], action=1), replace(samples[0], start_slot=1),
                        replace(samples[0], bootstrap_discount=.5), replace(samples[0], discounted_cost=.5)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                reconstruct_logged_returns((changed, *samples[1:]), cohort, episodes, gamma_per_slot=1.)
        with self.assertRaises(ValueError):
            reconstruct_logged_returns(samples[:2], {**cohort, "keys": cohort["keys"][:2]}, episodes, gamma_per_slot=1.)
        with self.assertRaises(ValueError):
            reconstruct_logged_returns(samples, cohort, {}, gamma_per_slot=1.)

    def test_ledger_training_flag_and_gamma_guards(self):
        samples, cohort, episodes = self.fixture()
        for name in episodes[0]["accounting"]:
            changed = copy.deepcopy(episodes)
            changed[0]["accounting"][name]["1"] += .5
            with self.subTest(ledger=name), self.assertRaises(ValueError):
                reconstruct_logged_returns(samples, cohort, changed, gamma_per_slot=1.)
        changed = copy.deepcopy(episodes)
        changed[0]["training"] = False
        with self.assertRaises(ValueError):
            reconstruct_logged_returns(samples, cohort, changed, gamma_per_slot=1.)
        for gamma in (-.1, 1.1, math.nan, math.inf, True, "1"):
            with self.subTest(gamma=gamma), self.assertRaises(ValueError):
                reconstruct_logged_returns(samples, cohort, episodes, gamma_per_slot=gamma)

    def test_pinball_residual_and_marginal_coverage_by_hand(self):
        result = prediction_return_statistics([[0., 2.], [0., 2.]], [1., 3.])
        self.assertEqual(result["mean_pinball_loss_vs_logged_behavior_return"], .5)
        self.assertEqual(result["signed_prediction_mean_minus_logged_return"]["mean"], -1.)
        self.assertEqual(result["signed_prediction_mean_minus_logged_return"]["rms"], math.sqrt(2.))
        self.assertEqual(result["mean_absolute_mean_return_discrepancy"], 1.)
        low, high = result["marginal_quantile_coverage"]
        self.assertEqual((low["tau"], low["strict_below_fraction"], low["inclusive_below_fraction"]), (.25, 0., 0.))
        self.assertEqual((high["tau"], high["strict_below_fraction"], high["inclusive_below_fraction"]), (.75, .5, .5))
        self.assertEqual(result["max_marginal_coverage_gap"], .25)

    def test_exact_ties_and_unsorted_quantile_indices(self):
        tied = prediction_return_statistics([[1., 1.]], [1.])
        self.assertEqual(tied["mean_pinball_loss_vs_logged_behavior_return"], 0.)
        self.assertEqual(tied["max_marginal_coverage_gap"], 0.)
        self.assertTrue(all(c["ties"] == 1 and c["strict_below_fraction"] == 0. and c["inclusive_below_fraction"] == 1.
                            for c in tied["marginal_quantile_coverage"]))
        self.assertEqual(prediction_return_statistics([[2., 0.]], [1.])["mean_pinball_loss_vs_logged_behavior_return"], .75)

    def test_invalid_prediction_shapes_and_nonfinite_inputs_rejected(self):
        for predictions, returns in (([], []), ([[]], [1.]), ([[1.], [1., 2.]], [1., 2.]),
                                     ([[math.nan]], [1.]), ([[True]], [1.]), ([[1.]], [-1.]),
                                     ([[1.]], [math.inf]), ([[1.]], [True]), ([[1.]], [])):
            with self.subTest(predictions=predictions, returns=returns), self.assertRaises(ValueError):
                prediction_return_statistics(predictions, returns)

    def test_predictions_gather_historical_action_even_when_current_choice_differs(self):
        samples, cohort, episodes = self.fixture()
        logged, _ = reconstruct_logged_returns(samples, cohort, episodes, gamma_per_slot=1.)
        encoder = ObservationEncoder(max_server_vehicles=1, scales=FeatureScales())
        agent = NeuralCostAgent(AgentConfig(algorithm="qr_dqn_cvar", hidden_sizes=(), num_quantiles=2,
            batch_size=2, replay_capacity=4, learning_starts=2), encoder, seed=8)
        with torch.no_grad():
            for p in agent.online.parameters():
                p.zero_()
            agent.online.layers[-1].bias.copy_(torch.tensor([3., 1., 2.2, 2.2]))
        report = _prediction_report(agent, samples, logged)
        self.assertEqual(report["rows"][0]["recorded_action_quantiles"], [3., 1.])
        self.assertEqual(report["rows"][0]["current_configured_action"], 1)
        self.assertFalse(report["rows"][0]["current_action_matches_historical"])
        self.assertAlmostEqual(report["rows"][0]["predicted_recorded_action_upper_cvar"], 3.)
        self.assertEqual(report["statistics"]["current_choice_matches_historical"]["samples"], 1)
        self.assertEqual(report["statistics"]["current_choice_differs_from_historical"]["samples"], 2)


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies")
class LoggedReturnSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.study = cls.root / "study"
        cls.plan, cls.scenes = budget_fixture()
        for variant in cls.plan.variants:
            for algorithm in cls.plan.learning.algorithms:
                run_learning_budget_session(output_directory=cls.session(variant, algorithm), protocol=cls.plan,
                    scenarios=cls.scenes, variant=variant, algorithm=algorithm, max_additional_episodes=6)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def session(cls, variant="linear_v3", algorithm="qr_dqn_cvar"):
        return cls.study / variant / algorithm / "seed-11"

    def audit(self, **kwargs):
        return audit_logged_training_returns(session_directory=self.session(), plan=self.plan,
            scenarios=self.scenes, cohort_episodes=2, **kwargs)

    def test_full_grid_and_all_source_model_rng_states_unchanged(self):
        before, rng = snapshot(self.study), _global_state()
        output = self.root / "diagnostics"
        forbidden = AssertionError("no act/sample/update/simulation allowed")
        with patch.object(NeuralCostAgent, "act", side_effect=forbidden), \
             patch.object(NeuralCostAgent, "observe", side_effect=forbidden), \
             patch.object(NeuralCostAgent, "learn", side_effect=forbidden), \
             patch.object(ReplayBuffer, "sample", side_effect=forbidden), \
             patch.object(torch.Tensor, "backward", side_effect=forbidden), \
             patch.object(torch.optim.Adam, "step", side_effect=forbidden), \
             patch.object(SlottedEnvironment, "step", side_effect=forbidden), \
             patch("experiments.run_learning_budget_session.generate_scenario", side_effect=forbidden):
            manifest = run_logged_training_return_study(study_directory=self.study, output_directory=output,
                plan=self.plan, scenarios=self.scenes, cohort_episodes=2)
        self.assertEqual(len(manifest["reports"]), 4)
        self.assertEqual(before, snapshot(self.study))
        self.assertTrue(_same_state(rng, _global_state()))
        for row in manifest["reports"]:
            self.assertEqual(hashlib.sha256((output / row["path"]).read_bytes()).hexdigest(), row["sha256"])
            report = json.loads((output / row["path"]).read_text())
            self.assertEqual(report["cohort"]["episode_indices"], [4, 5])
            self.assertEqual(len(report["cohort"]["keys"]), 12)
            self.assertTrue(all(report["mutation_checks"].values()))
            self.assertFalse(any(report["flags"].values()))
            initial, final = report["initial_network"], report["final_network"]
            self.assertEqual([r["logged_behavior_return"] for r in initial["rows"]],
                             [r["logged_behavior_return"] for r in final["rows"]])
            for network in (initial, final):
                stats = network["statistics"]
                self.assertEqual(stats["all"]["samples"], 12)
                self.assertEqual(stats["terminal"]["samples"] + stats["nonterminal"]["samples"], 12)
                self.assertEqual(stats["current_choice_matches_historical"]["samples"] + stats["current_choice_differs_from_historical"]["samples"], 12)
                self.assertTrue(all(r["current_action_matches_historical"] == (r["current_configured_action"] == r["historical_action"])
                                    for r in network["rows"]))
            for chain in report["owner_chains"]:
                if chain["decisions"]:
                    self.assertAlmostEqual(chain["first_logged_return"], chain["total_cost"] - chain["prefix_cost"])

    def test_validation_outcomes_cannot_change_returns_or_predictions(self):
        original = self.audit()
        copied = self.root / "changed-validation"
        shutil.copytree(self.session(), copied)
        final = sorted((copied / "steps").iterdir())[-1]
        path = final / "report.json"
        report = json.loads(path.read_text())
        report["validation"]["nominal"][0]["metrics"]["total_cost"] = 1e250
        path.write_text(json.dumps(report))
        commit_path = final / "commit.json"
        commit = json.loads(commit_path.read_text())
        commit["artifacts"]["report.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
        commit_path.write_text(json.dumps(commit))
        changed = audit_logged_training_returns(session_directory=copied, plan=self.plan, scenarios=self.scenes, cohort_episodes=2)
        for key in ("cohort", "owner_chains", "logged_returns_sha256", "initial_network", "final_network"):
            self.assertEqual(original[key], changed[key])

    def test_explicit_source_cohort_and_exclusive_outside_output_guards(self):
        for kwargs in ({"expected_source": "0" * 64}, {"expected_cohort": "0" * 64},
                       {"output_path": self.session() / "forbidden.json"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.audit(**kwargs)
        existing = self.root / "existing.json"
        existing.write_text("preserve")
        with self.assertRaises(ValueError):
            self.audit(output_path=existing)
        self.assertEqual(existing.read_text(), "preserve")
        with self.assertRaises(ValueError):
            run_logged_training_return_study(study_directory=self.study, output_directory=self.study / "inside",
                plan=self.plan, scenarios=self.scenes, cohort_episodes=2)

    def test_corrupt_checkpoint_and_incorrect_loaded_metadata_rejected(self):
        copied = self.root / "corrupt"
        shutil.copytree(self.session(), copied)
        next((copied / "steps").glob("*/agent.pt")).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            audit_logged_training_returns(session_directory=copied, plan=self.plan, scenarios=self.scenes, cohort_episodes=2)
        original = NeuralCostAgent.load_checkpoint
        def wrong(*args, **kwargs):
            agent, metadata = original(*args, **kwargs)
            return agent, {**metadata, "step_index": -1}
        with patch.object(NeuralCostAgent, "load_checkpoint", side_effect=wrong), self.assertRaises(ValueError):
            self.audit()


if __name__ == "__main__":
    unittest.main()
