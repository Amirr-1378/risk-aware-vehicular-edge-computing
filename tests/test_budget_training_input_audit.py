"""Training-cohort chronology, numerical formulas and immutable budget audits."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))
if HAS_LEARNING:
    import torch
    from experiments.run_budget_training_input_audit import (
        select_training_cohort, quantile_decision_diagnostics,
        audit_budget_training_session, run_budget_training_input_study, _contract, training_records,
    )
    from experiments.run_learning_budget_session import run_learning_budget_session
    from experiments.run_return_scope_audit import _same_state
    from experiments.run_training_input_audit import _global_state, _agent_state
    from experiments.session_journal import inspect_session
    from risk_aware_v2x.agents import EncodedObservation, ObservationEncoder, DecisionTransition, FeatureScales
    from risk_aware_v2x.agents.neural import AgentConfig, NeuralCostAgent
    from risk_aware_v2x.agents.replay import ReplayBuffer
    from risk_aware_v2x.environment import SlottedEnvironment
    from test_learning_budget_session import budget_fixture


def snapshot(path):
    return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file()}


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies")
class BudgetTrainingNumericsTests(unittest.TestCase):
    def sample(self, task, cost=1., valid=True):
        encoder = ObservationEncoder(max_server_vehicles=1, scales=FeatureScales())
        observation = EncodedObservation(3, (0.,) * encoder.dimension, (True, valid), 1, task)
        return DecisionTransition(observation, 0, 0, 1, cost, cost, 0., None, True)

    def records(self, counts):
        return [{"episode_index": i, "transition_count": n, "owners": {(1, task) for task in range(1, n + 1)},
                 "episode_id": f"nominal:train:{i}", "seeds": {"index": i}, "scenario_fingerprint": str(i)}
                for i, n in enumerate(counts)]

    def test_wrapped_ring_maps_repeated_task_ids_to_complete_last_episodes(self):
        replay = ReplayBuffer(capacity=4, seed=2)
        for index in range(6):
            replay.append(self.sample(index % 2 + 1, float(index)))
        agent = SimpleNamespace(replay=replay, seen_transitions=6)
        samples, identity = select_training_cohort(agent, self.records([2, 2, 2]), cohort_episodes=2)
        self.assertEqual([s.cost for s in samples], [2., 3., 4., 5.])
        self.assertEqual(identity["episode_indices"], [1, 2])
        self.assertEqual(identity["keys"], [[1, 1, 1], [1, 1, 2], [2, 1, 1], [2, 1, 2]])
        with self.assertRaises(ValueError):
            select_training_cohort(agent, self.records([2, 2, 2]), cohort_episodes=3)

    def test_empty_episode_boundaries_and_unfilled_ring_keep_fixed_indices(self):
        replay = ReplayBuffer(capacity=8, seed=2)
        for i in range(4):
            replay.append(self.sample(i % 2 + 1, float(i)))
        samples, identity = select_training_cohort(SimpleNamespace(replay=replay, seen_transitions=4),
            self.records([2, 0, 2]), cohort_episodes=2)
        self.assertEqual(identity["episode_indices"], [1, 2])
        self.assertEqual([s.cost for s in samples], [2., 3.])

    def test_replay_identity_and_cursor_corruption_fail_closed(self):
        replay = ReplayBuffer(capacity=4, seed=2)
        replay.append(self.sample(99))
        agent = SimpleNamespace(replay=replay, seen_transitions=1)
        with self.assertRaises(ValueError):
            select_training_cohort(agent, self.records([1]), cohort_episodes=1)
        replay._next = 0
        with self.assertRaises(ValueError):
            select_training_cohort(agent, self.records([1]), cohort_episodes=1)

    def agent(self, algorithm="qr_dqn_cvar"):
        encoder = ObservationEncoder(max_server_vehicles=1, scales=FeatureScales())
        agent = NeuralCostAgent(AgentConfig(algorithm=algorithm, hidden_sizes=(), num_quantiles=2,
            batch_size=1, replay_capacity=4, learning_starts=1), encoder, seed=8)
        with torch.no_grad():
            for p in agent.online.parameters():
                p.zero_()
            agent.online.layers[-1].bias.copy_(torch.tensor([3., 1., 2.2, 2.2]))
        return agent

    def test_crossing_action_change_and_terminal_residual_by_hand(self):
        agent = self.agent()
        before = _agent_state(agent)
        state = _global_state()
        result = quantile_decision_diagnostics(agent, (self.sample(1),))
        self.assertEqual(result["adjacent_quantile_pairs"], 2)
        self.assertEqual(result["crossing_pairs"], 1)
        self.assertEqual(result["adjacent_crossing_fraction"], .5)
        self.assertEqual(result["half_risk_vs_mean_action_disagreements"], 1)
        self.assertEqual(result["multiple_valid_action_observations"], 1)
        self.assertEqual(result["half_risk_vs_mean_disagreement_fraction_when_choice_exists"], 1.)
        self.assertEqual(result["configured_risk_vs_mean_action_disagreements"], 1)
        self.assertEqual(result["current_configured_choice_vs_historical_replay_action_disagreements"], 1)
        self.assertEqual(result["signed_mean_prediction_minus_bootstrap_target"]["mean"], 1.)
        self.assertEqual(result["terminal_atom_prediction_minus_recorded_cost"]["max_abs"], 2.)
        self.assertTrue(_same_state(before, _agent_state(agent)))
        self.assertTrue(_same_state(state, _global_state()))

    def test_neutral_configuration_unchanged_and_invalid_atoms_excluded(self):
        agent = self.agent("qr_dqn")
        result = quantile_decision_diagnostics(agent, (self.sample(1),))
        self.assertEqual(result["configured_risk_vs_mean_action_disagreements"], 0)
        self.assertEqual(result["half_risk_vs_mean_action_disagreements"], 1)
        with torch.no_grad():
            agent.online.layers[-1].bias.copy_(torch.tensor([-3., -1., -1e20, -1e20]))
        result = quantile_decision_diagnostics(agent, (self.sample(1, valid=False),))
        self.assertEqual(result["valid_action_atom_count"], 2)
        self.assertEqual(result["negative_atom_fraction"], 1.)
        self.assertEqual(result["half_risk_vs_mean_action_disagreements"], 0)
        self.assertEqual(result["multiple_valid_action_observations"], 0)
        self.assertIsNone(result["half_risk_vs_mean_disagreement_fraction_when_choice_exists"])


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies")
class BudgetTrainingSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.study = cls.root / "study"
        cls.plan, cls.scenes = budget_fixture()
        for variant in cls.plan.variants:
            for algorithm in cls.plan.learning.algorithms:
                run_learning_budget_session(output_directory=cls.session(variant, algorithm),
                    protocol=cls.plan, scenarios=cls.scenes, variant=variant, algorithm=algorithm,
                    max_additional_episodes=6)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @classmethod
    def session(cls, variant="linear_v3", algorithm="qr_dqn_cvar"):
        return cls.study / variant / algorithm / "seed-11"

    def audit(self, **kwargs):
        return audit_budget_training_session(session_directory=self.session(), plan=self.plan,
            scenarios=self.scenes, cohort_episodes=2, **kwargs)

    def test_full_grid_is_read_only_training_only_and_cohort_keys_pair(self):
        before, globals_before = snapshot(self.study), _global_state()
        output = self.root / "diagnostics"
        forbidden = AssertionError("no learning, sampling or simulation during audit")
        with patch.object(NeuralCostAgent, "act", side_effect=forbidden), \
                patch.object(NeuralCostAgent, "observe", side_effect=forbidden), \
                patch.object(NeuralCostAgent, "learn", side_effect=forbidden), \
                patch.object(ReplayBuffer, "sample", side_effect=forbidden), \
                patch.object(torch.optim.Adam, "step", side_effect=forbidden), \
                patch.object(SlottedEnvironment, "step", side_effect=forbidden), \
                patch("experiments.run_learning_budget_session.generate_scenario", side_effect=forbidden):
            manifest = run_budget_training_input_study(study_directory=self.study, output_directory=output,
                plan=self.plan, scenarios=self.scenes, cohort_episodes=2)
        self.assertEqual(len(manifest["reports"]), 4)
        self.assertEqual(before, snapshot(self.study))
        self.assertTrue(_same_state(globals_before, _global_state()))
        for row in manifest["reports"]:
            report = json.loads((output / row["path"]).read_text())
            self.assertEqual(report["cohort"]["episode_indices"], [4, 5])
            self.assertEqual(report["replay"]["selected"], 12)
            self.assertEqual(report["cohort"]["cohort_identity_sha256"], manifest["cohort_identity_sha256"])
            self.assertTrue(all(report["mutation_checks"].values()))
            self.assertFalse(any(report["flags"].values()))
            self.assertEqual(report["initial_network"]["input_audit"]["sample_count"], 12)

    def test_existing_and_inside_outputs_and_wrong_archive_source_rejected(self):
        inside = self.session() / "bad-diagnostic.json"
        with self.assertRaises(ValueError):
            self.audit(output_path=inside)
        self.assertFalse(inside.exists())
        existing = self.root / "existing.json"
        existing.write_text("preserve")
        with self.assertRaises(ValueError):
            self.audit(output_path=existing)
        self.assertEqual(existing.read_text(), "preserve")
        with self.assertRaises(ValueError):
            self.audit(expected_source="0" * 64)

    def test_team_teacher_and_incomplete_budget_are_rejected(self):
        contract = json.loads((self.session() / "contract.json").read_text())
        for key, value in (("return_scope", "team"), ("training_behavior", "teacher"), ("centralized_controller", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _contract({**contract, key: value}, self.plan, self.scenes)
        config, _ = _contract(contract, self.plan, self.scenes)
        entries = inspect_session(self.session(), contract)
        with self.assertRaises(ValueError):
            training_records(self.session(), entries[:-1], contract, self.plan, config)

    def test_validation_metrics_do_not_change_training_analytics(self):
        original = self.audit()
        import shutil
        copy = self.root / "validation-only-change"
        shutil.copytree(self.session(), copy)
        final = sorted((copy / "steps").iterdir())[-1]
        report_path = final / "report.json"
        validation = json.loads(report_path.read_text())
        validation["validation"]["nominal"][0]["metrics"]["total_cost"] = 1e250
        report_path.write_text(json.dumps(validation))
        commit_path = final / "commit.json"
        commit = json.loads(commit_path.read_text())
        commit["artifacts"]["report.json"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
        commit_path.write_text(json.dumps(commit))
        changed = audit_budget_training_session(session_directory=copy, plan=self.plan,
            scenarios=self.scenes, cohort_episodes=2)
        for key in ("initial_network", "final_network", "cohort", "replay", "training_updates"):
            self.assertEqual(original[key], changed[key])

    def test_corrupt_checkpoint_and_mismatched_loaded_metadata_rejected(self):
        import shutil
        copy = self.root / "corrupt"
        shutil.copytree(self.session(), copy)
        next((copy / "steps").glob("*/agent.pt")).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            audit_budget_training_session(session_directory=copy, plan=self.plan, scenarios=self.scenes, cohort_episodes=2)
        original = NeuralCostAgent.load_checkpoint
        def wrong(*args, **kwargs):
            agent, metadata = original(*args, **kwargs)
            return agent, {**metadata, "step_index": -1}
        with patch.object(NeuralCostAgent, "load_checkpoint", side_effect=wrong):
            with self.assertRaises(ValueError):
                self.audit()


if __name__ == "__main__":
    unittest.main()
