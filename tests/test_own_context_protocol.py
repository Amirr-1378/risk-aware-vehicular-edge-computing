"""Fixed final-only counts and strict causal/matched development contracts."""
import contextlib
import copy
import importlib.util
import io
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))
if HAS_LEARNING:
    from experiments.own_context_protocol import OwnContextProtocol, DEFAULT_OWN_CONTEXT_PROTOCOL, DEFAULT_BUDGET_SCENARIO_PROTOCOL
    from experiments.learning_budget_protocol import LearningBudgetProtocol, DEFAULT_LEARNING_BUDGET_PROTOCOL
    from experiments.run_own_context_session import main
    from risk_aware_v2x.agents.neural import NeuralCostAgent
    from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol
    from test_learning_budget_session import budget_fixture


def own_fixture():
    base, scenes = budget_fixture()
    return OwnContextProtocol("own-context-fixture", base.learning, checkpoint_interval_episodes=3), scenes


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies for candidate protocol")
class OwnContextProtocolTests(unittest.TestCase):
    def setUp(self):
        self.plan = OwnContextProtocol.load(DEFAULT_OWN_CONTEXT_PROTOCOL)
        self.scenes = DevelopmentProtocol.load(DEFAULT_BUDGET_SCENARIO_PROTOCOL)
        self.record = json.loads(DEFAULT_OWN_CONTEXT_PROTOCOL.read_text())

    def load_record(self, record):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            path.write_text(json.dumps(record, allow_nan=False))
            return OwnContextProtocol.load(path)

    def test_fixed_grid_final_only_budget_and_unchanged_shared_controls(self):
        self.plan.validate_against(self.scenes)
        old = LearningBudgetProtocol.load(DEFAULT_LEARNING_BUDGET_PROTOCOL)
        old_learning, new_learning = asdict(old.learning), asdict(self.plan.learning)
        self.assertEqual({key for key in old_learning if old_learning[key] != new_learning[key]}, {"revision"})
        plan = self.plan.execution_plan()
        self.assertEqual(plan["model_chains"], 12)
        self.assertEqual(plan["budgets"], [500])
        self.assertEqual((plan["training_episode_executions"], plan["learned_validation_episode_executions"], plan["fixed_policy_episode_executions"]), (6000, 960, 400))
        self.assertEqual(plan["total_physical_episode_executions"], 7360)
        self.assertFalse(plan["main_training_started"])
        self.assertFalse(plan["test_split_accessed"])
        self.assertEqual(self.plan.next_budget(20), 500)
        self.assertIsNone(self.plan.next_budget(500))
        with self.assertRaises(ValueError):
            self.plan.next_budget(501)

    def test_modes_are_equal_width_explicit_schemas_and_fingerprint_round_trips(self):
        zero, own = [self.plan.encoder_for(mode, max_server_vehicles=4) for mode in self.plan.variants]
        self.assertEqual((zero.schema_version, own.schema_version), (5, 6))
        self.assertEqual((zero.dimension, own.dimension), (98, 98))
        self.assertEqual(zero.feature_names, own.feature_names)
        self.assertEqual(self.load_record(self.record).fingerprint, self.plan.fingerprint)
        self.assertNotEqual(replace(self.plan, revision="another").fingerprint, self.plan.fingerprint)

    def test_invalid_scope_modes_selection_primary_and_risk_controls_rejected(self):
        invalid = [{"return_scope": "team"}, {"variants": ("linear_v3", "log_snr_v4")},
                   {"selection_rule": "best-validation"}, {"primary_profile": "harsh_channel"},
                   {"tail_guard": "ignore"}, {"checkpoint_interval_episodes": 0}]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                replace(self.plan, **changes)
        for name, value in (("gamma_per_slot", .9), ("alpha", .8), ("risk_weight", 0.)):
            bad_learning = replace(self.plan.learning, common_agent=replace(self.plan.learning.common_agent, **{name: value}))
            with self.subTest(name=name), self.assertRaises(ValueError):
                replace(self.plan, learning=bad_learning)

    def test_json_requires_explicit_fields_and_rejects_old_protocol_or_bad_types(self):
        for changes in ({"schema_version": True}, {"schema_version": 1.}, {"extra": 1},
                        {"purpose": "paper-main-training"}, {"variants": "zero_context"}):
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                self.load_record({**self.record, **changes})
        missing = dict(self.record)
        del missing["primary_metric"]
        with self.assertRaises(ValueError):
            self.load_record(missing)
        with self.assertRaises(ValueError):
            OwnContextProtocol.load(DEFAULT_LEARNING_BUDGET_PROTOCOL)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.json"
            path.write_text('{"schema_version":1,"schema_version":1}')
            with self.assertRaises(ValueError):
                OwnContextProtocol.load(path)

    def test_zero_output_and_profile_action_capacity_mismatch_fail_before_work(self):
        # ScenarioSpec already enforces positive output sizes before binding.
        with self.assertRaises(ValueError):
            replace(self.scenes.profiles[0], output_size_bits=(0, 100))
        changed = replace(self.scenes.profiles[1], max_server_vehicle_slots=5)
        profiles = tuple(changed if p.label == changed.label else p for p in self.scenes.profiles)
        with self.assertRaises(ValueError):
            scenes = replace(self.scenes, profiles=profiles)
            plan = replace(self.plan, learning=replace(self.plan.learning, scenario_protocol_sha256=scenes.fingerprint))
            plan.validate_against(scenes)
        with self.assertRaises(ValueError):
            self.plan.validate_against(replace(self.scenes, revision="changed"))

    def test_plan_only_constructs_no_learner_trajectory_or_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "absent"
            with patch.object(NeuralCostAgent, "__init__", side_effect=AssertionError("no learner")), \
                 patch("experiments.run_learning_budget_session.generate_scenario", side_effect=AssertionError("no scene")), \
                 contextlib.redirect_stdout(io.StringIO()) as stdout:
                main(["--plan", "--output-dir", str(output)])
            self.assertEqual(json.loads(stdout.getvalue())["total_physical_episode_executions"], 7360)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
