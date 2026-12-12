"""Exercise the distinct runtime-smoke journal and the pinned study inputs."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))
if HAS_LEARNING:
    from experiments.run_return_scope_audit import _same_state, _training_state
    from experiments.run_sv_load_evaluation import METRICS
    from experiments.run_sv_load_training_session import _inputs, run_chain, validation_summary
    from experiments.session_journal import inspect_session
    from experiments.sv_load_training_plan import ARMS, CONTEXT, SVLoadTrainingPlan
    from risk_aware_v2x.agents.neural import NeuralCostAgent


@unittest.skipUnless(HAS_LEARNING, "install the optional learning dependencies to test sessions")
class SVLoadTrainingSessionTests(unittest.TestCase):
    def test_study_inputs_have_exact_frozen_validation_and_paired_training(self):
        study = SVLoadTrainingPlan()
        for arm in ARMS:
            plan, scenes, scene_for = _inputs(arm, "study")
            plan.validate_against(scenes)
            self.assertEqual((plan.budgets, plan.learning.validation_cases), ((500,), 40))
            for profile in plan.learning.validation_profiles:
                scene, seeds, _ = study.evaluation.case(profile, 39)
                self.assertEqual(scene, scene_for(profile, seeds))
            scene, seeds, _ = study.training_case(arm, 1)
            self.assertEqual(scene, scene_for("nominal", seeds))
            with self.assertRaises(ValueError):
                scenes.episode_seeds("test", 0)

    def test_smoke_resume_matches_direct_and_records_validation(self):
        arm = ARMS[1]
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            defaults = {"arm": arm, "agent_seed": 11, "mode": "smoke"}
            first = run_chain(output_root=base/"resume", max_additional_episodes=2, **defaults)
            self.assertEqual((first["status"], first["completed_training_episodes"]), ("incomplete", 2))
            self.assertEqual(first["completed_validation_episodes"], 0)
            resumed = run_chain(output_root=base/"resume", resume=True, max_additional_episodes=2, **defaults)
            direct = run_chain(output_root=base/"direct", max_additional_episodes=4, **defaults)
            self.assertEqual((resumed["status"], resumed["completed_validation_episodes"]), ("complete", 2))
            self.assertGreater(resumed["gradient_updates"], 0)
            self.assertEqual(resumed["latest_validation"], direct["latest_validation"])
            plan = _inputs(arm, "smoke")[0]
            encoder = plan.encoder_for(CONTEXT, max_server_vehicles=4)
            states = []
            for summary in (resumed, direct):
                directory = Path(summary["output_directory"])
                contract = json.loads((directory/"contract.json").read_bytes())
                history = inspect_session(directory, contract)
                self.assertEqual([x["metadata"]["phase"] for x in history],
                                 ["initialized", "training_chunk", "training_chunk", "validation"])
                agent, _ = NeuralCostAgent.load_checkpoint(directory/summary["checkpoint"], encoder)
                states.append(_training_state(agent))
                self.assertFalse(summary["main_training_started"])
                self.assertFalse(summary["test_split_accessed"])
            self.assertTrue(_same_state(*states))
            all_metrics = validation_summary(resumed["latest_validation"])
            self.assertEqual(set(all_metrics), {"nominal", "sv_bursty_severe"})
            for metrics in all_metrics.values():
                self.assertEqual(set(metrics["endpoints"]), set(METRICS))
                self.assertGreater(metrics["calibration"]["all_decisions"]["decisions"], 0)
                self.assertGreater(metrics["calibration"]["first_owner_decisions"]["decisions"], 0)
            other = run_chain(output_root=base/"resume", mode="smoke", arm=ARMS[0], agent_seed=11,
                              max_additional_episodes=1)
            self.assertEqual(other["initial_model_sha256"], resumed["initial_model_sha256"])
            self.assertNotEqual(other["output_directory"], resumed["output_directory"])
