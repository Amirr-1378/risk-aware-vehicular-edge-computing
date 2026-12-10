"""Evaluation entry point and the additional outcome records."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.run_sv_load_evaluation import _input_plan, _publish, _read, _rollout, _window_summary
from risk_aware_v2x.baselines import AlwaysMEC, AlwaysV2V


class SVLoadEvaluationTests(unittest.TestCase):
    def test_baselines_use_the_same_case_and_record_full_task_outcomes(self):
        plan, inventory, protocol = _input_plan()
        self.assertEqual(len(inventory["models"]), 12)
        scene, seeds, _ = plan.case("sv_busy_start_severe", 2)
        encoder = plan.learner.encoder_for("own_issued_context", max_server_vehicles=4)
        outcome = [_rollout(scene, encoder=encoder, channel_seed=seeds.channel_seed, fixed_policy=policy)
                   for policy in (AlwaysMEC(), AlwaysV2V())]
        self.assertEqual([{t["task_id"] for t in entry["tasks"]} for entry in outcome],
                         [{t.task_id for t in scene.tasks}] * 2)
        self.assertTrue(all(entry["terminal_proof"]["client_outstanding_empty"] for entry in outcome))
        self.assertNotEqual(outcome[0]["metrics"]["direct_mec_task_fraction"],
                            outcome[1]["metrics"]["direct_mec_task_fraction"])
        for entry in outcome:
            metrics = entry["metrics"]
            windows = _window_summary([entry], plan.arrival_windows_slots)
            self.assertEqual(sum(row["tasks"] for row in windows), metrics["arrived_tasks"])
            self.assertEqual(sum(row["on_time"] for row in windows),
                             metrics["completed_tasks"] - metrics["deadline_misses"])
            self.assertAlmostEqual(sum(row["mobile_energy_j"] for row in windows), metrics["mobile_energy_j"])
        self.assertFalse(protocol["test_split_accessed"])

    def test_case_publication_does_not_replace_committed_evidence(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "case.json"
            _publish(path, {"result": 1})
            with self.assertRaises(FileExistsError):
                _publish(path, {"result": 2})
            self.assertEqual(_read(path), {"result": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])
