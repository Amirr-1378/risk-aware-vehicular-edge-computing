"""Complete-grid read-only supplementation, pairing and immutable identities."""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.deadline_energy_metrics import METRIC

HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))
if HAS_LEARNING:
    from experiments.report_deadline_energy import _seed_statistics, report_learning_budget_deadline_energy
    from experiments.learning_budget_results import run_learning_budget_references
    from experiments.run_learning_budget_session import run_learning_budget_session
    from test_learning_budget_results import _snapshot, result_fixture


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies for archived-grid collection tests")
class DeadlineEnergyReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.study = cls.root / "study"
        cls.plan, cls.scenes = result_fixture()
        for variant in cls.plan.variants:
            for algorithm in cls.plan.learning.algorithms:
                run_learning_budget_session(output_directory=cls.study / variant / algorithm / "seed-11",
                    protocol=cls.plan, scenarios=cls.scenes, variant=variant,
                    algorithm=algorithm, agent_seed=11, max_additional_episodes=2)
        run_learning_budget_references(output_directory=cls.study / "references", protocol=cls.plan, scenarios=cls.scenes)

    def report(self, output, study=None):
        return report_learning_budget_deadline_energy(study_directory=study or self.study,
            output_directory=output, protocol=self.plan, scenarios=self.scenes)

    def test_reports_entire_grid_without_new_work_or_any_input_change(self):
        before = _snapshot(self.study)
        with tempfile.TemporaryDirectory() as directory, \
             patch("torch.load", side_effect=AssertionError("must not deserialize learner")), \
             patch("experiments.run_scenario_audit.generate_scenario", side_effect=AssertionError("must not run scenes")), \
             patch("experiments.learning_runtime.run_episode", side_effect=AssertionError("must not train")):
            output = Path(directory) / "supplement"
            report = self.report(output)
            self.assertEqual(len(report["model_rows"]), 8)
            self.assertEqual(len(report["fixed_policy_rows"]), 5)
            self.assertEqual(len(report["seed_groups"]), 8)
            self.assertEqual({r["budget"] for r in report["model_rows"]}, {1, 2})
            self.assertTrue(all(r["agent_seed"] == 11 for r in report["model_rows"]))
            for row in [*report["model_rows"], *report["fixed_policy_rows"]]:
                self.assertEqual(len(row["episode_metrics"]), 1)
                self.assertEqual(row[METRIC], row["total_mobile_energy_j"] / row["on_time_tasks"])
            contract = json.loads((self.study / "linear_v3/qr_dqn/seed-11/contract.json").read_text())
            self.assertEqual(report["producer_source_sha256"], contract["source_sha256"])
            self.assertFalse(report["cost_reward_weights_or_primary_selection_changed"])
            self.assertFalse(report["evaluation_executed"])
            self.assertEqual(report["selection_rule"], self.plan.selection_rule)
            text = (output / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Deadline % | MEC %", text)
            self.assertIn("minimum_estimated_combined_cost", text)
            json.loads((output / "report.json").read_text())
            with self.assertRaises(FileExistsError):
                self.report(output)
        self.assertEqual(before, _snapshot(self.study))

    def test_missing_seed_or_references_is_rejected_before_any_output(self):
        for relative in ("linear_v3/qr_dqn/seed-11", "references"):
            with self.subTest(missing=relative), tempfile.TemporaryDirectory() as directory:
                study, output = Path(directory) / "study", Path(directory) / "out"
                shutil.copytree(self.study, study)
                shutil.rmtree(study / relative)
                with self.assertRaisesRegex(ValueError, "complete grid"):
                    self.report(output, study)
                self.assertFalse(output.exists())

    def test_output_cannot_write_into_original_study(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            self.report(self.study / "supplement")

    def test_seed_mean_does_not_drop_an_undefined_seed(self):
        result = _seed_statistics([1., None, 3.])
        self.assertIsNone(result["mean"])
        self.assertIsNone(result["sample_sd"])
        self.assertEqual(result["defined_seeds"], 2)
        self.assertEqual(result["values"], [1., None, 3.])
        result = _seed_statistics([1., 2., 3.])
        self.assertEqual(result["mean"], 2.)
        self.assertEqual(result["sample_sd"], 1.)
