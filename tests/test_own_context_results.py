"""Received own-context grids: strict identity/drain, all rows, immutable reads."""

import hashlib
import importlib.util
import json
import random
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))
if HAS_LEARNING:
    import numpy as np
    import torch
    from experiments.own_context_results import summarize_own_context, verify_own_context_session, render_markdown
    from experiments.run_own_context_session import run_own_context_session, run_own_context_references
    from experiments.run_resumable_development import _canonical
    from test_own_context_protocol import own_fixture
    from test_learning_budget_results import _snapshot


def result_plans():
    plan, scenes = own_fixture()
    scenes = replace(scenes, profiles=(scenes.profile("nominal"), replace(scenes.profile("harsh"), label="high_load")))
    return replace(plan, learning=replace(plan.learning, training_episodes=2,
        scenario_protocol_sha256=scenes.fingerprint,
        validation_profiles=("nominal", "high_load"), validation_cases=2, agent_seeds=(11, 29))), scenes


def rewrite_report(session, step, operation):
    """Rehash the remaining chain to test semantics beyond byte corruption."""
    path = session / "steps" / f"{step:06d}" / "report.json"
    report = json.loads(path.read_text())
    operation(report)
    path.write_text(json.dumps(report), encoding="utf-8")
    previous = None
    contract_digest = hashlib.sha256(_canonical(json.loads((session / "contract.json").read_text())).encode()).hexdigest()
    for directory in sorted((session / "steps").iterdir()):
        commit_path = directory / "commit.json"
        commit = json.loads(commit_path.read_text())
        commit["previous_commit_sha256"] = previous
        commit["contract_sha256"] = contract_digest
        commit["artifacts"]["report.json"] = hashlib.sha256((directory / "report.json").read_bytes()).hexdigest()
        commit_path.write_text(json.dumps(commit), encoding="utf-8")
        previous = hashlib.sha256(commit_path.read_bytes()).hexdigest()


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies for received-grid fixtures")
class OwnContextResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.plan, cls.scenes = result_plans()
        cls.study = cls.root / "study"
        for mode in cls.plan.variants:
            for algorithm in cls.plan.learning.algorithms:
                for seed in cls.plan.learning.agent_seeds:
                    run_own_context_session(output_directory=cls.study / mode / algorithm / f"seed-{seed}",
                        protocol=cls.plan, scenarios=cls.scenes, variant=mode, algorithm=algorithm,
                        agent_seed=seed, max_additional_episodes=2)
        run_own_context_references(output_directory=cls.study / "references", protocol=cls.plan, scenarios=cls.scenes)

    def collect(self, study=None, **kwargs):
        return summarize_own_context(study_directory=study or self.study, protocol=self.plan, scenarios=self.scenes, **kwargs)

    def copied(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        study = Path(temp.name) / "study"
        shutil.copytree(self.study, study)
        return study

    @staticmethod
    def chain(study, mode="zero_context", algorithm="qr_dqn", seed=11):
        return study / mode / algorithm / f"seed-{seed}"

    def test_all_modes_algorithms_seeds_profiles_and_supplementary_metrics_survive(self):
        before = _snapshot(self.study)
        python_rng, torch_rng, numpy_rng = random.getstate(), torch.get_rng_state().clone(), np.random.get_state()
        with patch("torch.load", side_effect=AssertionError("no tensor deserialization")), \
             patch("experiments.run_learning_budget_session.generate_scenario", side_effect=AssertionError("no scenes")), \
             patch("experiments.run_scenario_audit.generate_scenario", side_effect=AssertionError("no fixed rerun")), \
             patch("experiments.run_own_context_session.own_context_episode", side_effect=AssertionError("no episodes")):
            result = self.collect()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(result["progress"]), 8)
        self.assertEqual(len(result["model_rows"]), 16)
        self.assertEqual(len(result["paired_context_differences"]), 8)
        self.assertEqual(len(result["seed_groups"]), 8)
        self.assertEqual(set(result["fixed_references"]), {"nominal", "high_load"})
        self.assertTrue(all(len(v) == 5 for v in result["fixed_references"].values()))
        for row in result["model_rows"]:
            energy = row["metrics"]["deadline_energy"]
            self.assertEqual(len(energy["episode_metrics"]), 2)
            self.assertIn("deadline_compliance_fraction", energy)
            self.assertIn("episode_mean_mec_workload_fraction_nonempty", energy)
            self.assertIn("greedy_comparison", row)
        self.assertEqual(result["primary_metric"], "mean_episode_total_cost")
        primary = [r for r in result["paired_context_differences"] if r["algorithm"] == "qr_dqn_cvar" and r["profile"] == "nominal"]
        self.assertEqual(result["primary_comparison"]["mean_cost_own_minus_zero"]["mean"],
            sum(r["mean_cost_own_minus_zero"] for r in primary) / 2.)
        self.assertIn("Deadline % | MEC workload %", render_markdown(result))
        self.assertFalse(result["training_executed"])
        self.assertFalse(result["test_split_accessed"])
        self.assertEqual(before, _snapshot(self.study))
        self.assertEqual(random.getstate(), python_rng)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), numpy_rng)))

    def test_missing_or_partial_chain_exposes_progress_only(self):
        study = self.copied()
        shutil.rmtree(self.chain(study))
        result = self.collect(study)
        self.assertEqual(result["status"], "incomplete")
        for key in ("model_rows", "paired_context_differences", "seed_groups", "primary_comparison", "fixed_references"):
            self.assertIsNone(result[key])
        self.assertIn("progress only", render_markdown(result))
        run_own_context_session(output_directory=self.chain(study), protocol=self.plan, scenarios=self.scenes,
            variant="zero_context", algorithm="qr_dqn", agent_seed=11, max_additional_episodes=1)
        result = self.collect(study)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["progress"][0]["completed_training_episodes"], 1)
        self.assertIsNone(result["model_rows"])

    def test_full_grid_without_references_is_explicit_and_never_claims_greedy_gap(self):
        study = self.copied()
        shutil.rmtree(study / "references")
        result = self.collect(study)
        self.assertEqual(result["status"], "awaiting_references")
        self.assertIsNone(result["fixed_references"])
        self.assertTrue(all("greedy_comparison" not in row for row in result["model_rows"]))

    def test_fresh_output_outside_sources_and_pinned_producer_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            result = self.collect(output_path=output)
            self.assertEqual(json.loads(output.read_text())["status"], "complete")
            with self.assertRaises(FileExistsError):
                self.collect(output_path=output)
            self.assertEqual(self.collect(expected_source_sha256=result["producer_source_sha256"])["status"], "complete")
            with self.assertRaisesRegex(ValueError, "pinned"):
                self.collect(expected_source_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.collect(output_path=self.study / "result.json")

    def test_false_or_integer_client_proof_rejected_even_after_rehash(self):
        for value in (False, 1):
            with self.subTest(value=value):
                study = self.copied()
                rewrite_report(self.chain(study), 2,
                    lambda r: r["validation"]["nominal"][0]["own_context_boundary"].update(client_outstanding_empty=value))
                with self.assertRaisesRegex(ValueError, "drain"):
                    self.collect(study)

    def test_rehashed_training_manifest_and_owner_accounting_are_checked(self):
        changes = (
            lambda r: r["episodes"][0]["scenario_manifest"].update(scenario_seed=0),
            lambda r: r["episodes"][0]["episode"]["accounting"]["total_cost"].update({"1": 999.}),
        )
        for change in changes:
            with self.subTest(change=change):
                study = self.copied()
                rewrite_report(self.chain(study), 1, change)
                with self.assertRaises(ValueError):
                    self.collect(study)

    def test_validation_updates_clocks_and_scenario_pairing_cannot_be_changed(self):
        changes = (
            lambda r: r["validation"]["nominal"][0].update(updates=[{}]),
            lambda r: r["validation"]["nominal"][0].update(training_slots_after=999),
            lambda r: r["validation"]["nominal"][0].update(scenario_fingerprint="0" * 64),
        )
        for change in changes:
            with self.subTest(change=change):
                study = self.copied()
                rewrite_report(self.chain(study), 2, change)
                with self.assertRaises(ValueError):
                    self.collect(study)

    def test_legacy_purpose_or_boolean_integer_contract_drift_fails_closed(self):
        changes = ({"purpose": "resumable-learning-budget-session-v1"},
                   {"centralized_controller": 0}, {"source_sha256": "bad"})
        for change in changes:
            with self.subTest(change=change):
                study = self.copied()
                path = self.chain(study) / "contract.json"
                contract = json.loads(path.read_text())
                contract.update(change)
                path.write_text(json.dumps(contract))
                with self.assertRaises(ValueError):
                    self.collect(study)

    def test_corrupt_checkpoint_is_detected_without_tensor_loading(self):
        study = self.copied()
        checkpoint = self.chain(study) / "steps/000001/agent.pt"
        checkpoint.write_bytes(checkpoint.read_bytes() + b"bad")
        with patch("torch.load", side_effect=AssertionError("no deserialization")), self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.collect(study)

    def test_reference_proof_source_suite_and_cohort_mismatches_fail(self):
        changes = (
            lambda r: r.update(source_sha256="0" * 64),
            lambda r: r.update(purpose="learning-budget-fixed-references-not-training"),
            lambda r: r["references"]["nominal"]["policies"].pop("always_mec"),
            lambda r: r["references"]["nominal"]["policies"]["always_mec"][0]["own_context_boundary"].update(episode_fully_drained=1),
            lambda r: r["references"]["nominal"]["scenarios"][0]["seeds"].update(scenario_seed=0),
        )
        for change in changes:
            with self.subTest(change=change):
                study = self.copied()
                path = study / "references/report.json"
                report = json.loads(path.read_text())
                change(report)
                path.write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    self.collect(study)

    def test_zero_on_time_model_rows_and_seed_values_remain_visible(self):
        study = self.copied()
        def all_late(report):
            for episodes in report["validation"].values():
                for episode in episodes:
                    metrics = episode["metrics"]
                    metrics.update(deadline_misses=metrics["arrived_tasks"],
                        on_time_task_fraction=0., deadline_miss_fraction=1.)
        rewrite_report(self.chain(study), 2, all_late)
        result = self.collect(study)
        self.assertEqual(len(result["model_rows"]), 16)
        row = next(r for r in result["model_rows"] if (r["representation_variant"], r["algorithm"], r["agent_seed"], r["profile"]) == ("zero_context", "qr_dqn", 11, "nominal"))
        self.assertIsNone(row["metrics"]["deadline_energy"]["mobile_energy_per_on_time_task_j"])
        self.assertGreater(row["metrics"]["deadline_energy"]["total_mobile_energy_j"], 0.)
        group = next(g for g in result["seed_groups"] if (g["representation_variant"], g["algorithm"], g["profile"]) == ("zero_context", "qr_dqn", "nominal"))
        self.assertIsNone(group["mobile_energy_per_on_time_task_j"]["mean"])
        self.assertEqual(len(group["mobile_energy_per_on_time_task_j"]["values"]), 2)
        self.assertIn("undefined", render_markdown(result))

    def test_self_consistent_but_unpaired_training_scene_fails(self):
        study = self.copied()
        def change_scene(report):
            item = report["episodes"][0]
            item["scenario_manifest"]["users"][0]["position_m"][0] += 1.
            item["episode"]["scenario_fingerprint"] = hashlib.sha256(_canonical(item["scenario_manifest"]).encode()).hexdigest()
        rewrite_report(self.chain(study), 1, change_scene)
        with self.assertRaisesRegex(ValueError, "training scenes"):
            self.collect(study)

    def test_consistent_source_or_runtime_relabeling_cannot_mix_chains(self):
        for field in ("source_sha256", "runtime_identity"):
            with self.subTest(field=field):
                study = self.copied()
                chain = self.chain(study)
                contract_path = chain / "contract.json"
                contract = json.loads(contract_path.read_text())
                if field == "source_sha256":
                    contract[field] = "0" * 64
                    def change_initial(report):
                        report["preflight"]["provenance"]["source_sha256"] = "0" * 64
                else:
                    contract[field]["torch_version"] += ".post1"
                    def change_initial(report):
                        report["preflight"]["runtime_identity"]["torch_version"] += ".post1"
                contract_path.write_text(json.dumps(contract))
                rewrite_report(chain, 0, change_initial)
                with self.assertRaisesRegex(ValueError, "producer source/runtime"):
                    self.collect(study)
