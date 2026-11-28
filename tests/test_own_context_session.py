"""Tiny final-only sessions: exact continuation, immutable boundary proof and references."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))
if HAS_LEARNING:
    from experiments.run_own_context_session import (
        RUN_KIND, REFERENCE_KIND, run_own_context_session, run_own_context_references, own_context_episode, main,
    )
    from experiments.run_learning_budget_session import run_learning_budget_session
    from experiments.run_return_scope_audit import _same_state, _training_state
    from experiments.session_journal import copy_verified_prefix, inspect_session
    from experiments.run_scenario_audit import run_scenario_audit
    from experiments.learning_runtime import deterministic_cpu
    from experiments.provenance import source_provenance
    from experiments.runtime_preflight import collect_preflight
    from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
    from risk_aware_v2x.agents.neural import NeuralCostAgent
    from risk_aware_v2x.scenarios import generate_scenario
    from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol
    from test_own_context_protocol import own_fixture


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies for candidate sessions")
class OwnContextSessionTests(unittest.TestCase):
    def setUp(self):
        self.plan, self.scenes = own_fixture()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_session(self, name, **kwargs):
        options = dict(output_directory=self.root / name, protocol=self.plan, scenarios=self.scenes)
        options.update(kwargs)
        return run_own_context_session(**options)

    def entries(self, name):
        path = self.root / name
        return inspect_session(path, json.loads((path / "contract.json").read_text()))

    def snapshot(self, name):
        path = self.root / name
        return {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}

    def agent(self, name, report, mode="own_issued_context"):
        encoder = self.plan.encoder_for(mode, max_server_vehicles=2)
        return NeuralCostAgent.load_checkpoint(self.root / name / report["checkpoint"], encoder)

    def test_one_shot_and_every_episode_resume_match_final_state_validation_and_boundaries(self):
        initials = {}
        for mode in self.plan.variants:
            for algorithm in self.plan.learning.algorithms:
                whole_name, split_name = mode + algorithm + "whole", mode + algorithm + "split"
                whole = self.run_session(whole_name, variant=mode, algorithm=algorithm, max_additional_episodes=6)
                split = self.run_session(split_name, variant=mode, algorithm=algorithm, max_additional_episodes=1)
                self.assertEqual(split["completed_validation_episodes"], 0)
                for _ in range(5):
                    split = self.run_session(split_name, variant=mode, algorithm=algorithm, resume=True, max_additional_episodes=1)
                ignored = {"checkpoint", "last_commit_sha256"}
                self.assertEqual({k: v for k, v in whole.items() if k not in ignored}, {k: v for k, v in split.items() if k not in ignored})
                self.assertEqual(whole["purpose"], RUN_KIND)
                self.assertEqual(initials.setdefault(algorithm, whole["initial_model_sha256"]), whole["initial_model_sha256"])
                self.assertEqual(whole["status"], "complete")
                self.assertEqual(whole["completed_budget_points"], [6])
                self.assertEqual(whole["completed_validation_episodes"], 1)
                self.assertEqual((whole["seen_transitions"], whole["gradient_updates"]), (36, 35))
                a, metadata = self.agent(whole_name, whole, mode)
                b, _ = self.agent(split_name, split, mode)
                self.assertTrue(_same_state(_training_state(a), _training_state(b)))
                self.assertTrue(metadata["own_context_boundary"]["client_outstanding_empty"])
                self.assertTrue(metadata["own_context_boundary"]["episode_fully_drained"])
                self.assertEqual(metadata["own_context_boundary"]["own_context_contract"]["mode"], mode)
                self.assertEqual([e["metadata"]["phase"] for e in self.entries(whole_name)],
                                 ["initialized", "training_chunk", "training_chunk", "validation"])

    def test_chunked_training_matches_direct_own_adapter_sequence(self):
        result = self.run_session("direct", max_additional_episodes=6)
        encoder = self.plan.encoder_for("own_issued_context", max_server_vehicles=2)
        with deterministic_cpu():
            agent = NeuralCostAgent(self.plan.learning.agent_configuration("qr_dqn_cvar"), encoder, seed=11)
            clock = 0
            for i in range(6):
                key = self.scenes.episode_seeds("train", i)
                scene = generate_scenario(self.scenes.profile("nominal"), seed=key.scenario_seed)
                _, clock = own_context_episode(scene, key, encoder, agent, self.plan.learning, clock, training=True)
        restored, _ = self.agent("direct", result)
        self.assertTrue(_same_state(_training_state(agent), _training_state(restored)))
        self.assertEqual(clock, result["training_slots"])

    def test_full_drain_failure_cannot_publish_a_training_chunk_and_same_prefix_can_retry(self):
        with patch.object(OwnIssuedDecisionAdapter, "episode_boundary_metadata", side_effect=RuntimeError("not drained")):
            with self.assertRaisesRegex(RuntimeError, "not drained"):
                self.run_session("failed", max_additional_episodes=3)
        self.assertEqual([e["metadata"]["phase"] for e in self.entries("failed")], ["initialized"])
        recovered = self.run_session("failed", resume=True, max_additional_episodes=6)
        whole = self.run_session("whole", max_additional_episodes=6)
        self.assertTrue(_same_state(_training_state(self.agent("failed", recovered)[0]), _training_state(self.agent("whole", whole)[0])))

    def test_wrong_checkpoint_boundary_metadata_rejected_without_work_or_writes(self):
        self.run_session("metadata", max_additional_episodes=3)
        before = self.snapshot("metadata")
        original = NeuralCostAgent.load_checkpoint
        for value in (False, 1):
            def bad(*args, **kwargs):
                agent, saved = original(*args, **kwargs)
                saved["own_context_boundary"]["client_outstanding_empty"] = value
                return agent, saved
            with patch.object(NeuralCostAgent, "load_checkpoint", side_effect=bad), \
                 patch("experiments.run_own_context_session.own_context_episode", side_effect=AssertionError("no work")):
                with self.assertRaisesRegex(ValueError, "identity"):
                    self.run_session("metadata", resume=True)
        self.assertEqual(before, self.snapshot("metadata"))

    def test_rehashed_false_or_integer_boundary_in_validation_report_rejected(self):
        for value in (False, 1):
            name = "tampered" + str(value)
            self.run_session(name, max_additional_episodes=6)
            final = sorted((self.root / name / "steps").iterdir())[-1]
            path, commit_path = final / "report.json", final / "commit.json"
            report = json.loads(path.read_text())
            report["validation"]["nominal"][0]["own_context_boundary"]["client_outstanding_empty"] = value
            path.write_text(json.dumps(report))
            commit = json.loads(commit_path.read_text())
            commit["artifacts"]["report.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
            commit_path.write_text(json.dumps(commit))
            before = self.snapshot(name)
            with patch("experiments.run_own_context_session.own_context_episode", side_effect=AssertionError("no work")):
                with self.assertRaisesRegex(ValueError, "drain"):
                    self.run_session(name, resume=True)
            self.assertEqual(before, self.snapshot(name))

    def test_contract_mode_source_runtime_and_protocol_changes_fail_closed(self):
        self.run_session("contract", max_additional_episodes=1)
        before = self.snapshot("contract")
        for kwargs in ({"variant": "zero_context"}, {"protocol": replace(self.plan, revision="changed")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_session("contract", resume=True, **kwargs)
        for field in ("source", "runtime"):
            preflight = collect_preflight(require_learning=True)
            if field == "source":
                preflight["provenance"]["source_sha256"] = "0" * 64
            else:
                preflight["runtime_identity"]["python_version"] = "changed"
            with patch("experiments.run_learning_budget_session.collect_preflight", return_value=preflight), self.assertRaises(ValueError):
                self.run_session("contract", resume=True)
        self.assertEqual(before, self.snapshot("contract"))

    def test_failed_checkpoint_retains_evidence_and_requires_new_directory_prefix_recovery(self):
        original = NeuralCostAgent.save_checkpoint
        def fail(self_agent, path, *, run_metadata=None):
            original(self_agent, path, run_metadata=run_metadata)
            if run_metadata["phase"] == "training_chunk":
                raise RuntimeError("write interrupted")
        with patch.object(NeuralCostAgent, "save_checkpoint", new=fail):
            with self.assertRaisesRegex(RuntimeError, "write interrupted"):
                self.run_session("broken", max_additional_episodes=3)
        broken = self.snapshot("broken")
        with self.assertRaises(ValueError):
            self.run_session("broken", resume=True)
        contract = json.loads((self.root / "broken" / "contract.json").read_text())
        copy_verified_prefix(self.root / "broken", self.root / "recovered", contract)
        recovered = self.run_session("recovered", resume=True, max_additional_episodes=6)
        whole = self.run_session("reference", max_additional_episodes=6)
        self.assertTrue(_same_state(_training_state(self.agent("recovered", recovered)[0]), _training_state(self.agent("reference", whole)[0])))
        self.assertEqual(broken, self.snapshot("broken"))

    def test_completed_resume_does_no_episode_work_and_legacy_entry_point_cannot_relabel_candidate(self):
        result = self.run_session("complete", max_additional_episodes=6)
        before = self.snapshot("complete")
        with patch("experiments.run_own_context_session.own_context_episode", side_effect=AssertionError("already complete")):
            self.assertEqual(result, self.run_session("complete", resume=True))
        self.assertEqual(before, self.snapshot("complete"))
        with self.assertRaises(TypeError):
            run_learning_budget_session(output_directory=self.root / "legacy", protocol=self.plan, scenarios=self.scenes)
        self.assertFalse((self.root / "legacy").exists())

    def test_candidate_seed_access_keeps_test_split_closed(self):
        original, splits = DevelopmentProtocol.episode_seeds, []
        def guard(plan, split, index):
            self.assertNotEqual(split, "test")
            splits.append(split)
            return original(plan, split, index)
        with patch.object(DevelopmentProtocol, "episode_seeds", new=guard):
            self.run_session("seeds", max_additional_episodes=6)
        self.assertEqual(set(splits), {"train", "validation"})

    def test_failed_final_validation_resumes_only_its_due_cohort(self):
        def fail(*args, **kwargs):
            if not kwargs["training"]:
                raise RuntimeError("final validation interrupted")
            return own_context_episode(*args, **kwargs)
        with patch("experiments.run_own_context_session.own_context_episode", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.run_session("due", max_additional_episodes=6)
        self.assertEqual(self.entries("due")[-1]["metadata"]["completed_training_episodes"], 6)
        calls = []
        def track(*args, **kwargs):
            calls.append(kwargs["training"])
            return own_context_episode(*args, **kwargs)
        with patch("experiments.run_own_context_session.own_context_episode", side_effect=track):
            result = self.run_session("due", resume=True)
        self.assertEqual(calls, [False])
        self.assertEqual(result["status"], "complete")

    def test_validation_learner_mutation_cannot_publish_its_cohort(self):
        def mutate(*args, **kwargs):
            report, clock = own_context_episode(*args, **kwargs)
            if not kwargs["training"]:
                args[3].gradient_updates += 1
            return report, clock
        with patch("experiments.run_own_context_session.own_context_episode", side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, "mutated"):
                self.run_session("mutated", max_additional_episodes=6)
        self.assertEqual(self.entries("mutated")[-1]["metadata"]["phase"], "training_chunk")

    def test_invalid_arguments_fail_before_creating_a_session(self):
        for changes in ({"max_additional_episodes": 0}, {"resume": "yes"}, {"agent_seed": 29},
                        {"variant": "linear_v3"}, {"algorithm": "dqn"}):
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                self.run_session("absent", **changes)
            self.assertFalse((self.root / "absent").exists())


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies for candidate references")
class OwnContextReferenceTests(unittest.TestCase):
    def setUp(self):
        self.plan, self.scenes = own_fixture()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_shared_five_policy_results_match_original_rules_and_save_exact_json(self):
        with patch.object(NeuralCostAgent, "__init__", side_effect=AssertionError("no learner")):
            report = run_own_context_references(output_directory=self.root / "refs", protocol=self.plan, scenarios=self.scenes)
        old = run_scenario_audit(protocol=self.scenes, profile="nominal", cases=1)
        actual = report["references"]["nominal"]
        self.assertEqual(report["purpose"], REFERENCE_KIND)
        self.assertEqual(report["physical_episode_executions"], 5)
        self.assertFalse(report["training_executed"])
        self.assertEqual(old["scenarios"], actual["scenarios"])
        self.assertEqual(old["policy_configuration"], actual["policy_configuration"])
        for name, rows in actual["policies"].items():
            for i, row in enumerate(rows):
                self.assertTrue(row["own_context_boundary"]["client_outstanding_empty"])
                self.assertEqual({k: v for k, v in row.items() if k != "own_context_boundary"}, old["policies"][name][i])
        saved = json.loads((self.root / "refs" / "report.json").read_text())
        self.assertEqual(saved, json.loads(json.dumps(report)))
        self.assertEqual((self.root / "refs" / "report.json").read_bytes(),
                         (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
        with self.assertRaises(FileExistsError):
            run_own_context_references(output_directory=self.root / "refs", protocol=self.plan, scenarios=self.scenes)

    def test_reference_source_change_preserves_failed_directory_and_cannot_publish_report(self):
        real = source_provenance()
        with patch("experiments.run_own_context_session.source_provenance", side_effect=[real, {**real, "source_sha256": "0" * 64}]):
            with self.assertRaisesRegex(RuntimeError, "changed"):
                run_own_context_references(output_directory=self.root / "changed", protocol=self.plan, scenarios=self.scenes)
        self.assertTrue((self.root / "changed").is_dir())
        self.assertFalse((self.root / "changed" / "report.json").exists())

    def test_cli_execution_is_explicit_and_references_cannot_resume(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main([])
            with self.assertRaises(SystemExit):
                main(["--run-session"])
            with self.assertRaises(SystemExit):
                main(["--references", "--resume", "--output-dir", str(self.root / "absent")])
        self.assertFalse((self.root / "absent").exists())


if __name__ == "__main__":
    unittest.main()
