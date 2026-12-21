"""Candidate freeze, independent seed plan, resume and notebook safety."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from notebooks import prepare_main_colab as builder
from experiments.colab_source import extract_source_archive
from experiments.colab_main import protocol as p, rehearsal as r


class CandidatePlanTests(unittest.TestCase):
    def test_exact_frozen_plan_and_distinct_actor(self):
        plan = p.verified_plan()
        self.assertEqual(p.digest(plan), builder.PLAN)
        self.assertEqual(plan["actor"], p.OverlapGuard.__module__+"."+p.OverlapGuard.__name__)
        self.assertEqual(plan["candidate_commit"], builder.COMMIT)
        self.assertEqual(plan["encoder_schema"], 11)
        self.assertEqual(plan["training_agent"]["risk_weight"], .5)
        self.assertEqual(plan["inference_risk_weight"], .25)
        self.assertEqual(plan["training_agent"]["alpha"], .9)
        self.assertEqual(tuple(plan["model_contract"]["objective_weights"]), (.6, .25, .15))
        self.assertEqual(plan["high_load_per_user_hz"], 12)
        self.assertEqual(plan["nominal"]["arrival_rate_per_user_hz"], 3)
        self.assertEqual(plan["nominal"]["mec_background_fraction"], .1)

    def test_coverage_and_no_model_selection(self):
        plan = p.verified_plan()
        self.assertEqual(plan["planned"], dict(training=2500, cases=560, candidate=2800, control=2800,
                                               references=2800, total=10900))
        self.assertEqual(tuple(p.PROFILES), p.audit.PROFILES)
        self.assertEqual(set(p.REFERENCES), set(p.evaluation.archive.references(0)))
        self.assertEqual(p.REFERENCES[0], "greedy_lowest_compute_load")
        self.assertFalse(plan["smoke"]["counts_toward_study"])

    def test_seed_domains_are_reproducible_and_disjoint(self):
        agents, smoke = p.seeds()
        self.assertEqual(agents, [176749, 445928, 592980, 343852, 934748])
        self.assertFalse(set(agents + [smoke]).intersection(p.HISTORY))
        seen = set()
        for stage, count in (("train", 500), ("smoke", 4), ("probe", 2),
                             ("grid", 40), ("blockage", 40), ("arrivals", 40)):
            for i in range(count):
                row = p.streams(stage, i)
                self.assertEqual(row, p.streams(stage, i))
                self.assertTrue(min(row.values()) >= 1 << 63)
                self.assertFalse(set(row.values()) & seen)
                seen.update(row.values())
            with self.assertRaises(ValueError):
                p.streams(stage, count)
        for stage, idx in (("test", 0), ("grid", -1), ("train", True)):
            with self.assertRaises(ValueError):
                p.streams(stage, idx)

    def test_guard_drift_is_detected_outside_core_fingerprint(self):
        with patch.object(p, "text_hash", return_value="0"*64):
            with self.assertRaisesRegex(ValueError, "unmatched source"):
                p.verified_plan()
        with patch.object(p, "EPISODES", 501):
            with self.assertRaisesRegex(ValueError, "frozen plan changed"):
                p.verified_plan()

    def test_plan_cannot_launch_training_or_open_legacy_splits(self):
        with patch.object(r, "advance", side_effect=AssertionError), patch.object(
                r, "generate_scenario", side_effect=AssertionError), patch(
                "risk_aware_v2x.scenarios.protocol.DevelopmentProtocol.episode_seeds", side_effect=AssertionError):
            plan = r.run("plan")
            self.assertTrue(plan["planning_only"])
            self.assertFalse(plan["main_launch_available"] or plan["test_split_accessed"])
            for name in ("main", "train", "study", "test"):
                with self.assertRaises(ValueError):
                    r.run(name, Path("forbidden"))


class RehearsalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(r.deterministic_cpu())
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.info = r.identity()

    def test_split_recovery_export_and_actor_immutability(self):
        _, two = r.checkpoint(self.root, 2, self.info)
        _, same = r.checkpoint(self.root, 2, self.info)
        self.assertEqual(two, same)
        agent, four = r.checkpoint(self.root, 4, self.info)
        self.assertEqual(four["previous"], p.digest(two))
        self.assertTrue(four["updates"] > 0)
        config, mode = agent.config, agent.online.training
        actor = p.actor(agent)
        self.assertIsInstance(actor, p.OverlapGuard)
        self.assertEqual(actor.policy.risk_weight, .25)
        self.assertEqual((agent.config, agent.online.training), (config, mode))
        self.assertEqual(r.model_fingerprint(agent), four["model_sha256"])
        result = r.verify(self.root, self.info)
        self.assertTrue(result["resumed_matches_uninterrupted"])
        self.assertEqual(result["study_credit"], 0)
        with ZipFile(result["archive"]) as z:
            report = json.loads(z.read("verification.json"))
            for profile in ("nominal", "high_load"):
                self.assertEqual(set(report["probe"][profile]["outcomes"]),
                                 {p.CANDIDATE, p.CONTROL, *p.REFERENCES})
            self.assertFalse(report["test_split_accessed"] or report["main_training_started"])

    def test_wrong_seed_or_budget_cannot_enter_rehearsal(self):
        agent = r.fresh()
        with self.assertRaises(ValueError):
            r.advance(agent, 0, 500, 0)
        agent.seed = p.seeds()[0][0]
        with self.assertRaises(ValueError):
            r.advance(agent, 0, 2, 0)
        with self.assertRaises(ValueError):
            r.checkpoint(self.root, 500, self.info)

    def test_missing_modified_or_foreign_resume_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            r.checkpoint(self.root, 4, self.info)
        _, two = r.checkpoint(self.root, 2, self.info)
        with self.assertRaisesRegex(ValueError, "different smoke"):
            r.checkpoint(self.root, 4, dict(self.info, runtime={}))
        (self.root / two["checkpoint"]).write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            r.checkpoint(self.root, 4, self.info)
        self.assertFalse((self.root / "step-4.json").exists())


class BundleTests(unittest.TestCase):
    def test_plan_is_pinned_and_actions_are_off_by_default(self):
        nb = builder.notebook("1"*64)
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 6)
        for source in code:
            compile(source, "<cell>", "exec")
        scope = {}
        with patch("builtins.print"):
            exec(code[0], scope)
        self.assertEqual(scope["PLAN"], p.digest(p.verified_plan()))
        with patch.object(Path, "read_bytes", return_value=b"wrong"):
            with self.assertRaisesRegex(ValueError, "Wrong source"):
                exec(code[1], scope)
        with patch("subprocess.run", side_effect=AssertionError):
            for source in code[2:]:
                exec(source, scope)
        self.assertFalse(scope["DRIVE_READY"])

    @unittest.skipUnless((builder.ROOT / ".git").exists(), "requires frozen Git tree")
    def test_package_filters_and_offline_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "handoff"
            manifest = builder.build(output)
            with self.assertRaises(FileExistsError):
                builder.build(output)
            for name, sha in manifest["hashes"].items():
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), sha)
            root = extract_source_archive(output/"source.zip", Path(folder)/"source",
                                          expected_commit=p.COMMIT, expected_source_sha256=p.CORE)
            self.assertFalse(list(root.rglob("*.pt")))
            self.assertFalse((root / "experiments/analysis/receipt_guard.py").exists())
            for f, sha in p.SCIENTIFIC_FILES.items():
                self.assertEqual(p.text_hash(root / f), sha)
            self.assertEqual(p.digest(json.loads((root / "experiments/colab_main/protocol_v1.json").read_bytes())),
                             builder.PLAN)
