"""Exercise the actual study code with smoke streams and artificial tabulation fixtures only."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from experiments.colab_main import cases, protocol as p, rehearsal, results, study, training
from experiments.learning_runtime import deterministic_cpu
from experiments.sv_load_protocol import digest
from notebooks import prepare_study as builder
from test_deadline_energy_metrics import metrics


class PlanTests(unittest.TestCase):
    def test_exact_schedule_and_conditions(self):
        plan = study.study_plan()
        self.assertEqual(digest(plan), "f275cc5a78b608f72a8cf24c1090369ad2a1370d53a3b3e799c2284cb862d9da")
        self.assertEqual(plan["planned"], dict(cases=560, candidate=2800, control=2800, references=2800,
                                               training=2500, total=10900))
        self.assertEqual(tuple(plan["fixed_references"]), p.REFERENCES)
        self.assertEqual(plan["primary_reference"], "greedy_lowest_compute_load")
        self.assertEqual(plan["primary_metric"], results.COST)
        self.assertEqual(plan["checkpoint_every"], 10)
        self.assertNotIn(plan["smoke"]["seed"], plan["agent_seeds"])
        grid = list(cases.inputs(plan))
        self.assertEqual(len(set(c["episode_id"] for c in grid)), 560)
        self.assertEqual(len({digest(c["seeds"]) for c in grid}), 120)
        for family in p.FAMILIES:
            for index in range(40):
                same = [c for c in grid if c["family"] == family and c["index"] == index]
                self.assertEqual(len({digest(c["seeds"]) for c in same}), 1)

    def test_all_profiles_constructed_on_probe_keys_only(self):
        specs = p.design()[0]
        pairs = {name: cases.make_pair(dict(profile=name, seeds=p.streams("probe", 0)), specs)
                 for name in p.PROFILES}
        self.assertEqual(len(pairs), 14)
        for name in p.PROFILES:
            pair = pairs[name]
            if name in p.evaluation.BLOCKAGE:
                self.assertIsNotNone(pair.gains)
            elif name.startswith("sv_"):
                self.assertTrue(pair.base.server_load_trace)
            self.assertIsNot(pair.environment(), pair.environment())
        a, b = [cases.evidence(pairs[name])["arrivals"] for name in p.evaluation.ARRIVALS]
        self.assertEqual(sorted((r[0], *r[2:]) for r in a), sorted((r[0], *r[2:]) for r in b))

    def test_main_package_plan_only_and_disabled_stages(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / "handoff"
            manifest = builder.build(folder)
            with self.assertRaises(FileExistsError):
                builder.build(folder)
            for name, value in manifest["files"].items():
                self.assertEqual(rehearsal.sha(folder / name), value)
            archive = folder / builder.SOURCE
            with ZipFile(archive) as source:
                self.assertIsNone(source.testzip())
                self.assertFalse(any(name.endswith(".pt") for name in source.namelist()))
            nb = json.loads((folder / builder.NOTEBOOK).read_bytes())
            code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertEqual(len(code), 6)
            ns = {}
            with patch("builtins.print"):
                exec(code[0], ns)
                ns["ARCHIVE"] = archive
                exec(code[1], ns)
            self.assertTrue(ns["READY"])
            self.assertTrue(ns["preflight"]["planning_only"])
            self.assertFalse(ns["preflight"]["main_training_started"])
            self.assertFalse(ns["preflight"]["test_split_accessed"])
            self.assertEqual(ns["preflight"]["protocol_sha256"], manifest["protocol_sha256"])
            self.assertEqual(ns["preflight"]["metrics"], list(results.COLUMNS))
            with patch("subprocess.Popen", side_effect=AssertionError):
                for code_cell in code[2:]:
                    exec(code_cell, ns)
                self.assertFalse(ns["DRIVE_READY"])
                with self.assertRaises(RuntimeError):
                    ns["project"]("train")
                with patch("builtins.input", return_value="cancel"):
                    exec(code[3].replace("RUN_TRAINING = False", "RUN_TRAINING = True"), ns)
                ns["ARCHIVE"] = folder / "manifest.json"
                with self.assertRaisesRegex(ValueError, "Wrong main_source"):
                    exec(code[1], ns)
                self.assertFalse(ns["READY"])


class SixOutcomeTests(unittest.TestCase):
    def test_full_size_artificial_grid_and_paired_resampling(self):
        plan = study.study_plan()

        def fake(fit, i, offset):
            m = metrics(misses=i % 3, energy=.2 + .01 * fit, mec=fit / 8)
            m.update(query_count=0, total_cost=(1 + i + fit + offset) * .1,
                     mean_task_latency_s=0., mean_task_tardiness_s=0., total_task_tardiness_s=0.)
            return dict(metrics=m, activity=dict(query_ul_active_s=.02))

        def groups():
            for case in cases.inputs(plan):
                i = case["index"]
                rows = {str(s): {p.CANDIDATE: fake(j, i, 0), p.CONTROL: fake(j, i, 1)}
                        for j, s in enumerate(plan["agent_seeds"])}
                rows["fixed"] = {m: fake(4, i, 3) for m in p.REFERENCES}
                yield dict(**case, rows=rows, service_hz=1.e9)

        tables, checks = results.tables(groups(), plan)
        self.assertEqual({name: len(rows) for name, rows in tables.items()},
                         {"means.csv": 98, "members.csv": 140, "paired.csv": 504})
        self.assertTrue(checks["nominal_cost_advantage"])
        for row in tables["paired.csv"]:
            if row["reference"] == p.CONTROL and row["metric"] in (results.COST, results.TAIL):
                self.assertAlmostEqual(row["lower_95"], -.1)
                self.assertAlmostEqual(row["upper_95"], -.1)

    def test_tail_ratios_empty_work_and_seed_weighting(self):
        # One empty case, 38 cases with a late task, one case with two timely results.
        a = np.array([(0, 0, 0, 0, 0, 0, 0)] +
                     [(i, 1, 0, 1, .2, 1, 0) for i in range(1, 39)] + [(39, 2, 2, 2, .8, 1, 1)])
        b = a.copy()
        b[:, 0] += 2
        b[1:, 2] = b[1:, 3]
        grid = np.array([a, b])
        draw = np.arange(40)[None, :]
        sample = results.resample(grid, np.array([[0, 1]]), draw)[0]
        np.testing.assert_allclose(sample, [20.5, 38.5, 10.5, 52.5, 100*(38*.2+.8)/39, 2.5])
        duplicated = results.resample(grid, np.array([[1, 1]]), draw)[0]
        self.assertEqual(duplicated[2], 1)
        fixed = results.resample(grid[:1], np.array([[1, 1]]), draw)[0]
        self.assertEqual(fixed[2], 20)
        blank = results.resample(grid, np.array([[0, 1]]), np.zeros_like(draw))[0]
        self.assertTrue(np.isnan(blank[2:]).all())

    def test_primary_rule_is_strict_and_tail_guard_is_required(self):
        plan = study.study_plan()
        ref = plan["primary_reference"]
        by_method = {m: dict.fromkeys(results.COLUMNS, 1.) for m in (p.CONTROL, p.CANDIDATE, *p.REFERENCES)}
        means = {"nominal": by_method, "high_load": by_method}
        interval = dict(profile="nominal", reference=ref, metric=results.COST, upper_95=0.)
        self.assertFalse(results.decisions(means, [interval], plan)["nominal_cost_advantage"])
        interval["upper_95"] = -.01
        self.assertTrue(results.decisions(means, [interval], plan)["nominal_cost_advantage"])
        by_method[p.CANDIDATE][results.TAIL] = 1.1
        self.assertFalse(results.decisions(means, [interval], plan)["nominal_cost_advantage"])


class SessionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.info = dict(archive_sha256="0"*64, runtime="test-only")
        self.root = Path(temp.name) / study.location(self.info)
        self.plan = study.study_plan()
        self.seed = self.plan["smoke"]["seed"]
        self.plan.update(agent_seeds=[self.seed], checkpoint_every=2, train_episodes=4,
                         families={"grid": ("nominal", "high_load")}, cases_per_profile=10,
                         planned={"cases": 20}, bootstrap=dict(seed=42, draws=20, confidence=.95))
        # All ten fixture indices within a profile intentionally repeat the same probe.
        streams = p.streams
        def fixtures(stage, i):
            if stage == "train":
                return streams("smoke", i)
            if stage == "grid":
                return streams("probe", 0)
            if stage == "smoke":
                return streams(stage, i)
            raise AssertionError(stage)
        for cm in (patch.object(study, "study_plan", return_value=self.plan),
                   patch.object(study, "identity", return_value=self.info),
                   patch.object(p, "streams", fixtures), deterministic_cpu()):
            cm.__enter__()
            self.addCleanup(cm.__exit__, None, None, None)

    def step(self, stage, **kw):
        return study.run(stage, None, root=self.root, confirm=digest(self.info), **kw)

    def test_preconditions_and_corruption(self):
        with self.assertRaises(ValueError):
            study.run("train", None, root=self.root, seed=self.seed, target=2)
        with self.assertRaises(ValueError):
            self.step("train", seed=1, target=2)
        self.assertFalse(self.root.exists())
        with self.assertRaises(ValueError):
            self.step("train", seed=self.seed, target=3)
        self.assertFalse(self.root.exists())
        self.step("train", seed=self.seed, target=2)
        with self.assertRaisesRegex(ValueError, "final checkpoints"):
            self.step("evaluate", target=1)
        with patch.dict(self.info, runtime="changed"):
            with self.assertRaisesRegex(ValueError, "identity"):
                self.step("train", seed=self.seed, target=4)
        next(self.root.rglob("*.pt")).write_bytes(b"partial")
        with patch.object(training, "episode", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "missing or corrupted training file"):
                self.step("train", seed=self.seed, target=4)

    def test_resume_paired_cases_and_verified_archive(self):
        first = self.step("train", seed=self.seed, target=2)
        self.assertEqual(first["status"], "incomplete")
        final = self.step("train", seed=self.seed, target=4)
        self.assertEqual(final, self.step("train", seed=self.seed, target=4))
        independent = rehearsal.fresh()
        slots, _ = rehearsal.advance(independent, 0, 4, 0)
        self.assertEqual((final["slots"], final["model_sha256"]), (slots, rehearsal.model_fingerprint(independent)))
        agents, _ = training.final_models(self.root, digest(self.info), self.plan)
        self.assertEqual(digest(independent.replay.state_dict()), digest(agents[str(self.seed)].replay.state_dict()))
        real_rollout = cases.paired_rollouts
        fixtures = {}
        def repeat(pair, case, actors):
            name = case["profile"]
            if name not in fixtures:
                fixtures[name] = real_rollout(pair, case, actors)
            return fixtures[name]
        with patch.object(cases, "paired_rollouts", side_effect=repeat) as rollout:
            self.assertEqual(self.step("evaluate", target=1)["completed_cases"], 1)
            _, last = training.final_models(self.root, digest(self.info), self.plan)
            last[str(self.seed)]["checkpoint_sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "unmatched evaluation inputs"):
                list(cases.committed(self.root, self.plan, digest(self.info), study.model_sources(last)))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self.step("export")
            self.assertEqual(self.step("evaluate", target=20)["completed_rollouts"], 140)
            self.assertEqual(self.step("evaluate", target=20)["status"], "complete")
            self.assertEqual(rollout.call_count, 20)
        report = self.step("export")
        self.assertEqual(rehearsal.sha(Path(report["archive"])), report["archive_sha256"])
        with ZipFile(report["archive"]) as archive:
            for name, value in json.loads(archive.read("hashes.json")).items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), value)
            means = list(csv.DictReader(archive.read("means.csv").decode().splitlines()))
            self.assertEqual(len(means), 14)
            self.assertEqual(tuple(means[0]), ("profile", "method", *results.COLUMNS))
            self.assertEqual(len(archive.read("paired.csv").splitlines()), 1 + 2 * 6 * 6)
        marker = self.root / "cases" / "case-0000.json"
        marker.write_bytes(marker.read_bytes().replace(b"nominal", b"changed"))
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.step("export")
