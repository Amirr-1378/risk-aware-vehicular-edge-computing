"""Audit the controls, replay event order, matched evaluation and evidence."""

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from experiments.analysis import evaluate_common_replay as evaluation
from experiments.analysis import summarize_common_replay as report
from experiments.analysis import train_common_replay as study
from experiments.learning_runtime import deterministic_cpu
from experiments.run_learning_audit import model_fingerprint
from experiments.sv_load_protocol import digest
from risk_aware_v2x.agents.neural import NeuralCostAgent
from test_neural_agents import neural_fixture


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(deterministic_cpu())
        self.first, self.encoder, self.item = neural_fixture("qr_dqn_cvar", replay_capacity=3)
        self.events = []
        self.first.replay = study.LoggedReplay(3, self.events.append)

    def follower(self, seed=8):
        new = NeuralCostAgent(self.first.config, self.encoder, seed=seed)
        new.replay = study.LoggedReplay(3, None)
        return new

    def record(self):
        for i in range(8):
            self.first.observe(replace(self.item, start_slot=i))
            if i % 2:
                self.first.learn()
                self.first.learn()

    def test_duplicates_by_value_remain_distinct_after_overwrite(self):
        for _ in range(7):
            self.first.replay.append(replace(self.item))
        self.first.replay.sample(3)
        self.assertEqual(set(self.events[-1]), {4, 5, 6})
        self.assertEqual(len(self.first.replay.ids), 3)

    def test_same_initial_weights_reproduce_optimizer_result(self):
        self.record()
        copy = self.follower()
        study.apply_events(copy, json.loads(json.dumps(self.events)))
        self.assertEqual(model_fingerprint(copy), model_fingerprint(self.first))
        self.assertEqual(copy.gradient_updates, 8)
        self.assertEqual(copy.replay.state_dict(), self.first.replay.state_dict())
        for a, b in zip(self.first.target.parameters(), copy.target.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_different_initialization_keeps_training_data_and_batch_order(self):
        self.record()
        other = self.follower(17)
        study.apply_events(other, self.events)
        self.assertNotEqual(model_fingerprint(other), model_fingerprint(self.first))
        self.assertEqual(other.replay.state_dict(), self.first.replay.state_dict())
        self.assertEqual(other.gradient_updates, self.first.gradient_updates)
        self.assertEqual(other._exploration, {})

    def test_reject_reordered_or_premature_minibatches(self):
        self.record()
        self.events[2].reverse()
        for data in (self.events, [[0, 1]], ["incomplete"]):
            with self.assertRaises(ValueError):
                study.apply_events(self.follower(), data)

    def test_disk_roundtrip_and_truncated_stream(self):
        self.record()
        with TemporaryDirectory() as folder:
            blocks = study.Blocks(Path(folder))
            for event in self.events:
                blocks.emit(event)
            blocks.flush()
            self.assertEqual(study.consume(Path(folder), len(self.events), self.follower()), digest(blocks.hashes))
            with self.assertRaises(ValueError):
                study.consume(Path(folder), len(self.events)+1, self.follower())

    def test_all_initializations_use_original_values_and_one_sampler(self):
        plan = study.SVLoadEvaluation()
        models = [study.build(plan, s) for s in study.SEEDS]
        self.assertEqual(len({model_fingerprint(a) for a in models}), 5)
        self.assertEqual(len({a.replay.state_dict()["rng_state"] for a in models}), 1)
        native = study.SharedDeadlineAgent(models[0].config, study.parent.encoder_for(plan, study.CONTROL),
                                           seed=study.SOURCE)
        self.assertEqual(native.replay.state_dict(), models[0].replay.state_dict())
        self.assertEqual(model_fingerprint(native), model_fingerprint(models[0]))


class AnalysisTests(unittest.TestCase):
    def test_anchor_requires_all_outcomes_to_match(self):
        expected = dict(actions={"3": 2}, metrics={"total_cost": 2.0})
        actual = dict(expected, actions={3: 2})
        evaluation.compare_anchor(actual, expected)
        for bad in (dict(actual, actions={3: 0}), dict(actual, metrics={"total_cost": 3.0})):
            with self.assertRaises(ValueError):
                evaluation.compare_anchor(bad, expected)

    def test_paired_case_resampling_keeps_all_initializations_together(self):
        rows = [dict(rows={s: {a: dict(metrics=dict(total_cost=v+j*(i+1),
                mec_completed_workload_fraction=.1*(v+j*(i+1)))) for i, a in enumerate(report.ARMS)}
                for j, s in enumerate(report.MEMBERS)}) for v in (0., .5)]
        stats = report.paired_intervals(rows, np.array([[0, 0], [1, 0], [1, 1]]))
        for r, value in zip(stats, (2., 4., .2, .4), strict=True):
            for k in ("lower", "delta", "upper"):
                self.assertAlmostEqual(r[k], value)

    def test_reference_direction_and_ties(self):
        for k in (report.earlier.WORK, report.earlier.COST, report.earlier.SYSTEM):
            self.assertTrue(report.compare(k, 1., 3., 2.)["online_better"])
        result = report.compare(report.earlier.TIMELY, .9, .8, .8)
        self.assertTrue(result["online_better"])
        self.assertFalse(result["common_better"])

    def test_deadline_switches_use_task_ids(self):
        before = [dict(id=4, deadline=.15, late=True), dict(id=9, deadline=.6, late=False)]
        after = [dict(t, late=not t["late"]) for t in reversed(before)]
        e = dict(rows={"s": {study.ONLINE: dict(tasks=before, decisions="a"),
                             study.COMMON: dict(tasks=after, decisions="b")}})
        self.assertEqual(report.changes([e], "s"), dict(changed=1, rescued=1, newly_late=1,
                                                       short_rescued=1, short_newly_late=0))
        after[0]["deadline"] = .3
        with self.assertRaises(ValueError):
            report.changes([e], "s")


class EvidenceTests(unittest.TestCase):
    def test_complete_comparison_and_unchanged_control(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        summary = json.loads((docs / "common_replay_summary_20261220.json").read_text(encoding="utf-8"))
        self.assertFalse(summary["policy_promoted"] or summary["main_training_started"]
                         or summary["test_split_accessed"])
        self.assertEqual((summary["cases"], summary["rollouts"], summary["anchor_matches"]), (976, 4880, 976))
        self.assertEqual(set(summary["proofs"]), set(report.MEMBERS))
        for field in ("stream", "final_replay"):
            self.assertEqual(len({p[field] for p in summary["proofs"].values()}), 1)
        self.assertEqual(len({r["initial_model_sha256"] for r in summary["records"]}), 5)
        for r in summary["records"]:
            self.assertEqual((r["episodes"], r["transitions"], r["updates"]), (500, 8930, 8899))
        tables = {}
        for name in ("members", "means", "references", "changes", "dispersion", "paired_intervals", "probe"):
            text = (docs / f"common_replay_{name}_20261220.csv").read_text(encoding="utf-8")
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), summary[name+"_sha256"])
            tables[name] = list(csv.DictReader(text.splitlines()))
        probes = {(r["method"], r["seed"]): r for r in tables["probe"]}
        self.assertEqual(len(probes), 10)
        self.assertEqual(len({(probes[study.COMMON, s]["wait_limit_s"], probes[study.COMMON, s]["pending_limit"])
                              for s in report.MEMBERS}), 1)
        self.assertEqual({r["inputs"] for r in probes.values()}, {"10179"})
        self.assertEqual(dict(probes[study.ONLINE, report.ANCHOR], method=study.COMMON),
                         probes[study.COMMON, report.ANCHOR])
        before = json.loads((docs / "seed_replication_summary_20261219.json").read_text(encoding="utf-8"))
        for r in before["exploratory_training_margins"]:
            self.assertAlmostEqual(r[study.ONLINE], float(probes[study.ONLINE, str(r["seed"])]["mean_margin"]))
        with (docs / "seed_replication_members_20261219.csv").open(encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["method"] == study.ONLINE]
        self.assertEqual(old, [r for r in tables["members"] if r["method"] == study.ONLINE])
        records = {(r["cohort"], r["profile"], r["method"], r["seed"]): r for r in tables["members"]}
        self.assertEqual(len(records), 300)
        self.assertEqual(sum(int(r["cases"]) for r in records.values()), 9760)
        self.assertEqual(len(tables["changes"]), 150)
        for r in tables["changes"]:
            old, common = [records[r["cohort"], r["profile"], a, r["seed"]] for a in report.ARMS]
            if r["seed"] == report.ANCHOR:
                self.assertEqual(dict(old, method=study.COMMON), common)
                self.assertEqual(int(r["changed"]), 0)
            for k, rescued, late in (("deadline_misses", "rescued", "newly_late"),
                                     ("short_misses", "short_rescued", "short_newly_late")):
                self.assertEqual(int(old[k])-int(common[k]), int(r[rescued])-int(r[late]))
        self.assertEqual(len(tables["references"]), 30*5*len(report.earlier.METRICS))
        for r in tables["dispersion"]:
            v = [float(records[r["cohort"], r["profile"], r["method"], s][r["metric"]]) for s in report.MEMBERS]
            self.assertAlmostEqual(float(r["spread"]), max(v)-min(v))
            self.assertAlmostEqual(float(r["sd"]), stdev(v))
