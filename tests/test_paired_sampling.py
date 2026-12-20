"""Online experience must remain independent under coupled random draws."""

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import unittest

from experiments.analysis import train_paired_sampling as train
from experiments.analysis import summarize_paired_sampling as report
from experiments.learning_runtime import deterministic_cpu
from experiments.sv_load_protocol import digest
from risk_aware_v2x.agents.replay import ReplayBuffer
from test_neural_agents import neural_fixture


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(deterministic_cpu())
        _, _, self.item = neural_fixture("qr_dqn_cvar", replay_capacity=5)
        self.plan = dict(capacity=5, batch=2, size_prefix=[2, 4, 4, 5], warmup=2, transitions=7, updates=6)

    def simulate(self, sizes, offset=0):
        obj = train.PairedReplay(5, self.plan["size_prefix"])
        for n in sizes:
            while obj.insertions < n:
                obj.append(replace(self.item, start_slot=offset + obj.insertions))
            batch = obj.sample(2)
            indexes = obj.draws[-1][1]
            self.assertEqual(len(set(indexes)), 2)
            self.assertEqual([x.start_slot for x in batch], [offset+k for k in obj.last])
            self.assertEqual([list(obj)[k] for k in indexes], list(batch))
        return obj

    def test_reference_is_identical_to_uniform_sampler_after_ring_wrap(self):
        obj = self.simulate([2, 4, 4, 5, 6, 7])
        standard = ReplayBuffer(capacity=5, seed=train.BATCH_SEED)
        n = 0
        for count, positions in obj.draws:
            while n < count:
                standard.append(replace(self.item, start_slot=n))
                n += 1
            sampled = standard.sample(2)
            self.assertEqual([x.start_slot % 5 for x in sampled], positions)
        self.assertEqual(standard.state_dict(), obj.state_dict())
        self.assertEqual(train.audit(obj.draws, self.plan, True), (0, digest(obj._rng.getstate())))

    def test_different_sizes_do_not_desynchronize_other_updates_or_copy_inputs(self):
        first = self.simulate([2, 4, 4, 5, 6, 7])
        other = self.simulate([2, 3, 4, 5, 7, 7], 100)
        self.assertNotEqual(first.state_dict()["items"], other.state_dict()["items"])
        self.assertEqual(first._rng.getstate(), other._rng.getstate())
        self.assertEqual([v for _, v in first.draws[2:]], [v for _, v in other.draws[2:]])
        self.assertEqual(train.audit(other.draws, self.plan)[0], 1)
        with self.assertRaises(ValueError):
            train.audit(other.draws, self.plan, True)

    def test_training_draws_require_correct_counts_order_and_positions(self):
        draws = self.simulate([2, 4, 4, 5, 6, 7]).draws
        for bad in [draws[:-1], [[1, [0, 1]], *draws[1:]], [*draws[:-1], [8, [0, 1]]],
                    [*draws[:-1], [7, list(reversed(draws[-1][1]))]]]:
            with self.assertRaises(ValueError):
                train.audit(bad, self.plan)
        with self.assertRaises(ValueError):
            train.PairedReplay(3, [1]).sample(2)

    def test_sampler_only_does_not_change_exploration_or_initialization(self):
        scene = train.SVLoadEvaluation()
        config = scene.learner.learning.agent_configuration("qr_dqn_cvar")
        encoder = train.parent.encoder_for(scene, train.CONTROL)
        for seed in train.SEEDS:
            actor = train.SharedDeadlineAgent(config, encoder, seed=seed)
            original = train.base.model_fingerprint(actor)
            original_rng = actor.replay.state_dict()["rng_state"]
            actor.replay = train.PairedReplay(config.replay_capacity, [])
            self.assertEqual(original, train.base.model_fingerprint(actor))
            self.assertEqual(original_rng == actor.replay.state_dict()["rng_state"], seed == train.SOURCE)
            self.assertFalse(actor._exploration)

    def test_retention_rules_reject_individual_regressions_and_lost_wins(self):
        arm, other = report.stats.ARMS
        keys = report.stats.earlier
        tables = dict(means=[{"method": a, "profile": "high_load", keys.WORK: .4, keys.SYSTEM: .006}
                             for a in (arm, other)],
                      members=[dict(method=a, deadline_misses=3, short_misses=1) for a in (arm, other)])
        checks = {"A": dict(work_range_lower=True, work_sd_lower=True, nominal_cost_nonincreasing=True,
                            nominal_cvar_nonincreasing=True, lost_wins={"mean_episode_total_cost": 0})}
        self.assertTrue(report.passed(checks, report.retention(tables)))
        for kind, k in (("means", keys.WORK), ("means", keys.SYSTEM),
                        ("members", "deadline_misses"), ("members", "short_misses")):
            row = tables[kind][1]
            before = row[k]
            row[k] += 1
            self.assertFalse(report.passed(checks, report.retention(tables)))
            row[k] = before
        checks["A"]["lost_wins"]["mean_episode_total_cost"] = 1
        self.assertFalse(report.passed(checks, report.retention(tables)))


class EvidenceTests(unittest.TestCase):
    def test_artifacts_match_controls_and_all_guardrails(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        summary = json.loads((docs / "paired_sampling_summary_20261220.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["cases"], summary["rollouts"], summary["new_rollouts"], summary["reused"]),
                         (976, 4880, 3904, 976))
        self.assertFalse(summary["policy_promoted"] or summary["main_training_started"]
                         or summary["test_split_accessed"])
        self.assertEqual(set(summary["proofs"]), set(report.study.MEMBERS))
        self.assertEqual(len({p["rng"] for p in summary["proofs"].values()}), 1)
        self.assertEqual(len({p["final_replay"] for p in summary["proofs"].values()}), 5)
        self.assertEqual(summary["proofs"][report.study.ANCHOR]["different_sizes"], 0)
        self.assertEqual(len(summary["records"]), 5)
        for r in summary["records"]:
            self.assertEqual((r["episodes"], r["transitions"], r["updates"]), (500, 8930, 8899))
        tables = {}
        for name in ("members", "means", "references", "changes", "dispersion", "paired_intervals"):
            text = (docs / f"paired_sampling_{name}_20261220.csv").read_text(encoding="utf-8")
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), summary[name + "_sha256"])
            tables[name] = list(csv.DictReader(text.splitlines()))
        with (docs / "seed_replication_members_20261219.csv").open(encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r["method"] == report.ONLINE]
        self.assertEqual(old, [r for r in tables["members"] if r["method"] == report.ONLINE])
        records = {(r["cohort"], r["profile"], r["method"], r["seed"]): r for r in tables["members"]}
        self.assertEqual(len(records), 300)
        self.assertEqual(sum(int(r["cases"]) for r in records.values()), 9760)
        self.assertEqual(len(tables["changes"]), 150)
        for r in tables["changes"]:
            old, paired = [records[r["cohort"], r["profile"], a, r["seed"]] for a in report.ARMS]
            if r["seed"] == report.study.ANCHOR:
                self.assertEqual(dict(old, method=train.PAIRED), paired)
                self.assertEqual(int(r["changed"]), 0)
            for k, rescued, late in (("deadline_misses", "rescued", "newly_late"),
                                     ("short_misses", "short_rescued", "short_newly_late")):
                self.assertEqual(int(old[k])-int(paired[k]), int(r[rescued])-int(r[late]))
        self.assertEqual(len(tables["references"]), 30*5*len(report.stats.earlier.METRICS))
        self.assertEqual(len(tables["paired_intervals"]), 24)
        for r in tables["dispersion"]:
            v = [float(records[r["cohort"], r["profile"], r["method"], s][r["metric"]])
                 for s in report.study.MEMBERS]
            self.assertAlmostEqual(float(r["spread"]), max(v)-min(v))
            self.assertAlmostEqual(float(r["sd"]), stdev(v))
            self.assertAlmostEqual(float(r["mean"]), mean(v))
        for r in tables["references"]:
            for name in ("online", "paired"):
                sign = 1 if r["metric"] == report.stats.earlier.TIMELY else -1
                self.assertEqual(r[name+"_better"] == "True", (float(r[name])-float(r["fixed"]))*sign > 0)
        for k, guard in summary["retention"].items():
            for a, field in zip(report.ARMS, ("online", "paired"), strict=True):
                if k in ("short_misses", "deadline_misses"):
                    value = sum(int(r[k]) for r in records.values() if r["method"] == a)
                else:
                    value = mean(float(r[k]) for r in tables["means"]
                                 if r["method"] == a and r["profile"] == "high_load")
                self.assertAlmostEqual(value, guard[field])
            self.assertEqual(guard["passed"], guard["paired"] <= guard["online"])
        self.assertEqual(summary["passed"], report.passed(summary["checks"], summary["retention"]))
