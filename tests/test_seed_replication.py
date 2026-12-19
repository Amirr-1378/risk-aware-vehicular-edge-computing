"""Independent learner seeds, frozen trace, paired dispatch and acceptance checks."""

import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.analysis import benchmark_seed_replication as bench
from experiments.analysis import evaluate_seed_replication as evaluate
from experiments.analysis import summarize_seed_replication as report
from experiments.analysis import train_seed_replication as train
from experiments.analysis.evaluate_seed_replication import MEMBERS
from experiments.analysis.train_seed_replication import ARMS, COHORTS, SEEDS
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import digest
from risk_aware_v2x.models.randomness import RandomStreams


class ReplicationTests(unittest.TestCase):
    def test_exploratory_route_margin_uses_only_valid_scores(self):
        opts = SimpleNamespace(alpha=.9, effective_risk_weight=.25)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        atoms = torch.tensor([[[1., 3.], [1., 1.], [float("nan"), 0.]],
                              [[2., 2.], [6., 6.], [3., 3.]]])
        self.assertEqual(report.route_margins(atoms, mask, opts).tolist(), [1.25, -1.])
        mask[0, 1] = False
        with self.assertRaises(ValueError):
            report.route_margins(atoms, mask, opts)
        mask[0, 2] = True
        with self.assertRaises(ValueError):
            report.route_margins(atoms, mask, opts)

    def test_seed_draw_and_fixed_design(self):
        stream = RandomStreams(20261219).stream("replication:training-seeds:v1")
        self.assertEqual(tuple(stream.randrange(100000, 1000000) for _ in range(5)), SEEDS)
        self.assertEqual(len(set(SEEDS)), 5)
        self.assertTrue(set(SEEDS).isdisjoint({11, 29, 47, 71, 97}))
        self.assertEqual(ARMS, ("local_wait", "within_seed_midpoint"))
        self.assertEqual(len(report.fixed_means()), 150)
        self.assertEqual(len(train.pilot.study.cases())*2 + len(train.check.cases()), 976)

    def test_training_journal_rejects_seed_or_weight_changes(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            plan = dict(updates=8899, transitions=8930, scenes_sha256="training")
            _publish(root / "contract.json", plan)
            records = []
            for s in SEEDS:
                path = root / f"{train.CONTROL}-{s}.pt"
                path.write_bytes(str(s).encode())
                records.append(dict(**plan, arm=train.CONTROL, seed=s, episodes=500,
                                    initial_model_sha256=str(s), final_model_sha256=str(s+1),
                                    contract_sha256=digest(plan), checkpoint_sha256=_sha(path)))
            journal = dict(contract_sha256=digest(plan), records=records)
            _publish(root / "training.json", journal)
            self.assertEqual(train.checked_records(root, plan), records)
            for change in (dict(seed=11), dict(episodes=499), dict(updates=8898),
                           dict(initial_model_sha256=str(SEEDS[1])), dict(scenes_sha256="other")):
                bad = deepcopy(journal)
                bad["records"][0].update(change)
                with patch.object(train, "_read", side_effect=[bad, plan]), self.assertRaises(ValueError):
                    train.checked_records(root, plan)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                train.checked_records(root, plan)

    def test_single_seed_dispatch_for_both_policies(self):
        policies = {arm: {s: object() for s in MEMBERS} for arm in ARMS}
        with patch.object(evaluate.pilot, "rollout", side_effect=lambda pair, actor, s, tasks: actor) as dispatch:
            rows = evaluate.evaluate(None, {}, policies)
        self.assertEqual(dispatch.call_count, 10)
        for s in MEMBERS:
            for a in ARMS:
                self.assertIs(rows[s][a], policies[a][s])

    def test_paired_tasks_and_fully_observed_groups(self):
        task = dict(id=9, deadline=.15, budget=.1, late=False, margin=0.)
        metrics = dict(arrived_tasks=1, completed_tasks=1, deadline_misses=0)
        row = dict(tasks=[task], metrics=metrics, actions={"9": 0})
        group = {s: {a: deepcopy(row) for a in ARMS} for s in MEMBERS}
        fingerprint = digest([(9, (.15, .1))])
        report.check_rows(group, fingerprint)
        for change in (dict(actions={}), dict(tasks=[dict(task, budget=.2)]),
                       dict(tasks=[dict(task, late=True)])):
            bad = deepcopy(group)
            bad[MEMBERS[-1]][ARMS[1]].update(change)
            with self.assertRaises(ValueError):
                report.check_rows(bad, fingerprint)
        group[MEMBERS[0]].pop(ARMS[0])
        with self.assertRaises(ValueError):
            report.check_rows(group, fingerprint)
        del group[MEMBERS[0]]
        with self.assertRaises(ValueError):
            report.check_rows(group, fingerprint)

    def test_bootstrap_pairs_fitted_seeds_and_recomputes_range(self):
        draws = np.array([[0, 0, 0, 0, 0], [1, 0, 2, 4, 3], [3, 0, 3, 0, 3]])
        original = np.arange(5.)
        avg, spread = report.bootstrap([original, original+1], draws)
        for col in ("lower", "upper", "delta"):
            self.assertAlmostEqual(avg[col], 1.)
            self.assertAlmostEqual(spread[col], 0.)
        _, spread = report.bootstrap([original, original*2], draws)
        self.assertEqual(spread["delta"], 4.)
        self.assertAlmostEqual(spread["lower"], .15)
        self.assertAlmostEqual(spread["upper"], 3.95)
        with self.assertRaises(ValueError):
            report.bootstrap([original[:3], original[:3]], draws)
        with self.assertRaises(ValueError):
            report.bootstrap([original, original*np.nan], draws)

    def test_strict_guards(self):
        checks = {c: dict(nominal_cost_nonincreasing=True, nominal_cvar_nonincreasing=True,
                          high_load_work_spread_and_sd_lower=True, lost_work_wins_vs_greedy=0,
                          high_load_cost_spread_and_sd_lower=False) for c in COHORTS}
        self.assertTrue(report.adoption(checks))
        for change in (dict(nominal_cost_nonincreasing=False), dict(nominal_cvar_nonincreasing=False),
                       dict(high_load_work_spread_and_sd_lower=False), dict(lost_cost_wins=1)):
            bad = deepcopy(checks)
            bad[COHORTS[-1]].update(change)
            self.assertFalse(report.adoption(bad))
        checks.pop(COHORTS[0])
        self.assertFalse(report.adoption(checks))

    def test_interleaved_decisions_are_individual_and_repeatable(self):
        raw = SimpleNamespace(action_mask=(True, True, False))
        samples = [(p, (raw,)) for p in ("nominal", "high_load")]
        policies = {a: {s: SimpleNamespace(act=lambda obs: 0) for s in MEMBERS} for a in ARMS}
        policies[ARMS[1]][MEMBERS[0]].act = lambda obs: 1
        with patch.object(bench, "perf_counter_ns", side_effect=range(1000)):
            results = bench.measure(samples, policies)
        for row in results:
            self.assertEqual(row["pooled"]["calls"], 25)
            self.assertEqual(row["different_routes"], int(row["method"] == ARMS[1]))
        policies[ARMS[1]][MEMBERS[0]].act = lambda obs: 2
        with self.assertRaises(ValueError):
            bench.measure(samples, policies)


class EvidenceTests(unittest.TestCase):
    def test_paired_coverage_and_report_arithmetic(self):
        docs = Path(__file__).resolve().parents[1] / "docs"

        def artifact(key, suffix):
            return (docs / f"seed_replication_{key}_20261219.{suffix}").read_text(encoding="utf-8")

        summary = json.loads(artifact("summary", "json"))
        self.assertFalse(summary["main_training_started"] or summary["test_split_accessed"])
        self.assertEqual((summary["train_episodes"], summary["cases"], summary["rollouts"]), (2500, 976, 9760))
        self.assertEqual({r["seed"] for r in summary["records"]}, set(SEEDS))
        self.assertEqual(summary["passed_all_guards"], report.adoption(summary["checks"]))
        tables = {}
        for k in ("members", "means", "changes", "dispersion", "references", "paired_intervals"):
            text = artifact(k, "csv")
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), summary[k+"_sha256"])
            tables[k] = list(csv.DictReader(text.splitlines()))
        expected = {(c, p, a, s) for c in COHORTS
                    for p in (train.check.PROFILES if c == train.check.COHORT else train.pilot.PROFILES)
                    for a in ARMS for s in MEMBERS}
        records = {(r["cohort"], r["profile"], r["method"], r["seed"]): r for r in tables["members"]}
        self.assertEqual(set(records), expected)
        self.assertEqual(len(tables["members"]), len(expected))
        self.assertEqual(sum(int(r["cases"]) for r in records.values()), summary["rollouts"])
        self.assertEqual(len(tables["changes"]), 150)
        for r in tables["changes"]:
            old, mid = [records[r["cohort"], r["profile"], arm, r["seed"]] for arm in ARMS]
            for k, saved, lost in (("deadline_misses", "rescued", "new_misses"),
                                   ("short_misses", "short_rescued", "new_short_misses")):
                self.assertEqual(int(old[k])-int(mid[k]), int(r[saved])-int(r[lost]))
        for r in tables["dispersion"]:
            v = [float(records[r["cohort"], r["profile"], r["method"], s][r["metric"]]) for s in MEMBERS]
            self.assertAlmostEqual(max(v)-min(v), float(r["spread"]))
            self.assertAlmostEqual(stdev(v), float(r["sd"]))
        for r in tables["references"]:
            for arm in ("original", "midpoint"):
                expected = float(r[arm]) > float(r["fixed"]) if r["metric"] == report.prior.TIMELY else (
                    float(r[arm]) < float(r["fixed"]))
                self.assertEqual(str(expected), r[arm+"_better"])
        clock = json.loads(artifact("clock", "json"))
        self.assertEqual(clock["contract"], summary["evaluation_contract"])
        self.assertEqual(clock["midpoint_models"], summary["midpoint_models"])
        self.assertEqual(len(clock["results"]), 4)
        for r in clock["results"]:
            self.assertEqual(set(r["by_seed"]), set(MEMBERS))
            self.assertEqual(r["pooled"]["calls"], r["inputs"]*len(MEMBERS)*clock["repeats"])
            self.assertLessEqual(r["different_routes"], r["different_destinations"])
            self.assertLessEqual(r["different_destinations"], r["inputs"])
