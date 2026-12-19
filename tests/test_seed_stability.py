"""Exact within-seed checkpoint rules, single-network inference and paired evidence."""

from copy import deepcopy
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.analysis import confirm_seed_stability as confirmation, evaluate_seed_stability as pilot
from experiments.analysis import probe_seed_stability as probe, summarize_seed_stability as report
from experiments.learning_runtime import deterministic_cpu
from risk_aware_v2x.agents.local_queue import LocalQueue
from risk_aware_v2x.agents.own_context import OwnIssuedSummary
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy
from risk_aware_v2x.agents.temporal_snapshot import midpoint_network, midpoint_policy, prepared_snapshot
from test_fast_local_wait import reference
from test_slotted_environment import make_env, to_decision


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(deterministic_cpu())
        self.actor = reference()
        self.agent = self.actor.agent
        self.agent.gradient_updates = self.agent.config.target_update_interval + 1

    def test_midpoint_is_unweighted_by_seed_and_independent_of_source(self):
        with torch.no_grad():
            for new, old in zip(self.agent.online.parameters(), self.agent.target.parameters(), strict=True):
                new.fill_(.25)
                old.fill_(-.75)
        snapshot = midpoint_network(self.agent)
        with torch.no_grad():
            for new, old, val in zip(self.agent.online.parameters(), self.agent.target.parameters(),
                                     snapshot.parameters(), strict=True):
                self.assertTrue((new == .25).all() and (old == -.75).all())
                new.zero_()
                old.zero_()
                self.assertTrue((val == -.25).all())
                self.assertFalse(val.requires_grad)
        self.assertFalse(snapshot.training)

    def test_synchronized_snapshot_has_original_decision_and_one_actor(self):
        self.agent.target.load_state_dict(self.agent.online.state_dict())
        self.assertEqual(pilot.fingerprint(midpoint_network(self.agent)), pilot.fingerprint(self.agent.online))
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        raw = env.observations[1]
        servers = (raw.servers[0], None, None, None)
        raw = replace(raw, servers=servers, action_mask=(True, True, False, False, False))
        args = (raw, OwnIssuedSummary(1, 0, 0.), LocalQueue(1, .01), .10)
        before, after = PreparedLocalWaitPolicy(self.actor), midpoint_policy(self.actor)
        self.assertIs(type(after), PreparedLocalWaitPolicy)
        self.assertFalse(hasattr(after, "agent"))
        self.assertEqual(after.limits, before.limits)
        self.assertEqual(before.act(*args), after.act(*args))
        pilot.prior.check_views(before.views(*args[:2]), after.views(*args[:2]), raw.action_mask)

    def test_refuse_untrained_training_nonfinite_and_mismatched_networks(self):
        self.agent.gradient_updates = 0
        with self.assertRaises(ValueError):
            midpoint_network(self.agent)
        self.agent.gradient_updates = self.agent.config.target_update_interval
        self.agent.online.train()
        with self.assertRaises(ValueError):
            midpoint_network(self.agent)
        self.agent.online.eval()
        with torch.no_grad():
            self.agent.target.mec[-1].bias[0] = torch.inf
        with self.assertRaises(ValueError):
            midpoint_network(self.agent)
        self.agent.target = deepcopy(self.agent.online).double()
        with self.assertRaises(ValueError):
            midpoint_network(self.agent)
        with self.assertRaises(TypeError):
            prepared_snapshot(SimpleNamespace(), self.agent.online)

    def test_balanced_diagnostic_requires_three_seeds(self):
        x = torch.tensor([[0, 1, 2], [0, 1, 3], [0, 0, 2]])
        self.assertEqual(probe.disagreement(x), 2)
        self.assertEqual(probe.disagreement(x == 0), 1)
        with self.assertRaises(ValueError):
            probe.disagreement(x[:2])
        with self.assertRaises(ValueError):
            probe.probe({"11": self.actor})


class PairedValidationTests(unittest.TestCase):
    def test_confirmatory_streams_and_pairing(self):
        cases = confirmation.cases()
        self.assertEqual(len(cases), 80)
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(a["seeds"], b["seeds"])
            self.assertEqual((a["profile"], b["profile"]), confirmation.PROFILES)
        self.assertEqual(len({r["seeds"]["channel_seed"] for r in cases}), 40)

    def test_pairing_preserves_both_directions_of_deadline_change(self):
        tasks = [dict(id=1, deadline=.15, late=True), dict(id=2, deadline=.6, late=False)]
        old = dict(tasks=tasks, decisions="a", metrics=dict(completed_tasks=2, arrived_tasks=2))
        new = dict(old, tasks=[dict(t, late=not t["late"]) for t in reversed(tasks)], decisions="b")
        rows = [dict(rows={"11": {pilot.CONTROL: old, pilot.MID: new}})]
        self.assertEqual(report.matched_counts(rows, "11"), dict(changed_trajectories=1, new_misses=1,
                         rescued=1, new_short_misses=0, short_rescued=1))
        new["tasks"][0]["deadline"] = .15
        with self.assertRaises(ValueError):
            report.matched_counts(rows, "11")

    def test_resample_matched_cases_with_seeds_held_fixed(self):
        rows = []
        for i in (.1, .2, .4):
            rows.append(dict(rows={s: {a: dict(metrics=dict(total_cost=i+j*(1+k),
                mec_completed_workload_fraction=i+.1*j*(1+k))) for k, a in enumerate(confirmation.ARMS)}
                for j, s in enumerate(confirmation.study.SEEDS)}))
        result = report.paired_intervals(rows, np.random.default_rng(42))
        for r, value in zip(result, (1., 2., .1, .2), strict=True):
            for name in ("midpoint_minus_original", "lower", "upper"):
                self.assertAlmostEqual(r[name], value)


class EvidenceTests(unittest.TestCase):
    def test_published_tables_cover_all_cases_and_both_methods(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        def artifact(key, suffix):
            return (docs / f"seed_stability_{key}_20261219.{suffix}").read_text(encoding="utf-8")

        tables = {}
        for name in ("summary", "clock"):
            metadata = json.loads(artifact(name, "json"))
            self.assertFalse(metadata["training_executed"] or metadata["test_split_accessed"])
            self.assertEqual(set(metadata["models"]), set(confirmation.study.SEEDS))
            for key, value in metadata.items():
                if key.endswith("_sha256") and key != "samples_sha256":
                    label = key.removesuffix("_sha256")
                    text = artifact(label, "csv")
                    self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), value)
                    tables[label] = list(csv.DictReader(text.splitlines()))
        expected = {(c, p, a, s) for c in (*pilot.COHORTS, confirmation.COHORT)
                    for p in (confirmation.PROFILES if c == confirmation.COHORT else pilot.PROFILES)
                    for a in confirmation.ARMS for s in confirmation.study.SEEDS}
        members = {(r["cohort"], r["profile"], r["method"], r["seed"]): r for r in tables["members"]}
        self.assertEqual(set(members), expected)
        self.assertEqual(len(tables["members"]), len(expected))
        self.assertEqual(len(tables["changes"]), len(expected)//2)
        self.assertEqual(len(tables["references"]), 30*len(report.METRICS)*len(confirmation.study.REFERENCES))
        for change in tables["changes"]:
            before, after = [members[change["cohort"], change["profile"], a, change["seed"]]
                             for a in confirmation.ARMS]
            for k, gained, lost in (("deadline_misses", "rescued", "new_misses"),
                                    ("short_misses", "short_rescued", "new_short_misses")):
                self.assertEqual(int(before[k])-int(after[k]), int(change[gained])-int(change[lost]))
        for row in tables["dispersion"]:
            values = [float(members[row["cohort"], row["profile"], row["method"], seed][row["metric"]])
                      for seed in confirmation.study.SEEDS]
            self.assertAlmostEqual(float(row["spread"]), max(values)-min(values))
            self.assertAlmostEqual(float(row["sd"]), float(np.std(values, ddof=1)))
