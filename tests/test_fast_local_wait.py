"""Exact parity for the compact, CPU-only, single local_wait decision."""

from dataclasses import replace
from itertools import product
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments.analysis import benchmark_fast_wait as clock, verify_fast_wait as verify
from experiments.analysis import summarize_fast_wait as report
from experiments.learning_runtime import deterministic_cpu
from risk_aware_v2x.agents import FeatureScales, OwnIssuedSummary
from risk_aware_v2x.agents.fast_local_wait import FastLocalWaitPolicy
from risk_aware_v2x.agents.local_queue import LocalQueue, select_destination
from risk_aware_v2x.agents.neural import AgentConfig
from risk_aware_v2x.agents.own_context import LogDeadlineSlackEncoder
from risk_aware_v2x.agents.replay_congestion import ReplayCongestionPolicy
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from test_slotted_environment import make_env, to_decision


def reference(slots=4, weight=.25, alpha=.9):
    encoder = LogDeadlineSlackEncoder(max_server_vehicles=slots, scales=FeatureScales(), enabled=True)
    config = AgentConfig(hidden_sizes=(64, 64), risk_weight=weight, alpha=alpha)
    agent = SharedDeadlineAgent(config, encoder, seed=11)
    agent.online.eval()
    agent.replay = [SimpleNamespace(observation=SimpleNamespace(
        values=(0.,)*encoder.dimension, action_mask=(True, True), schema_version=encoder.schema_version))]
    return ReplayCongestionPolicy(agent, encoder)


class FastLocalWaitTests(unittest.TestCase):
    policy_type = FastLocalWaitPolicy

    def setUp(self):
        self.enterContext(deterministic_cpu())
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        raw = env.observations[1]
        v = raw.servers[0]
        servers = tuple(replace(v, record=replace(v.record, server_vehicle_id=10+i,
                                                   estimated_snr_linear=float(i))) for i in range(4))
        self.raw = replace(raw, servers=servers, action_mask=(True,)*5)
        self.history = OwnIssuedSummary(1, 0, 0.)
        self.queue = LocalQueue(1, .01)
        self.source = reference()
        self.fast = self.policy_type(self.source)

    def compare(self, raw):
        before = self.source.views(raw, self.history)
        after = self.fast.views(raw, self.history)
        verify.check_views(before, after, raw.action_mask)
        self.assertEqual(self.source.encoder.encode_with_context(raw, self.history),
                         self.fast.encoder.encode_with_context(raw, self.history))
        self.assertEqual(self.fast.act(raw, self.history, self.queue, .1),
                         select_destination(raw, [before], self.queue, .1))
        for i, ok in enumerate(raw.action_mask):
            if not ok:
                self.assertEqual(after[0].scores[i], math.inf)
                self.assertEqual(torch.count_nonzero(after[0].atoms[i]), 0)

    def test_all_masks_symmetric_and_sparse_records(self):
        for valid in product((False, True), repeat=4):
            raw = replace(self.raw, action_mask=(True, *valid))
            self.compare(raw)
            self.compare(replace(raw, servers=tuple(r if ok else None
                                                     for r, ok in zip(raw.servers, valid))))

    def test_replay_anchor_queue_and_short_deadlines(self):
        self.queue.sent(replace(self.raw, task_id=71, deadline_slack_s=.08), 1, .09)
        self.history = OwnIssuedSummary(1, 1, float(self.raw.required_cpu_cycles))
        mec = self.raw.mec
        raw = replace(self.raw, mec=replace(mec, available_cpu_hz=0.,
                      queue_workload_cycles=.02*mec.cpu_capacity_hz, estimated_queue_delay_s=.02))
        self.assertIsNotNone(self.fast.views(raw, self.history)[1])
        for slack in (-.01, 0., .02, .10, .150):
            self.compare(replace(raw, deadline_slack_s=slack))

    def test_tied_heads_and_fractional_tail_order(self):
        for weight in (0., .25, 1.):
            self.source = reference(weight=weight, alpha=.93)
            with torch.no_grad():
                for p in self.source.agent.online.parameters():
                    p.zero_()
                for head in (self.source.agent.online.sv, self.source.agent.online.mec):
                    head[-1].bias.copy_(torch.arange(51, 0, -1))
            self.fast = self.policy_type(self.source)
            self.compare(self.raw)
            self.assertEqual(self.fast.predict(self.raw, self.history).action, 0)

    def test_snapshot_does_not_depend_on_training_state_or_future_updates(self):
        saved = self.fast.predict(self.raw, self.history)
        self.assertFalse(hasattr(self.fast, "agent"))
        with torch.no_grad():
            self.source.agent.online.mec[-1].bias.add_(10.)
        self.source.agent.replay.clear()
        self.assertEqual(saved.scores, self.fast.predict(self.raw, self.history).scores)
        self.assertNotEqual(saved.scores, self.source.predict(self.raw, self.history).scores)

    def test_invalid_inputs_are_still_rejected(self):
        for bad in (replace(self.raw, user_speed_mps=math.inf),
                    replace(self.raw, action_mask=(True,)),
                    replace(self.raw, user_battery_fraction=True),
                    replace(self.raw, servers=(None,)*4)):
            for actor in (self.fast, self.source):
                with self.assertRaises((ValueError, TypeError)):
                    actor.predict(bad, self.history)
        with self.assertRaises(ValueError):
            self.fast.act(self.raw, self.history, LocalQueue(2, .01), 0.)
        with self.assertRaises(ValueError):
            self.fast.predict(self.raw, OwnIssuedSummary(2, 0, 0.))

    def test_reject_training_double_and_nonfinite_models(self):
        self.source.agent.online.train()
        with self.assertRaises(ValueError):
            self.policy_type(self.source)
        self.source.agent.online.eval().double()
        with self.assertRaises(ValueError):
            self.policy_type(self.source)
        self.fast.mec[1][1].fill_(math.nan)
        with self.assertRaises(ValueError):
            self.fast.predict(self.raw, self.history)

    def test_audit_rejects_an_atom_even_if_action_and_scores_match(self):
        actual, _ = self.fast.views(self.raw, self.history)
        altered = replace(actual, atoms=actual.atoms.clone())
        altered.atoms[0, 0] += 1.
        with self.assertRaises(ValueError):
            verify.check_views((actual, None), (altered, None), self.raw.action_mask)
        with self.assertRaises(ValueError):
            verify.check_views((actual, None), (actual, actual), self.raw.action_mask)


class FastAuditTests(unittest.TestCase):
    def test_audit_rejects_changed_trajectory_and_metrics(self):
        row = dict(decisions=verify.digest([(1, (0, 1))]), tasks=[dict(
            id=1, deadline=.15, late=False, fallback=False, wait=0.)], metrics={}, activity={})
        original = dict(tasks={"1": dict(**row["tasks"][0], action=1, slot=0)}, metrics={}, activity={})
        verify.check_result(row, original, clock.clock.PARENT)
        for key in ("slot", "action"):
            edited = {**original, "tasks": {"1": {**original["tasks"]["1"], key: 2}}}
            with self.assertRaises(ValueError):
                verify.check_result(row, edited, clock.clock.PARENT)
        with self.assertRaises(ValueError):
            verify.check_result(row, {**row, "metrics": {"cost": 1.}}, verify.FRESH)

    def test_benchmark_rejects_missing_or_unpaired_times(self):
        counts = dict.fromkeys(clock.clock.SOURCES, 1)
        samples = [(p, 1000) for p in counts] * clock.study.REPEATS
        rows = [dict(arm=a, team=t, samples_ns=samples) for a, t in clock.METHODS]
        table = clock.statistics(rows, counts)
        self.assertAlmostEqual(table[0]["mean_s"], .000001)
        with self.assertRaises(ValueError):
            clock.statistics(rows[:-1], counts)
        rows[0]["samples_ns"] = samples[:-1]
        with self.assertRaises(ValueError):
            clock.statistics(rows, counts)


class FastReportTests(unittest.TestCase):
    def test_require_both_cohorts_every_seed_and_matching_counts(self):
        case = dict(profile="nominal", index=0)
        rows = [dict(cohort=f, case="nominal-00.json", profile="nominal", seed=s,
                     decisions=1, anchors=1, quantiles=204, valid_scores=4,
                     skipped_sv_rows=6, total_sv_rows=8)
                for f in verify.INPUTS for s in clock.study.SEEDS]
        self.assertEqual(len(report.parity_table(rows, [case])), 6)
        for invalid in [rows[:-1], rows + rows[:1], [{**rows[0], "quantiles": 203}, *rows[1:]],
                        [{**rows[0], "skipped_sv_rows": 5}, *rows[1:]]]:
            with self.assertRaises(ValueError):
                report.parity_table(invalid, [case])

    def test_each_policy_pays_own_time_on_the_same_frozen_paths(self):
        prior = report.prior
        one = dict(tasks=[dict(deadline=.15, margin=.003, budget=.1)], metrics={"total_cost": 1.})
        rows = {s: {clock.study.SINGLE: one} for s in clock.study.SEEDS}
        rows["fixed"] = {a: one for a in clock.study.REFERENCES}
        timings = [dict(profile="pooled", method=a, seed=s, median_s=.001, p95_s=.004,
                        mean_s={clock.FAST: .0015, clock.study.SINGLE: .0025}.get(a, .0005))
                   for a, s in clock.METHODS]

        def stats(episodes, seed, arm):
            self.assertNotEqual(arm, clock.FAST)
            return dict(arrived_tasks=1, total_mobile_energy_j=.001,
                        total_system_j=.002 if arm == clock.study.SINGLE else .004)

        with patch.object(report, "per_model", stats), patch.object(prior, "GROUPS", {"grid": ("nominal",)}):
            values, roots = report.sensitivity({"nominal": [dict(rows=rows)]}, timings)
        for r in roots:
            if r["delay"] == "median_s":
                self.assertAlmostEqual(r["equal_power_w"], 2. if r["method"] == clock.FAST else 1.)
            else:
                self.assertIsNone(r["equal_power_w"])
        for r in values:
            if r["method"] == clock.FAST and r["power_w"] == 1. and r["delay"] == "median_s":
                self.assertAlmostEqual(r[prior.SYSTEM], .0035)
