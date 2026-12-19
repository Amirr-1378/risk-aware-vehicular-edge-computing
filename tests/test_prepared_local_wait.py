"""Prepared inference must preserve the public QR-CVaR and local queue contracts."""

import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from experiments.analysis import benchmark_prepared_wait as clock, summarize_prepared_wait as report
from experiments.analysis import verify_prepared_wait as replay
from risk_aware_v2x.agents.local_queue import LocalQueue, _service
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy, _seconds
from risk_aware_v2x.agents.slot_deadline import solo_receipt_s
from risk_aware_v2x.environment.observations import estimated_service_time_s
from risk_aware_v2x.models.latency import computation_time_s, transmission_time_s
import test_fast_local_wait as first


class PreparedPolicyTests(first.FastLocalWaitTests):
    policy_type = PreparedLocalWaitPolicy

    def test_slack_and_both_screens_use_their_own_service_rates(self):
        for busy in (False, True):
            raw = self.raw
            if busy:
                capacity = raw.mec.cpu_capacity_hz
                raw = replace(raw, mec=replace(raw.mec, available_cpu_hz=0.,
                              queue_workload_cycles=.03*capacity, estimated_queue_delay_s=.06))
                self.assertEqual(estimated_service_time_s(raw, 0), math.inf)
            self.compare(raw)
            for dt in (.005, .01, .02):
                services, _ = self.fast._prepare(raw, self.history, compare=True)
                for a in range(len(raw.action_mask)):
                    expected = estimated_service_time_s(raw, a)
                    slack = max(-1., min(1., (raw.deadline_slack_s-expected)/raw.deadline_s))
                    self.assertEqual(services.slack(a), slack)
                    result = services.service(a, dt)
                    self.assertEqual(result, _service(raw, a, dt))
                    self.assertEqual(result[1]+result[2]+result[3],
                                     solo_receipt_s(raw, a, dt))
                    self.assertIs(services.service(a, dt), result)

    def test_repeat_observation_with_new_queue_and_clock(self):
        raw = self.raw
        for dt in (.01, .02):
            self.queue = LocalQueue(raw.user_vehicle_id, dt)
            self.compare(raw)
            self.queue.sent(replace(raw, task_id=42, deadline_slack_s=.12), 1, .085)
            pending = self.queue.pending.copy()
            for slack in (.01, .15, .12, 0., -.01):
                self.compare(replace(raw, deadline_slack_s=slack))
            self.assertEqual(self.queue.pending, pending)
            with self.assertRaises(ValueError):
                self.fast.act(raw, self.history, self.queue, .02)

    def test_zero_throughput_and_absent_server_records(self):
        r = self.raw.servers[0]
        record = replace(r.record, available_cpu_hz=0., estimated_rate_bps=0.)
        raw = replace(self.raw, servers=(replace(r, record=record), None, None, None),
                      action_mask=(True, True, False, False, False))
        self.compare(raw)
        self.compare(replace(raw, action_mask=(True, False, False, False, False)))

    def test_finite_input_with_nonstandard_tail_and_negative_head_bias(self):
        for w in (.1, .25, .6, .99):
            self.source = first.reference(weight=w, alpha=.91)
            with torch.no_grad():
                self.source.agent.online.mec[-1].bias.sub_(.1)
            self.fast = self.policy_type(self.source)
            for mask in ((True,)*5, (True, False, True, False, True)):
                self.compare(replace(self.raw, action_mask=mask))

    def test_observer_requires_the_exact_same_inputs_and_checks_selection(self):
        monitor = replay.CheckedActor(self.source)
        monitor.observe(self.raw, self.history, self.queue, .1)
        with self.assertRaises(ValueError):
            monitor.views(replace(self.raw), self.history)
        monitor.views(self.raw, self.history)
        with self.assertRaises(ValueError):
            monitor.views(self.raw, self.history)
        with patch.object(replay, "select_destination", return_value=-1):
            with self.assertRaisesRegex(ValueError, "destination"):
                monitor.observe(self.raw, self.history, self.queue, .1)


class PreparedBenchmarkTests(unittest.TestCase):
    def test_native_service_seconds_retain_zero_and_error_behavior(self):
        for checked in (transmission_time_s, computation_time_s):
            for work, rate in ((0., 0.), (0, 1.), (1., 0.), (100, 10.), (100., 1), (1e-10, 1e5)):
                self.assertEqual(_seconds(work, rate, checked), checked(work, rate))
            for invalid in (-1., True, math.inf, math.nan):
                with self.assertRaises((ValueError, TypeError)):
                    _seconds(invalid, 2., checked)
                with self.assertRaises((ValueError, TypeError)):
                    _seconds(1, invalid, checked)

    def test_both_clock_scopes_and_unpaired_inputs(self):
        counts = dict.fromkeys(clock.prior.clock.SOURCES, 1)
        sequence = [(p, 2000) for p in counts] * clock.study.REPEATS
        rows = [dict(scope=k, method=a, seed=s,
                     samples_ns=[(p, t//2 if a == replay.PREPARED else t) for p, t in sequence])
                for k, methods in clock.METHODS.items() for a, s in methods]
        comparisons = report.speedups(clock.statistics(rows, counts))
        self.assertEqual(len(comparisons), 2*3*4*2)
        for r in comparisons:
            self.assertEqual(r["mean_speedup"], 2.)
            self.assertEqual(r["p95_time_saved_fraction"], .5)
            self.assertEqual(r["mean_time_saved_fraction"], .5)
        with self.assertRaises(ValueError):
            clock.statistics(rows[:-1], counts)
        rows[0]["samples_ns"].reverse()
        with self.assertRaises(ValueError):
            clock.statistics(rows, counts)

    def test_energy_sensitivity_excludes_the_views_clock(self):
        prior = clock.prior
        timings = [dict(scope=k, method=a, seed=s, profile="pooled",
                        mean_s=1. if k == "views" else .001 if a == replay.PREPARED else .002)
                   for k, methods in clock.METHODS.items() for a, s in methods]

        def fake_projection(groups, inputs):
            self.assertTrue(all(r["scope"] == "decision" for r in inputs))
            self.assertEqual(len(inputs), len(prior.METHODS))
            return inputs, []

        with patch.object(report.audit, "sensitivity", fake_projection):
            result, _ = report.sensitivity({}, timings)
            self.assertEqual(len(result), len(clock.METHODS["decision"]))
            for r in result:
                self.assertEqual(r["mean_s"], .001 if r["method"] == replay.PREPARED else .002)
            with self.assertRaises(ValueError):
                report.sensitivity({}, timings[1:])


class PublishedEvidenceTests(unittest.TestCase):
    def test_completed_trajectory_inventory_and_clock_counts(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        summary = json.loads((docs / "prepared_wait_summary_20261219.json").read_text())
        self.assertEqual(summary["episodes"], replay.PRIOR_EPISODES)
        self.assertFalse(summary["training_executed"] or summary["test_split_accessed"])
        tables = {}
        for key in ("clock", "speedups", "parity", "sensitivity", "crossovers"):
            text = (docs / f"prepared_wait_{key}_20261219.csv").read_text(encoding="utf-8")
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), summary[key + "_sha256"])
            tables[key] = list(csv.DictReader(text.splitlines()))
        self.assertEqual(len(tables["parity"]), 2*14*3)
        for key in ("rollouts", "decisions", "valid_scores", "quantiles"):
            self.assertEqual(sum(int(r[key]) for r in tables["parity"]), summary[key])
        for scope, methods in clock.METHODS.items():
            rows = [r for r in tables["clock"] if r["scope"] == scope
                    and r["seed"] != "all" and r["profile"] == "pooled"]
            self.assertEqual({(r["method"], r["seed"]) for r in rows}, set(methods))
            self.assertEqual(sum(int(r["calls"]) for r in rows), summary["timed_calls"][scope])
        self.assertEqual(len(tables["sensitivity"]), 16*8*2*4)
        self.assertEqual(len(tables["crossovers"]), 16*3*2)
        self.assertEqual(len(tables["speedups"]), 2*3*4*2)
