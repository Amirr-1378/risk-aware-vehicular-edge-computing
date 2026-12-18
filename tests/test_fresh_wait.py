"""Sampling, owner-only decisions, timing integrity and frozen-path sensitivity."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments.analysis import benchmark_local_wait as bench
from experiments.analysis import evaluate_fresh_wait as fresh
from experiments.analysis import summarize_fresh_wait as report
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.agents.local_queue import LocalQueue


class FreshCases(TestCase):
    def test_exact_cohort_and_split_isolation(self):
        rows = fresh.cases()
        fresh.check_seeds(rows)
        self.assertEqual(len(fresh.METHODS), 12)
        self.assertEqual(rows, fresh.cases())
        for profile in (*fresh.GRID, *fresh.SCREENS):
            cases = [c for c in rows if c["profile"] == profile]
            self.assertEqual(len(cases), 40 if profile in fresh.GRID else 12)
        original = SVLoadEvaluation().case_seeds(0)[0].scenario_seed
        rows[0]["seeds"]["scene"] = original
        with self.assertRaisesRegex(ValueError, "collision"):
            fresh.check_seeds(rows)
        rows = fresh.cases()
        rows[-1]["seeds"]["channel"] += 1
        with self.assertRaisesRegex(ValueError, "unpaired"):
            fresh.check_seeds(rows)

    def test_paired_screens_reuse_inputs_and_preserve_task_attributes(self):
        zero = {c["profile"]: fresh.make_pair(c) for c in fresh.cases() if c["index"] == 0}
        a, b = [zero[p] for p in fresh.BLOCKAGE]
        self.assertEqual(a.base.fingerprint, b.base.fingerprint)
        self.assertEqual(a.seed, b.seed)
        for link in a.gains:
            self.assertCountEqual(a.gains[link], b.gains[link])
        a, b = [zero[p] for p in fresh.ARRIVALS]
        def attributes(pair):
            return sorted((t.task_id, t.owner_vehicle_id, t.deadline_s, t.input_size_bits,
                           t.output_size_bits, t.required_cpu_cycles) for t in pair.base.tasks)
        self.assertEqual(attributes(a), attributes(b))
        self.assertEqual(a.seed, b.seed)
        self.assertNotEqual(a.base.fingerprint, b.base.fingerprint)

    def test_reference_rollout_matches_meter_and_checks_dispatch_and_deadline(self):
        case = fresh.cases()[0]
        pair = fresh.make_pair(case)
        policy = fresh.archive.references(case["seeds"]["policy"])
        row = fresh.rollout(pair, {}, report.GREEDY, "fixed", policy)
        m, energy = fresh.archive.rollout(pair, None, policy[report.GREEDY])
        self.assertEqual(row["metrics"], m)
        self.assertEqual(row["activity"], energy)
        expected = {t.task_id: (t.deadline_s, t.energy_budget_j) for t in pair.base.tasks}
        fresh.check_outcome(row, expected)
        with self.assertRaises(ValueError):
            fresh.check_outcome(row, {})
        row["tasks"][0]["late"] = not row["tasks"][0]["late"]
        with self.assertRaises(ValueError):
            fresh.check_outcome(row, expected)


class DecisionClock(TestCase):
    def test_snapshot_is_not_mutated_by_later_events(self):
        queue = LocalQueue(1, .01)
        queue.pending[3] = None
        queue._seen.add(3)
        _, _, state, now = bench.snapshot(None, None, queue, .05)
        queue.pending.clear()
        queue._seen.add(5)
        self.assertEqual(state._seen, {3})
        self.assertIn(3, state.pending)
        self.assertEqual(now, .05)

    def test_pooled_timing_no_trimming_or_missing_calls(self):
        times = [[p, n] for p, n in zip(bench.SOURCES, (10_000_000, 20_000_000))] * fresh.REPEATS
        data = [dict(arm=a, team=t, samples_ns=times) for a, t in fresh.METHODS]
        counts = dict.fromkeys(bench.SOURCES, 1)
        pooled = bench.summarize(data, counts)[2]
        self.assertEqual(pooled["calls"], 2 * fresh.REPEATS)
        self.assertAlmostEqual(pooled["median_s"], .015)
        self.assertAlmostEqual(pooled["p95_s"], .02)
        self.assertEqual(pooled["over_10ms"], fresh.REPEATS)
        with self.assertRaises(ValueError):
            bench.summarize(data[:-1], counts)
        with self.assertRaises(ValueError):
            bench.summarize(data, dict.fromkeys(bench.SOURCES, 2))
        with self.assertRaises(ValueError):
            bench.statistics([0])

    def test_common_inputs_include_warmup_and_repeat_without_memoization(self):
        from types import SimpleNamespace
        raw = SimpleNamespace(action_mask=(True,))
        samples = [("nominal", (raw, None, None, 0.))]
        with patch.object(fresh, "METHODS", [(fresh.TRIO, "11-29-47")]), \
             patch.object(fresh, "choose", return_value=0) as act, \
             patch.object(bench, "perf_counter_ns", side_effect=range(100)):
            rows = bench.measure({}, samples)
        self.assertEqual(act.call_count, 1 + fresh.REPEATS)
        self.assertEqual(rows[0]["samples_ns"], [("nominal", 1)] * fresh.REPEATS)
        self.assertEqual(len(act.call_args.args), 7)


class FixedPathProjection(TestCase):
    def setUp(self):
        self.rows = [
            dict(metrics={"total_cost": 3.}, tasks=[
                dict(deadline=.15, budget=.1, margin=.001, fallback=False),
                dict(deadline=.30, budget=.2, margin=-.01, fallback=True)]),
            dict(metrics={"total_cost": 2.}, tasks=[
                dict(deadline=.15, budget=.1, margin=.0009, fallback=False)])]
        self.stats = dict(arrived_tasks=3, total_mobile_energy_j=.012, total_system_j=.021)

    def test_boundary_inclusive_and_all_energy_even_for_misses_and_fallback(self):
        original = deepcopy(self.rows)
        x = report.exposure(self.rows, self.stats, .001)
        out = report.projected(x, .002, .5)
        self.assertAlmostEqual(out[report.TIMELY], 1/3)
        self.assertEqual(out["short_timely_fraction"], .5)
        self.assertAlmostEqual(out[report.MOBILE], .015)
        self.assertAlmostEqual(out[report.SYSTEM], .024)
        self.assertAlmostEqual(out[report.TAIL], 3. + .006 + .00375)
        self.assertAlmostEqual(out[report.COST], (3.00975 + 2.0065)/2)
        self.assertEqual(original, self.rows)

    def test_zero_effect_undefined_ratio_and_invalid_times(self):
        x = report.exposure(self.rows, self.stats, 0.)
        out = report.projected(x, .01, 0.)
        self.assertAlmostEqual(out[report.SYSTEM], .021/2)
        self.assertAlmostEqual(out[report.COST], 2.5)
        late = report.exposure(self.rows, self.stats, .02)
        self.assertIsNone(report.projected(late, .01, 1.)[report.SYSTEM])
        with self.assertRaises(ValueError):
            report.projected(x, -.1, .5)
        with self.assertRaises(ValueError):
            report.projected(x, .01, float("inf"))
        with self.assertRaises(ValueError):
            report.exposure(self.rows, self.stats, -.001)

    def test_threshold_uses_both_methods_and_nonnegative_power(self):
        self.assertAlmostEqual(report.threshold(-.002, .001), 2.)
        self.assertEqual(report.threshold(.002, -.001), 2.)
        self.assertIsNone(report.threshold(.002, .001))
        self.assertIsNone(report.threshold(-1., 0.))
        self.assertIsNone(report.threshold(None, None))

    def test_paired_resampling_counts_cases_once(self):
        episodes = []
        for i in [3., 6.]:
            row = {s: {fresh.SINGLE: {"metrics": {"total_cost": float(s) + i}}} for s in fresh.SEEDS}
            row["fixed"] = {report.GREEDY: {"metrics": {"total_cost": i}}}
            episodes.append({"rows": row})
        out = report.paired_cost(episodes, fresh.SINGLE, report.GREEDY, np.array([[0, 0], [1, 0], [1, 1]]))
        self.assertEqual(out["pairs"], 2)
        self.assertEqual(out["lower"], 29.)
        self.assertEqual(out["upper"], 29.)
