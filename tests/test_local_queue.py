"""Owner-only queue timing, score averaging, and paired rollout invariants."""

import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import unittest
from types import SimpleNamespace

from experiments.analysis import evaluate_local_wait as study
from experiments.analysis import summarize_local_wait as report
from experiments.learning_runtime import deterministic_cpu
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.agents.congestion import Prediction
from risk_aware_v2x.agents.local_queue import LocalQueue, mean_views, select_destination
from risk_aware_v2x.agents.neural import AgentConfig
from risk_aware_v2x.agents.replay_congestion import ReplayCongestionPolicy
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from risk_aware_v2x.agents.slot_deadline import SlotDeadlinePolicy, solo_receipt_s
from risk_aware_v2x.environment.receipts import OwnResultReceipt
from test_slotted_environment import make_env, to_decision


def scores(mec, sv):
    return Prediction(None, (mec, sv, math.inf, math.inf))


class AnalysisTests(unittest.TestCase):
    def test_initial_batch_includes_simultaneous_dispatches_only_once(self):
        tasks = {"1": {"slot": 9}, "2": {"slot": 5}, "3": {"slot": 5}}
        probes = {s: {tid: {"predictions": tid} for tid in tasks} for s in ("11", "29", "47")}
        probes["47"]["1"]["predictions"] = "later"
        self.assertEqual(report.initial_decisions(tasks, probes), [probes["11"]["2"], probes["11"]["3"]])
        probes["29"]["3"]["predictions"] = "mismatch"
        with self.assertRaises(ValueError):
            report.initial_decisions(tasks, probes)

    def test_published_tables_reconcile_all_models_and_paired_misses(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        result = json.loads((docs / "local_wait_summary_20261218.json").read_text())
        tables = {}
        for name in ("means", "by_team", "forecast", "changes", "spread"):
            text = (docs / f"local_wait_{name}_20261218.csv").read_text(encoding="utf-8")
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), result[name + "_sha256"])
            tables[name] = list(csv.DictReader(text.splitlines()))
        teams = study.design((11, 29, 47))
        groups = {(a, "-".join(t)) for a, members in teams.items() for t in members}
        models = {(r["profile"], r["method"], r["members"]): r for r in tables["by_team"]}
        profiles = {p for p, _, _ in models}
        self.assertEqual(len(profiles), 14)
        self.assertEqual(set(models), {(p, a, s) for p in profiles for a, s in groups})
        self.assertEqual(sum(int(r["cases"]) for r in models.values()), 4928)
        self.assertEqual(len(tables["changes"]), 56)
        for r in tables["changes"]:
            profile, arm, team = r["profile"], r["method"], r["members"]
            original = study.BASE if arm == study.WAIT else study.TRIO
            before, after = models[profile, original, team], models[profile, arm, team]
            for key, rescued, extra in (("deadline_misses", "rescued", "new_misses"),
                                        ("short_misses", "short_rescued", "short_new")):
                self.assertEqual(int(before[key]) - int(after[key]), int(r[rescued]) - int(r[extra]))
        self.assertTrue(all(result["checks"][study.BOTH].values()))
        self.assertFalse(result["checks"][study.TRIO]["grid_short_misses"])

    def test_forecast_does_not_count_retry_against_original_cpu(self):
        x = dict(fallback=False, cpu_wait=.04, cpu_est=.02, cached=.03, solo_s=.10,
                 radio_reserve=.02, slack=.12, late=True)
        retry = dict(x, fallback=True, cpu_wait=1., slack=.09)
        summary = report.timing([x, retry])
        self.assertEqual(summary["nonfallback_tasks"], 1)
        self.assertAlmostEqual(summary["local_mae_s"], .02)
        self.assertAlmostEqual(summary["cached_rmse_s"], .01)
        self.assertAlmostEqual(summary["zero_mae_s"], .04)
        self.assertEqual(summary["cpu_flags"], 1)
        self.assertEqual(summary["reserve_late"], 2)
        self.assertIsNone(report.timing([retry])["local_mae_s"])

    def test_member_spread_does_not_treat_single_ensemble_as_zero_variance(self):
        keys = (*report.prev.METRICS, report.SYSTEM, *report.LATENCY)
        rows = [dict.fromkeys(keys, x) for x in (4., 1., 7.)]
        with self.assertRaises(ValueError):
            report.dispersion(rows[:1], "nominal", study.BOTH)
        for r in report.dispersion(rows, "nominal", study.PAIR):
            self.assertEqual((r["sd"], r["spread"], r["mean"]), (3., 6., 4.))


class QueueTests(unittest.TestCase):
    def setUp(self):
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        raw = env.observations[1]
        r = raw.servers[0]
        self.sv = replace(r, record=replace(r.record, available_cpu_hz=1e6,
                          estimated_rate_bps=1e6, estimated_downlink_rate_bps=1e6))
        mec = replace(raw.mec, estimated_uplink_rate_bps=1e6, estimated_downlink_rate_bps=1e6,
                      cpu_capacity_hz=2e6, available_cpu_hz=2e6)
        self.raw = replace(raw, mec=mec, deadline_s=.15, deadline_slack_s=.12, remaining_lifetime_s=.09,
                           servers=(self.sv, None, None), action_mask=(True, True, False, False))
        self.q = LocalQueue(1, .01)

    def test_idle_service_and_expiry_equality(self):
        for a in (0, 1):
            pred = self.q.forecast(self.raw, a, .03)
            self.assertEqual(pred.solo_s, solo_receipt_s(self.raw, a, .01))
            self.assertEqual(pred.cpu_delay_s, 0)
            self.assertEqual(pred.query_allowance_s, .02 if a else 0)
        fresh = replace(self.raw, remaining_lifetime_s=.11)
        self.assertAlmostEqual(self.q.forecast(fresh, 1, .03).projected_s, .1101)

    def test_release_times_and_stable_destination_independent_of_position(self):
        self.q.sent(self.raw, 1, .0)
        self.assertAlmostEqual(self.q.forecast(self.raw, 1, .02).cpu_delay_s, .08)
        self.assertEqual(self.q.forecast(self.raw, 0, .02).cpu_delay_s, 0)
        moved = replace(self.raw, servers=(None, self.sv, None), action_mask=(True, False, True, False))
        self.assertAlmostEqual(self.q.forecast(moved, 2, .02).cpu_delay_s, .08)
        self.assertEqual(self.q.forecast(moved, 2, .13).cpu_delay_s, 0)
        self.assertEqual(len(self.q.pending), 1)
        self.q.received([OwnResultReceipt(1, self.raw.task_id, .14, self.raw.output_size_bits)])
        self.assertEqual(self.q.pending, {})

    def test_earlier_deadline_can_preempt_and_two_earlier_jobs_accumulate(self):
        self.q.sent(self.raw, 1, .0)
        self.q.sent(replace(self.raw, task_id=3), 1, .01)
        self.assertAlmostEqual(self.q.forecast(self.raw, 1, .02).cpu_delay_s, .18)
        self.assertEqual(self.q.forecast(replace(self.raw, deadline_slack_s=.09), 1, .02).cpu_delay_s, 0)
        self.assertAlmostEqual(self.q.forecast(replace(self.raw, deadline_slack_s=.10), 1, .02).cpu_delay_s, .08)

    def test_stale_mec_cache_ages_during_upload_and_overlapping_backlogs_are_not_summed(self):
        self.q.sent(self.raw, 0, .0)
        m = replace(self.raw.mec, queue_workload_cycles=120000., estimated_queue_delay_s=.06, available_cpu_hz=0.)
        obs = replace(self.raw, mec=m, snapshot_age_s=.01)
        self.assertAlmostEqual(self.q.forecast(obs, 0, .02).cpu_delay_s, .04)
        self.assertAlmostEqual(self.q.forecast(replace(obs, snapshot_age_s=.05), 0, .02).cpu_delay_s, .03)
        self.assertEqual(self.q.forecast(replace(obs, snapshot_age_s=.06), 0, .10).cpu_delay_s, 0.)

    def test_invalid_or_duplicate_dispatch_and_atomic_receipts(self):
        self.q.sent(self.raw, 1, .03)
        receipt = OwnResultReceipt(1, self.raw.task_id, .16, self.raw.output_size_bits)
        for bad in (replace(receipt, user_vehicle_id=2), replace(receipt, received_time_s=.02),
                    replace(receipt, result_size_bits=1), replace(receipt, task_id=9)):
            with self.assertRaises(ValueError):
                self.q.received([bad])
        with self.assertRaises(ValueError):
            self.q.received([receipt, receipt])
        self.assertEqual(len(self.q.pending), 1)
        self.q.received([receipt])
        for bad in (self.raw, replace(self.raw, task_id=3, user_vehicle_id=2), replace(self.raw, task_id=4, output_size_bits=0)):
            with self.assertRaises(ValueError):
                self.q.sent(bad, 1, .19)
        with self.assertRaises(ValueError):
            self.q.forecast(self.raw, 1, .14)
        with self.assertRaises(ValueError):
            self.q.forecast(self.raw, 2, .18)

    def test_reserve_cannot_discard_all_choices_or_undo_slot_screen(self):
        views = [(scores(2, 1), None)]
        self.assertEqual(select_destination(self.raw, views, self.q, 0, forecast=False), 1)
        self.assertEqual(select_destination(self.raw, views, self.q, 0), 0)
        too_late = replace(self.raw, deadline_slack_s=.05)
        self.assertEqual(select_destination(too_late, views, self.q, 0), 1)
        no_spare = replace(self.raw, deadline_slack_s=.07, remaining_lifetime_s=0.)
        self.assertEqual(select_destination(no_spare, views, self.q, 0), 0)

    def test_both_views_average_identical_action_indices_and_preserve_padding(self):
        views = [(scores(2, 1), scores(4, 3)), (scores(4, 5), None)]
        a, b = mean_views(views)
        self.assertEqual(a.scores, scores(3, 3).scores)
        self.assertEqual(b.scores, scores(4, 4).scores)
        self.assertEqual(mean_views(views[::-1]), (a, b))
        self.assertEqual(mean_views(views[:1]), views[0])
        for invalid in ([], [views[0], (scores(2, math.inf), None)]):
            with self.assertRaises(ValueError):
                mean_views(invalid)

    def test_all_seed_pairs_and_no_best_seed_selection(self):
        groups = study.design((11, 29, 47))
        self.assertEqual(groups[study.PAIR], [("11", "29"), ("11", "47"), ("29", "47")])
        self.assertEqual(groups[study.BASE], groups[study.WAIT])
        self.assertEqual(groups[study.TRIO], groups[study.BOTH])
        with self.assertRaises(ValueError):
            study.design((11, 11, 29))

    def test_matched_environment_singleton_and_identical_member_replay(self):
        plan = SVLoadEvaluation()
        scene, seeds, _ = plan.case("nominal", 0)
        pair = study.archive.PairedCase(scene, seeds.channel_seed)
        with deterministic_cpu():
            encoder = study.archive.slack.encoder_for(plan, study.archive.CONTROL)
            agent = SharedDeadlineAgent(AgentConfig(risk_weight=.25), encoder, seed=11)
            agent.online.eval()
            agent.replay = [SimpleNamespace(observation=SimpleNamespace(
                values=(0.,)*encoder.dimension, action_mask=(True, True), schema_version=encoder.schema_version))]
            actor = ReplayCongestionPolicy(agent, encoder)
            old = study.audit.parent.audit.measured_episode(pair, SlotDeadlinePolicy(actor, .01))
            baseline = study.rollout(pair, {"11": actor}, ("11",), False, {})
            study.check_control(baseline, old)
            cache = {}
            models = {"11": actor, "29": actor}
            a = study.rollout(pair, models, ("11",), True, cache)
            b = study.rollout(pair, models, ("11", "29"), True, cache)
            self.assertEqual(a, b)
            with self.assertRaises(ValueError):
                study.check_control({**baseline, "activity": {}}, old)
