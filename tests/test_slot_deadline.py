"""Deadline timing, policy boundaries and paired evaluation checks."""

from dataclasses import replace
import math
import unittest
from types import SimpleNamespace

from experiments.analysis import audit_short_deadlines as audit, evaluate_slot_deadline as study
from risk_aware_v2x.agents.congestion import Prediction
from risk_aware_v2x.agents.slot_deadline import SlotDeadlinePolicy, dispatch_action, solo_receipt_s
from test_slotted_environment import make_env, to_decision


def scores(*values):
    return Prediction(None, values)


class SlotDeadlineTests(unittest.TestCase):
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
        self.raw = replace(raw, mec=mec, deadline_s=.15, deadline_slack_s=.11,
                           servers=(self.sv, None, None), action_mask=(True, True, False, False))
        self.view = scores(2., 1., math.inf, math.inf)

    def test_round_upload_and_service_but_only_use_active_download_seconds(self):
        self.assertAlmostEqual(solo_receipt_s(self.raw, 1, .01), .1101)
        self.assertAlmostEqual(solo_receipt_s(self.raw, 0, .01), .0601)
        self.assertAlmostEqual(solo_receipt_s(self.raw, 1, .02), .1201)
        raw = replace(self.raw, required_cpu_cycles=100001.)
        self.assertAlmostEqual(solo_receipt_s(raw, 1, .01), .1201)
        self.assertEqual(dispatch_action(self.raw, .01, self.view, None), 0)

    def test_slot_prediction_matches_uncontended_completion_at_constant_rates(self):
        env = make_env()
        env.reset(seed=3)
        to_decision(env)
        raw = env.observations[1]
        start = env.current_time_s
        dt = env.config.slot_duration_s
        # Freeze the first physical links within the simulator's verified battery envelope.
        rates = {direction: env.wireless.rate_bps(1, None, direction) for direction in ("up", "down")}
        mec = replace(raw.mec, estimated_uplink_rate_bps=rates["up"], estimated_downlink_rate_bps=rates["down"])
        env.wireless.rate_bps = lambda uid, server, direction, share=1: rates[direction]
        env.step({1: 0})
        while not env.terminated:
            env.step({})
        self.assertAlmostEqual(solo_receipt_s(replace(raw, mec=mec), 0, dt),
                               env.tasks[1].completion_time_s-start)

    def test_equality_on_time_and_elapsed_query_already_in_slack(self):
        exact = replace(self.raw, deadline_slack_s=.1101)
        self.assertEqual(dispatch_action(exact, .01, self.view, None), 1)
        self.assertEqual(dispatch_action(replace(exact, deadline_slack_s=.110099), .01, self.view, None), 0)
        self.assertEqual(dispatch_action(replace(exact, deadline_s=.3), .01, self.view, None), 1)

    def test_busy_cache_recovers_capacity_and_never_uses_hidden_future_queue(self):
        m = replace(self.raw.mec, available_cpu_hz=0., queue_workload_cycles=200000., estimated_queue_delay_s=.1)
        busy = replace(self.raw, mec=m)
        self.assertEqual(solo_receipt_s(busy, 0, .01), solo_receipt_s(self.raw, 0, .01))
        self.assertEqual(busy.mec.available_cpu_hz, 0.)
        self.assertEqual(audit.estimate_components(busy, 0)["cpu"], .05)
        self.assertEqual(audit.estimate_components(busy, 0)["wait"], .1)

    def test_no_timely_alternative_or_expired_preserves_original(self):
        for slack in (.06, .0, -.01):
            self.assertEqual(dispatch_action(replace(self.raw, deadline_slack_s=slack), .01, self.view, None), 1)
        only = replace(self.raw, action_mask=(True, False, False, False))
        self.assertEqual(dispatch_action(only, .01, scores(1., math.inf, math.inf, math.inf), None), 0)

    def test_score_ranking_wins_among_timely_actions_and_anchor_cannot_restore_late_sv(self):
        faster = replace(self.sv, record=replace(self.sv.record, available_cpu_hz=1.5e6))
        raw = replace(self.raw, servers=(self.sv, faster, None), action_mask=(True, True, True, False))
        self.assertGreater(solo_receipt_s(raw, 2, .01), solo_receipt_s(raw, 0, .01))
        self.assertEqual(dispatch_action(raw, .01, scores(4., 1., 3., math.inf), None), 2)
        self.assertEqual(dispatch_action(raw, .01, scores(2., 1., 3., math.inf),
                                         scores(2., 0., 4., math.inf)), 0)
        self.assertEqual(dispatch_action(raw, .01, scores(2., 1., 3., math.inf),
                                         scores(5., 0., 4., math.inf)), 2)

    def test_mec_can_also_be_late_and_padding_never_wins(self):
        slow = replace(self.raw.mec, available_cpu_hz=1e5)
        raw = replace(self.raw, mec=slow, deadline_slack_s=.12)
        self.assertEqual(dispatch_action(raw, .01, scores(1., 2., math.inf, math.inf), None), 1)
        for action in (True, -1, 2, 4):
            with self.assertRaises(ValueError):
                solo_receipt_s(raw, action, .01)
        with self.assertRaises(ValueError):
            dispatch_action(raw, .01, scores(2., 1., -1., math.inf), None)
        with self.assertRaises(ValueError):
            solo_receipt_s(raw, 0, 0.)

    def test_wrapper_reuses_views_without_mutating_local_context(self):
        seen = []
        def views(raw, history):
            seen.append((raw, history))
            return self.view, None
        guard = SlotDeadlinePolicy(SimpleNamespace(encoder="frozen", views=views), .01)
        self.assertEqual(guard.act(self.raw, "local"), 0)
        self.assertEqual(seen, [(self.raw, "local")])
        self.assertEqual(self.view.action, 1)
        self.assertEqual(guard.encoder, "frozen")

    def test_pairing_rejects_missing_task_changed_deadline_or_wrong_miss_count(self):
        r = {"tasks": {"a": {"deadline": .15, "late": False}}, "metrics": {"arrived_tasks": 1, "deadline_misses": 0}}
        study.check_pair(r, r)
        for bad in ({"tasks": {}}, {"tasks": {"a": {"deadline": .30, "late": False}}},
                    {"metrics": {"arrived_tasks": 1, "deadline_misses": 1}}):
            with self.assertRaises(ValueError):
                study.check_pair(r, {**r, **bad})


class DeadlineReportTests(unittest.TestCase):
    def test_paired_counts_include_regressions_and_indirect_effects(self):
        from experiments.analysis.summarize_slot_deadline import paired_counts

        a = dict(deadline=.15, late=True, cost=.9)
        b = dict(deadline=.15, late=False, cost=.8)
        pair = paired_counts([(a, b), (a, {**b, "cost": 1.}), (b, a), (a, a),
                              ({**b, "deadline": .6}, {**a, "deadline": .6})])
        self.assertEqual(pair["short_rescued"], 2)
        self.assertEqual(pair["short_rescued_lower_v2_cost"], 1)
        self.assertEqual(pair["short_new_misses"], 1)
        self.assertEqual(pair["new_misses"], 2)
        self.assertEqual((pair["short_before"], pair["short_after"]), (3, 2))
        self.assertEqual(pair["misses_before"], pair["misses_after"])

    def test_diagnosis_keeps_query_and_interruption_separate_and_counts_flags(self):
        from experiments.analysis.summarize_slot_deadline import diagnose

        slow = dict(cpu=.11, up=.002, down=.0001, wait=0.)
        a = dict(action=1, late=True, deadline=.15, slack=.12, fallback=False,
                 estimates={"0": {**slow, "cpu": .05}, "1": slow},
                 latency={"query_wait_s": .03, "interrupted_attempt_s": 0.})
        b = {**a, "fallback": True, "latency": {"query_wait_s": .03, "interrupted_attempt_s": .05}}
        results = diagnose([(a, b)], .01)
        self.assertEqual(results["slot_flags_late"], 1)
        self.assertEqual(results["continuous_sv_flags_late"], 0)
        self.assertEqual(results[study.CONTROL + "_sv"]["query_wait_s"], .03)
        self.assertEqual(results[study.CANDIDATE + "_fallback"]["interrupted_attempt_s"], .05)

    def test_forks_require_joint_success_on_a_single_alternative(self):
        from experiments.analysis.fork_slot_deadline import classify

        data = dict(task_cost=.8, episode_cost=2., misses=1, alternatives=[])
        self.assertEqual(classify(data)["no_other_action"], 1)
        a = dict(late=False, task_cost=.9, episode_cost=1.8, misses=1)
        b = dict(late=False, task_cost=.7, episode_cost=2.2, misses=0)
        c = dict(late=True, task_cost=.6, episode_cost=1.7, misses=1)
        result = classify({**data, "alternatives": [a, b, c]})
        self.assertEqual(result["forks"], 3)
        self.assertEqual(result["lower_task_cost"], 1)
        self.assertEqual(result["lower_episode_cost"], 1)
        self.assertEqual(result["lower_cost_and_misses"], 0)
        self.assertEqual(classify({**data, "alternatives": [{**a, "misses": 0}]})["lower_cost_and_misses"], 1)
        self.assertEqual(classify({**data, "alternatives": [c]})["has_timely"], 0)

    def test_alternative_keeps_original_environment_intact(self):
        from experiments.analysis.fork_slot_deadline import alternative
        from test_slotted_environment import make_task, make_user
        from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
        from risk_aware_v2x.agents.encoding import FeatureScales
        from risk_aware_v2x.agents.own_context import LogDeadlineSlackEncoder

        env = make_env(users=[make_user(1), make_user(2)],
                       tasks=[make_task(1), make_task(2, owner_vehicle_id=2)])
        encoder = LogDeadlineSlackEncoder(max_server_vehicles=env.config.max_server_vehicles,
                                          scales=FeatureScales(), enabled=True)
        adapter = OwnIssuedDecisionAdapter(env, encoder)
        adapter.reset(seed=7)
        while not adapter.raw_observations:
            adapter.step({})
        parent_actions = {1: 0, 2: 0}
        state = (env.slot, dict(adapter.raw_observations), tuple(env.events))
        result = alternative(adapter, parent_actions, 1, 1, SimpleNamespace(act=lambda raw, history: 0))
        self.assertEqual(result["action"], 1)
        self.assertEqual(parent_actions, {1: 0, 2: 0})
        self.assertEqual(state, (env.slot, dict(adapter.raw_observations), tuple(env.events)))
        self.assertFalse(env.terminated)
