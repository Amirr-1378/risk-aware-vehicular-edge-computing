"""Cached congestion contrast, action masking and paired frozen-policy replay."""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from experiments.analysis import evaluate_mec_congestion as study
from experiments.learning_runtime import deterministic_cpu
from experiments.run_learning_audit import model_fingerprint
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.agents import FeatureScales, OwnIssuedSummary
from risk_aware_v2x.agents.congestion import CongestionPolicy, Prediction, bounded_action, idle_mec_view
from risk_aware_v2x.agents.neural import AgentConfig
from risk_aware_v2x.agents.own_context import LogDeadlineSlackEncoder
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from test_slotted_environment import make_env, to_decision


def prediction(*scores):
    return Prediction(torch.empty(0), scores)


class CachedCongestionTests(unittest.TestCase):
    def setUp(self):
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        self.raw = env.observations[1]
        m = replace(self.raw.mec, cpu_capacity_hz=1e9, available_cpu_hz=0.,
                    queue_workload_cycles=180e6, estimated_queue_delay_s=.2)
        self.busy = replace(self.raw, mec=m, mec_utilization=1.)
        self.h = OwnIssuedSummary(1, 2, 1.e9)
        self.enc = LogDeadlineSlackEncoder(max_server_vehicles=len(self.raw.servers),
                                           scales=FeatureScales(), enabled=True)
        self.agent = SharedDeadlineAgent(AgentConfig(risk_weight=.25), self.enc, seed=11)
        self.agent.online.eval()
        self.policy = CongestionPolicy(self.agent, self.enc, clear_history=True)

    def test_idle_reference_recovers_service_hz_and_reprojects_slack_from_cache(self):
        self.assertIs(idle_mec_view(self.raw), self.raw)
        idle = idle_mec_view(self.busy)
        self.assertEqual(idle.mec.available_cpu_hz, 900e6)
        self.assertAlmostEqual(idle.mec_utilization, .1)
        self.assertEqual((idle.mec.queue_workload_cycles, idle.mec.estimated_queue_delay_s), (0., 0.))
        self.assertEqual(replace(idle, mec=self.busy.mec, mec_utilization=1.), self.busy)
        before, after = [self.enc.encode_with_context(o, self.h) for o in (self.busy, idle)]
        k = -2 - len(idle.action_mask)
        self.assertEqual(before.values[k], -1.)
        self.assertGreater(after.values[k], before.values[k])
        self.assertEqual(before.values[k+1:], after.values[k+1:])
        self.assertEqual(self.busy.mec.queue_workload_cycles, 180e6)

    def test_impossible_work_wait_or_capacity_is_rejected(self):
        for changes in ({"estimated_queue_delay_s": 0.}, {"queue_workload_cycles": 0.},
                        {"estimated_queue_delay_s": .1}, {"available_cpu_hz": 1.e9}):
            with self.assertRaises(ValueError):
                idle_mec_view(replace(self.busy, mec=replace(self.busy.mec, **changes)))

    def test_bound_is_max_of_two_margins_and_never_uses_reference_sv_order(self):
        actual = prediction(1., math.inf, 3., 2.)
        reference = prediction(5., math.inf, 1., 4.)
        self.assertEqual((actual.margin, reference.margin), (-1., 4.))
        self.assertEqual(bounded_action(actual, reference), 3)
        self.assertEqual(bounded_action(reference, actual), 2)
        self.assertEqual(bounded_action(actual, None), 0)
        self.assertEqual(bounded_action(actual, prediction(1., math.inf, 1., 3.)), 0)
        self.assertEqual(bounded_action(prediction(1., 2., 2.), prediction(3., 2., 1.)), 1)
        self.assertEqual(bounded_action(prediction(1., math.inf), None), 0)
        self.assertEqual(bounded_action(prediction(1.), None), 0)

    def test_idle_and_mec_only_use_one_original_prediction(self):
        only = replace(self.busy, action_mask=(True,) + (False,) * len(self.raw.servers))
        for raw in (self.raw, only):
            with patch.object(self.policy, "predict", wraps=self.policy.predict) as spy:
                selected = self.policy.act(raw, self.h)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(selected, self.agent.act(self.enc.encode_with_context(raw, self.h)))
                self.assertTrue(raw.action_mask[selected])

    def test_history_ablation_is_local_to_the_hypothetical_input(self):
        for clear in (True, False):
            actor = CongestionPolicy(self.agent, self.enc, clear_history=clear)
            with patch.object(actor, "predict", wraps=actor.predict) as spy:
                actor.act(self.busy, self.h)
                self.assertEqual(spy.call_count, 2)
                first, second = spy.call_args_list
                self.assertEqual(first.args, (self.busy, self.h))
                expected = OwnIssuedSummary(1, 0, 0.) if clear else self.h
                self.assertEqual(second.args, (idle_mec_view(self.busy), expected))
        with self.assertRaises(ValueError):
            self.policy.act(self.busy, replace(self.h, user_vehicle_id=2))

    def test_only_matching_evaluation_agent_and_finite_valid_predictions(self):
        other = LogDeadlineSlackEncoder(max_server_vehicles=len(self.raw.servers),
                                         scales=FeatureScales(time_s=2.), enabled=True)
        with self.assertRaises(ValueError):
            CongestionPolicy(self.agent, other, clear_history=True)
        atoms = torch.zeros((1, len(self.raw.action_mask), 51))
        atoms[0, 0, -1] = torch.inf
        with patch.object(self.agent.online, "forward", return_value=atoms), self.assertRaises(ValueError):
            self.policy.act(self.raw, self.h)
        self.agent.online.train()
        with self.assertRaises(ValueError):
            CongestionPolicy(self.agent, self.enc, clear_history=False)

    def test_audit_rejects_missing_or_different_control_outcomes(self):
        row = dict(metrics={"total_cost": 4.}, counts={"busy": 1}, decisions_with_valid_v2v=1,
                   decisions_with_multiple_valid_v2v=0)
        cases = [{"episode_id": "a", "profile": "nominal", "policies": {study.CONTROL + "/seed-11": row}}]
        self.assertEqual(study.attach_audit(cases, 11, {"a": row})["nominal"]["busy"], 1)
        for rows in ({}, {"a": {**row, "metrics": {"total_cost": 5.}}}):
            with self.assertRaises(ValueError):
                study.attach_audit(cases, 11, rows)

    def test_frozen_rollout_reproducibility_and_physical_sv_symmetry(self):
        plan = SVLoadEvaluation()
        encoder = study.encoder_for(plan, study.CONTROL)
        scene, seeds, _ = plan.case("high_load", 0)
        with deterministic_cpu():
            agent = SharedDeadlineAgent(AgentConfig(risk_weight=.25), encoder, seed=29)
            agent.online.eval()
            before = model_fingerprint(agent)
            for clear in (False, True):
                actor = CongestionPolicy(agent, encoder, clear_history=clear)
                row = study.episode(scene, seeds.channel_seed, actor)
                self.assertEqual(row, study.episode(scene, seeds.channel_seed, actor))
                self.assertEqual(row["counts"]["quantile_mismatch"], 0)
                self.assertEqual(row["counts"]["reversal_switch"], 0)
                self.assertEqual(row["metrics"]["completed_tasks"], row["metrics"]["arrived_tasks"])
            self.assertEqual(before, model_fingerprint(agent))
            self.assertEqual((agent.gradient_updates, agent.seen_transitions), (0, 0))
