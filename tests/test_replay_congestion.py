"""Train-only boundaries and exact trajectory reuse for the follow-up."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from experiments.analysis import evaluate_replay_congestion as study
from experiments.learning_runtime import deterministic_cpu
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.agents import OwnIssuedSummary
from risk_aware_v2x.agents.neural import AgentConfig
from risk_aware_v2x.agents.replay_congestion import ReplayCongestionPolicy, ReplayLimits
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent


class ReplayCongestionTests(unittest.TestCase):
    def setUp(self):
        self.plan = SVLoadEvaluation()
        self.encoder = study.encoder_for(self.plan, study.CONTROL)
        self.scene, self.seeds, _ = self.plan.case("nominal", 0)

    def sample(self, seconds, count, valid=True, schema=11):
        values = [0.] * self.encoder.dimension
        for field, value in (("mec.queue_delay", seconds / self.encoder.scales.time_s),
                             ("user.issued_unfinished_count", count / self.encoder.scales.task_count)):
            values[self.encoder.feature_names.index(field)] = value
        return SimpleNamespace(observation=SimpleNamespace(
            values=values, action_mask=(True, valid), schema_version=schema))

    def test_strict_separate_maxima_preserve_units_ignore_forced_mec(self):
        replay = [self.sample(.04, 4), self.sample(.06, 3), self.sample(.9, 20, False)]
        limits = ReplayLimits.from_buffer(replay, self.encoder)
        self.assertEqual(limits, ReplayLimits(.06, 4))
        self.assertFalse(limits.exceeded(.06, 4))
        self.assertTrue(limits.exceeded(.06001, 0))
        self.assertTrue(limits.exceeded(0., 5))
        for bad in ([], [self.sample(.1, 2, False)], [self.sample(.1, 2, schema=10)]):
            with self.assertRaises(ValueError):
                ReplayLimits.from_buffer(bad, self.encoder)
        for args in ((-1., 0), (float("nan"), 1), (.1, -2)):
            with self.assertRaises(ValueError):
                ReplayLimits(*args)

    def test_reference_only_outside_limits_with_a_positive_queue_and_a_choice(self):
        env = self.scene.environment()
        env.reset(seed=self.seeds.channel_seed)
        while not env.observations:
            env.step({})
        raw = next(iter(env.observations.values()))
        self.assertTrue(any(raw.action_mask[1:]))
        self.assertEqual(raw.mec.queue_workload_cycles, 0.)
        agent = SharedDeadlineAgent(AgentConfig(risk_weight=.25), self.encoder, seed=11)
        agent.online.eval()
        agent.replay = [self.sample(.05, 2)]
        actor = ReplayCongestionPolicy(agent, self.encoder)
        for delay, count, views in ((.05, 2, 1), (.05, 3, 2), (.051, 1, 2), (0., 4, 1)):
            mec = replace(raw.mec, estimated_queue_delay_s=delay,
                          queue_workload_cycles=delay * raw.mec.available_cpu_hz)
            with patch.object(actor, "predict", wraps=actor.predict) as spy:
                actor.act(replace(raw, mec=mec), OwnIssuedSummary(raw.user_vehicle_id, count, 1e8))
                self.assertEqual(spy.call_count, views)
        self.assertEqual(actor.limits, ReplayLimits(.05, 2))

    def test_within_limits_matches_original_metrics_and_every_control_probe(self):
        with deterministic_cpu():
            agent = SharedDeadlineAgent(AgentConfig(risk_weight=.25), self.encoder, seed=11)
            agent.online.eval()
            agent.replay = [self.sample(100., 100)]
            actor = ReplayCongestionPolicy(agent, self.encoder)
            original = study.first.flat.evaluate_episode(
                self.scene, self.seeds.channel_seed, self.encoder, agent,
                probe_fn=study.first.parent.shared.probe)
            limited = study.first.episode(self.scene, self.seeds.channel_seed, actor)
            self.assertEqual(limited["counts"].pop("anchor"), 0)
            self.assertEqual(limited["counts"].pop("changed"), 0)
            self.assertEqual(original, limited)

    def test_reuse_rejects_missing_or_extra_or_inconsistent_episodes(self):
        with deterministic_cpu():
            agent = SharedDeadlineAgent(AgentConfig(risk_weight=.25), self.encoder, seed=11)
            agent.online.eval()
            agent.replay = [self.sample(0., 0)]
            actor = ReplayCongestionPolicy(agent, self.encoder)
            row = study.first.episode(self.scene, self.seeds.channel_seed, actor)
        key = study.first.JOINT + "/seed-11"
        never = {**row, "counts": {**row["counts"], "anchor": 0, "changed": 0}}
        active = {**row, "counts": {**row["counts"], "anchor": 1}}
        cases = [{"episode_id": "a", "policies": {key: never}},
                 {"episode_id": "b", "policies": {key: active}}]
        for missing in ({}, {"a": row, "b": row}):
            with self.assertRaises(ValueError):
                study.merge(cases, 11, missing)
        never["counts"]["changed"] = 1
        with self.assertRaises(ValueError):
            study.merge(cases, 11, {"b": row})
        never["counts"]["changed"] = 0
        study.merge(cases, 11, {"b": row})
        name = study.CANDIDATE + "/seed-11"
        self.assertIs(cases[0]["policies"][name], never)
        self.assertIs(cases[1]["policies"][name], row)
