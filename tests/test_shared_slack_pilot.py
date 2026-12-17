"""Cached projected deadline slack, slot symmetry and matched comparisons."""

import itertools
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from experiments.analysis import evaluate_shared_slack as evaluation
from experiments.learning_runtime import deterministic_cpu
from experiments.run_learning_audit import model_fingerprint
from experiments.run_own_log_snr_pilot import verify_pairs
from experiments.run_shared_slack_pilot import ARMS, REFERENCES, encoder_for, train
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.agents import FeatureScales, OwnIssuedSummary
from risk_aware_v2x.agents.own_context import LogDeadlineSlackEncoder, OwnLogSNRObservationEncoder
from risk_aware_v2x.agents.replay import validate_observation
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent, SharedSVAgent
from test_slotted_environment import make_env, to_decision


class LogSlackTests(unittest.TestCase):
    def setUp(self):
        env = make_env()
        env.reset(seed=4)
        to_decision(env)
        self.raw = env.observations[1]
        args = dict(max_server_vehicles=len(self.raw.servers), scales=FeatureScales())
        self.history = OwnIssuedSummary(1, 2, 1.e9)
        self.old = OwnLogSNRObservationEncoder(**args)
        self.zero, self.slack = [LogDeadlineSlackEncoder(**args, enabled=b) for b in (False, True)]

    def test_seconds_and_normalization_preserve_log_snr_and_history(self):
        mec = replace(self.raw.mec, estimated_queue_delay_s=.1, available_cpu_hz=1000.,
                      estimated_uplink_rate_bps=1000., estimated_downlink_rate_bps=1000.)
        first = self.raw.servers[0]
        record = replace(first.record, estimated_rate_bps=2000., estimated_downlink_rate_bps=500.,
                         available_cpu_hz=500., queue_workload_cycles=50.)
        raw = replace(self.raw, mec=mec, input_size_bits=100, output_size_bits=50,
                      required_cpu_cycles=200., deadline_s=.5, deadline_slack_s=.40,
                      servers=(replace(first, record=record), *self.raw.servers[1:]),
                      action_mask=(True, True) + (False,) * (len(self.raw.servers) - 1))
        base, zero, slack = [enc.encode_with_context(raw, self.history)
                             for enc in (self.old, self.zero, self.slack)]
        self.assertEqual((base.schema_version, zero.schema_version, slack.schema_version), (9, 10, 11))
        count = len(raw.action_mask)
        for obs in (zero, slack):
            validate_observation(obs)
            self.assertEqual(obs.values[:-2-count] + obs.values[-2:], base.values)
            self.assertEqual(obs.action_mask, base.action_mask)
        self.assertEqual(zero.values[-2-count:-2], (0.,) * count)
        # MEC takes .10 + .10 + .20 + .05 seconds, SV takes .05 + .10 + .40 + .10.
        projected = slack.values[-2-count:-2]
        self.assertAlmostEqual(projected[0], -.10)
        self.assertAlmostEqual(projected[1], -.50)
        self.assertEqual(projected[2:], (0.,) * (count - 2))
        early = self.slack.encode_with_context(replace(raw, deadline_slack_s=.50), self.history)
        self.assertAlmostEqual(early.values[-2-count], .10)

    def test_clipping_and_replay_validation_for_both_schemas(self):
        raw = replace(self.raw, mec=replace(self.raw.mec, available_cpu_hz=0.),
                      action_mask=(True,) + (False,) * len(self.raw.servers))
        zero, active = [enc.encode_with_context(raw, self.history) for enc in (self.zero, self.slack)]
        start = -2 - len(raw.action_mask)
        self.assertEqual(active.values[start:-2], (-1.,) + (0.,) * len(raw.servers))
        for obs, pos, value in ((zero, start, .1), (active, start, -1.01),
                                (active, start, 1.01), (active, start + 1, .2)):
            changed = list(obs.values)
            changed[pos] = value
            with self.assertRaises(ValueError):
                validate_observation(replace(obs, values=tuple(changed)))


class SharedSlackTests(unittest.TestCase):
    def test_slack_travels_with_each_record_in_every_permutation(self):
        plan = SVLoadEvaluation()
        config = plan.learner.learning.agent_configuration("qr_dqn_cvar")
        agent = SharedDeadlineAgent(config, encoder_for(plan, ARMS[1]), seed=29)
        net = agent.online
        rng = torch.Generator().manual_seed(47)
        values = torch.randn(3, 103, generator=rng)
        values[:, 96:101] = torch.tensor([.1, .2, .3, -.4, -.5])
        mask = torch.tensor([[True] * 5, [True, False, True, True, False], [False] * 5])
        with deterministic_cpu(), torch.inference_mode():
            context, records = net._parts(values)
            self.assertTrue(torch.equal(context[:, -1], values[:, 96]))
            self.assertTrue(torch.equal(context[:, -3:-1], values[:, -2:]))
            self.assertTrue(torch.equal(records[:, :, -1], values[:, 97:101]))
            original = net(values, mask)
            blocks = values[:, 36:96].reshape(3, 4, 15)
            for order in itertools.permutations(range(4)):
                columns = [0, *(j + 1 for j in order)]
                changed = torch.cat((values[:, :36], blocks[:, order, :].flatten(1),
                                     values[:, 96:101][:, columns], values[:, -2:]), dim=1)
                self.assertTrue(torch.equal(original[:, columns], net(changed, mask[:, columns])), order)
            changed = values.clone()
            changed[1, 97] = 1000.
            self.assertTrue(torch.equal(original, net(changed, mask)))

    def test_equal_initialization_and_no_cross_loading(self):
        plan = SVLoadEvaluation()
        with tempfile.TemporaryDirectory() as tmp, deterministic_cpu():
            root = Path(tmp)
            rows = [train(arm, 11, root, "fixture", 3) for arm in ARMS]
            verify_pairs(rows, (11,), 3, "fixture", arms=ARMS)
            self.assertGreater(rows[1]["updates"], 0)
            path = root / f"{ARMS[1]}-11.pt"
            control, active = [encoder_for(plan, a) for a in ARMS]
            with self.assertRaises(ValueError):
                SharedDeadlineAgent.load_checkpoint(path, control)
            with self.assertRaises(ValueError):
                SharedSVAgent.load_checkpoint(path, active)
            agent, metadata = SharedDeadlineAgent.load_checkpoint(path, active)
            scene, seeds, _ = plan.case("nominal", 0)
            row = evaluation.flat.evaluate_episode(scene, seeds.channel_seed, active, agent,
                                                    probe_fn=evaluation.shared.probe)
            evaluation.check_counts(row)
            self.assertEqual(row["counts"]["quantile_mismatch"], 0)
            self.assertEqual(model_fingerprint(agent), metadata["final_model_sha256"])
            self.assertEqual(agent.gradient_updates, metadata["updates"])

    def test_registered_comparators_and_malformed_results(self):
        self.assertEqual(REFERENCES, ("greedy_lowest_compute_load", "always_mec", "always_v2v",
                                      "minimum_estimated_latency", "uniform_random"))
        row = dict(metrics=dict(arrived_tasks=2, completed_tasks=2, deadline_misses=1),
                   counts={"150ms": 2, "150ms_missed": 1, "deadline_switch": 1,
                           "reversal_switch": 0, "tie_switch": 0, "quantile_mismatch": 0},
                   decisions_with_multiple_valid_v2v=1)
        evaluation.check_counts(row)
        for key in ("150ms", "150ms_missed", "tie_switch", "reversal_switch", "quantile_mismatch"):
            with self.assertRaises(ValueError):
                evaluation.check_counts({**row, "counts": {**row["counts"], key: 3}})
