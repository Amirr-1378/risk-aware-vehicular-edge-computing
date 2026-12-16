"""Paired log-SNR representation, reference policy and validation integrity."""

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from experiments.analysis.evaluate_own_log_snr import evaluate_episode, replay_inputs, summarize
from experiments.run_own_log_snr_pilot import ARMS, _train, encoder_for, verify_pairs
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.agents import FeatureScales, OwnIssuedDecisionAdapter, OwnIssuedObservationEncoder, OwnIssuedSummary
from risk_aware_v2x.agents.neural import NeuralCostAgent
from risk_aware_v2x.agents.own_context import OwnLogSNRObservationEncoder
from risk_aware_v2x.agents.replay import validate_observation
from risk_aware_v2x.baselines.simple import GreedyLowestComputeLoad
from test_own_context_adapter import drain_adapter
from test_slotted_environment import make_env, make_task, to_decision


class LogHistoryTests(unittest.TestCase):
    def setUp(self):
        env = make_env()
        env.reset(seed=7)
        to_decision(env)
        self.raw = env.observations[1]
        params = dict(max_server_vehicles=len(self.raw.servers), scales=FeatureScales())
        self.linear = OwnIssuedObservationEncoder(**params, mode="own_issued_context")
        self.log = OwnLogSNRObservationEncoder(**params)
        self.history = OwnIssuedSummary(1, 2, 1.5e9)

    def test_only_snr_changes_even_for_present_masked_candidates(self):
        for snr in (0., 100., 1e10):
            server = self.raw.servers[0]
            updated = replace(server, record=replace(server.record, estimated_snr_linear=snr))
            raw = replace(self.raw, servers=(updated, *self.raw.servers[1:]),
                          action_mask=(True,) + (False,) * len(self.raw.servers))
            a, b = [encoder.encode_with_context(raw, self.history) for encoder in (self.linear, self.log)]
            validate_observation(b)
            self.assertEqual((a.schema_version, b.schema_version), (6, 9))
            self.assertEqual(a.action_mask, b.action_mask)
            self.assertEqual(a.values[-2:], (.2, 1.5))
            self.assertEqual(self.linear.dimension, self.log.dimension)
            j = self.log.feature_names.index("server[0].snr_log1p")
            self.assertAlmostEqual(b.values[j], math.log1p(snr) / math.log1p(100.))
            self.assertEqual(a.values[:j] + a.values[j+1:], b.values[:j] + b.values[j+1:])
            self.assertEqual(self.log.representation_contract()["base_encoder_schema_version"], 4)

    def test_history_advances_and_closes_with_receipts(self):
        adapter = OwnIssuedDecisionAdapter(make_env(tasks=[make_task(1), make_task(2)]), self.log)
        adapter.reset(seed=11)
        while not adapter.observations:
            adapter.step({})
        result = adapter.step({1: 0})
        self.assertEqual(result.observations[1].values[-2:], (.1, .0001))
        self.assertEqual(result.transitions[0].observation.schema_version, 9)
        drain_adapter(adapter)
        self.assertTrue(adapter.episode_boundary_metadata()["client_outstanding_empty"])

    def test_cached_cpu_work_includes_new_task_and_queue(self):
        policy = GreedyLowestComputeLoad()
        server = self.raw.servers[0]
        sv = replace(server.record, available_cpu_hz=400_000., queue_workload_cycles=50_000.,
                     estimated_rate_bps=1., estimated_contact_time_s=0.)
        raw = replace(self.raw, required_cpu_cycles=100_000., servers=(replace(server, record=sv), None, None),
                      action_mask=(True, True, False, False),
                      mec=replace(self.raw.mec, queue_workload_cycles=0., available_cpu_hz=200_000.))
        # SV 0.375 s versus MEC 0.5 s, including the arrival reverses the empty-queue preference.
        self.assertEqual(policy.act(raw), 1)
        self.assertEqual(policy.act(replace(raw, deadline_s=.01, energy_budget_j=1e-8)), 1)
        self.assertEqual(policy.act(replace(raw, action_mask=(True, False, False, False))), 0)
        for queued in (100_000., 120_000.):
            busy = replace(sv, queue_workload_cycles=queued)
            self.assertEqual(policy.act(replace(raw, servers=(replace(server, record=busy), None, None))), 0)
        unavailable = replace(server, record=replace(sv, available_cpu_hz=0.))
        self.assertEqual(policy.act(replace(raw, servers=(unavailable, None, None))), 0)
        self.assertEqual(policy.act(replace(raw, servers=(unavailable, None, None),
                                            mec=replace(raw.mec, available_cpu_hz=0.))), 0)


class PairedPilotTests(unittest.TestCase):
    def test_checkpoints_are_paired_and_cannot_cross_load(self):
        plan = SVLoadEvaluation()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [_train(arm, 11, root, "fixture", 3) for arm in ARMS]
            verify_pairs(records, (11,), 3, "fixture")
            self.assertGreater(records[1]["updates"], 0)
            for key in ("initial_model_sha256", "scenes_sha256", "contract_sha256"):
                with self.assertRaises(ValueError):
                    verify_pairs([records[0], {**records[1], key: "wrong"}], (11,), 3, "fixture")
            with self.assertRaises(ValueError):
                verify_pairs([records[0], records[0]], (11,), 3, "fixture")
            path = root / f"{ARMS[1]}-11.pt"
            with self.assertRaises(ValueError):
                NeuralCostAgent.load_checkpoint(path, encoder_for(plan, ARMS[0]))
            enc = encoder_for(plan, ARMS[1])
            agent, metadata = NeuralCostAgent.load_checkpoint(path, enc)
            self.assertEqual(metadata["episodes"], 3)
            scene, seeds, _ = plan.case("nominal", 0)
            result = evaluate_episode(scene, seeds.channel_seed, enc, agent)
            self.assertEqual(result["metrics"]["arrived_tasks"], len(scene.tasks))
            self.assertLessEqual(result["counts"]["reversal_switch"], result["decisions_with_multiple_valid_v2v"])
            self.assertEqual(agent.gradient_updates, records[1]["updates"])

    def test_reject_changed_trace_and_missing_reference(self):
        plan = SVLoadEvaluation()
        with self.assertRaises(ValueError):
            replay_inputs(plan, {"profile": "nominal", "index": 0, "scenario_fingerprint": "changed"})
        with self.assertRaises(ValueError):
            summarize([{"profile": "nominal", "policies": {}}], (11, 29, 47))
