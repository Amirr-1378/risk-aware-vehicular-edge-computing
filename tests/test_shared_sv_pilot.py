"""Mask-aware shared SV scoring and paired development checks."""

import itertools
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from experiments.analysis.evaluate_own_log_snr import evaluate_episode
from experiments.analysis.evaluate_shared_sv import attach, probe
from experiments.learning_runtime import deterministic_cpu
from experiments.run_learning_audit import model_fingerprint
from experiments.run_own_log_snr_pilot import encoder_for
from experiments.run_shared_sv_pilot import CANDIDATE, CONTROL, check_records, train
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents import DecisionTransition, EncodedObservation
from risk_aware_v2x.agents.neural import NeuralCostAgent
from risk_aware_v2x.agents.own_context import OwnLogSNRObservationEncoder
from risk_aware_v2x.agents.shared_sv import SharedSVAgent, SharedSVNetwork


class SharedNetworkTests(unittest.TestCase):
    def setUp(self):
        plan = SVLoadEvaluation()
        self.encoder = encoder_for(plan, CONTROL)
        self.config = replace(plan.learner.learning.agent_configuration("qr_dqn_cvar"),
                              batch_size=1, learning_starts=1)
        self.agent = SharedSVAgent(self.config, self.encoder, seed=11)

    def test_all_permutations_preserve_quantiles_with_noncontiguous_masks(self):
        rng = torch.Generator().manual_seed(29)
        values = torch.randn(5, 98, generator=rng)
        mask = torch.tensor([[True] * 5, [True, True, False, True, True],
                             [True, False, False, False, False],
                             [True, False, False, True, False], [False] * 5])
        with deterministic_cpu(), torch.inference_mode():
            original = self.agent.online(values, mask)
            self.assertEqual(original.shape, (5, 5, 51))
            blocks = values[:, 36:96].reshape(5, 4, 15)
            for order in itertools.permutations(range(4)):
                indices = [0, *(i + 1 for i in order)]
                changed = torch.cat((values[:, :36], blocks[:, order, :].flatten(1), values[:, -2:]), dim=1)
                other = self.agent.online(changed, mask[:, indices])
                self.assertTrue(torch.equal(original[:, indices], other), order)

    def test_masked_mean_and_backpropagation_including_empty_set(self):
        h = torch.tensor([[[1., 3.], [50., 70.], [3., 9.]], [[4., 7.]] * 3], requires_grad=True)
        pooled = SharedSVNetwork.pool(h, torch.tensor([[True, False, True], [False] * 3]))
        self.assertEqual(pooled.tolist(), [[2., 6.], [0., 0.]])
        pooled.sum().backward()
        self.assertEqual(h.grad.tolist(), [[[.5, .5], [0., 0.], [.5, .5]], [[0., 0.]] * 3])

    def test_masked_values_cannot_influence_actions_targets_or_update(self):
        before = EncodedObservation(9, (.1,) * 98, (True, False, True, False, False), 1, 1)
        after = replace(before, task_id=2, action_mask=(True, False, False, False, False))
        changed = (.1,) * 36 + (1e6,) * 15 + (.1,) * 47
        first = DecisionTransition(before, 2, 0, 1, 1., 1., self.config.gamma_per_slot, after, False)
        second = replace(first, observation=replace(before, values=changed),
                         next_observation=replace(after, values=changed))
        clone = SharedSVAgent(self.config, self.encoder, seed=11)
        self.assertEqual(self.agent.act(after), 0)
        self.assertEqual(self.agent.act(before), self.agent.preference_diagnostics(before)["selected_action"])
        self.assertEqual(self.agent.preference_diagnostics(before),
                         clone.preference_diagnostics(second.observation))
        self.assertTrue(torch.equal(self.agent.targets((first,)), clone.targets((second,))))
        terminal = replace(first, bootstrap_discount=0., next_observation=None, terminated=True)
        self.assertTrue(torch.all(self.agent.targets((terminal,)) == 1.))
        for agent, sample in ((self.agent, first), (clone, second)):
            agent.observe(sample)
            self.assertIsNotNone(agent.learn())
        self.assertEqual(model_fingerprint(self.agent), model_fingerprint(clone))

    def test_invalid_encoder_algorithm_and_mask_fail(self):
        with self.assertRaises(ValueError):
            SharedSVAgent(self.config, encoder_for(SVLoadEvaluation(), "own_linear"), seed=11)
        with self.assertRaises(ValueError):
            SharedSVAgent(replace(self.config, algorithm="qr_dqn"), self.encoder, seed=11)
        for mask in (torch.ones(1, 5), torch.ones(1, 4, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                self.agent.online(torch.zeros(1, 98), mask)

    def test_zero_slots_produce_only_a_finite_mec_distribution(self):
        scales = SVLoadEvaluation().learner.learning.feature_scales
        encoder = OwnLogSNRObservationEncoder(max_server_vehicles=0, scales=scales)
        agent = SharedSVAgent(self.config, encoder, seed=47)
        output = agent.online(torch.zeros(1, 38), torch.tensor([[True]]))
        self.assertEqual(output.shape, (1, 1, 51))
        self.assertTrue(torch.isfinite(output).all())

    def test_probe_counts_tied_vehicle_choices_separately(self):
        # All SVs have cost zero, MEC has cost one. Ties use the first valid slot.
        with torch.no_grad():
            for parameter in self.agent.online.parameters():
                parameter.zero_()
            self.agent.online.mec[-1].bias.fill_(1.)
        scene, seeds, _ = SVLoadEvaluation().case("nominal", 0)
        row = evaluate_episode(scene, seeds.channel_seed, self.encoder, self.agent, probe_fn=probe)
        multiple = row["decisions_with_multiple_valid_v2v"]
        self.assertGreater(multiple, 0)
        self.assertEqual(row["counts"]["tie_switch"], multiple)
        self.assertEqual(row["counts"]["reversal_switch"], multiple)
        self.assertEqual(row["counts"]["quantile_mismatch"], 0)
        self.assertEqual(row["counts"]["deadline_switch"], 0)


class PairedDevelopmentTests(unittest.TestCase):
    def test_complete_seed_grid_and_fixed_training_trace_required(self):
        contract = dict(seeds=[11, 29, 47], training=[0, 1], scenes_sha256="trace")
        rows = [dict(seed=s, arm=CANDIDATE, episodes=2, scenes_sha256="trace",
                     contract_sha256=digest(contract)) for s in contract["seeds"]]
        check_records(contract, rows[::-1])
        for bad in (rows[:2], rows + rows[:1], [rows[0], rows[0], rows[2]]):
            with self.assertRaises(ValueError):
                check_records(contract, bad)
        for change in (dict(arm=CONTROL), dict(episodes=1), dict(scenes_sha256="other"),
                       dict(contract_sha256="other")):
            with self.assertRaises(ValueError):
                check_records(contract, [{**rows[0], **change}, *rows[1:]])

    def test_unpaired_or_duplicate_results_rejected(self):
        cases = [{"episode_id": "a", "policies": {}}]
        with self.assertRaises(ValueError):
            attach(cases, CANDIDATE, {"b": {}})
        attach(cases, CANDIDATE, {"a": {"test": 1}})
        with self.assertRaises(ValueError):
            attach(cases, CANDIDATE, {"a": {"test": 2}})
        self.assertEqual(cases[0]["policies"][CANDIDATE], {"test": 1})

    def test_frozen_rollout_after_checkpoint_round_trip(self):
        plan = SVLoadEvaluation()
        encoder = encoder_for(plan, CONTROL)
        with tempfile.TemporaryDirectory() as tmp, deterministic_cpu():
            record = train(11, Path(tmp), "fixture", 3)
            self.assertGreater(record["updates"], 0)
            path = Path(tmp) / f"{CANDIDATE}-11.pt"
            with self.assertRaises(ValueError):
                NeuralCostAgent.load_checkpoint(path, encoder)
            agent, metadata = SharedSVAgent.load_checkpoint(path, encoder)
            self.assertEqual(metadata["episodes"], 3)
            scene, seeds, _ = plan.case("nominal", 0)
            row = evaluate_episode(scene, seeds.channel_seed, encoder, agent, probe_fn=probe)
            self.assertGreater(row["decisions_with_multiple_valid_v2v"], 0)
            self.assertEqual(row["counts"]["quantile_mismatch"], 0)
            self.assertEqual(row["counts"]["reversal_switch"], row["counts"]["tie_switch"])
            self.assertEqual(row["metrics"]["completed_tasks"], len(scene.tasks))
            self.assertEqual(model_fingerprint(agent), record["final_model_sha256"])
            self.assertEqual(agent.gradient_updates, record["updates"])
