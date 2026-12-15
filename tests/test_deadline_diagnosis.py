"""Causal replay and observation probes for the frozen deadline audit."""

import unittest
from dataclasses import replace

from experiments.run_deadline_diagnosis import _branch, _deadline_probe, _outcome, _reversed_servers, _service_estimate
from risk_aware_v2x.environment.evaluation import terminal_metrics
from test_own_context_adapter import candidate, drain_adapter
from test_slotted_environment import make_config, make_env, make_server, make_task


class DeadlineDiagnosisTests(unittest.TestCase):
    def test_summary_separates_task_rescue_from_system_cost_and_checks_pairing(self):
        from experiments.analysis.sv_diagnosis_summary import counts

        row = dict(task_id=9, chosen=2, greedy=0, valid=[0, 1, 2], missed=True, task_cost=1.,
                   relabel_changes_qr=True, relabel_changes_greedy=False,
                   deadline_changes_qr=False, deadline_changes_greedy=True,
                   branch=dict(missed=False, task_cost=.4, system_cost=7.))
        trace = dict(task_id=9, action=2, active=0, active_without_snr=5)
        totals = counts(row, trace, 6.)
        self.assertTrue(totals["zero_reactivated"])
        self.assertTrue(totals["rescued_lower_task"])
        self.assertFalse(totals["rescued_lower_system"])
        with self.assertRaises(ValueError):
            counts(row, dict(trace, task_id=10), 6.)
        del row["branch"]
        with self.assertRaises(ValueError):
            counts(row, trace, 6.)

    def test_archive_reconstructs_receipt_including_mec_and_all_mobile_energy(self):
        from experiments.analysis.sv_deadline_archive import task_checks

        task = {"task_id": 1, "arrival_slot": 10, "deadline_s": .15, "completed_s": .25,
                "deadline_missed": False, "final_executor": "mec", "total_cost": .80,
                "mobile_energy_j": {"query": .005, "attempt": .01, "fallback": .005}}
        task_checks(task)
        task["completed_s"] = .25000000001
        with self.assertRaises(ValueError):
            task_checks(task)
        task["deadline_missed"] = True
        task["total_cost"] = .65
        with self.assertRaises(ValueError):
            task_checks(task)

    def test_archive_bias_match_requires_every_quantile_of_every_valid_action(self):
        from experiments.analysis.sv_deadline_archive import bias_match

        bias = [[.1, .2], [.4, .5], [.6, .7]]
        record = {"action": 2, "valid_sv_count": 1, "valid_actions": [
            {"action": 0, "quantile_costs": [.1, .2]}, {"action": 2, "quantile_costs": [.6, .7]}]}
        self.assertTrue(bias_match(record, bias))
        record["valid_actions"][0]["quantile_costs"][1] += 1e-12
        self.assertFalse(bias_match(record, bias))
        record["valid_actions"].pop()
        with self.assertRaises(ValueError):
            bias_match(record, bias)

    def test_unavailable_cached_estimate_is_distinct_from_zero(self):
        self.assertIsNone(_service_estimate(float("inf")))
        self.assertEqual(_service_estimate(0.), 0.)
        self.assertEqual(_service_estimate(.125), .125)

    def setUp(self):
        self.adapter = candidate(make_env(servers=[make_server(), make_server(10)],
            config=make_config(arrival_horizon_slots=3), tasks=[make_task(arrival_slot=2)]))
        self.adapter.reset(seed=11)
        while not self.adapter.observations:
            self.adapter.step({})
        self.raw = self.adapter.raw_observations[1]

    def test_deadline_probe_recomputes_slack_and_fraction(self):
        probe = _deadline_probe(self.raw, .15)
        elapsed = (self.adapter.environment.slot - 2) * .01
        self.assertAlmostEqual(probe.deadline_slack_s, .15 - elapsed)
        self.assertAlmostEqual(probe.elapsed_deadline_fraction, elapsed / .15)
        self.assertEqual(probe.servers, self.raw.servers)
        self.assertEqual(probe.action_mask, self.raw.action_mask)

    def test_reverse_mapping_keeps_mask_mec_and_physical_identity(self):
        alternate, mapping = _reversed_servers(self.raw)
        self.assertEqual(mapping, [0, 2, 1, 3])
        self.assertEqual(alternate.action_mask, self.raw.action_mask)
        self.assertEqual(alternate.server_id_for_action(1), self.raw.server_id_for_action(mapping[1]))
        self.assertEqual(_reversed_servers(alternate)[0], self.raw)
        masked = replace(self.raw, action_mask=(True, False, True, False))
        self.assertEqual(_reversed_servers(masked)[0], masked)

    def test_replaying_unchanged_choice_reproduces_terminal_result_without_mutating_parent(self):
        slot = self.adapter.environment.slot
        result = _branch(self.adapter, {1: 0}, 1, 0, None)
        self.assertEqual(self.adapter.environment.slot, slot)
        self.assertEqual(self.adapter.raw_observations[1], self.raw)
        drain_adapter(self.adapter)
        env = self.adapter.environment
        self.assertEqual(result["system_cost"], terminal_metrics(env)["total_cost"])
        self.assertEqual(result["task_cost"], _outcome(env, 1)["task_cost"])
        env.tasks[1].deadline_missed = not result["missed"]
        with self.assertRaises(RuntimeError):
            _outcome(env, 1)

    def test_order_average_maps_scores_back_to_the_physical_server(self):
        from types import SimpleNamespace
        from experiments.run_sv_order_diagnosis import OrderAverage

        # A head-specific bias makes the lower score depend on position before averaging.
        def network(values):
            scores = values.clone()
            scores[:, 1] += 10.
            return scores.unsqueeze(-1)

        encoder = SimpleNamespace(max_server_vehicles=3,
            feature_names=("mec.cpu", "server[0].cpu", "server[1].cpu", "server[2].cpu"))
        agent = SimpleNamespace(online=network, config=SimpleNamespace(alpha=.9, effective_risk_weight=.25))
        actor = OrderAverage(encoder, agent)
        observation = SimpleNamespace(values=(12., 1., 4., -50.), action_mask=(True, True, True, False))
        self.assertEqual(actor.act(observation, epsilon=0.), 1)
        observation.values = (12., 4., 1., -50.)
        self.assertEqual(actor.act(observation, epsilon=0.), 2)
        observation.values = (2., 4., 1., -50.)
        self.assertEqual(actor.act(observation, epsilon=0.), 0)
        observation.values = (15., 4., 8., 1.)
        observation.action_mask = (True,) * 4
        self.assertEqual(actor.act(observation, epsilon=0.), 3)
        columns, inverse = actor.orders[observation.action_mask]
        self.assertEqual(columns.shape[0], 6)
        for perm, undo in zip(columns, inverse, strict=True):
            self.assertEqual(perm[undo].tolist(), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            actor.act(observation, epsilon=.1)

    def test_snr_probe_isolates_a_bias_only_output_without_altering_inputs(self):
        from types import SimpleNamespace
        import torch
        from experiments.run_sv_activation_diagnosis import hidden_activity
        from risk_aware_v2x.agents.neural import CostNetwork

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            network = CostNetwork(2, 2, 1, (1,))
        with torch.no_grad():
            network.layers[0].weight.copy_(torch.tensor([[1., -1.]]))
            network.layers[0].bias.zero_()
            network.layers[-1].bias.copy_(torch.tensor([2., 1.]))
        obs = SimpleNamespace(task_id=9, values=(3., 4.))
        result = hidden_activity(network, obs, [1])
        self.assertEqual(result["active"], 0)
        self.assertEqual(result["active_snr_only"], 0)
        self.assertEqual(result["active_without_snr"], 1)
        self.assertAlmostEqual(result["snr_input_mass_fraction"], 16 / 25)
        self.assertEqual(obs.values, (3., 4.))
        self.assertEqual(hidden_activity(network, obs, [0])["active_without_snr"], 0)
        obs.values = (4., 3.)
        self.assertEqual(hidden_activity(network, obs, [1])["active"], 1)
