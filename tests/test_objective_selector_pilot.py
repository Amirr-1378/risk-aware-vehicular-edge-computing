"""Check workload accounting and a monotone repair of crossed quantile heads."""

import math
import unittest
from types import SimpleNamespace

import torch

from experiments.objective_selector_variants import (
    IsotonicRiskPolicy, WorkloadCostAdapter, isotonic_quantiles, workload_total_cost,
)
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.agents import FeatureScales, OwnIssuedObservationEncoder
from risk_aware_v2x.environment.evaluation import terminal_metrics
from test_own_context_adapter import drain_adapter
from test_slotted_environment import make_env


class ObjectiveSelectorTests(unittest.TestCase):
    def test_isotonic_projection_pools_neighbors_and_preserves_mean(self):
        atoms = [3., 1., 2., 8., 4.]
        result = isotonic_quantiles(atoms)
        self.assertEqual(result, [2., 2., 2., 6., 6.])
        self.assertEqual(isotonic_quantiles(result), result)
        self.assertEqual(math.fsum(result), math.fsum(atoms))
        self.assertEqual(isotonic_quantiles([2., 3., 0.]), [5 / 3] * 3)

    def test_projection_changes_tail_selection_and_respects_mask(self):
        class Policy:
            config = SimpleNamespace(alpha=.9, effective_risk_weight=.25)

            def _validate_input(self, observation):
                pass

            def online(self, inputs):
                return torch.tensor([[[7., 1.], [3.8, 5.], [float('nan'), float('nan')]]])

        projected = IsotonicRiskPolicy(Policy())
        obs = SimpleNamespace(values=(0.,), action_mask=(True, True, False))
        self.assertEqual(projected.act(obs, epsilon=0.), 0)
        self.assertEqual((projected.decisions, projected.crossing_decisions, projected.changed_actions), (1, 1, 1))
        self.assertEqual(projected.act(SimpleNamespace(values=(0.,), action_mask=(False, True, False)), epsilon=0.), 1)

    def test_workload_cost_scales_once_and_uses_same_physical_outcomes(self):
        self.assertAlmostEqual(workload_total_cost(1., [16e6, 32e6, 64e6], reference_cpu_cycles=32e6,
                                                  mec_weight=.15), 1.075)
        plan = SVLoadEvaluation()
        scene, seeds, _ = plan.case("nominal", 0)
        encoder = plan.learner.encoder_for("own_issued_context", max_server_vehicles=len(scene.servers))
        adapter = WorkloadCostAdapter(scene.environment(), encoder, reference_cpu_cycles=32e6)
        adapter.reset(seed=seeds.channel_seed)
        closed = []
        while not adapter.environment.terminated:
            step = adapter.step({uid: 0 for uid in adapter.observations})
            closed.extend(step.transitions)
        environment = adapter.environment
        v2_cost = terminal_metrics(environment)["total_cost"]
        expected = math.fsum(environment.ledgers[task.task_id].total_cost - .15
                             + .15 * task.required_cpu_cycles / 32e6 for task in environment.tasks.values())
        self.assertTrue(closed)
        self.assertNotAlmostEqual(v2_cost, expected)
        self.assertAlmostEqual(math.fsum(adapter.accounting.total_cost.values()), expected)
        self.assertAlmostEqual(math.fsum(item.cost for item in closed)
                               + math.fsum(adapter.accounting.prefix_cost.values()), expected)

    def test_workload_cost_reprices_a_fallback_mec_event_once(self):
        environment = make_env()
        encoder = OwnIssuedObservationEncoder(max_server_vehicles=environment.config.max_server_vehicles,
                                              scales=FeatureScales(), mode="own_issued_context")
        adapter = WorkloadCostAdapter(environment, encoder, reference_cpu_cycles=200_000.)
        adapter.reset(seed=4)
        while not adapter.observations:
            adapter.step({})
        environment.server_vehicles[9].position_m = (400., 0.)
        adapter.step({1: 1})
        drain_adapter(adapter)
        self.assertTrue(environment.tasks[1].fallback_used)
        self.assertEqual(sum(event.kind == "mec_selected" for event in environment.events), 1)
        self.assertAlmostEqual(adapter.accounting.total_cost[1], terminal_metrics(environment)["total_cost"] - .075)
