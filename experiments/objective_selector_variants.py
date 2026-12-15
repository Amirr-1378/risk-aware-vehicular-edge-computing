"""Opt-in workload cost and quantile-order variants for development only."""

import math
from dataclasses import replace

import torch

from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.agents.updates import masked_cost_actions
from risk_aware_v2x.baselines import MinimumEstimatedCombinedCost
from risk_aware_v2x.entities import ExecutorKind


def workload_charge_delta(cpu_cycles, reference_cpu_cycles, mec_weight):
    """Difference between workload-proportional and fixed one-time MEC charges."""
    return mec_weight * (cpu_cycles / reference_cpu_cycles - 1.)


class WorkloadCostAdapter(OwnIssuedDecisionAdapter):
    """Use realized MEC events for replay while retaining the v2 physical ledger."""

    def __init__(self, environment, encoder, *, reference_cpu_cycles, gamma_per_slot=1.):
        super().__init__(environment, encoder, gamma_per_slot=gamma_per_slot)
        self.reference_cpu_cycles = reference_cpu_cycles

    def _learning_slot_costs(self, result):
        costs = dict(result.costs)
        for event in result.events:
            if event.kind == "mec_selected":
                costs[event.user_vehicle_id] += workload_charge_delta(
                    self.environment.tasks[event.task_id].required_cpu_cycles, self.reference_cpu_cycles,
                    self.environment.config.mec_weight,
                )
        return costs


class WorkloadGreedy(MinimumEstimatedCombinedCost):
    """Same observed point estimate with a workload-proportional MEC term."""

    def __init__(self, parameters, *, reference_cpu_cycles):
        super().__init__(parameters)
        self.reference_cpu_cycles = reference_cpu_cycles

    def estimate(self, observation, action):
        estimate = super().estimate(observation, action)
        if action == 0:
            return replace(estimate, cost=estimate.cost + workload_charge_delta(
                observation.required_cpu_cycles, self.reference_cpu_cycles, self.parameters.mec_weight,
            ))
        return estimate


def workload_total_cost(v2_total_cost, mec_task_cycles, *, reference_cpu_cycles, mec_weight):
    """Re-express the same physical trajectory under the candidate objective."""
    return math.fsum([v2_total_cost, *(workload_charge_delta(cycles, reference_cpu_cycles, mec_weight)
                                    for cycles in mec_task_cycles)])


def rollout_workload_cost(rollout, *, reference_cpu_cycles, mec_weight):
    return workload_total_cost(
        rollout["metrics"]["total_cost"],
        (task["required_cpu_cycles"] for task in rollout["tasks"] if task["final_executor"] == ExecutorKind.MEC),
        reference_cpu_cycles=reference_cpu_cycles, mec_weight=mec_weight,
    )


def isotonic_quantiles(values):
    """Equal-weight least-squares monotone projection in quantile-head order."""
    blocks = []
    for value in values:
        blocks.append((value, 1))
        while len(blocks) > 1:
            left_sum, left_count = blocks[-2]
            right_sum, right_count = blocks[-1]
            if left_sum / left_count <= right_sum / right_count:
                break
            blocks[-2:] = [(left_sum + right_sum, left_count + right_count)]
    return [total / count for total, count in blocks for _ in range(count)]


class IsotonicRiskPolicy:
    """Select over locally observed destinations using projected QR-DQN atoms."""

    def __init__(self, agent):
        self.agent = agent
        self.decisions = self.changed_actions = self.crossing_decisions = 0

    @torch.no_grad()
    def act(self, observation, *, epsilon):
        if epsilon != 0.:
            raise ValueError("quantile projection is an inference-only experiment")
        agent = self.agent
        agent._validate_input(observation)
        atoms = agent.online(torch.tensor([observation.values], dtype=torch.float32))
        masks = torch.tensor([observation.action_mask], dtype=torch.bool)
        score_options = {"alpha": agent.config.alpha, "risk_weight": agent.config.effective_risk_weight}
        standard = int(masked_cost_actions(atoms, masks, **score_options)[0])
        valid = atoms[masks]
        self.decisions += 1
        if not bool((valid[:, 1:] < valid[:, :-1]).any()):
            return standard
        self.crossing_decisions += 1
        monotone = atoms.clone()
        monotone[masks] = torch.tensor([isotonic_quantiles(row) for row in valid.tolist()], dtype=atoms.dtype)
        selected = int(masked_cost_actions(monotone, masks, **score_options)[0])
        self.changed_actions += selected != standard
        return selected
