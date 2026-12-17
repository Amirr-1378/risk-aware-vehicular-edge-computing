"""Shared CPU episode execution for neural experiment entry points."""

import math
import platform
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import distributions

import numpy
import torch
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.agents.team_returns import TeamReturnAdapter, team_return_contract
from risk_aware_v2x.baselines import MinimumEstimatedCombinedCost


@contextmanager
def deterministic_cpu():
    """Local experiment settings; restore process flags/threads on exit."""
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(threads)


def runtime_metadata() -> dict:
    return {
        "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "numpy_version": numpy.__version__, "device": "cpu", "threads": 1,
        "platform": platform.platform(), "machine": platform.machine(),
        "installed_packages": dict(sorted((package.metadata["Name"], package.version)
                                           for package in distributions())),
        "deterministic_algorithms": True,
    }


@dataclass(frozen=True)
class UpdateBudget:
    """Spread a fixed number of optimizer steps across eligible replay insertions."""

    eligible: int
    steps: int

    def __post_init__(self):
        if type(self.eligible) is not int or type(self.steps) is not int or not 0 < self.steps <= self.eligible:
            raise ValueError("update budget requires 0 < steps <= eligible transitions")

    def cumulative(self, count):
        if type(count) is not int or not 0 <= count <= self.eligible:
            raise ValueError("eligible count outside the planned training trace")
        return count * self.steps // self.eligible


def run_episode(adapter, agent, *, environment_seed: int, training: bool,
                schedule, training_slots: int, behavior_policy=None, update_budget=None) -> tuple[dict, int]:
    """Choose the complete user batch before service/updates; fully drain.

    One update per newly eligible transition by default. An optional budget
    thins updates after all transitions in a slot have been inserted.
    Evaluation does not advance training slots or
    consume exploration/replay RNG. Costs include the pre-decision prefix.
    """
    if update_budget is not None and (training is not True or not isinstance(update_budget, UpdateBudget)):
        raise ValueError("an update budget requires training")
    team = isinstance(adapter, TeamReturnAdapter)
    if behavior_policy is not None:
        if training is not True:
            raise ValueError("a teacher behavior policy is forbidden during evaluation")
        if type(behavior_policy) is not MinimumEstimatedCombinedCost:
            raise TypeError("only the declared cached combined-cost greedy training behavior is supported")
    if agent.learning_return_contract() != (team_return_contract() if team else None):
        raise ValueError("adapter and agent learning return scopes differ")
    adapter.reset(seed=environment_seed)
    losses, actions_taken, transition_count = [], [], 0
    slot_start = training_slots
    was_training = agent.online.training
    agent.online.train(training)
    try:
        while not adapter.environment.terminated:
            scheduled_epsilon = schedule.value(training_slots) if training else 0.
            epsilon = scheduled_epsilon if behavior_policy is None else 0.
            actions = ({user_id: agent.act(observation, epsilon=epsilon)
                        for user_id, observation in sorted(adapter.observations.items())}
                       if behavior_policy is None else
                       {user_id: behavior_policy.act(observation)
                        for user_id, observation in sorted(adapter.raw_observations.items())})
            preferences = {} if training else {user_id: agent.preference_diagnostics(observation)
                for user_id, observation in sorted(adapter.observations.items())}
            if any(preferences[user_id]["selected_action"] != action for user_id, action in actions.items()
                   if user_id in preferences):
                raise RuntimeError("greedy selector and preference diagnostic disagree")
            actions_taken.extend({"slot": adapter.environment.slot, "user_vehicle_id": user_id,
                                  "task_id": adapter.observations[user_id].task_id,
                                  "action": action, "epsilon": epsilon,
                                  "preference_diagnostics": preferences.get(user_id),
                                  **({"behavior_source": "cached_combined_cost_greedy",
                                      "scheduled_epsilon": scheduled_epsilon,
                                      "scheduled_epsilon_applied": False} if behavior_policy is not None else {})}
                                 for user_id, action in actions.items())
            result = adapter.step(actions)
            transition_count += len(result.transitions)
            if training:
                training_slots += 1
                warmup = max(agent.config.batch_size, agent.config.learning_starts)
                eligible_before = max(0, agent.seen_transitions - warmup + 1)
                for item in result.transitions:
                    agent.observe(item)
                eligible_after = max(0, agent.seen_transitions - warmup + 1)
                steps = eligible_after - eligible_before
                if update_budget is not None:
                    steps = update_budget.cumulative(eligible_after) - update_budget.cumulative(eligible_before)
                for _ in range(steps):
                    update = agent.learn()
                    if update is not None:
                        losses.append(asdict(update))
    finally:
        agent.online.train(was_training)
    accounting = asdict(adapter.individual_accounting if team else adapter.accounting)
    for user_id in accounting["total_cost"]:
        for total_key, prefix_key, closed_key in (
            ("total_cost", "prefix_cost", "closed_transition_cost"),
            ("discounted_total_cost", "discounted_prefix_cost", "discounted_closed_transition_cost"),
        ):
            if not math.isclose(accounting[total_key][user_id],
                                accounting[prefix_key][user_id] + accounting[closed_key][user_id],
                                rel_tol=1e-12, abs_tol=1e-12):
                raise RuntimeError("learning run lost prefix or decision-interval costs")
    team_fields = {}
    if team:
        aggregate = asdict(adapter.accounting)
        for total, prefix, closed in (("total_cost", "prefix_cost", "closed_interval_cost"),
                                      ("discounted_total_cost", "discounted_prefix_cost", "discounted_closed_interval_cost")):
            if (not math.isclose(aggregate[total], aggregate[prefix] + aggregate[closed], rel_tol=1e-12, abs_tol=1e-12)
                    or not math.isclose(aggregate[total], math.fsum(accounting[total].values()), rel_tol=1e-12, abs_tol=1e-12)):
                raise RuntimeError("team run lost/duplicated global prefix or interval costs")
            for uid in accounting[total]:
                user_prefix = "per_user_prefix_cost" if total == "total_cost" else "per_user_discounted_prefix_cost"
                user_closed = "per_user_closed_cost" if total == "total_cost" else "per_user_discounted_closed_cost"
                if not math.isclose(aggregate[total], aggregate[user_prefix][uid] + aggregate[user_closed][uid],
                                    rel_tol=1e-12, abs_tol=1e-12):
                    raise RuntimeError("team actor view lost part of its global return")
        team_fields = {"team_accounting": aggregate, "learning_return_contract": team_return_contract()}
    behavior_fields = ({"training_behavior": {"source": "cached_combined_cost_greedy",
        "parameters": asdict(behavior_policy.parameters), "actions": len(actions_taken),
        "scheduled_epsilon_applied": False, "learner_exploration_rng_consumed": False}}
        if behavior_policy is not None else {})
    return {
        "environment_seed": environment_seed, "training": training,
        "training_slots_before": slot_start, "training_slots_after": training_slots,
        "elapsed_slots": adapter.environment.slot, "transition_count": transition_count,
        "updates": losses, "metrics": terminal_metrics(adapter.environment),
        "accounting": accounting, "actions": actions_taken, **team_fields, **behavior_fields,
    }, training_slots
