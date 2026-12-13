"""Observation-only comparison rules; not the paper best-response baseline."""

from typing import Protocol

from ..environment.observations import OffloadingObservation, estimated_service_time_s
from ..environment.observations import observed_valid_actions as valid_actions
from ..models.randomness import RandomStreams


class OffloadingPolicy(Protocol):
    def act(self, observation: OffloadingObservation) -> int:
        """Return one action from the received observation's mask."""
        ...


class AlwaysMEC:
    def act(self, observation: OffloadingObservation) -> int:
        valid_actions(observation)
        return 0


class AlwaysV2V:
    """Prefer any observed-valid V2V; choose minimum cached service time among SVs.

    If none are observed-valid, select MEC. Any subsequent true-state rejection
    and full-restart MEC recovery belong to the common simulator, not this rule.
    """
    def act(self, observation: OffloadingObservation) -> int:
        candidates = valid_actions(observation)[1:]
        if not candidates:
            return 0
        return min(candidates, key=lambda action: (
            estimated_service_time_s(observation, action), action,
        ))


class MinimumEstimatedLatency:
    """Supplementary latency-only heuristic, NOT greedy combined-cost control."""
    def act(self, observation: OffloadingObservation) -> int:
        return min(valid_actions(observation), key=lambda action: (
            estimated_service_time_s(observation, action), action,
        ))


class UniformRandom:
    """Uniform over observed-valid actions with explicit independent per-user RNGs."""
    def __init__(self, *, seed: int) -> None:
        self._streams = RandomStreams(seed)

    def act(self, observation: OffloadingObservation) -> int:
        return self._streams.stream(f"baseline-uniform:user:{observation.user_vehicle_id}").choice(
            valid_actions(observation)
        )
