"""Validated uniform replay with explicit RNG and primitive checkpoint records."""

from dataclasses import asdict
from random import Random

from ..entities._validation import (
    require_finite_float, require_fraction, require_non_negative_float,
    require_non_negative_int, require_positive_int,
)
from ..models.randomness import RandomStreams
from ..contracts import COST_MODEL_VERSION
from .encoding import (
    ENCODED_OBSERVATION_SCHEMA_VERSION, LOG_SNR_ENCODED_OBSERVATION_SCHEMA_VERSION,
    EncodedObservation,
)
from .transitions import DecisionTransition
from .own_context import DEADLINE_CONTROL_SCHEMA_VERSION, DEADLINE_FEATURE_SCHEMAS, OWN_CONTEXT_SCHEMAS


def validate_observation(observation: EncodedObservation) -> None:
    if (not isinstance(observation, EncodedObservation)
            or type(observation.schema_version) is not int
            or observation.schema_version not in (
                ENCODED_OBSERVATION_SCHEMA_VERSION, LOG_SNR_ENCODED_OBSERVATION_SCHEMA_VERSION, *OWN_CONTEXT_SCHEMAS)):
        raise ValueError("expected explicit encoded observation schema v3 through v8")
    require_non_negative_int("user_vehicle_id", observation.user_vehicle_id)
    require_non_negative_int("task_id", observation.task_id)
    if not isinstance(observation.values, tuple) or not observation.values:
        raise ValueError("encoded values must be a nonempty immutable tuple")
    for value in observation.values:
        require_finite_float("feature", value)
    mask = observation.action_mask
    if (not isinstance(mask, tuple) or not mask or mask[0] is not True
            or not all(isinstance(flag, bool) for flag in mask)):
        raise ValueError("encoded mask must be an immutable boolean tuple with valid MEC")
    if observation.schema_version in OWN_CONTEXT_SCHEMAS:
        deadline_count = len(mask) if observation.schema_version in DEADLINE_FEATURE_SCHEMAS else 0
        if len(observation.values) != 38 + 15 * (len(mask) - 1) + deadline_count:
            raise ValueError("own-context schema requires its full explicit vector dimensions")
        if deadline_count:
            controls = observation.schema_version == DEADLINE_CONTROL_SCHEMA_VERSION
            coordinates = observation.values[-2 - deadline_count:-2]
            if any(not -1. <= value <= 1. or ((controls or not valid) and value != 0.)
                   for value, valid in zip(coordinates, mask, strict=True)):
                raise ValueError("invalid projected deadline-slack coordinates")
        count, work = observation.values[-2:]
        if (count < 0. or work < 0. or (count == 0.) != (work == 0.)
                or (observation.schema_version == OWN_CONTEXT_SCHEMAS[0] and (count != 0. or work != 0.))):
            raise ValueError("invalid own-context or nonzero zero-context coordinates")


def validate_transition(transition: DecisionTransition) -> None:
    if not isinstance(transition, DecisionTransition):
        raise TypeError("replay accepts DecisionTransition records only")
    require_positive_int("cost_model_version", transition.cost_model_version)
    if transition.cost_model_version != COST_MODEL_VERSION:
        raise ValueError("transition cost model mismatch")
    validate_observation(transition.observation)
    require_non_negative_int("start_slot", transition.start_slot)
    require_positive_int("duration_slots", transition.duration_slots)
    action = require_non_negative_int("action", transition.action)
    mask = transition.observation.action_mask
    if action >= len(mask) or not mask[action]:
        raise ValueError("transition action must have been valid in its original observation")
    require_non_negative_float("cost", transition.cost)
    require_non_negative_float("discounted_cost", transition.discounted_cost)
    require_fraction("bootstrap_discount", transition.bootstrap_discount)
    if not isinstance(transition.terminated, bool):
        raise TypeError("terminated must be boolean")
    if transition.terminated:
        if transition.next_observation is not None or transition.bootstrap_discount != 0.:
            raise ValueError("terminal samples have no next observation and zero bootstrap")
    else:
        validate_observation(transition.next_observation)
        current, following = transition.observation, transition.next_observation
        if (following.schema_version != current.schema_version
                or following.user_vehicle_id != current.user_vehicle_id
                or len(following.values) != len(current.values)
                or len(following.action_mask) != len(current.action_mask)):
            raise ValueError("next observation must preserve encoder schema, user, vector, and action dimensions")


def validate_replay_schema(transitions) -> None:
    """A replay container retains one encoded meaning, without new payload keys.

    Empty replay has no sample schema; the checkpoint's encoder signature still
    binds its representation. Existing v3 state dictionaries remain unchanged.
    """
    schemas = {item.observation.schema_version for item in transitions}
    if len(schemas) > 1:
        raise ValueError("replay cannot mix encoded observation schemas")


def transition_record(transition: DecisionTransition) -> dict:
    validate_transition(transition)
    return asdict(transition)


def transition_from_record(record: dict) -> DecisionTransition:
    if record.get("cost_model_version") != COST_MODEL_VERSION:
        raise ValueError("transition must explicitly record current cost model")
    def observation(data):
        if data is None:
            return None
        data = dict(data)
        data["values"], data["action_mask"] = tuple(data["values"]), tuple(data["action_mask"])
        return EncodedObservation(**data)
    data = dict(record)
    data["observation"] = observation(data["observation"])
    data["next_observation"] = observation(data["next_observation"])
    result = DecisionTransition(**data)
    validate_transition(result)
    return result


class ReplayBuffer:
    """Fixed-capacity ring; sample uniformly without replacement, never global RNG."""
    def __init__(self, *, capacity: int, seed: int) -> None:
        self.capacity = require_positive_int("capacity", capacity)
        self._rng = RandomStreams(seed).stream("replay")
        self._items: list[DecisionTransition] = []
        self._next = 0

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def append(self, transition: DecisionTransition) -> None:
        validate_transition(transition)
        if self._items and self._items[0].observation.schema_version != transition.observation.schema_version:
            raise ValueError("replay cannot mix encoded observation schemas")
        if len(self._items) < self.capacity:
            self._items.append(transition)
        else:
            self._items[self._next] = transition
        self._next = (self._next + 1) % self.capacity

    def sample(self, size: int) -> tuple[DecisionTransition, ...]:
        size = require_positive_int("sample size", size)
        if size > len(self._items):
            raise ValueError("not enough replay samples")
        return tuple(self._rng.sample(self._items, size))

    def state_dict(self) -> dict:
        validate_replay_schema(self._items)
        return {"schema_version": 2, "cost_model_version": COST_MODEL_VERSION,
                "capacity": self.capacity, "next_index": self._next,
                "items": [transition_record(item) for item in self._items],
                "rng_state": self._rng.getstate()}

    @classmethod
    def from_state_dict(cls, state: dict) -> "ReplayBuffer":
        if (state.get("schema_version") != 2 or type(state.get("cost_model_version")) is not int
                or state.get("cost_model_version") != COST_MODEL_VERSION):
            raise ValueError("unsupported replay cost model/schema")
        result = cls(capacity=state["capacity"], seed=0)
        items = [transition_from_record(record) for record in state["items"]]
        validate_replay_schema(items)
        index = require_non_negative_int("next_index", state["next_index"])
        if (len(items) > result.capacity or index >= result.capacity
                or (len(items) < result.capacity and index != len(items))):
            raise ValueError("invalid replay size/cursor")
        rng = Random(0)
        rng.setstate(state["rng_state"])
        result._items, result._next, result._rng = items, index, rng
        return result
