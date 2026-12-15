"""Common burst schedule and a uniform timing control with identical tasks."""

from dataclasses import replace

from ..models.randomness import RandomStreams
from .generator import GeneratedScenario, generate_scenario
from .specification import ScenarioSpec


PROFILES = ("synchronized_arrivals", "uniform_matched_arrivals")
CYCLE_SLOTS = 100
BUSY_SLOTS = 25
BUSY_RATE_HZ = 9.
QUIET_RATE_HZ = 1.


def paired_arrival_scenarios(spec: ScenarioSpec, *, scene_seed: int, timing_seed: int
                             ) -> tuple[GeneratedScenario, GeneratedScenario, int]:
    """Draw burst tasks, then reschedule each owner's same tasks uniformly."""
    if (spec.label != "nominal" or spec.slot_duration_s != .01
            or spec.arrival_horizon_slots % CYCLE_SLOTS
            or spec.arrival_rate_per_user_hz != 3.):
        raise ValueError("burst design requires the nominal 10 ms scene and complete cycles")
    streams = RandomStreams(timing_seed)
    phase = streams.stream("synchronized-arrival-phase").randrange(CYCLE_SLOTS)
    rates = tuple(BUSY_RATE_HZ if (slot - phase) % CYCLE_SLOTS < BUSY_SLOTS else QUIET_RATE_HZ
                  for slot in range(spec.arrival_horizon_slots))
    burst = generate_scenario(spec, seed=scene_seed, arrival_rates_hz=rates)
    control_tasks = []
    for user in burst.users:
        uid = user.vehicle_id
        own_tasks = [task for task in burst.tasks if task.owner_vehicle_id == uid]
        slots = sorted(streams.stream(f"uniform-control-arrivals:{uid}").sample(
            range(spec.arrival_horizon_slots), len(own_tasks)))
        control_tasks.extend(replace(task, arrival_slot=slot) for task, slot in zip(own_tasks, slots, strict=True))
    control_tasks.sort(key=lambda task: (task.arrival_slot, task.task_id))
    control = replace(burst, specification=replace(spec, label=PROFILES[1]), tasks=tuple(control_tasks))
    return replace(burst, specification=replace(spec, label=PROFILES[0])), control, phase
