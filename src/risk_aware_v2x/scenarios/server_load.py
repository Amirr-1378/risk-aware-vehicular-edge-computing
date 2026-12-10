"""Exogenous CPU demand traces for paired synthetic SV load scenarios."""

from dataclasses import dataclass, replace

from ..models.randomness import RandomStreams
from .generator import GeneratedScenario

STRESS_PROFILES = ("sv_bursty_moderate", "sv_bursty_severe",
                   "sv_busy_start_moderate", "sv_busy_start_severe")
MEAN_CONTROLS = ("sv_constant_matched_moderate", "sv_constant_matched_severe")


@dataclass(frozen=True, slots=True)
class ServerLoadDesign:
    """Fractions of nominal SV CPU and durations measured in slots."""

    slot_duration_s: float = .01
    low_to_high: float = 1 / 60
    high_to_low: float = 1 / 20
    burst_increments: tuple[float, float] = (.30, .55)
    busy_start_ranges: tuple[tuple[float, float], ...] = ((.60, .70), (.75, .85))
    busy_server_count: int = 2
    busy_hold_slots: tuple[int, int] = (30, 60)
    busy_recovery_slots: int = 20
    max_self_load: float = .85

    @property
    def burst_probability(self) -> float:
        return self.low_to_high / (self.low_to_high + self.high_to_low)


def burst_states(slots, rng, design: ServerLoadDesign) -> tuple[bool, ...]:
    """Start at stationarity, then draw one transition per slot boundary."""
    high = rng.random() < design.burst_probability
    states = []
    for slot in range(slots):
        if slot:
            probability = design.high_to_low if high else design.low_to_high
            if rng.random() < probability:
                high = not high
        states.append(high)
    return tuple(states)


def busy_start_levels(base, initial, hold, recovery, slots) -> tuple[float, ...]:
    """Hold L(0) for slots 0..hold-1, and reach base at hold+recovery."""
    return tuple(
        base + (initial - base) * max(0., 1. - max(0, slot - hold) / recovery)
        if slot >= hold else initial
        for slot in range(slots)
    )


def with_server_load(scene: GeneratedScenario, profile: str, *, seed: int,
                     design: ServerLoadDesign = ServerLoadDesign()) -> GeneratedScenario:
    """Overlay only SV self-workload on a pristine nominal scenario."""
    if profile not in (*STRESS_PROFILES, *MEAN_CONTROLS):
        raise ValueError("unknown SV-load profile")
    if (scene.specification.label != "nominal" or scene.server_load_trace
            or scene.configuration.slot_duration_s != design.slot_duration_s
            or len(scene.servers) != 4):
        raise ValueError("SV-load profiles require the original nominal slot and fleet specification")
    severe = int(profile.endswith("_severe"))
    slots = scene.configuration.max_episode_slots
    streams = RandomStreams(seed)
    ids = sorted(server.vehicle_id for server in scene.servers)
    busy_ids = set(streams.stream("busy-start-members").sample(ids, design.busy_server_count))
    trace = []
    for server in sorted(scene.servers, key=lambda sv: sv.vehicle_id):
        sid = server.vehicle_id
        base = server.self_workload_cpu_hz / server.cpu_capacity_hz
        increment = design.burst_increments[severe]
        if profile in MEAN_CONTROLS:
            levels = (base + design.burst_probability * increment,) * slots
        elif profile.startswith("sv_bursty_"):
            states = burst_states(slots, streams.stream(f"burst:{sid}"), design)
            levels = tuple(min(design.max_self_load, base + increment) if high else base
                           for high in states)
        elif sid in busy_ids:
            initial = streams.stream(f"busy-start-level:{sid}").uniform(*design.busy_start_ranges[severe])
            hold = streams.stream(f"busy-start-duration:{sid}").randint(*design.busy_hold_slots)
            levels = busy_start_levels(base, initial, hold, design.busy_recovery_slots, slots)
        else:
            levels = (base,) * slots
        trace.append((sid, levels))
    return replace(scene, specification=replace(scene.specification, label=profile),
                   server_load_trace=tuple(trace))
