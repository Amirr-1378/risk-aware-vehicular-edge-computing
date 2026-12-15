"""Synthetic, exogenous V2V attenuation and a matched-order control."""

import math
from dataclasses import dataclass

from ..environment import SlottedEnvironment
from ..models.mobility import MotionState
from ..models.randomness import RandomStreams
from .generator import GeneratedScenario


PROFILES = ("persistent_blockage", "shuffled_blockage")
BLOCKED_GAIN = 10 ** (-18 / 10)
P_ENTER = 1 / 30
P_LEAVE = 1 / 10
TRAJECTORY_BLOCK_SLOTS = 200


@dataclass(frozen=True)
class BlockageScenario:
    base: GeneratedScenario
    profile: str
    gain_trace: tuple[tuple[tuple[int, int], tuple[float, ...]], ...]

    def environment(self):
        scene = self.base
        return SlottedEnvironment(config=scene.configuration, users=scene.users,
            server_vehicles=scene.servers, mec=scene.mec, task_trace=scene.tasks,
            v2v_gain_trace=dict(self.gain_trace))


def _velocity(node):
    return MotionState(node.position_m, node.speed_mps, node.heading_rad).velocity_mps


def with_blockage(base, profile, *, seed):
    """Attenuate the two highest-relative-speed SV links per user in both directions."""
    if profile not in PROFILES:
        raise ValueError("unknown V2V blockage profile")
    if (base.specification.label != "nominal" or len(base.servers) != 4
            or base.configuration.slot_duration_s != .01):
        raise ValueError("blockage design requires the nominal four-SV, 10 ms scene")
    streams = RandomStreams(seed)
    traces = []
    for user in base.users:
        ranked = sorted(base.servers, key=lambda sv: (-math.dist(_velocity(user), _velocity(sv)), sv.vehicle_id))
        for server in ranked[:2]:
            link = user.vehicle_id, server.vehicle_id
            rng = streams.stream(f"blockage:{link}")
            blocked = rng.random() < P_ENTER / (P_ENTER + P_LEAVE)
            levels = []
            for _ in range(base.configuration.max_episode_slots):
                levels.append(BLOCKED_GAIN if blocked else 1.)
                if rng.random() < (P_LEAVE if blocked else P_ENTER):
                    blocked = not blocked
            if profile == "shuffled_blockage":
                shuffle = streams.stream(f"shuffle:{link}")
                for start in range(0, len(levels), TRAJECTORY_BLOCK_SLOTS):
                    stop = start + TRAJECTORY_BLOCK_SLOTS
                    window = levels[start:stop]
                    shuffle.shuffle(window)
                    levels[start:stop] = window
            traces.append((link, tuple(levels)))
    return BlockageScenario(base, profile, tuple(traces))
