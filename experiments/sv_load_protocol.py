"""Frozen validation-only design for the 12 existing own-context models."""

import hashlib
from dataclasses import asdict, dataclass
from functools import cached_property

from risk_aware_v2x.entities._validation import require_non_negative_int
from risk_aware_v2x.models.randomness import RandomStreams
from risk_aware_v2x.scenarios.generator import canonical_json, generate_scenario
from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol, EpisodeSeeds
from risk_aware_v2x.scenarios.server_load import MEAN_CONTROLS, STRESS_PROFILES, ServerLoadDesign, with_server_load
from .own_context_protocol import DEFAULT_BUDGET_SCENARIO_PROTOCOL, DEFAULT_OWN_CONTEXT_PROTOCOL, OwnContextProtocol

BASE_PROFILES = ("nominal", "high_load", "fast_servers", "harsh_channel")
PRODUCER_SOURCE_SHA256 = "4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd"
SCENARIO_SHA256 = "0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22"
LEARNER_PROTOCOL_SHA256 = "e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e"


def digest(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SVLoadEvaluation:
    revision: str = "sv-load-frozen-development-v1"
    master_seed: int = 20261210
    cases_per_profile: int = 40
    arrival_windows_slots: tuple[int, ...] = (0, 30, 80, 200)
    profiles: tuple[str, ...] = (*BASE_PROFILES, *STRESS_PROFILES, *MEAN_CONTROLS)
    static_comparisons: tuple[tuple[str, str], ...] = (
        (STRESS_PROFILES[0], MEAN_CONTROLS[0]), (STRESS_PROFILES[1], MEAN_CONTROLS[1]),
        (STRESS_PROFILES[2], "nominal"), (STRESS_PROFILES[3], "nominal"),
    )
    load_design: ServerLoadDesign = ServerLoadDesign()

    @cached_property
    def base(self) -> DevelopmentProtocol:
        plan = DevelopmentProtocol.load(DEFAULT_BUDGET_SCENARIO_PROTOCOL)
        if plan.fingerprint != SCENARIO_SHA256:
            raise ValueError("legacy scenario protocol differs from the frozen design")
        return plan

    @cached_property
    def learner(self) -> OwnContextProtocol:
        plan = OwnContextProtocol.load(DEFAULT_OWN_CONTEXT_PROTOCOL)
        if plan.fingerprint != LEARNER_PROTOCOL_SHA256:
            raise ValueError("checkpoint protocol differs from the frozen design")
        return plan

    def case_seeds(self, index: int) -> tuple[EpisodeSeeds, int]:
        require_non_negative_int("validation index", index)
        if index >= self.cases_per_profile:
            raise ValueError("outside the 40-case validation cohort")
        streams = RandomStreams(self.master_seed)
        scenario, channel, policy, load = (
            streams.stream(f"{self.revision}:validation:{index}:{role}").getrandbits(63)
            for role in ("scenario", "channel", "policy", "sv-load")
        )
        return EpisodeSeeds("validation", index, scenario, channel, policy), load

    def case(self, profile: str, index: int):
        if profile not in self.profiles:
            raise ValueError("profile outside the frozen validation plan")
        seeds, load_seed = self.case_seeds(index)
        base_profile = profile if profile in BASE_PROFILES else "nominal"
        scene = generate_scenario(self.base.profile(base_profile), seed=seeds.scenario_seed)
        return (scene if profile in BASE_PROFILES else
                with_server_load(scene, profile, seed=load_seed, design=self.load_design)), seeds, load_seed

    def manifest(self) -> dict:
        old = [self.base.episode_seeds(split, i) for split, count in zip(
            ("train", "validation"), self.base.split_counts[:2], strict=True) for i in range(count)]
        used = set(self.base.agent_seeds)
        used.update(value for entry in old for value in (entry.scenario_seed, entry.channel_seed, entry.policy_seed))
        seeds = []
        for index in range(self.cases_per_profile):
            entry, load_seed = self.case_seeds(index)
            new = {entry.scenario_seed, entry.channel_seed, entry.policy_seed, load_seed}
            if len(new) != 4 or new & used:
                raise ValueError("validation seed collision")
            used.update(new)
            seeds.append({**asdict(entry), "server_load_seed": load_seed})
        models = len(self.learner.variants) * len(self.learner.learning.algorithms) * len(self.learner.learning.agent_seeds)
        cases = len(self.profiles) * self.cases_per_profile
        return {**asdict(self), "scenario_protocol_sha256": self.base.fingerprint,
                "producer_learner_protocol_sha256": self.learner.fingerprint,
                "producer_source_sha256": PRODUCER_SOURCE_SHA256,
                "agent_seeds": self.learner.learning.agent_seeds, "validation_seeds": seeds,
                "checkpoint_budget_episodes": self.learner.learning.training_episodes,
                "primary_profile": self.learner.primary_profile, "primary_algorithm": self.learner.primary_algorithm,
                "primary_metric": self.learner.primary_metric, "tail_guard": self.learner.tail_guard,
                "epsilon": 0.0, "training_episodes": 0, "test_split_accessed": False,
                "learned_episode_executions": models * cases, "fixed_episode_executions": 5 * cases}
