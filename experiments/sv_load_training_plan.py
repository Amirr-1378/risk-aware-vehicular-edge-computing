"""Plan a paired nominal versus SV-mixture development study without rollouts."""

import argparse
import json
from dataclasses import asdict, dataclass
from functools import cached_property

from risk_aware_v2x.contracts import model_contract
from risk_aware_v2x.entities._validation import require_non_negative_int
from risk_aware_v2x.models.randomness import RandomStreams
from risk_aware_v2x.scenarios.generator import generate_scenario
from risk_aware_v2x.scenarios.protocol import EpisodeSeeds
from risk_aware_v2x.scenarios.server_load import STRESS_PROFILES, with_server_load

from .own_context_protocol import FIXED_POLICY_NAMES
from .run_sv_load_evaluation import METRICS, _input_plan
from .sv_load_protocol import SVLoadEvaluation, digest


REVISION = "sv-load-mixture-development-v1"
MASTER_SEED = 20261212
ARMS = ("nominal_only", "nominal_sv_mixture")
AGENT_SEEDS = (11, 29, 47)
EPISODES = 500
MIXTURE_BLOCK = ("nominal",) * 6 + STRESS_PROFILES
ALGORITHM = "qr_dqn_cvar"
CONTEXT = "own_issued_context"
VALIDATION_PROTOCOL_SHA256 = "d852299a8234515b6a80d8e690fdf7dabc47b4fd448432129a6c8aee13168ee8"
VALIDATION_SUMMARY_SHA256 = "048615e9ce37ca86ac295a8ac8f1d698a0da5bf6f786a3b2b69bb6a420304946"


@dataclass(frozen=True)
class SVLoadTrainingPlan:
    """Fixed episode pairing for the two training distributions."""

    @cached_property
    def evaluation(self) -> SVLoadEvaluation:
        plan, _, protocol = _input_plan()
        if digest(protocol) != VALIDATION_PROTOCOL_SHA256:
            raise ValueError("the reference validation protocol has changed")
        return plan

    @cached_property
    def mixture_profiles(self) -> tuple[str, ...]:
        streams = RandomStreams(MASTER_SEED)
        profiles = []
        for start in range(0, EPISODES, len(MIXTURE_BLOCK)):
            block = list(MIXTURE_BLOCK)
            streams.stream(f"{REVISION}:profile-order:{start}").shuffle(block)
            profiles.extend(block)
        if len(profiles) != EPISODES:
            raise ValueError("training budget must contain complete mixture blocks")
        return tuple(profiles)

    def training_seeds(self, index: int) -> tuple[EpisodeSeeds, int]:
        require_non_negative_int("training episode index", index)
        if index >= EPISODES:
            raise ValueError("episode index is outside the 500-episode study")
        streams = RandomStreams(MASTER_SEED)
        scenario, channel, policy, load = (
            streams.stream(f"{REVISION}:train:{index}:{role}").getrandbits(63)
            for role in ("scenario", "channel", "policy", "sv-load")
        )
        return EpisodeSeeds("train", index, scenario, channel, policy), load

    def training_profile(self, arm: str, index: int) -> str:
        if arm not in ARMS:
            raise ValueError("unknown training arm")
        require_non_negative_int("training episode index", index)
        if index >= EPISODES:
            raise ValueError("episode index is outside the 500-episode study")
        return self.mixture_profiles[index] if arm == ARMS[1] else "nominal"

    def training_case(self, arm: str, index: int):
        """Build a pristine scenario and seeds without resetting an environment."""
        profile = self.training_profile(arm, index)
        seeds, load_seed = self.training_seeds(index)
        scene = generate_scenario(self.evaluation.base.profile("nominal"), seed=seeds.scenario_seed)
        if profile != "nominal":
            scene = with_server_load(scene, profile, seed=load_seed, design=self.evaluation.load_design)
        return scene, seeds, load_seed

    def manifest(self) -> dict:
        validation = self.evaluation.manifest()
        learner, scenarios = self.evaluation.learner, self.evaluation.base
        if learner.learning.agent_seeds != AGENT_SEEDS or learner.budgets != (EPISODES,):
            raise ValueError("the matched comparison requires the historical seed and budget grid")
        used = set(AGENT_SEEDS)
        for split, count in zip(("train", "validation"), scenarios.split_counts[:2], strict=True):
            for index in range(count):
                old = scenarios.episode_seeds(split, index)
                used.update((old.scenario_seed, old.channel_seed, old.policy_seed))
        for old in validation["validation_seeds"]:
            used.update(old[key] for key in ("scenario_seed", "channel_seed", "policy_seed", "server_load_seed"))
        sequence = []
        for index, profile in enumerate(self.mixture_profiles):
            seeds, load_seed = self.training_seeds(index)
            new = {seeds.scenario_seed, seeds.channel_seed, seeds.policy_seed, load_seed}
            if len(new) != 4 or used & new:
                raise ValueError("seed-role collision with other training or validation inputs")
            used.update(new)
            sequence.append({**asdict(seeds), "server_load_seed": load_seed,
                             ARMS[0]: "nominal", ARMS[1]: profile})
        models = len(ARMS) * len(AGENT_SEEDS)
        cases = len(self.evaluation.profiles) * self.evaluation.cases_per_profile
        return {
            "plan_schema_version": 1, "purpose": REVISION, "planning_only": True,
            "master_seed": MASTER_SEED, "model_contract": model_contract(),
            "training_arms": ARMS, "agent_seeds": AGENT_SEEDS,
            "algorithm": ALGORITHM, "representation_variant": CONTEXT,
            "learning_protocol_sha256": learner.fingerprint,
            "agent_configuration": asdict(learner.learning.agent_configuration(ALGORITHM)),
            "epsilon_schedule": asdict(learner.learning.epsilon_schedule),
            "return_scope": learner.return_scope, "representation": learner.variant_contract(CONTEXT),
            "training_episodes_per_chain": EPISODES, "training_sequence": sequence,
            "initialization": "fresh model and empty replay, paired by agent seed",
            "updates_per_new_transition": 1, "warmup_counting": "total-transitions",
            "selection_rule": learner.selection_rule,
            "checkpoint_interval_episodes": learner.checkpoint_interval_episodes,
            "validation_protocol_sha256": VALIDATION_PROTOCOL_SHA256,
            "reference_summary_sha256": VALIDATION_SUMMARY_SHA256,
            "validation_profiles": self.evaluation.profiles,
            "validation_cases_per_profile": self.evaluation.cases_per_profile,
            "validation_seeds": validation["validation_seeds"],
            "validation_epsilon": 0.0, "fixed_references_from_archive": FIXED_POLICY_NAMES,
            "reporting_metrics": METRICS,
            "primary_metric": learner.primary_metric, "primary_profiles": STRESS_PROFILES,
            "primary_contrast": "mixed minus nominal-only; equal weight across paired seeds and stress profiles",
            "tail_guard": learner.tail_guard, "nominal_guard": "mean episode cost nonincreasing",
            "calibration_diagnostic": {
                "return_scope": "same owner, dispatch through full drain",
                "metrics": ("signed_mean_error", "mean_absolute_error", "q90_coverage", "mean_pinball"),
                "strata": ("all_decisions", "first_owner_decisions", "early_fresh_decisions"),
                "early_dispatch_stop_slot_exclusive": 30, "fresh_snapshot_threshold_s": .020,
            },
            "model_chains": models, "planned_training_rollouts": models * EPISODES,
            "planned_learned_validation_rollouts": models * cases,
            "planned_fixed_validation_rollouts": 0,
            "planned_total_rollouts": models * (EPISODES + cases),
            "planning_rollouts_executed": 0, "training_started": False,
            "main_training_started": False, "test_split_accessed": False,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", required=True, help="print the immutable study manifest")
    parser.parse_args(argv)
    manifest = SVLoadTrainingPlan().manifest()
    print(json.dumps({"protocol_sha256": digest(manifest), **manifest}, indent=2))


if __name__ == "__main__":
    main()
