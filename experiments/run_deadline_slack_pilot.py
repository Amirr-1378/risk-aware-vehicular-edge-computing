"""Paired development screen of one cached deadline-slack observation feature."""

import argparse
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

from risk_aware_v2x.agents.own_context import DeadlineSlackObservationEncoder
from risk_aware_v2x.scenarios.server_load import STRESS_PROFILES

from .deadline_energy_metrics import summarize_deadline_energy
from .own_context_protocol import OwnContextProtocol
from .run_sv_load_evaluation import _metrics
from .run_sv_load_training_session import PROTOCOL_SHA256, _episode, _inputs, _run_sv_session
from .summarize_learning_audit import summarize_episodes
from .sv_load_training_plan import CONTEXT, digest


ARMS = ("zero_slack_control", "projected_slack")
PROFILES = ("nominal", *STRESS_PROFILES)
SEED = 11
PILOT_EPISODES = 100
INFERENCE_RISK_WEIGHT = .25
REVISION = "sv-load-deadline-slack-pilot-v1"


@dataclass(frozen=True, slots=True)
class _DeadlineProtocol(OwnContextProtocol):
    feature_enabled: bool = False
    inference_risk_weight: float = INFERENCE_RISK_WEIGHT

    def encoder_for(self, variant, *, max_server_vehicles):
        if variant != CONTEXT:
            raise ValueError("the deadline-slack pilot retains own-issued context")
        return DeadlineSlackObservationEncoder(
            max_server_vehicles=max_server_vehicles, scales=self.learning.feature_scales, enabled=self.feature_enabled,
        )


def session_inputs(arm, mode):
    if arm not in ARMS or mode not in ("smoke", "pilot"):
        raise ValueError("unknown deadline-slack arm or mode")
    base, scenes, scene_for = _inputs("nominal_sv_mixture", "smoke" if mode == "smoke" else "study")
    training = scenes.training if mode == "smoke" else scenes.training[:PILOT_EPISODES]
    scenes = replace(scenes, training=training, mode=f"{REVISION}:{mode}")
    learning = replace(base.learning, scenario_protocol_sha256=scenes.fingerprint,
                       training_episodes=len(training),
                       validation_profiles=base.learning.validation_profiles if mode == "smoke" else PROFILES)
    inherited = {item.name: getattr(base, item.name) for item in fields(base)}
    inherited.update(revision=f"{REVISION}:{mode}:{arm}", learning=learning)
    return _DeadlineProtocol(**inherited, feature_enabled=arm == ARMS[1]), scenes, scene_for


def _deadline_episode(scene, seeds, encoder, agent, learning, clock, *, training, return_scope):
    original_config = agent.config
    if not training:
        agent.config = replace(original_config, risk_weight=INFERENCE_RISK_WEIGHT)
    try:
        return _episode(scene, seeds, encoder, agent, learning, clock, training=training, return_scope=return_scope)
    finally:
        agent.config = original_config


def planning_manifest():
    plans = {arm: session_inputs(arm, "pilot")[0].fingerprint for arm in ARMS}
    study = {
        "purpose": REVISION, "parent_protocol_sha256": PROTOCOL_SHA256, "planning_only": True,
        "arm_protocols": plans, "agent_seeds": [SEED], "model_chains": len(ARMS),
        "training_episodes_per_chain": PILOT_EPISODES, "validation_profiles": PROFILES,
        "validation_cases_per_profile": 40, "validation_risk_weight": INFERENCE_RISK_WEIGHT,
        "planned_learned_validation_rollouts": 400, "planned_total_rollouts": 600,
        "training_started": False, "test_split_accessed": False,
    }
    return {"protocol_sha256": digest(study), **study}


def run_chain(*, output_root, arm, mode, resume=False, max_additional_episodes=10):
    plan, scenes, scene_for = session_inputs(arm, mode)
    directory = Path(output_root).resolve() / mode / arm / f"seed-{SEED}"
    result = _run_sv_session(directory, plan, scenes, scene_for, agent_seed=SEED, resume=resume,
                             max_additional_episodes=max_additional_episodes,
                             run_kind=f"{REVISION}:{mode}", episode_runner=_deadline_episode)
    return {**result, "training_arm": arm, "mode": mode, "output_directory": str(directory),
            "inference_risk_weight": INFERENCE_RISK_WEIGHT}


def endpoint_summary(validation):
    return {profile: _metrics({**summarize_episodes(episodes, alpha=.9),
                               "deadline_energy": summarize_deadline_energy(episodes)})
            for profile, episodes in validation.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--mode", choices=("smoke", "pilot"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-additional-episodes", type=int, default=10)
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(planning_manifest(), indent=2))
        return
    if args.mode is None or args.arm is None or args.output_root is None:
        parser.error("--mode, --arm and --output-root are required to run a chain")
    result = run_chain(output_root=args.output_root, arm=args.arm, mode=args.mode,
                       resume=args.resume, max_additional_episodes=args.max_additional_episodes)
    if (validation := result.pop("latest_validation")) is not None:
        result["validation_summary"] = endpoint_summary(validation)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
