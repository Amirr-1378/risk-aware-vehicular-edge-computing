"""Resume an episode-boundary SV-load development chain, or an isolated smoke run."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from risk_aware_v2x.models.randomness import RandomStreams
from risk_aware_v2x.scenarios.generator import canonical_json, generate_scenario
from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol, EpisodeSeeds
from risk_aware_v2x.scenarios.server_load import MEAN_CONTROLS, STRESS_PROFILES, with_server_load

from .analysis import sv_load_return_calibration as calibration
from .deadline_energy_metrics import summarize_deadline_energy
from .run_learning_budget_session import _run_learning_session
from .run_own_context_session import _check_boundary, own_context_episode
from .run_resumable_development import _check_episode
from .run_sv_load_evaluation import _metrics, _rollout
from .run_sv_load_return_audit import DecisionReturnAudit
from .summarize_learning_audit import summarize_episodes
from .sv_load_protocol import BASE_PROFILES
from .sv_load_training_plan import (
    AGENT_SEEDS, ALGORITHM, ARMS, CONTEXT, EPISODES, MASTER_SEED, REVISION, SVLoadTrainingPlan, digest,
)


PROTOCOL_SHA256 = "d3ded079da578674a6b31bb49996454232e92c0ec8acfc5688e6533392c8653f"
SMOKE_EPISODES = 4
SMOKE_PROFILES = ("nominal", "sv_bursty_severe")
RUN_KIND = "resumable-sv-load-mixture-development-v1"
SMOKE_KIND = "sv-load-mixture-runtime-smoke-not-study"


@dataclass(frozen=True)
class _SessionScenes:
    base: DevelopmentProtocol
    design_sha256: str
    calibration_sha256: str
    arm: str
    mode: str
    training: tuple[tuple[EpisodeSeeds, int], ...]
    validation: tuple[tuple[EpisodeSeeds, int], ...]

    @property
    def fingerprint(self):
        return digest(asdict(self))

    @property
    def agent_seeds(self):
        return AGENT_SEEDS

    @property
    def cvar_alpha(self):
        return self.base.cvar_alpha

    def profile(self, label):
        if label in (*STRESS_PROFILES, *MEAN_CONTROLS):
            return replace(self.base.profile("nominal"), label=label)
        return self.base.profile(label)

    def episode_seeds(self, split, index):
        if split not in ("train", "validation"):
            raise ValueError("the session exposes only training and validation")
        return self.seed_pair(split, index)[0]

    def seed_pair(self, split, index):
        pairs = {"train": self.training, "validation": self.validation}[split]
        if type(index) is not int or not 0 <= index < len(pairs):
            raise ValueError("episode index is outside the session cohort")
        return pairs[index]


def _smoke_seeds(split, index):
    streams = RandomStreams(MASTER_SEED)
    scenario, channel, policy, load = (
        streams.stream(f"{REVISION}:runtime-smoke:{split}:{index}:{role}").getrandbits(63)
        for role in ("scenario", "channel", "policy", "sv-load")
    )
    return EpisodeSeeds(split, index, scenario, channel, policy), load


def _inputs(arm, mode):
    if arm not in ARMS or mode not in ("study", "smoke"):
        raise ValueError("unknown arm or execution mode")
    study = SVLoadTrainingPlan()
    if digest(study.manifest()) != PROTOCOL_SHA256:
        raise ValueError("the approved training protocol fingerprint has changed")
    evaluation = study.evaluation
    if mode == "smoke":
        training = tuple(_smoke_seeds("train", i) for i in range(SMOKE_EPISODES))
        validation = (_smoke_seeds("validation", 0),)
        profiles, interval = SMOKE_PROFILES, 2
    else:
        training = tuple(study.training_seeds(i) for i in range(EPISODES))
        validation = tuple(evaluation.case_seeds(i) for i in range(evaluation.cases_per_profile))
        profiles, interval = evaluation.profiles, evaluation.learner.checkpoint_interval_episodes
    calibration_sha = digest(Path(calibration.__file__).read_text(encoding="utf-8"))
    scenes = _SessionScenes(evaluation.base, PROTOCOL_SHA256, calibration_sha, arm, mode, training, validation)
    parent = evaluation.learner
    learning = replace(parent.learning, scenario_protocol_sha256=scenes.fingerprint,
                       training_episodes=len(training), validation_cases=len(validation),
                       validation_profiles=profiles)
    session = replace(parent, revision=f"{REVISION}:{mode}:{arm}", learning=learning,
                      checkpoint_interval_episodes=interval)

    def scene_for(profile, key):
        expected, load_seed = scenes.seed_pair(key.split, key.index)
        if key != expected:
            raise ValueError("scenario seed does not match the pinned session cohort")
        if key.split == "train":
            profile = study.training_profile(arm, key.index)
        elif profile not in profiles:
            raise ValueError("validation profile is outside the session cohort")
        base_profile = profile if profile in BASE_PROFILES else "nominal"
        scene = generate_scenario(evaluation.base.profile(base_profile), seed=key.scenario_seed)
        if profile != base_profile:
            scene = with_server_load(scene, profile, seed=load_seed, design=evaluation.load_design)
        return scene

    return session, scenes, scene_for


def _episode(scene, seeds, encoder, agent, learning, clock, *, training, return_scope):
    if training:
        return own_context_episode(scene, seeds, encoder, agent, learning, clock,
                                   training=True, return_scope=return_scope)
    import torch

    audit = DecisionReturnAudit(agent)
    was_training = agent.online.training
    agent.online.eval()
    try:
        with torch.inference_mode():
            result = _rollout(scene, encoder=encoder, channel_seed=seeds.channel_seed, agent=agent, audit=audit)
    finally:
        agent.online.train(was_training)
    actions = [{**decision, "epsilon": 0.} for decision in audit.decisions.values()]
    return {
        **json.loads(canonical_json(result)), "actions": actions, "updates": [], "transition_count": len(actions),
        "own_context_boundary": result["terminal_proof"],
        "seeds": asdict(seeds), "scenario_fingerprint": scene.fingerprint,
        "episode_id": f"{scene.specification.label}:{seeds.split}:{seeds.index}",
        "environment_seed": seeds.channel_seed, "training": False,
        "training_slots_before": clock, "training_slots_after": clock,
    }, clock


def run_chain(*, output_root, arm, agent_seed, mode, resume=False, max_additional_episodes=10):
    """Run one explicitly identified chain. Each arm and seed has its own journal."""
    plan, scenes, scene_for = _inputs(arm, mode)
    if type(agent_seed) is not int or agent_seed not in (AGENT_SEEDS if mode == "study" else (11,)):
        raise ValueError("the runtime smoke uses seed 11, and the study uses seeds 11, 29 and 47")
    directory = Path(output_root).resolve() / mode / arm / f"seed-{agent_seed}"
    result = _run_sv_session(
        directory, plan, scenes, scene_for, agent_seed=agent_seed, resume=resume,
        max_additional_episodes=max_additional_episodes,
        run_kind=RUN_KIND if mode == "study" else SMOKE_KIND, episode_runner=_episode,
    )
    return {**result, "training_arm": arm, "output_directory": str(directory),
            "study_protocol_sha256": PROTOCOL_SHA256, "mode": mode}


def _run_sv_session(directory, plan, scenes, scene_for, *, agent_seed, resume,
                    max_additional_episodes, run_kind, episode_runner):
    encoder = plan.encoder_for(CONTEXT, max_server_vehicles=scenes.profile("nominal").max_server_vehicle_slots)

    def validate(report, scene, key, *, clock, training):
        _check_episode(report, scene, key, clock=clock, training=training)
        _check_boundary(report["own_context_boundary"], encoder)
        if not training:
            calibration._check_owner_returns(report["actions"], report)

    def checkpoint_extras(completed, report):
        boundary = (report["episodes"][-1]["episode"]["own_context_boundary"] if completed
                    else {"boundary_kind": "initialization-before-any-episode",
                          "own_context_contract": encoder.representation_contract(), "client_outstanding_empty": True})
        if completed:
            _check_boundary(boundary, encoder)
        return {"own_context_boundary": boundary}

    return _run_learning_session(
        output_directory=directory, protocol=plan, scenarios=scenes, variant=CONTEXT,
        algorithm=ALGORITHM, agent_seed=agent_seed, resume=resume,
        max_additional_episodes=max_additional_episodes,
        run_kind=run_kind, protocol_key="sv_load_training_protocol",
        episode_runner=episode_runner, episode_validator=validate, checkpoint_extras=checkpoint_extras, scene_for=scene_for,
    )


def validation_summary(validation):
    """Report each of the five endpoints and separate calibration strata."""
    profiles = {}
    for profile, episodes in validation.items():
        episode_risk = summarize_episodes(episodes, alpha=.9)
        deadlines = summarize_deadline_energy(episodes)
        endpoints = {**episode_risk, "deadline_energy": deadlines}
        strata = {name: calibration.Totals()
                  for name in ("all_decisions", "first_owner_decisions", "early_fresh_decisions")}
        for episode in episodes:
            for decision in episode["actions"]:
                statistics = calibration.evaluate_decision(decision, weight=.5)
                strata["all_decisions"].add(statistics)
                if decision["first_owner_decision"]:
                    strata["first_owner_decisions"].add(statistics)
                if decision["slot"] < 30 and decision["snapshot_age_s"] <= .020 + 1e-12:
                    strata["early_fresh_decisions"].add(statistics)
        profiles[profile] = {
            "endpoints": _metrics(endpoints),
            "deadline_energy": deadlines,
            "calibration": {name: totals.summary() for name, totals in strata.items()},
        }
    return profiles


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "study"), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--agent-seed", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-additional-episodes", type=int, default=2)
    args = parser.parse_args(argv)
    result = run_chain(**vars(args))
    validation = result.pop("latest_validation")
    if validation is not None:
        result["validation_summary"] = validation_summary(validation)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
