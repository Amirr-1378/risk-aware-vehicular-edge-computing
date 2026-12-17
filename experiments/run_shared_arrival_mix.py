"""Train the shared slack actor on nominal and high user arrivals at fixed updates."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from risk_aware_v2x.models.randomness import RandomStreams
from risk_aware_v2x.scenarios.generator import generate_scenario
from . import run_shared_slack_pilot as parent
from .learning_runtime import UpdateBudget, deterministic_cpu
from .provenance import source_provenance
from .run_learning_audit import model_fingerprint
from .run_own_log_snr_pilot import train_fixed_chain, verify_pairs
from .run_sv_load_evaluation import _publish, _read, _sha
from .sv_load_protocol import SVLoadEvaluation, digest

CONTROL = parent.ARMS[1]
CANDIDATE = "shared_slack_arrival_mix"
PARENT_TRAIN = "shared-slack-development-v1-20261217"
PARENT_EVAL = "shared-slack-validation-v1-20261217"
TRAIN_SHA = "30d617bd4ea2c1d93da1b92959d21d6f2ea5924851f305a18d9ac850e1099319"
SUMMARY_SHA = "273918447f20dee8f14e1991f19b6de0f9f4ca5ed51bfb35a1b467bf77e2ac31"
MIX_SEED = 20261217


def profiles_for(episodes):
    """Exactly one high-load episode at a seeded position in every block of five."""
    if type(episodes) is not int or episodes <= 0 or episodes % 5:
        raise ValueError("the mixture requires whole blocks of five")
    stream = RandomStreams(MIX_SEED).stream("shared-slack:user-arrivals:v1")
    profiles = ["nominal"] * episodes
    for start in range(0, episodes, 5):
        profiles[start + stream.randrange(5)] = "high_load"
    return tuple(profiles)


def training_trace(plan, profiles):
    """Count train-only arrivals before fitting. No policy outcomes enter the plan."""
    counts = {"nominal": 0, "high_load": 0}
    fingerprints = []
    for i, profile in enumerate(profiles):
        if profile not in counts:
            raise ValueError("unregistered training profile")
        keys = plan.base.episode_seeds("train", i)
        scene = generate_scenario(plan.base.profile(profile), seed=keys.scenario_seed)
        counts[profile] += len(scene.tasks)
        fingerprints.append(scene.fingerprint)
    return counts, digest(fingerprints)


def encoder_for(plan, arm):
    if arm not in (CONTROL, CANDIDATE):
        raise ValueError("unknown arrival arm")
    return parent.encoder_for(plan, CONTROL)


def comparison_plan(root, plan):
    archive = root / PARENT_TRAIN
    previous = _read(archive / "contract.json")
    journal = _read(archive / "training.json")
    if digest(journal) != TRAIN_SHA or journal["contract_sha256"] != digest(previous):
        raise ValueError("unverified nominal training evidence")
    current = parent.comparison_plan(root, plan)
    if digest({**current, "source": previous["source"]}) != digest(previous):
        raise ValueError("nominal experiment settings changed")
    records, seeds = journal["records"], previous["seeds"]
    episodes = len(previous["training"])
    verify_pairs(records, seeds, episodes, digest(previous), arms=parent.ARMS)
    config = plan.learner.learning.agent_configuration("qr_dqn_cvar")
    encoder = encoder_for(plan, CONTROL)
    initial = {}
    for r in records:
        if r["arm"] == CONTROL:
            seed = r["seed"]
            initial[str(seed)] = model_fingerprint(SharedDeadlineAgent(config, encoder, seed=seed))
            if (_sha(archive / f"{CONTROL}-{seed}.pt") != r["checkpoint_sha256"]
                    or initial[str(seed)] != r["initial_model_sha256"]):
                raise ValueError("control checkpoint or paired initialization mismatch")
    budgets = {(r["transitions"], r["updates"]) for r in records if r["arm"] == CONTROL}
    if len(budgets) != 1:
        raise ValueError("nominal budgets differ")
    transitions, steps = budgets.pop()
    profiles = profiles_for(episodes)
    counts, scenes = training_trace(plan, profiles)
    warmup = max(config.learning_starts, config.batch_size)
    budget = UpdateBudget(sum(counts.values()) - warmup + 1, steps)
    return {
        **current, "revision": "shared-slack-arrival-mix-v1",
        "control": CONTROL, "candidate": CANDIDATE,
        "arms": {a: previous["arms"][CONTROL] for a in (CONTROL, CANDIDATE)},
        "training_profile": "nominal_4_high_load_1", "profile_order": profiles, "mix_seed": MIX_SEED,
        "tasks_by_profile": counts, "control_transitions": transitions, "scenes_sha256": scenes,
        "control_scene_sha256": previous["scenes_sha256"], "initial_models": initial,
        "update_budget": asdict(budget), "update_rule": "floor(eligible_so_far * steps / eligible_total)",
        "guard": "nominal mean of seed CVaRs must not increase versus nominal-only projected slack",
        "stress_check": "lower high_load mean of seed CVaRs versus nominal-only projected slack",
        "training_parent_sha256": TRAIN_SHA, "reference_summary_sha256": SUMMARY_SHA,
    }


def check_records(contract, records):
    if sorted(r["seed"] for r in records) != sorted(contract["seeds"]):
        raise ValueError("incomplete or duplicated mixed training seeds")
    identity = digest(contract)
    for r in records:
        if (r["arm"] != CANDIDATE or r["contract_sha256"] != identity
                or r["episodes"] != len(contract["training"])
                or r["initial_model_sha256"] != contract["initial_models"][str(r["seed"])]
                or r["scenes_sha256"] != contract["scenes_sha256"]
                or r["transitions"] != sum(contract["tasks_by_profile"].values())
                or r["updates"] != contract["update_budget"]["steps"]):
            raise ValueError("mixed trace, weights or optimizer budget mismatch")


def train(seed, output, identity, profiles, budget):
    plan = SVLoadEvaluation()
    return train_fixed_chain(plan, encoder_for(plan, CANDIDATE), SharedDeadlineAgent, CANDIDATE,
                             seed, output, identity, len(profiles), profiles=profiles, update_budget=budget)


def run(archive_root, output, workers):
    with deterministic_cpu():
        contract = comparison_plan(archive_root, SVLoadEvaluation())
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", contract)
    print(contract["tasks_by_profile"], contract["update_budget"], flush=True)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(train, seed, output, digest(contract), contract["profile_order"],
                            UpdateBudget(**contract["update_budget"])) for seed in contract["seeds"]]
        for job in as_completed(jobs):
            record = job.result()
            _publish(output / f"{CANDIDATE}-{record['seed']}.json", record)
            records.append(record)
    check_records(contract, records)
    if source_provenance()["source_sha256"] != contract["source"]["source_sha256"]:
        raise RuntimeError("scientific sources changed during training")
    _publish(output / "training.json", {"contract_sha256": digest(contract),
                                       "records": sorted(records, key=lambda x: x["seed"])})
    print(f"Verified {len(records)} mixed training runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
