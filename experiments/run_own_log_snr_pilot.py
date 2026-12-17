"""Train the two paired, final-only own-history QR-CVaR development arms."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import product
from pathlib import Path

from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.agents.neural import NeuralCostAgent, encoder_signature
from risk_aware_v2x.agents.own_context import OwnLogSNRObservationEncoder
from risk_aware_v2x.contracts import model_contract
from risk_aware_v2x.scenarios.generator import generate_scenario

from .learning_runtime import deterministic_cpu, run_episode
from .provenance import source_provenance
from .run_learning_audit import model_fingerprint
from .run_objective_selector_pilot import _read_archive
from .run_sv_load_evaluation import FIXED_POLICY_NAMES, _publish, _sha
from .runtime_preflight import runtime_identity
from .sv_load_protocol import SVLoadEvaluation, digest

ARMS = ("own_linear", "own_log_snr")
LOWEST = "greedy_lowest_compute_load"
REVISION = "own-log-snr-development-v1"
RISK = .25


def encoder_for(plan, arm):
    slots = plan.base.profile("nominal").max_server_vehicle_slots
    if arm == ARMS[0]:
        return plan.learner.encoder_for("own_issued_context", max_server_vehicles=slots)
    if arm == ARMS[1]:
        return OwnLogSNRObservationEncoder(max_server_vehicles=slots, scales=plan.learner.learning.feature_scales)
    raise ValueError("unknown representation")


def protocol(plan, screens):
    learning = plan.learner.learning
    training = [asdict(plan.base.episode_seeds("train", i)) for i in range(learning.training_episodes)]
    return {
        "revision": REVISION, "model_contract": model_contract(), "learner_sha256": plan.learner.fingerprint,
        "arms": {a: encoder_signature(encoder_for(plan, a)) for a in ARMS},
        "training_profile": "nominal", "training": training, "seeds": learning.agent_seeds,
        "agent": asdict(learning.agent_configuration("qr_dqn_cvar")), "inference_risk_weight": RISK,
        "selection_rule": "fixed-final-budget-no-validation-selection",
        "primary_profile": "nominal", "primary_metric": "mean_episode_total_cost",
        "guard": "nominal mean of seed CVaRs must not increase versus own_linear",
        "validation_profiles": plan.profiles, "cases_per_profile": plan.cases_per_profile,
        "validation_seeds": plan.manifest()["validation_seeds"], "screen_sha256": digest(screens),
        "additional_screen_ids": [c["episode_id"] for c in screens],
        "references": [LOWEST, *FIXED_POLICY_NAMES], "lowest_load": "(queued + task cycles) / cached CPU Hz",
        "main_training_started": False, "test_split_accessed": False,
    }


def _train(arm, seed, output, identity, episodes):
    plan = SVLoadEvaluation()
    return train_fixed_chain(plan, encoder_for(plan, arm), NeuralCostAgent, arm, seed, output, identity, episodes)


def train_fixed_chain(plan, encoder, agent_type, arm, seed, output, identity, episodes,
                      *, profiles=None, update_budget=None):
    """Run a predeclared profile sequence, defaulting to nominal training."""
    learning = plan.learner.learning
    if profiles is None:
        profiles = ("nominal",) * episodes
    if len(profiles) != episodes:
        raise ValueError("one training profile is required per episode")
    with deterministic_cpu():
        agent = agent_type(learning.agent_configuration("qr_dqn_cvar"), encoder, seed=seed)
        initial = model_fingerprint(agent)
        clock, scenes = 0, []
        for i in range(episodes):
            keys = plan.base.episode_seeds("train", i)
            scene = generate_scenario(plan.base.profile(profiles[i]), seed=keys.scenario_seed)
            scenes.append(scene.fingerprint)
            adapter = OwnIssuedDecisionAdapter(scene.environment(), encoder, gamma_per_slot=agent.config.gamma_per_slot)
            row, clock = run_episode(adapter, agent, environment_seed=keys.channel_seed, training=True,
                                     schedule=learning.epsilon_schedule, training_slots=clock,
                                     update_budget=update_budget)
            adapter.episode_boundary_metadata()
            if row["transition_count"] != len(scene.tasks) or row["metrics"]["completed_tasks"] != len(scene.tasks):
                raise RuntimeError("incomplete training episode or missing transitions")
            if not math.isclose(math.fsum(adapter.accounting.total_cost.values()), row["metrics"]["total_cost"],
                                rel_tol=1e-12, abs_tol=1e-12):
                raise RuntimeError("cost conservation failed")
            if (i + 1) % 100 == 0:
                print(f"{arm} seed {seed} completed {i + 1}/{episodes}", flush=True)
        if update_budget is not None and agent.gradient_updates != update_budget.steps:
            raise RuntimeError("incomplete optimizer budget")
        record = {"arm": arm, "seed": seed, "contract_sha256": identity, "episodes": len(scenes),
                  "scenes_sha256": digest(scenes), "initial_model_sha256": initial,
                  "final_model_sha256": model_fingerprint(agent), "training_slots": clock,
                  "transitions": agent.seen_transitions, "updates": agent.gradient_updates}
        checkpoint = output / f"{arm}-{seed}.pt"
        agent.save_checkpoint(checkpoint, run_metadata=record)
        return {**record, "checkpoint_sha256": _sha(checkpoint)}


def verify_pairs(records, seeds, episodes, identity, *, arms=ARMS):
    expected = set(product(arms, seeds))
    if len(records) != len(expected) or {(r["arm"], r["seed"]) for r in records} != expected:
        raise ValueError("incomplete or duplicated paired run")
    if any(r["episodes"] != episodes or r["contract_sha256"] != identity for r in records):
        raise ValueError("wrong fixed budget or contract")
    if len({r["scenes_sha256"] for r in records}) != 1:
        raise ValueError("training scenarios differ")
    for seed in seeds:
        if len({r["initial_model_sha256"] for r in records if r["seed"] == seed}) != 1:
            raise ValueError("unpaired initialization")


def run(output, archive_root, workers):
    plan = SVLoadEvaluation()
    with deterministic_cpu():
        contract = {**protocol(plan, _read_archive(archive_root)), "source": source_provenance(),
                    "runtime": runtime_identity()}
    run_pairs(contract, output, workers, arms=ARMS, train=_train)


def run_pairs(contract, output, workers, *, arms, train):
    """Persist all matched final checkpoints under a fresh scientific contract."""
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", contract)
    identity = digest(contract)
    episodes, seeds = len(contract["training"]), contract["seeds"]
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(train, arm, seed, output, identity, episodes) for seed, arm in product(seeds, arms)]
        for job in as_completed(jobs):
            record = job.result()
            _publish(output / f"{record['arm']}-{record['seed']}.json", record)
            records.append(record)
    verify_pairs(records, seeds, episodes, identity, arms=arms)
    if "scenes_sha256" in contract and records[0]["scenes_sha256"] != contract["scenes_sha256"]:
        raise ValueError("training trace differs from the reference")
    if source_provenance()["source_sha256"] != contract["source"]["source_sha256"]:
        raise RuntimeError("scientific sources changed during training")
    _publish(output / "training.json", {"contract_sha256": identity,
                                       "records": sorted(records, key=lambda x: (x["seed"], x["arm"]))})
    print(f"Verified {len(records)} chains at {episodes} episodes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.output, args.archive_root, args.workers)
