"""Paired workload-cost training and isotonic QR-CVaR inference on two archived screens."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from statistics import mean

import torch

from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.agents.neural import NeuralCostAgent
from risk_aware_v2x.models.randomness import RandomStreams
from risk_aware_v2x.risk.statistics import episode_cost_summary
from risk_aware_v2x.scenarios.generator import generate_scenario

from . import run_bursty_arrival_pilot as bursty
from . import run_v2v_blockage_pilot as blockage
from .comparison_policies import comparison_policies
from .learning_runtime import deterministic_cpu, run_episode
from .objective_selector_variants import (
    IsotonicRiskPolicy, WorkloadCostAdapter, WorkloadGreedy, rollout_workload_cost, workload_total_cost,
)
from .provenance import source_provenance
from .run_learning_audit import model_fingerprint
from .run_sv_load_evaluation import GREEDY, _publish, _read, _rollout, _sha
from .runtime_preflight import runtime_identity
from .sv_load_protocol import SVLoadEvaluation, digest


REVISION = "workload-objective-isotonic-selector-development-v1"
MASTER_SEED = 20261216
TRAINING_EPISODES = 200
SEEDS = (11, 29, 47)
OBJECTIVES = ("fixed_mec_charge", "workload_mec_charge")
SELECTORS = ("sorted", "isotonic")
INFERENCE_RISK_WEIGHT = .25
WORKLOAD_GREEDY = "minimum_estimated_workload_cost"
ARCHIVES = (
    (blockage, "v2v-blockage-pilot-v1-20261215", "675da847cdf9a5a65abc6e1e830956a41c24183015f7cc59c508abc56ca346ae"),
    (bursty, "bursty-arrival-pilot-v1-20261215", "53e2fdca2ad747c004106c84dc3f1b90310488e508421e89d5d0ff8c8b77cc95"),
)


def _training_keys():
    streams = RandomStreams(MASTER_SEED)
    return [tuple(streams.stream(f"{REVISION}:train:{index}:{role}").getrandbits(63)
                  for role in ("scene", "channel")) for index in range(TRAINING_EPISODES)]


def _read_archive(root):
    cases = []
    for module, name, contract_sha in ARCHIVES:
        archive = root / name
        if digest(_read(archive / "contract.json")) != contract_sha:
            raise ValueError(f"unexpected historical contract for {name}")
        for profile, index in product(module.PROFILES, range(blockage.CASES_PER_PROFILE)):
            record = _read(archive / "cases" / f"{profile}-{index:02}.json")
            fields = record["result"]
            if (digest(fields) != record["sha256"] or fields["contract_sha256"] != contract_sha
                    or (fields["profile"], fields["index"]) != (profile, index)):
                raise ValueError(f"historical case failed verification for {profile}/{index}")
            cases.append(fields)
    return cases


def _case_inputs(case, plan):
    module = blockage if case["profile"] in blockage.PROFILES else bursty
    scene, base, inputs = module._case_inputs((case["profile"], case["index"]), plan)
    if any(case[key] != value for key, value in inputs.items()):
        raise RuntimeError(f"case failed reproduction for {case['episode_id']}")
    return scene, base


def _compact_rollout(result, reference_cpu_cycles, mec_weight):
    return {**blockage._read_metrics(result), "workload_total_cost": rollout_workload_cost(
        result, reference_cpu_cycles=reference_cpu_cycles, mec_weight=mec_weight,
    )}


def _train_and_evaluate(objective, seed, cases, destination, reference_cpu_cycles):
    plan = SVLoadEvaluation()
    spec, learning = plan.base.profile("nominal"), plan.learner.learning
    encoder = plan.learner.encoder_for("own_issued_context", max_server_vehicles=spec.max_server_vehicle_slots)
    config = learning.agent_configuration("qr_dqn_cvar")
    tracked = []
    with deterministic_cpu():
        agent = NeuralCostAgent(config, encoder, seed=seed)
        initial = model_fingerprint(agent)
        clock = 0
        for scene_seed, channel_seed in _training_keys():
            scene = generate_scenario(spec, seed=scene_seed)
            environment = scene.environment()
            if objective == OBJECTIVES[1]:
                adapter = WorkloadCostAdapter(environment, encoder, reference_cpu_cycles=reference_cpu_cycles,
                                              gamma_per_slot=config.gamma_per_slot)
            else:
                adapter = OwnIssuedDecisionAdapter(environment, encoder, gamma_per_slot=config.gamma_per_slot)
            report, clock = run_episode(adapter, agent, environment_seed=channel_seed, training=True,
                                        schedule=learning.epsilon_schedule, training_slots=clock)
            adapter.episode_boundary_metadata()
            legacy = report["metrics"]["total_cost"]
            expected = (workload_total_cost(legacy, (task.required_cpu_cycles for task in environment.tasks.values()
                                                    if environment.ledgers[task.task_id].mec_charged),
                                            reference_cpu_cycles=reference_cpu_cycles,
                                            mec_weight=scene.configuration.mec_weight)
                        if objective == OBJECTIVES[1] else legacy)
            if not math.isclose(math.fsum(adapter.accounting.total_cost.values()), expected, abs_tol=1e-12):
                raise RuntimeError("replay cost failed terminal reconciliation")
            tracked.append({"scene_sha256": scene.fingerprint, "v2_cost": legacy, "learning_cost": expected})
        final = model_fingerprint(agent)
        checkpoint = destination / f"{objective}-seed-{seed}.pt"
        agent.save_checkpoint(checkpoint, run_metadata={"run_kind": REVISION, "training_objective": objective,
            "reference_cpu_cycles": reference_cpu_cycles, "final_training_episodes": len(tracked),
            "source_sha256": source_provenance()["source_sha256"], "train_keys_sha256": digest(_training_keys()),
            "train_scenes_sha256": digest([record["scene_sha256"] for record in tracked])})
        counters = (agent.seen_transitions, agent.gradient_updates, len(agent.replay))
        agent.config = replace(agent.config, risk_weight=INFERENCE_RISK_WEIGHT)
        agent.online.eval()
        results = []
        with torch.inference_mode():
            for case in cases:
                scene, base = _case_inputs(case, plan)
                channel_seed = case["seeds"]["channel"]
                projection = IsotonicRiskPolicy(agent)
                scores = {selector: _compact_rollout(
                    _rollout(scene, encoder=encoder, channel_seed=channel_seed, agent=actor),
                    reference_cpu_cycles, base.configuration.mec_weight,
                ) for selector, actor in zip(SELECTORS, (agent, projection), strict=True)}
                results.append({"episode_id": case["episode_id"], "scores": scores,
                                "projection_decisions": projection.decisions,
                                "crossing_decisions": projection.crossing_decisions,
                                "projection_switches": projection.changed_actions})
        if (counters != (agent.seen_transitions, agent.gradient_updates, len(agent.replay))
                or model_fingerprint(agent) != final):
            raise RuntimeError("validation changed the learner")
    return {"objective": objective, "seed": seed, "checkpoint": checkpoint.name, "checkpoint_sha256": _sha(checkpoint),
            "initial_model_sha256": initial, "final_model_sha256": final, "training": tracked,
            "seen_transitions": counters[0], "gradient_updates": counters[1], "cases": results}


def _greedy_pair(case, reference_cpu_cycles):
    plan = SVLoadEvaluation()
    scene, base = _case_inputs(case, plan)
    encoder = plan.learner.encoder_for("own_issued_context", max_server_vehicles=base.configuration.max_server_vehicles)
    seeds = case["seeds"]
    policies, _ = comparison_policies(base.configuration, base.users, base.servers, seed=seeds["policy"])
    greedy = policies[GREEDY]
    workload_greedy = WorkloadGreedy(greedy.parameters, reference_cpu_cycles=reference_cpu_cycles)
    results = {name: _compact_rollout(_rollout(scene, encoder=encoder, channel_seed=seeds["channel"], fixed_policy=policy),
                                     reference_cpu_cycles, base.configuration.mec_weight)
               for name, policy in ((GREEDY, greedy), (WORKLOAD_GREEDY, workload_greedy))}
    replayed = {key: results[GREEDY][key] for key in case["policies"][GREEDY]}
    if replayed != case["policies"][GREEDY]:
        raise RuntimeError("original greedy trajectory did not reproduce")
    return case["episode_id"], results


def _summaries(cases):
    rows = blockage._summarize(cases)
    for profile, policies in rows.items():
        cohort = [case for case in cases if case["profile"] == profile]
        for policy, metrics in policies.items():
            if "workload_total_cost" in cohort[0]["policies"][policy]:
                distribution = [case["policies"][policy]["workload_total_cost"] for case in cohort]
                stats = episode_cost_summary(distribution, alpha=.9)
                metrics["mean_workload_cost"] = stats["mean_episode_total_cost"]
                metrics["cvar_workload_cost"] = stats["cvar_episode_total_cost"]
    return rows


def run(archive_root, output, workers):
    cases = _read_archive(archive_root)
    plan = SVLoadEvaluation()
    spec = plan.base.profile("nominal")
    reference = (sum(spec.input_size_bits) / 2) * (sum(spec.cpu_cycles_per_bit) / 2)
    contract = {"revision": REVISION, "reference_cpu_cycles": reference, "training_objectives": OBJECTIVES,
                "inference_selectors": SELECTORS, "agent_seeds": SEEDS, "training_keys": _training_keys(),
                "training_profile": "nominal", "agent": asdict(plan.learner.learning.agent_configuration("qr_dqn_cvar")),
                "inference_risk_weight": INFERENCE_RISK_WEIGHT, "learner_protocol_sha256": plan.learner.fingerprint,
                "validation_cases_sha256": digest(cases), "validation_case_ids": [case["episode_id"] for case in cases],
                "promotion_rule": "v2 mean cost must improve and v2 CVaR and MEC CPU workload must not rise in either stress profile",
                "source": source_provenance(), "runtime": runtime_identity(), "test_split_accessed": False}
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", contract)
    chains, greedy = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        chain_jobs = {pool.submit(_train_and_evaluate, objective, seed, cases, output, reference)
                      for objective, seed in product(OBJECTIVES, SEEDS)}
        greedy_jobs = {pool.submit(_greedy_pair, case, reference) for case in cases}
        for job in as_completed(chain_jobs | greedy_jobs):
            if job in chain_jobs:
                chain = job.result()
                _publish(output / f"{chain['objective']}-seed-{chain['seed']}.json", chain)
                chains.append(chain)
                print(f"Completed {chain['objective']} seed {chain['seed']} ({len(chains)}/6 chains)", flush=True)
            else:
                episode_id, results = job.result()
                greedy[episode_id] = results
    for seed in SEEDS:
        pair = [chain for chain in chains if chain["seed"] == seed]
        if (pair[0]["initial_model_sha256"] != pair[1]["initial_model_sha256"]
                or [row["scene_sha256"] for row in pair[0]["training"]] !=
                   [row["scene_sha256"] for row in pair[1]["training"]]):
            raise RuntimeError("paired initialization or training trace differed")
    for case in cases:
        case["policies"].update(greedy[case["episode_id"]])
    for chain in chains:
        for case, results in zip(cases, chain["cases"], strict=True):
            if results["episode_id"] != case["episode_id"]:
                raise RuntimeError("case order differs between paired model evaluations")
            for selector, scores in results["scores"].items():
                case["policies"][f"{chain['objective']}/{selector}/seed-{chain['seed']}"] = scores
    rows = _summaries(cases)
    arms = [f"{objective}/{selector}" for objective, selector in product(OBJECTIVES, SELECTORS)]
    means = {profile: {arm: blockage._mean_group(policies, f"{arm}/") for arm in arms}
             for profile, policies in rows.items()}
    macro = {name: {metric: mean(values[name][metric] for values in means.values())
                    for metric in next(iter(means.values()))[name]} for name in arms}
    dominance = {profile: {arm: {ref: blockage.dominates(means[profile][arm], row)
                                for ref, row in policies.items() if "/" not in ref}
                           for arm in arms} for profile, policies in rows.items()}
    if source_provenance()["source_sha256"] != contract["source"]["source_sha256"]:
        raise RuntimeError("source changed during the pilot")
    _publish(output / "paired_cases.json", cases)
    result = {"status": "complete", "contract_sha256": digest(contract), "case_count": len(cases),
              "training_episodes": sum(len(chain["training"]) for chain in chains),
              "new_validation_rollouts": (2 * len(chains) + 2) * len(cases),
              "projection": {key: sum(case[key] for chain in chains for case in chain["cases"]) for key in
                             ("projection_decisions", "crossing_decisions", "projection_switches")},
              "rows": rows, "seed_means": means, "profile_means": macro, "dominance": dominance,
              "test_split_accessed": False, "main_training_started": False}
    _publish(output / "summary.json", result)
    print(f"Complete: {result['new_validation_rollouts']} new validation rollouts", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.archive_root.resolve(), output, args.workers)


if __name__ == "__main__":
    main()
