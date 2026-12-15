"""Screen frozen own-context models under persistent V2V blockage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product, repeat
from pathlib import Path
from statistics import mean

import torch

from risk_aware_v2x.models.randomness import RandomStreams
from risk_aware_v2x.scenarios.generator import generate_scenario
from risk_aware_v2x.scenarios.v2v_blockage import BLOCKED_GAIN, PROFILES, P_ENTER, P_LEAVE, with_blockage

from .comparison_policies import comparison_policies
from .deadline_energy_metrics import summarize_deadline_energy
from .provenance import source_provenance
from .run_learning_audit import model_fingerprint
from .run_sv_load_evaluation import METRICS, _CaseRunner, _input_plan, _metrics, _model_name, _publish, _rollout
from .runtime_preflight import runtime_identity
from .summarize_learning_audit import summarize_episodes
from .sv_load_protocol import SVLoadEvaluation, digest


CASES_PER_PROFILE = 12
REVISION = "v2v-blockage-development-v1"
MASTER_SEED = 20261215
PROPOSED_PREFIX = "own_issued_context/qr_dqn_cvar/"
NEUTRAL_PREFIX = "own_issued_context/qr_dqn/"
_RUNNER = None


def _case_seeds(index):
    streams = RandomStreams(MASTER_SEED)
    return {role: streams.stream(f"{REVISION}:{index}:{role}").getrandbits(63)
            for role in ("scene", "channel", "policy", "blockage")}


def _init_worker(root, inventory):
    global _RUNNER
    _RUNNER = _CaseRunner(root, inventory)
    for name, (_, agent, _) in _RUNNER.models.items():
        if name.startswith(PROPOSED_PREFIX):
            agent.config = replace(agent.config, risk_weight=.25)


def _read_metrics(result):
    return {
        "metrics": result["metrics"],
        "decisions_with_valid_v2v": sum(row["valid_sv_count"] > 0 for row in result["decisions"]),
        "decisions_with_multiple_valid_v2v": sum(row["valid_sv_count"] >= 2 for row in result["decisions"]),
    }


def _run_models(scene, base, seeds):
    fixed, _ = comparison_policies(base.configuration, base.users, base.servers, seed=seeds["policy"])
    models = {}
    with torch.inference_mode():
        for name, (encoder, agent, fingerprint) in _RUNNER.models.items():
            state = (agent.seen_transitions, agent.gradient_updates, len(agent.replay))
            models[name] = _read_metrics(_rollout(scene, encoder=encoder, channel_seed=seeds["channel"], agent=agent))
            if (state != (agent.seen_transitions, agent.gradient_updates, len(agent.replay))
                    or model_fingerprint(agent) != fingerprint):
                raise RuntimeError(f"learned state changed during {name}")
        for name, policy in fixed.items():
            models[name] = _read_metrics(_rollout(
                scene, encoder=_RUNNER.fixed_encoder, channel_seed=seeds["channel"], fixed_policy=policy,
            ))
    return models


def _case_inputs(identity, plan):
    profile, index = identity
    seeds = _case_seeds(index)
    base = generate_scenario(plan.base.profile("nominal"), seed=seeds["scene"])
    scene = with_blockage(base, profile, seed=seeds["blockage"])
    links = {f"{uid}/{sid}": sum(value < 1. for value in levels[:base.configuration.arrival_horizon_slots])
             for (uid, sid), levels in scene.gain_trace}
    return scene, base, {
        "profile": profile, "index": index, "episode_id": f"{profile}:validation:{index}",
        "base_fingerprint": base.fingerprint, "gain_trace_sha256": digest(scene.gain_trace),
        "blocked_slots_during_arrivals": links, "seeds": seeds,
    }


def _case(identity, contract_sha):
    scene, base, inputs = _case_inputs(identity, _RUNNER.plan)
    return {**inputs, "policies": _run_models(scene, base, inputs["seeds"]), "contract_sha256": contract_sha}


def _summarize(cases):
    rows = {}
    for profile in dict.fromkeys(case["profile"] for case in cases):
        cohort = [case for case in cases if case["profile"] == profile]
        methods = tuple(sorted(cohort[0]["policies"]))
        rows[profile] = {}
        for method in methods:
            episodes = [{"episode_id": case["episode_id"], **case["policies"][method]} for case in cohort]
            summary = summarize_episodes(episodes, alpha=.9)
            energy = summarize_deadline_energy(episodes)
            rows[profile][method] = _metrics({**summary, "deadline_energy": energy})
            tasks = energy["arrived_tasks"]
            rows[profile][method].update({
                key: sum(episode[key] for episode in episodes) / tasks for key in
                ("decisions_with_valid_v2v", "decisions_with_multiple_valid_v2v")
            })
            rows[profile][method]["fallback_task_fraction"] = energy["fallback_task_fraction"]
    return rows


def _mean_group(rows, prefix):
    models = [row for name, row in rows.items() if name.startswith(prefix)]
    return {key: mean(model[key] for model in models) for key in models[0]}


def dominates(candidate, control):
    if any(candidate[k] is None or control[k] is None for k in METRICS):
        return False
    differences = [candidate[k] - control[k] for k in METRICS]
    deadline_index = METRICS.index("deadline_compliance_fraction")
    differences[deadline_index] *= -1
    return all(d <= 1e-12 for d in differences) and any(d < -1e-12 for d in differences)


def run(root, output, workers):
    _run_paired_pilot(root, output, workers, _case, {
        "revision": REVISION, "master_seed": MASTER_SEED, "cases_per_profile": CASES_PER_PROFILE,
        "profiles": PROFILES, "blocked_gain": BLOCKED_GAIN, "p_enter": P_ENTER, "p_leave": P_LEAVE,
    }, shared_keys=("base_fingerprint", "seeds", "blocked_slots_during_arrivals"))


def _run_paired_pilot(root, output, workers, evaluate_case, settings, *, shared_keys):
    plan, inventory, _ = _input_plan()
    inventory["models"] = [row for row in inventory["models"]
                           if _model_name(row).startswith((PROPOSED_PREFIX, NEUTRAL_PREFIX))]
    if len(inventory["models"]) != 6:
        raise ValueError("the screen requires all six pinned own-context models")
    contract = {
        **settings,
        "inventory": inventory, "scenario_protocol_sha256": plan.base.fingerprint,
        "source_sha256": source_provenance()["source_sha256"], "runtime": runtime_identity(),
        "proposed_inference_risk_weight": .25, "training_executed": False, "test_split_accessed": False,
    }
    contract_sha = digest(contract)
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    _publish(output / "contract.json", contract)
    cases = []
    profiles, cases_per_profile = settings["profiles"], settings["cases_per_profile"]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(root, inventory)) as pool:
        for case in pool.map(evaluate_case, product(profiles, range(cases_per_profile)), repeat(contract_sha)):
            path = output / "cases" / f'{case["profile"]}-{case["index"]:02}.json'
            _publish(path, {"sha256": digest(case), "result": case})
            cases.append(case)
            print(f"Committed {len(cases)}/{len(profiles) * cases_per_profile} cases", flush=True)
    by_id = {(row["profile"], row["index"]): row for row in cases}
    for index in range(cases_per_profile):
        first, second = (by_id[profile, index] for profile in profiles)
        if any(first[key] != second[key] for key in shared_keys):
            raise RuntimeError("paired profiles differ on shared case inputs")
    rows = _summarize(cases)
    aggregated = {profile: {label: _mean_group(values, prefix) for label, prefix in
                            (("qr_cvar_seed_mean", PROPOSED_PREFIX), ("qr_seed_mean", NEUTRAL_PREFIX))}
                  for profile, values in rows.items()}
    screen = {profile: {name: dominates(aggregated[profile]["qr_cvar_seed_mean"], baseline)
                        for name, baseline in {**values, "qr_seed_mean": aggregated[profile]["qr_seed_mean"]}.items()
                        if "/" not in name}
              for profile, values in rows.items()}
    if source_provenance()["source_sha256"] != contract["source_sha256"]:
        raise RuntimeError("source changed during the screen")
    result = {"status": "complete", "contract_sha256": contract_sha, "cases": len(cases),
              "validation_rollouts": sum(len(case["policies"]) for case in cases), "rows": rows,
              "learned_seed_means": aggregated, "dominance_screen": screen,
              "training_executed": False, "test_split_accessed": False}
    _publish(output / "summary.json", result)


def _parse_args(argv, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root, output = args.checkpoint_root.resolve(), args.output.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        parser.error("output must be separate from checkpoint evidence")
    return root, output, args.workers


def main(argv=None):
    run(*_parse_args(argv, __doc__))


if __name__ == "__main__":
    main()
