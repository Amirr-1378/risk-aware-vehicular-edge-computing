"""Evaluate the paired SNR pilot on archived validation scenes and two matched screens."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import torch

from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.agents.neural import NeuralCostAgent
from risk_aware_v2x.baselines.simple import GreedyLowestComputeLoad
from risk_aware_v2x.environment.evaluation import terminal_metrics

from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_deadline_diagnosis import _deadline_probe, _reversed_servers
from experiments.run_learning_audit import model_fingerprint
from experiments.run_objective_selector_pilot import _case_inputs, _read_archive
from experiments.run_own_log_snr_pilot import ARMS, LOWEST, RISK, encoder_for, protocol, verify_pairs
from experiments.run_sv_load_evaluation import FIXED_POLICY_NAMES, _publish, _read, _sha
from experiments.run_sv_load_return_audit import PARENT_CONTRACT, PARENT_SUMMARY
from experiments.run_v2v_blockage_pilot import _mean_group, _read_metrics, _summarize
from experiments.runtime_preflight import runtime_identity
from experiments.sv_load_protocol import SVLoadEvaluation, digest


def cohort(root, plan, screens):
    """Reuse the five unchanged reference outcomes after checking the parent archive."""
    archive = root / "sv-load-frozen-development-v1-20261210"
    summary = _read(archive / "summary.json")
    if digest(summary) != PARENT_SUMMARY or digest(_read(archive / "contract.json")) != PARENT_CONTRACT:
        raise ValueError("unexpected parent validation archive")
    rows = []
    for profile, index in product(plan.profiles, range(plan.cases_per_profile)):
        filename = f"{profile}-{index:02}.json"
        source = _read(archive / "cases" / filename)
        row = source["result"]
        if (digest(row) != summary["case_sha256"][filename] or source["sha256"] != summary["case_sha256"][filename]
                or row["contract_sha256"] != PARENT_CONTRACT or (row["profile"], row["index"]) != (profile, index)):
            raise ValueError(f"archive mismatch for {filename}")
        fixed = {name: _read_metrics(row["policies"][name]) for name in FIXED_POLICY_NAMES}
        rows.append({**{k: row[k] for k in ("profile", "index", "episode_id", "scenario_fingerprint",
                                           "server_load_sha256", "seeds")}, "policies": fixed})
    for case in screens:
        rows.append({**case, "policies": {k: case["policies"][k] for k in FIXED_POLICY_NAMES}})
    if len(rows) != 448 or len({r["episode_id"] for r in rows}) != len(rows):
        raise ValueError("expected the complete 400 + 48 validation cohort")
    return rows


def replay_inputs(plan, case):
    if case["profile"] not in plan.profiles:
        scene, _ = _case_inputs(case, plan)
        return scene, case["seeds"]["channel"]
    scene, seeds, load = plan.case(case["profile"], case["index"])
    if (case["scenario_fingerprint"] != scene.fingerprint
            or case["server_load_sha256"] != (digest(scene.server_load_trace) if scene.server_load_trace else None)
            or case["seeds"] != {**asdict(seeds), "server_load_seed": load}):
        raise ValueError("scenario, channel or external load changed")
    return scene, seeds.channel_seed


def probe(adapter, agent, uid, selected):
    """Score only counterfactual inputs. Never replace the action in the rollout."""
    raw, encoded = adapter.raw_observations[uid], adapter.observations[uid]
    hidden = agent.online.layers[:-1](torch.tensor([encoded.values], dtype=torch.float32))
    summary = adapter.own_summary(uid)

    def choose(obs):
        return agent.act(adapter.encoder.encode_with_context(obs, summary), epsilon=0.)

    different = choose(_deadline_probe(raw, .15)) != choose(_deadline_probe(raw, .60))
    multiple = sum(raw.action_mask) >= 3
    reversed_raw, mapping = _reversed_servers(raw)
    switched = multiple and mapping[choose(reversed_raw)] != selected
    return {"zero_hidden": int(torch.count_nonzero(hidden) == 0), "deadline_switch": int(different),
            "reversal_switch": int(switched)}


@torch.inference_mode()
def evaluate_episode(scene, channel_seed, encoder, agent, *, probe_fn=probe):
    adapter = OwnIssuedDecisionAdapter(scene.environment(), encoder)
    adapter.reset(seed=channel_seed)
    counts, decisions = Counter(), []
    while not adapter.environment.terminated:
        actions = {}
        for uid, raw in adapter.raw_observations.items():
            if isinstance(agent, GreedyLowestComputeLoad):
                chosen = agent.act(raw)
            else:
                chosen = agent.act(adapter.observations[uid], epsilon=0.)
                counts.update(probe_fn(adapter, agent, uid, chosen))
            actions[uid] = chosen
            decisions.append({"valid_sv_count": sum(raw.action_mask) - 1})
        adapter.step(actions)
    adapter.episode_boundary_metadata()
    env = adapter.environment
    metrics = terminal_metrics(env)
    if len(decisions) != len(env.tasks) or metrics["completed_tasks"] != len(env.tasks):
        raise RuntimeError("unaccounted task or incomplete episode")
    for task in env.tasks.values():
        key = f"{round(task.deadline_s * 1000)}ms"
        counts[key] += 1
        counts[key + "_missed"] += int(task.deadline_missed)
    return {**_read_metrics({"metrics": metrics, "decisions": decisions}), "counts": dict(counts)}


def _evaluate(training, record, cases, *, agent_type=NeuralCostAgent, encoder_arm=None,
              encoder_factory=encoder_for, probe_fn=probe):
    plan = SVLoadEvaluation()
    with deterministic_cpu():
        if record is None:
            name, actor = LOWEST, GreedyLowestComputeLoad()
            encoder = encoder_for(plan, ARMS[0])
        else:
            arm, seed = record["arm"], record["seed"]
            name = f"{arm}/seed-{seed}"
            encoder = encoder_factory(plan, encoder_arm or arm)
            checkpoint = training / f"{arm}-{seed}.pt"
            if _sha(checkpoint) != record["checkpoint_sha256"]:
                raise ValueError("checkpoint file changed")
            actor, metadata = agent_type.load_checkpoint(checkpoint, encoder)
            if (metadata != {k: v for k, v in record.items() if k != "checkpoint_sha256"}
                    or model_fingerprint(actor) != record["final_model_sha256"]
                    or actor.config != plan.learner.learning.agent_configuration("qr_dqn_cvar") or actor.seed != seed):
                raise ValueError("model or metadata mismatch")
            actor.config = replace(actor.config, risk_weight=RISK)
            actor.online.eval()
        results = {}
        for case in cases:
            scene, channel_seed = replay_inputs(plan, case)
            results[case["episode_id"]] = evaluate_episode(scene, channel_seed, encoder, actor, probe_fn=probe_fn)
            if len(results) % 100 == 0:
                print(f"{name} validated {len(results)}/{len(cases)}", flush=True)
        if record and (model_fingerprint(actor) != record["final_model_sha256"]
                       or actor.gradient_updates != record["updates"] or actor.seen_transitions != record["transitions"]):
            raise RuntimeError("evaluation mutated agent")
    return name, results


def summarize(cases, seeds, *, arms=ARMS, references=(*FIXED_POLICY_NAMES, LOWEST), historical_arms=()):
    all_arms = (*arms, *historical_arms)
    expected = {*references, *(f"{a}/seed-{s}" for a, s in product(all_arms, seeds))}
    counts = {}
    for case in cases:
        policies = case["policies"]
        if set(policies) != expected:
            raise ValueError("one or more methods missing")
        totals = counts.setdefault(case["profile"], {})
        for name, row in policies.items():
            if row["metrics"]["arrived_tasks"] != policies[LOWEST]["metrics"]["arrived_tasks"]:
                raise ValueError("offered task count differs between policies")
            if "counts" in row:
                counter = totals.setdefault(name, Counter())
                counter.update(row["counts"])
                counter.update(decisions=int(row["metrics"]["arrived_tasks"]),
                               multi_sv=row["decisions_with_multiple_valid_v2v"])
    rows = _summarize(cases)
    means = {profile: {arm: _mean_group(policies, arm + "/") for arm in all_arms}
             for profile, policies in rows.items()}
    control, candidate = [means["nominal"][arm] for arm in arms]
    return {"rows": rows, "means": means, "counts": counts,
            "nominal_mean_cost_lower": candidate["mean_episode_total_cost"] < control["mean_episode_total_cost"],
            "nominal_tail_guard": candidate["cvar_episode_total_cost"] <= control["cvar_episode_total_cost"]}


def run(training, archive_root, output, workers):
    plan = SVLoadEvaluation()
    screens = _read_archive(archive_root)
    contract = _read(training / "contract.json")
    with deterministic_cpu():
        runtime = runtime_identity()
    current = protocol(plan, screens)
    if (digest({k: contract[k] for k in current}) != digest(current) or contract["runtime"] != runtime
            or source_provenance()["source_sha256"] != contract["source"]["source_sha256"]):
        raise ValueError("source, runtime or paired development plan changed")
    journal = _read(training / "training.json")
    if journal["contract_sha256"] != digest(contract):
        raise ValueError("unverified training run")
    records, seeds = journal["records"], contract["seeds"]
    verify_pairs(records, seeds, len(contract["training"]), digest(contract))
    cases = cohort(archive_root, plan, screens)
    identity = {"training_sha256": digest(journal), "cohort_sha256": digest(cases),
                "evaluation_script_sha256": _sha(Path(__file__)), "validation_cases": len(cases),
                "new_rollouts": len(cases) * (1 + len(records)),
                "reused_rollouts": len(cases) * len(FIXED_POLICY_NAMES),
                "training_executed": False, "main_training_started": False, "test_split_accessed": False}
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", identity)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(_evaluate, training, record, cases) for record in [None, *records]]
        for job in as_completed(jobs):
            name, results = job.result()
            if list(results) != [case["episode_id"] for case in cases]:
                raise ValueError("unpaired evaluation cases")
            _publish(output / (name.replace("/", "-") + ".json"), results)
            for case in cases:
                case["policies"][name] = results[case["episode_id"]]
            print(f"Completed {name}", flush=True)
    if (_sha(Path(__file__)) != identity["evaluation_script_sha256"]
            or source_provenance()["source_sha256"] != contract["source"]["source_sha256"]):
        raise RuntimeError("evaluation source changed")
    result = summarize(cases, seeds)
    _publish(output / "summary.json", {**result, "contract_sha256": digest(identity),
                                       "cases_sha256": digest(cases), "status": "complete"})
    print(result["means"]["nominal"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    run(**vars(parser.parse_args()))
