"""Replay archived QR-CVaR decisions and isolate one destination change at a time."""

import argparse
import copy
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path

import torch

from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.environment.observations import observed_valid_actions
from .comparison_policies import comparison_policies
from .provenance import source_provenance
from .run_learning_audit import model_fingerprint
from .run_objective_selector_pilot import _case_inputs, _read_archive
from .run_sv_load_evaluation import GREEDY, _CaseRunner, _input_plan, _model_name, _publish
from .run_v2v_blockage_pilot import PROPOSED_PREFIX
from .sv_load_protocol import digest


_RUNNER = None


def _init(root, inventory):
    global _RUNNER
    _RUNNER = _CaseRunner(root, inventory)
    for _, agent, _ in _RUNNER.models.values():
        agent.config = replace(agent.config, risk_weight=.25)


def _deadline_probe(raw, deadline_s):
    """Vary the relative deadline in seconds and all its dependent task fields."""
    elapsed_s = raw.deadline_s - raw.deadline_slack_s
    return replace(raw, deadline_s=deadline_s, deadline_slack_s=deadline_s - elapsed_s,
                   elapsed_deadline_fraction=elapsed_s / deadline_s)


def _reversed_servers(raw):
    """Relabel valid SVs while retaining padding and all masked positions."""
    valid = observed_valid_actions(raw)[1:]
    mapping = list(range(len(raw.action_mask)))
    for original, new in zip(valid, reversed(valid), strict=True):
        mapping[original] = new
    return replace(raw, servers=tuple(raw.servers[i - 1] for i in mapping[1:])), mapping


def _service_estimate(seconds):
    """No finite cached service projection is represented as JSON null."""
    return None if seconds == math.inf else seconds


def _outcome(env, task_id):
    task = env.tasks[task_id]
    deadline = Decimal(task.arrival_slot) * Decimal(str(env.config.slot_duration_s)) + Decimal(str(task.deadline_s))
    missed = Decimal(str(task.completion_time_s)) > deadline
    if missed != task.deadline_missed or missed != env.ledgers[task_id].deadline_recorded:
        raise RuntimeError("deadline label differs from independently reconstructed delivery time")
    return {"missed": missed, "late_s": task.completion_time_s - float(deadline), "fallback": task.fallback_used,
            "task_cost": env.ledgers[task_id].total_cost}


def _actions(adapter, agent):
    return {uid: agent.act(obs, epsilon=0.) for uid, obs in adapter.observations.items()}


def _branch(adapter, actions, uid, alternative, agent):
    """Copy the pre-dispatch state, keep simultaneous actions, then follow QR-CVaR."""
    branch = copy.deepcopy(adapter)
    task_id = branch.raw_observations[uid].task_id
    branch.step({**actions, uid: alternative})
    while not branch.environment.terminated:
        branch.step(_actions(branch, agent))
    branch.episode_boundary_metadata()
    metrics = terminal_metrics(branch.environment)
    return {**_outcome(branch.environment, task_id), "system_cost": metrics["total_cost"],
            "owner_cost": branch.accounting.total_cost[uid], "system_misses": metrics["deadline_misses"]}


def _probe(adapter, agent, greedy, uid, selected):
    raw = adapter.raw_observations[uid]
    valid = observed_valid_actions(raw)
    context = adapter.own_summary(uid)

    def choose(obs):
        return agent.act(adapter.encoder.encode_with_context(obs, context), epsilon=0.)

    reversed_raw, mapping = _reversed_servers(raw)
    short, long = (_deadline_probe(raw, d) for d in (.15, .60))
    reference = greedy.act(raw)
    estimates = {i: greedy.estimate(raw, i) for i in valid}
    scores = agent.preference_diagnostics(adapter.observations[uid])
    by_action = {row["action"]: row for row in scores["valid_actions"]}
    if scores["selected_action"] != selected:
        raise RuntimeError("logged and executed risk selections differ")
    return {
        "task_id": raw.task_id, "uid": uid, "slot": adapter.environment.slot, "deadline_s": raw.deadline_s,
        "slack_s": raw.deadline_slack_s, "snapshot_age_s": raw.snapshot_age_s, "valid": valid,
        "chosen": selected, "greedy": reference, "neutral": min(valid, key=lambda a: by_action[a]["mean_cost"]),
        "risk_margin": by_action[reference]["risk_cost"] - by_action[selected]["risk_cost"],
        "chosen_estimated_late": estimates[selected].projected_deadline_miss,
        "greedy_estimated_late": estimates[reference].projected_deadline_miss,
        "chosen_estimated_service_s": _service_estimate(estimates[selected].service_time_s),
        "greedy_estimated_service_s": _service_estimate(estimates[reference].service_time_s),
        "mec_cached_hz": raw.mec.available_cpu_hz, "cycles": raw.required_cpu_cycles,
        "chosen_cached_hz": raw.servers[selected-1].record.available_cpu_hz if selected else raw.mec.available_cpu_hz,
        "greedy_cached_hz": raw.servers[reference-1].record.available_cpu_hz if reference else raw.mec.available_cpu_hz,
        "chosen_contact_ok": estimates[selected].admissible,
        "relabel_changes_qr": mapping[choose(reversed_raw)] != selected,
        "relabel_changes_greedy": mapping[greedy.act(reversed_raw)] != reference,
        "deadline_changes_qr": choose(short) != choose(long),
        "deadline_changes_greedy": greedy.act(short) != greedy.act(long),
    }


def _replay(scene, seed, encoder, agent, greedy, archived):
    adapter = OwnIssuedDecisionAdapter(scene.environment(), encoder)
    adapter.reset(seed=seed)
    rows = []
    closed = {}
    while not adapter.environment.terminated:
        actions = _actions(adapter, agent)
        for uid, chosen in actions.items():
            row = _probe(adapter, agent, greedy, uid, chosen)
            if row["greedy"] != chosen:
                row["branch"] = _branch(adapter, actions, uid, row["greedy"], agent)
            rows.append(row)
        step = adapter.step(actions)
        for transition in step.transitions:
            closed[transition.observation.task_id] = (transition.start_slot + transition.duration_slots)
    adapter.episode_boundary_metadata()
    env = adapter.environment
    metrics = terminal_metrics(env)
    if metrics != archived or len(rows) != len(env.tasks) or len(closed) != len(env.tasks):
        raise RuntimeError("reference replay differs from archived episode")
    accounting = adapter.accounting
    for row in rows:
        task_id = row["task_id"]
        row.update(_outcome(env, task_id))
        row["owner_cost"] = accounting.total_cost[row["uid"]]
        row["interval_closed_before_delivery"] = (
            closed[task_id] * env.config.slot_duration_s + 1e-12 < env.tasks[task_id].completion_time_s)
        row["latency_s"] = asdict(env.ledgers[task_id].latency)
    return {"metrics": metrics, "decisions": rows}


@torch.inference_mode()
def _case(case):
    scene, base = _case_inputs(case, _RUNNER.plan)
    policies, _ = comparison_policies(base.configuration, base.users, base.servers, seed=case["seeds"]["policy"])
    greedy = policies[GREEDY]
    channel_seed = case["seeds"]["channel"]
    env = scene.environment()
    env.reset(seed=channel_seed)
    while not env.terminated:
        env.step({uid: greedy.act(obs) for uid, obs in env.observations.items()})
    if terminal_metrics(env) != case["policies"][GREEDY]["metrics"]:
        raise RuntimeError("greedy replay differs from archive")
    reference = [{"task_id": tid, "deadline_s": task.deadline_s, **_outcome(env, tid),
                  "latency_s": asdict(env.ledgers[tid].latency)} for tid, task in env.tasks.items()]
    models = {}
    for name, (encoder, agent, original) in _RUNNER.models.items():
        models[name] = _replay(scene, channel_seed, encoder, agent, greedy, case["policies"][name]["metrics"])
        if model_fingerprint(agent) != original:
            raise RuntimeError("model changed during inference")
    return {"episode_id": case["episode_id"], "profile": case["profile"], "greedy": reference, "models": models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cases = _read_archive(args.archive_root)
    _, inventory, _ = _input_plan()
    inventory["models"] = [row for row in inventory["models"] if _model_name(row).startswith(PROPOSED_PREFIX)]
    contract = {"purpose": "frozen-deadline-diagnosis-v1", "inventory": inventory, "inference_risk_weight": .25,
                "cases_sha256": digest(cases), "source_sha256": source_provenance()["source_sha256"],
                "training_executed": False, "test_split_accessed": False}
    args.output.mkdir(parents=True, exist_ok=False)
    _publish(args.output / "contract.json", contract)
    hashes = {}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.checkpoint_root, inventory)) as pool:
        for case, result in zip(cases, pool.map(_case, cases), strict=True):
            name = f"{case['profile']}-{case['index']:02}.json"
            _publish(args.output / name, result)
            hashes[name] = digest(result)
            print(f"Verified {len(hashes)}/{len(cases)} cases", flush=True)
    if source_provenance()["source_sha256"] != contract["source_sha256"]:
        raise RuntimeError("source changed during replay")
    _publish(args.output / "manifest.json", {"contract_sha256": digest(contract), "hashes": hashes})


if __name__ == "__main__":
    main()
