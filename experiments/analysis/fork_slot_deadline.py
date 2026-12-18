"""Offline one-decision alternatives for every remaining late delivery. No policy selection."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from experiments.analysis import evaluate_slot_deadline as study
from experiments.analysis.summarize_slot_deadline import verify_row
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.agents.slot_deadline import SlotDeadlinePolicy
from risk_aware_v2x.environment.accounting import final_task_cost
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.environment.observations import observed_valid_actions

MANIFEST = "3865bbb77a3779bb139e79423c7789480a73cf49697013b980a0300ed70ef66f"


def decisions(adapter, policy):
    return {uid: policy.act(raw, adapter.own_summary(uid)) for uid, raw in adapter.raw_observations.items()}


def alternative(adapter, actions, user, action, policy):
    """Hold simultaneous decisions fixed, then follow the frozen policy in the fork."""
    branch = copy.deepcopy(adapter)
    tid = branch.raw_observations[user].task_id
    branch.step({**actions, user: action})
    while not branch.environment.terminated:
        branch.step(decisions(branch, policy))
    branch.episode_boundary_metadata()
    env = branch.environment
    task = env.tasks[tid]
    metrics = terminal_metrics(env)
    return dict(action=action, late=task.deadline_missed,
                task_cost=final_task_cost(task, env.ledgers[tid], env.config),
                episode_cost=metrics["total_cost"], misses=metrics["deadline_misses"])


def examine(scene, channel, policy, control):
    late = {int(k) for k, task in control["tasks"].items() if task["late"]}
    adapter = OwnIssuedDecisionAdapter(scene.environment(), policy.encoder)
    adapter.reset(seed=channel)
    results = {}
    while not adapter.environment.terminated:
        actions = decisions(adapter, policy)
        for uid, raw in adapter.raw_observations.items():
            tid = str(raw.task_id)
            original = control["tasks"][tid]
            if actions[uid] != original["action"] or adapter.environment.slot != original["slot"]:
                raise ValueError("unmatched policy path")
            if raw.task_id in late:
                results[tid] = {
                    "deadline_s": raw.deadline_s, "action": actions[uid],
                    "task_cost": original["cost"], "episode_cost": control["metrics"]["total_cost"],
                    "misses": control["metrics"]["deadline_misses"],
                    "alternatives": [alternative(adapter, actions, uid, a, policy)
                                     for a in observed_valid_actions(raw) if a != actions[uid]],
                }
        adapter.step(actions)
    adapter.episode_boundary_metadata()
    if (set(map(int, results)) != late or terminal_metrics(adapter.environment) != control["metrics"]):
        raise ValueError("late cohort or metrics changed")
    return results


def worker(root, records, cases):
    plan = SVLoadEvaluation()
    rows = []
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = study.archive.load_agents(root, records, plan)
        for case, seed, control in cases:
            scene, channel = study.archive.parent.first.flat.replay_inputs(plan, case)
            base = actors[f"{study.CONTROL}/seed-{seed}"][1]
            policy = SlotDeadlinePolicy(base, getattr(scene, "base", scene).configuration.slot_duration_s)
            rows.append(dict(episode_id=case["episode_id"], seed=seed, profile=case["profile"],
                             tasks=examine(scene, channel, policy, control)))
        study.archive.check_frozen(frozen)
    return rows


def classify(row):
    timely = [r for r in row["alternatives"] if not r["late"]]
    return {
        "misses": 1, "forks": len(row["alternatives"]), "no_other_action": int(not row["alternatives"]),
        "has_timely": int(bool(timely)),
        "lower_task_cost": int(any(r["task_cost"] < row["task_cost"] for r in timely)),
        "lower_episode_cost": int(any(r["episode_cost"] < row["episode_cost"] for r in timely)),
        "lower_cost_and_misses": int(any(r["episode_cost"] < row["episode_cost"] and
                                         r["misses"] < row["misses"] for r in timely)),
    }


def run(archive_root, source, output, workers):
    records, cases, contract, _ = study.prepare(archive_root)
    manifest = _read(source / "complete.json")
    if digest(manifest) != MANIFEST or manifest["contract"] != digest(contract):
        raise ValueError("unverified parent")
    selected = []
    for case in cases:
        path = source / "cases" / study.archive.filename(case)
        if _sha(path) != manifest["sha256"][path.name]:
            raise ValueError("altered outcome")
        row = _read(path)
        verify_row(row, case, contract)
        for seed in contract["seeds"]:
            control = row["rows"][str(seed)][study.CANDIDATE]
            if control["metrics"]["deadline_misses"]:
                selected.append((case, seed, control))
    output.mkdir(parents=True, exist_ok=False)
    identity = dict(parent=MANIFEST, script=_sha(Path(__file__)), checks=_sha(Path(verify_row.__code__.co_filename)),
                    scope="all late candidate deliveries, one fork per other valid destination",
                    training_executed=False, test_split_accessed=False)
    _publish(output / "contract.json", identity)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, archive_root, records, selected[i::workers]) for i in range(workers)]
        rows = [r for future in jobs for r in future.result()]
    if len(rows) != len(selected):
        raise ValueError("incomplete replay")
    rows.sort(key=lambda r: (r["episode_id"], r["seed"]))
    _publish(output / "forks.json", rows)
    stats = []
    for p in contract["profiles"]:
        for deadline in (.15, .30, .60):
            cohort = [classify(t) for r in rows if r["profile"] == p
                      for t in r["tasks"].values() if t["deadline_s"] == deadline]
            if cohort:
                stats.append({"profile": p, "deadline_s": deadline,
                              **{k: sum(row[k] for row in cohort) for k in cohort[0]}})
    _publish(output / "summary.json", dict(contract=digest(identity), results=digest(rows), counts=stats))
    print(len(rows), "matched episodes,", sum(r["misses"] for r in stats), "misses,",
          sum(r["forks"] for r in stats), "forks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
