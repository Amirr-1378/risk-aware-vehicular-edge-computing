"""Audit dispatch-time estimates against frozen, fully drained QR-CVaR trajectories."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import argparse

import torch

from experiments.analysis import replay_mec_energy as archive
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.environment.accounting import final_task_cost
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.environment.observations import observed_valid_actions


def estimate_components(raw, action):
    """Only received records. Seconds, including cached waiting. A busy MEC may report zero free CPU."""
    if action == 0:
        r = raw.mec
        up, down = r.estimated_uplink_rate_bps, r.estimated_downlink_rate_bps
        wait = r.estimated_queue_delay_s
        service = r.queue_workload_cycles / wait if wait else r.available_cpu_hz
    else:
        r = raw.servers[action-1].record
        up, down = r.estimated_rate_bps, r.estimated_downlink_rate_bps
        service = r.available_cpu_hz
        wait = r.queue_workload_cycles / service
    return dict(up=raw.input_size_bits / up, down=raw.output_size_bits / down,
                cpu=raw.required_cpu_cycles / service, wait=wait, free=r.available_cpu_hz)


def measured_episode(pair, actor, track=False):
    """Trace the task only after each action. Deadline labels never reach the policy."""
    env = pair.environment()
    adapter = OwnIssuedDecisionAdapter(env, actor.encoder)
    adapter.reset(seed=pair.seed)
    tasks = {}
    while not env.terminated:
        actions = {}
        for uid, raw in adapter.raw_observations.items():
            summary = adapter.own_summary(uid)
            action = actor.act(raw, summary)
            actions[uid] = action
            item = {"action": action, "slot": env.slot, "slack": raw.deadline_slack_s}
            if track:
                item.update(age=raw.snapshot_age_s, pending=summary.issued_unfinished_count,
                            estimates={str(a): estimate_components(raw, a) for a in observed_valid_actions(raw)})
            tasks[str(raw.task_id)] = item
        adapter.step(actions)
    adapter.episode_boundary_metadata()
    if len(tasks) != len(env.tasks):
        raise ValueError("unmatched arrivals")
    for tid, t in env.tasks.items():
        ledger = env.ledgers[tid]
        tasks[str(tid)].update(deadline=t.deadline_s, late=t.deadline_missed, fallback=t.fallback_used,
                               latency=asdict(ledger.latency), cost=final_task_cost(t, ledger, env.config))
    return dict(metrics=terminal_metrics(env), activity=asdict(env.infrastructure_activity()), tasks=tasks)


def pair_for(plan, case):
    scene, seed = archive.parent.first.flat.replay_inputs(plan, case)
    return archive.PairedCase(scene, seed)


def worker(root, output, records, cases, key):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = archive.load_agents(root, records, plan)
        for case in cases:
            pair = pair_for(plan, case)
            rows = {}
            for seed in plan.learner.learning.agent_seeds:
                name = f"{archive.CANDIDATE}/seed-{seed}"
                row = measured_episode(pair, actors[name][1], track=True)
                if row["metrics"] != case["policies"][name]["metrics"]:
                    raise ValueError("control mismatch")
                rows[str(seed)] = row
            _publish(output / archive.filename(case), dict(contract=key, rows=rows, sha256=digest(rows)))
        archive.check_frozen(frozen)


def run(archive_root, output, workers):
    records, cases, identity = archive.prepare(archive_root)
    cases = [c for c in cases if c["profile"] in ("nominal", "high_load")]
    contract = dict(source=identity["source_sha256"], script=_sha(Path(__file__)),
                    cases=digest(cases), control=archive.CANDIDATE, parent=digest(identity),
                    training=False, test_split_accessed=False)
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", contract)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, archive_root, output, records, cases[i::workers], digest(contract))
                for i in range(workers)]
        for job in jobs:
            job.result()
    _publish(output / "complete.json", {archive.filename(c): _sha(output / archive.filename(c)) for c in cases})
    print(f"Matched {len(cases)*len(identity['seeds'])} original model-case controls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
