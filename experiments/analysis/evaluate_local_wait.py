"""Frozen, paired validation of local forecasts and score averaging, including every seed pair."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import torch

from experiments.analysis import audit_local_wait as audit
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.agents.local_queue import LocalQueue, select_destination
from risk_aware_v2x.environment.evaluation import terminal_metrics

BASE, WAIT, PAIR, TRIO, BOTH = "slot_deadline", "local_wait", "pair_wait", "trio_slot", "trio_wait"
archive = audit.parent.archive


def design(seeds):
    members = tuple(map(str, seeds))
    if len(set(members)) != 3 or len(members) != 3:
        raise ValueError("all three model seeds required")
    singles = [(s,) for s in members]
    return {BASE: singles, WAIT: singles, PAIR: list(combinations(members, 2)), TRIO: [members], BOTH: [members]}


def prepare(root):
    records, cases, contract, hashes = audit.prepare(root)
    groups = design(contract["seeds"])
    identity = {
        "revision": "local-wait-and-seed-v1", "source": source_provenance()["source_sha256"],
        "script": _sha(Path(__file__)), "audit": _sha(Path(audit.__file__)), "parent": audit.MANIFEST,
        "runtime": contract["runtime"], "profiles": contract["profiles"], "seeds": contract["seeds"],
        "cohort": contract["cohort"], "groups": groups, "cases": len(cases),
        "rollouts": len(cases)*sum(map(len, groups.values())),
        "primary": "nominal mean episode cost, unchanged cost v2",
        "forecast": "earlier EDF work, aged queue lower overlap proxy, two-slot radio reserve after expiry",
        "seed_check": "three equal pairs vs three singletons with forecast; overlapping pairs are dependent",
        "checks": ["preserve lower cost and CVaR than five fixed policies on 14 profiles",
                   "preserve lower matched system J/timely than five fixed policies outside high_load",
                   "retain lower MEC work than Greedy across profiles",
                   "retain nominal and high_load compliance advantages over Greedy",
                   "no more grid short or total misses than slot_deadline, no more screen misses",
                   "report all regressions against slot_deadline, no model or seed selection"],
        "training_executed": False, "test_split_accessed": False,
    }
    return records, cases, contract, hashes, identity


class Measured(audit.AttributedEnvironment):
    def _begin_slot(self):
        if self.slot == 0:
            self.wireless = archive._PairedWireless(self, self.tape)
        super()._begin_slot()


def rollout(pair, models, members, enabled, cache):
    b = pair.base
    env = Measured(config=b.configuration, users=b.users, server_vehicles=b.servers,
                   mec=b.mec, task_trace=b.tasks, server_load_trace=dict(b.server_load_trace) or None,
                   v2v_gain_trace=pair.gains)
    env.tape = pair
    adapter = OwnIssuedDecisionAdapter(env, models[members[0]].encoder)
    adapter.reset(seed=pair.seed)
    queues = {uid: LocalQueue(uid, env.config.slot_duration_s) for uid in env.users}
    trace = {}
    while not env.terminated:
        now = env.current_time_s
        batch = adapter.raw_observations
        actions = {}
        for uid, raw in batch.items():
            queue = queues[uid]
            history = adapter.own_summary(uid)
            if history.issued_unfinished_count != len(queue.pending):
                raise ValueError("owner ledger diverged")
            views = []
            for s in members:
                key = (s, raw, history)
                if key not in cache:
                    cache[key] = models[s].views(raw, history)
                views.append(cache[key])
            base = select_destination(raw, views, queue, now, forecast=False)
            action = select_destination(raw, views, queue, now) if enabled else base
            actions[uid] = action
            estimate = queue.forecast(raw, action, now)
            cached = audit.parent.audit.estimate_components(raw, action)["wait"]
            trace[str(raw.task_id)] = dict(action=action, slot=env.slot, changed=base != action,
                cached=cached, cpu_est=estimate.cpu_delay_s, radio_reserve=estimate.query_allowance_s,
                solo_s=estimate.solo_s, slack=raw.deadline_slack_s)
        adapter.step(actions)
        for uid, action in actions.items():
            queues[uid].sent(batch[uid], action, now)
        for uid, queue in queues.items():
            queue.received(env.own_result_receipts(uid))
    adapter.episode_boundary_metadata()
    if any(q.pending for q in queues.values()) or len(trace) != len(env.tasks):
        raise ValueError("incomplete client drain")
    for tid, task in env.tasks.items():
        trace[str(tid)].update(deadline=task.deadline_s, late=task.deadline_missed,
            fallback=task.fallback_used, cpu_wait=env.stalls[tid]["cpu"], query_block=env.stalls[tid]["query_radio"],
            wait=env.ledgers[tid].latency.queue_wait_s)
    return dict(metrics=terminal_metrics(env), activity=asdict(env.infrastructure_activity()), tasks=trace)


def check_control(result, old):
    if (result["metrics"] != old["metrics"] or result["activity"] != old["activity"]
            or result["tasks"].keys() != old["tasks"].keys()):
        raise ValueError("control outcomes differ")
    for tid, task in result["tasks"].items():
        if any(task[k] != old["tasks"][tid][k] for k in ("deadline", "late", "action", "slot", "fallback")):
            raise ValueError("control trajectory differs")


def worker(root, output, records, cases, contract, hashes, identity):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = archive.load_agents(root, records, plan)
        models = audit.actors_for(actors, contract["seeds"])
        for i, case in enumerate(cases, 1):
            controls = audit.original(root, case, contract, hashes)
            pair = audit.parent.audit.pair_for(plan, case)
            rows, cache = {}, {}
            for arm, teams in identity["groups"].items():
                for team in teams:
                    result = rollout(pair, models, team, arm not in (BASE, TRIO), cache)
                    if arm == BASE:
                        check_control(result, controls[team[0]])
                    audit.parent.check_pair(controls[team[0]], result)
                    rows.setdefault("-".join(team), {})[arm] = result
            record = {"contract": digest(identity), "episode_id": case["episode_id"], "profile": case["profile"],
                      "service_hz": pair.base.mec.cpu_capacity_hz-pair.base.mec.background_cpu_load_hz, "rows": rows}
            _publish(output / "cases" / archive.filename(case), record)
            if i % 20 == 0:
                print(archive.filename(case), i, "/", len(cases), flush=True)
        archive.check_frozen(frozen)


def run(archive_root, output, workers):
    if workers < 1:
        raise ValueError("positive worker count required")
    records, cases, contract, hashes, identity = prepare(archive_root)
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    _publish(output / "contract.json", identity)
    print("Fixed comparison", digest(identity), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, archive_root, output, records, cases[i::workers], contract, hashes, identity)
                for i in range(workers)]
        for job in as_completed(jobs):
            job.result()
    if (identity["source"] != source_provenance()["source_sha256"]
            or identity["script"] != _sha(Path(__file__)) or identity["audit"] != _sha(Path(audit.__file__))):
        raise RuntimeError("evaluation source changed")
    _publish(output / "complete.json", {"contract": digest(identity), "sha256": {
        archive.filename(c): _sha(output / "cases" / archive.filename(c)) for c in cases}})
    print("Completed", identity["rollouts"], "validation rollouts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
