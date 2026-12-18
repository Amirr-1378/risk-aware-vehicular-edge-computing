"""Identify wait components and compare frozen actors on identical local inputs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math

import torch

from experiments.analysis import evaluate_slot_deadline as parent
from experiments.analysis.summarize_slot_deadline import verify_row
from experiments.analysis.fork_slot_deadline import MANIFEST
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.agents.slot_deadline import dispatch_action, solo_receipt_s
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.environment.mec_meter import MeteredEnvironment
from risk_aware_v2x.environment.simulator import _COMPUTE, _DOWNLOAD, _UPLOAD

ARCHIVE = "slot-deadline-v1-20261218"
OLD_SOURCE = "7102fb9180d3f5bedeb946ed82f6cd4298947bc972928b1eb4f1e7c544fb990a"


def prepare(root):
    records, cases, contract, _ = parent.prepare(root)
    folder = root / ARCHIVE
    contract["source_sha256"] = OLD_SOURCE
    manifest = _read(folder / "complete.json")
    if (digest(manifest) != MANIFEST or manifest["contract"] != digest(contract)
            or _read(folder / "contract.json") != contract):
        raise ValueError("unverified slot comparison")
    return records, cases, contract, manifest["sha256"]


def original(root, case, contract, hashes):
    path = root / ARCHIVE / "cases" / parent.archive.filename(case)
    if _sha(path) != hashes[path.name]:
        raise ValueError("changed original trajectory")
    row = _read(path)
    verify_row(row, case, contract)
    return {k: v[parent.CANDIDATE] for k, v in row["rows"].items()}


class AttributedEnvironment(MeteredEnvironment):
    """Observer only. A fallback resets the ledger's final-attempt wait."""

    def reset(self, *, seed=0):
        self.stalls = defaultdict(Counter)
        return super().reset(seed=seed)

    def _account_elapsed(self, starting, busy):
        for tid, status in starting.items():
            task = self.tasks[tid]
            if status not in _COMPUTE | _UPLOAD | _DOWNLOAD or busy.get(tid, 0.) > 0.:
                continue
            if tid in self._blocked:
                key = "blocked"
            elif status in _COMPUTE:
                key = "cpu"
            elif self.users[task.owner_vehicle_id].query_in_flight:
                key = "query_radio"
            else:
                key = "upload_radio" if status in _UPLOAD else "download_radio"
            self.stalls[tid][key] += self.config.slot_duration_s
        super()._account_elapsed(starting, busy)

    def _interrupt(self, task, reason):
        super()._interrupt(task, reason)
        self.stalls.pop(task.task_id, None)


def actors_for(actors, seeds):
    return {str(s): actors[f"{parent.CONTROL}/seed-{s}"][1] for s in seeds}


def probe(pair, models, seed, control):
    b = pair.base
    env = AttributedEnvironment(config=b.configuration, users=b.users, server_vehicles=b.servers,
                                mec=b.mec, task_trace=b.tasks,
                                server_load_trace=dict(b.server_load_trace) or None,
                                v2v_gain_trace=pair.gains)
    adapter = OwnIssuedDecisionAdapter(env, models[seed].encoder)
    adapter.reset(seed=pair.seed)
    dt = env.config.slot_duration_s
    data = {}
    pending = defaultdict(dict)
    while not env.terminated:
        actions = {}
        for uid, raw in adapter.raw_observations.items():
            history = adapter.own_summary(uid)
            predictions = {}
            for s, model in models.items():
                actual, anchor = model.views(raw, history)
                predictions[s] = dict(
                    action=dispatch_action(raw, dt, actual, anchor),
                    unbounded=dispatch_action(raw, dt, actual, None), anchor=anchor is not None,
                    margin=actual.margin if any(raw.action_mask[1:]) else None)
            choice = predictions[seed]["action"]
            actions[uid] = choice
            tid = str(raw.task_id)
            before = control["tasks"][tid]
            if choice != before["action"] or env.slot != before["slot"]:
                raise ValueError("unmatched control action")
            dest = raw.server_id_for_action(choice) if choice else 0
            same = [d for d in pending[uid].values() if d[0] == dest]
            if len(pending[uid]) != history.issued_unfinished_count:
                raise ValueError("pending ledger discrepancy")
            data[tid] = dict(predictions=predictions, pending=len(pending[uid]), same=len(same),
                             earlier=sum(end <= env.current_time_s + raw.deadline_slack_s for _, end in same),
                             remaining=raw.remaining_lifetime_s, slack=raw.deadline_slack_s,
                             solo=solo_receipt_s(raw, choice, dt), mec_wait=raw.mec.estimated_queue_delay_s)
            pending[uid][raw.task_id] = (dest, env.current_time_s + raw.deadline_slack_s)
        adapter.step(actions)
        for uid in pending:
            for receipt in env.own_result_receipts(uid):
                del pending[uid][receipt.task_id]
    adapter.episode_boundary_metadata()
    if terminal_metrics(env) != control["metrics"] or set(data) != set(control["tasks"]):
        raise ValueError("original trajectory did not reproduce")
    for tid, t in control["tasks"].items():
        waits = env.stalls[int(tid)]
        if not math.isclose(sum(waits.values()), t["latency"]["queue_wait_s"], abs_tol=1e-10):
            raise ValueError("unreconciled wait attribution")
        data[tid].update(waits=dict(waits), deadline=t["deadline"], late=t["late"], fallback=t["fallback"])
    return data


def worker(root, records, cases, seeds, output):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = parent.archive.load_agents(root, records, plan)
        models = actors_for(actors, seeds)
        for case, selected in cases:
            pair = parent.audit.pair_for(plan, case)
            rows = {s: probe(pair, models, s, r) for s, r in selected.items()}
            _publish(output / parent.archive.filename(case), rows)
        parent.archive.check_frozen(frozen)


def run(archive_root, output, workers):
    records, cases, contract, hashes = prepare(archive_root)
    selected = []
    for case in cases:
        rows = original(archive_root, case, contract, hashes)
        keep = {s: v for s, v in rows.items() if case["profile"] in ("nominal", "high_load")
                or v["metrics"]["deadline_misses"]}
        if keep:
            selected.append((case, keep))
    output.mkdir(parents=True, exist_ok=False)
    who = dict(source=source_provenance()["source_sha256"], script=_sha(Path(__file__)),
               parent=MANIFEST, scope="nominal and high_load, plus all other runs with misses",
               episodes=sum(len(s) for _, s in selected), training=False, test_split_accessed=False)
    _publish(output / "contract.json", who)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, archive_root, records, selected[i::workers], contract["seeds"], output)
                for i in range(workers)]
        for job in jobs:
            job.result()
    _publish(output / "complete.json", {parent.archive.filename(c): _sha(output / parent.archive.filename(c))
                                        for c, _ in selected})
    print("Verified", who["episodes"], "original trajectories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
