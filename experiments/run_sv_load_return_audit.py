"""Replay the pinned SV validation cohort and record frozen individual returns."""

import argparse
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from risk_aware_v2x.agents.updates import cost_scores, masked_cost_actions

from .provenance import source_provenance
from .run_sv_load_evaluation import (
    _CaseRunner, _case_path, _input_plan, _inspect_grid, _model_name, _publish, _read, _rollout, digest,
)
from .runtime_preflight import runtime_identity


PARENT_CONTRACT = "07f0f7044c92daa25137078f4a825818571d9376c5baa8da52b6d42b1010d003"
PARENT_SUMMARY = "048615e9ce37ca86ac295a8ac8f1d698a0da5bf6f786a3b2b69bb6a420304946"


def _reconcile(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"return ledger mismatch: {actual} != {expected}")


class DecisionReturnAudit:
    """Capture network heads at dispatch and join closed intervals after full drain."""

    def __init__(self, agent):
        self.agent = agent
        if agent.config.gamma_per_slot != 1. or agent.config.atom_count != 51:
            raise ValueError("the frozen return audit requires gamma=1 and 51 quantiles")
        self.decisions = {}
        self.intervals = {}

    def record_decision(self, raw, encoded, decision):
        import torch

        if raw.action_mask != encoded.action_mask:
            raise ValueError("raw and encoded action masks differ")
        atoms = self.agent.online(torch.tensor([encoded.values], dtype=torch.float32))
        mask = torch.tensor([encoded.action_mask], dtype=torch.bool)
        config = self.agent.config
        alpha, weight = config.alpha, config.effective_risk_weight
        selected = int(masked_cost_actions(atoms, mask, alpha=alpha, risk_weight=weight)[0])
        if selected != decision["action"]:
            raise ValueError("recorded quantiles select a different action")
        valid = mask[0]
        ids = valid.nonzero(as_tuple=True)[0].tolist()
        mean = cost_scores(atoms, alpha=alpha)[0, valid].tolist()
        tail = cost_scores(atoms, alpha=alpha, risk_weight=1.)[0, valid].tolist()
        score = cost_scores(atoms, alpha=alpha, risk_weight=weight)[0, valid].tolist()
        options = []
        for action, quantiles, m, c, s in zip(
            ids, atoms[0, valid].tolist(), mean, tail, score, strict=True
        ):
            server = raw.servers[action - 1] if action else None
            record = server.record if server is not None else raw.mec
            options.append({
                "action": action,
                "server_vehicle_id": record.server_vehicle_id if server is not None else None,
                "cached_available_cpu_hz": record.available_cpu_hz,
                "cached_queue_cycles": record.queue_workload_cycles,
                "record_age_s": server.record_age_s if server is not None else raw.snapshot_age_s,
                "quantile_costs": quantiles,
                "mean_cost": m, "upper_cvar_cost": c, "score": s,
            })
        key = (raw.user_vehicle_id, decision["slot"])
        if key in self.decisions or raw.task_id != decision["task_id"]:
            raise ValueError("decision identity is invalid or repeated")
        self.decisions[key] = {**decision, "user_vehicle_id": raw.user_vehicle_id,
                               "valid_actions": options}

    def record_transitions(self, transitions):
        for transition in transitions:
            key = (transition.observation.user_vehicle_id, transition.start_slot)
            if (key in self.intervals or key not in self.decisions
                    or self.decisions[key]["action"] != transition.action
                    or transition.duration_slots <= 0
                    or transition.bootstrap_discount != (0. if transition.terminated else 1.)):
                raise ValueError("closed transition does not match the recorded decision")
            _reconcile(transition.cost, transition.discounted_cost)
            self.intervals[key] = transition

    def finish(self, accounting, elapsed_slots):
        if self.decisions.keys() != self.intervals.keys():
            raise ValueError("some recorded decisions have no closed transition")
        by_owner = defaultdict(list)
        for owner, slot in self.decisions:
            by_owner[owner].append(slot)
        for owner, total in accounting.total_cost.items():
            _reconcile(total, accounting.prefix_cost[owner] + accounting.closed_transition_cost[owner])
            _reconcile(total, accounting.discounted_total_cost[owner])
            _reconcile(accounting.prefix_cost[owner], accounting.discounted_prefix_cost[owner])
            _reconcile(accounting.closed_transition_cost[owner], accounting.discounted_closed_transition_cost[owner])
            slots = sorted(by_owner[owner])
            remaining_costs = []
            stop = elapsed_slots
            for slot in reversed(slots):
                transition = self.intervals[(owner, slot)]
                if slot + transition.duration_slots != stop or transition.terminated != (stop == elapsed_slots):
                    raise ValueError("owner intervals must be contiguous through episode termination")
                remaining_costs.append(transition.cost)
                self.decisions[(owner, slot)].update({
                    "first_owner_decision": slot == slots[0],
                    "decision_interval_end_slot_exclusive": stop,
                    "decision_interval_cost": transition.cost,
                    "realized_remaining_cost": math.fsum(remaining_costs),
                    "terminal_interval": transition.terminated,
                })
                stop = slot
            _reconcile(math.fsum(remaining_costs), accounting.closed_transition_cost[owner])
        if set(by_owner) - accounting.total_cost.keys():
            raise ValueError("a recorded owner is absent from the cost ledger")


class _ReplayWorker(_CaseRunner):
    def __init__(self, checkpoint_root, inventory, archive, parent_hashes):
        super().__init__(checkpoint_root, inventory)
        self.archive = archive
        self.parent_hashes = parent_hashes
        if any(agent.learning_return_contract() is not None for _, agent, _ in self.models.values()):
            raise ValueError("the audit requires individual-return checkpoints")

    def replay(self, case):
        import torch
        from .run_learning_audit import model_fingerprint

        profile, index = case
        archive_path = _case_path(self.archive, case)
        payload = _read(archive_path)
        original = payload["result"]
        parent_case_hash = self.parent_hashes[archive_path.name]
        if payload["sha256"] != parent_case_hash or digest(original) != parent_case_hash:
            raise ValueError(f"archived case changed: {archive_path}")
        scene, seeds, load_seed = self.plan.case(profile, index)
        identity = {
            "profile": profile, "index": index, "episode_id": f"{profile}:validation:{index}",
            "scenario_fingerprint": scene.fingerprint,
            "server_load_sha256": digest(scene.server_load_trace) if scene.server_load_trace else None,
            "seeds": {**asdict(seeds), "server_load_seed": load_seed},
        }
        if (original["contract_sha256"] != PARENT_CONTRACT
                or any(original[key] != value for key, value in identity.items())):
            raise ValueError(f"replay physical identity differs: {case}")
        methods = {}
        with torch.inference_mode():
            for name, (encoder, agent, fingerprint) in self.models.items():
                counters = (agent.seen_transitions, agent.gradient_updates, len(agent.replay))
                audit = DecisionReturnAudit(agent)
                replay = _rollout(scene, encoder=encoder, channel_seed=seeds.channel_seed,
                                  agent=agent, audit=audit)
                previous = original["policies"][name]
                replay_hash = digest(replay)
                if replay_hash != digest(previous):
                    differs = [key for key, value in replay.items() if digest(value) != digest(previous[key])]
                    raise ValueError(f"original rollout parity failed: {case}, {name}, {differs}")
                if (counters != (agent.seen_transitions, agent.gradient_updates, len(agent.replay))
                        or model_fingerprint(agent) != fingerprint):
                    raise RuntimeError(f"replay changed training state for {name}")
                methods[name] = {
                    "original_rollout_sha256": replay_hash,
                    "model_sha256": fingerprint, "risk_weight": agent.config.effective_risk_weight,
                    "decisions": list(audit.decisions.values()),
                }
        return {**identity, "original_case_sha256": parent_case_hash, "models": methods}


_worker = None


def _initialize_worker(root, inventory, archive, hashes):
    global _worker
    _worker = _ReplayWorker(root, inventory, archive, hashes)


def _replay_case(case):
    return _worker.replay(case)


def _run(args):
    root, archive, output = (p.resolve() for p in (args.checkpoint_root, args.archive, args.output))
    for input_directory in (root, archive):
        if output.is_relative_to(input_directory) or input_directory.is_relative_to(output):
            raise ValueError("output must be disjoint from historical evidence")

    plan, inventory, protocol = _input_plan()
    base_contract, base_summary = (_read(archive / name) for name in ("contract.json", "summary.json"))
    if (digest(base_contract) != PARENT_CONTRACT or digest(base_summary) != PARENT_SUMMARY
            or digest(protocol) != base_contract["protocol_sha256"]
            or base_summary["status"] != "complete"
            or base_summary["training_executed"] or base_summary["test_split_accessed"]):
        raise ValueError("the replay requires the pinned complete validation archive")
    cases = [(p, i) for p in plan.profiles for i in range(plan.cases_per_profile)]
    hashes = base_summary["case_sha256"]
    if len(cases) != 400 or set(hashes) != {_case_path(archive, case).name for case in cases}:
        raise ValueError("original validation cohort is incomplete")
    names = {_model_name(row) for row in inventory["models"]}
    contract = {
        "protocol_schema_version": 1, "purpose": "frozen-sv-load-selected-action-return-audit",
        "original_contract_sha256": PARENT_CONTRACT, "original_summary_sha256": PARENT_SUMMARY,
        "original_protocol_sha256": base_contract["protocol_sha256"],
        "physical_validation_cases": len(cases), "models": sorted(names),
        "quantile_count": 51, "quantile_order": "native head, tau=(index+0.5)/51",
        "return_scope": "same owner, action slot through full drain, gamma=1",
        "parity": "canonical equality of complete learned rollout against archive",
        "evaluation_source_sha256": source_provenance()["source_sha256"],
        "evaluation_runtime": runtime_identity(),
        "training_executed": False, "main_training_started": False, "test_split_accessed": False,
    }
    contract_sha = digest(contract)
    _inspect_grid(root, inventory)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "active.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        contract_path = output / "contract.json"
        if not contract_path.exists():
            if any(path != lock for path in output.iterdir()):
                raise ValueError("choose a fresh output directory")
            _publish(contract_path, contract)
        elif digest(_read(contract_path)) != contract_sha:
            raise ValueError("existing replay output has a different identity")
        (output / "cases").mkdir(exist_ok=True)
        pending = [case for case in cases if not _case_path(output, case).exists()]
        if pending:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_initialize_worker,
                                     initargs=(root, inventory, archive, hashes)) as pool:
                for count, (case, result) in enumerate(zip(pending, pool.map(_replay_case, pending), strict=True), start=1):
                    result["contract_sha256"] = contract_sha
                    _publish(_case_path(output, case), {"sha256": digest(result), "result": result})
                    if count == 1 or count % 10 == 0 or count == len(pending):
                        print(f"Verified and saved replay cases: {count}/{len(pending)}", flush=True)
        decision_count = 0
        completed = {}
        for case in cases:
            path = _case_path(output, case)
            saved = _read(path)
            result = saved["result"]
            if (digest(result) != saved["sha256"] or result["contract_sha256"] != contract_sha
                    or result["original_case_sha256"] != hashes[path.name]
                    or (result["profile"], result["index"]) != case or set(result["models"]) != names):
                raise ValueError(f"saved replay case failed verification: {path}")
            completed[path.name] = saved["sha256"]
            decision_count += sum(len(model["decisions"]) for model in result["models"].values())
        if (source_provenance()["source_sha256"] != contract["evaluation_source_sha256"]
                or digest(_read(archive / "contract.json")) != PARENT_CONTRACT
                or digest(_read(archive / "summary.json")) != PARENT_SUMMARY):
            raise RuntimeError("replay source or archive identity changed during execution")
        _inspect_grid(root, inventory)
        result = {
            "status": "complete", "contract_sha256": contract_sha, "case_sha256": completed,
            "validation_cases": len(completed), "parity_verified_learned_rollouts": len(completed) * len(names),
            "decisions": decision_count, "fixed_policy_replays": 0,
            "training_executed": False, "main_training_started": False, "test_split_accessed": False,
        }
        summary_path = output / "summary.json"
        if not summary_path.exists():
            _publish(summary_path, result)
        elif digest(_read(summary_path)) != digest(result):
            raise ValueError("existing summary differs from verified cases")
        print(f"Complete: {result['parity_verified_learned_rollouts']} matching learned rollouts, "
              f"{decision_count} decisions. Summary: {summary_path}", flush=True)
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    _run(args)


if __name__ == "__main__":
    main()
