"""Evaluate the pinned twelve own-context checkpoints on new validation cases."""

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.contracts import model_contract
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.scenarios.generator import canonical_json
from risk_aware_v2x.scenarios.protocol import _unique_object
from .comparison_policies import comparison_policies
from .deadline_energy_metrics import METRIC, summarize_deadline_energy
from .own_context_protocol import FIXED_POLICY_NAMES
from .provenance import source_provenance
from .runtime_preflight import runtime_identity
from .session_journal import inspect_session
from .summarize_learning_audit import summarize_episodes
from .sv_load_protocol import PRODUCER_SOURCE_SHA256, SVLoadEvaluation, digest

CHECKPOINT_INVENTORY = Path(__file__).parent / "configs" / "sv_load_v1_checkpoints.json"
GREEDY = "minimum_estimated_combined_cost"
METRICS = ("mean_episode_total_cost", "cvar_episode_total_cost", METRIC,
           "deadline_compliance_fraction", "episode_mean_mec_workload_fraction_nonempty")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _publish(path, value):
    """Atomically publish on a local filesystem without replacing evidence."""
    data = canonical_json(value).encode("utf-8") + b"\n"
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except OSError:
            stream.close()
            pending.unlink()
            raise
    try:
        os.link(pending, path)
    finally:
        pending.unlink()


def _model_name(row):
    return f"{row['representation_variant']}/{row['algorithm']}/seed-{row['agent_seed']}"


def _input_plan():
    plan = SVLoadEvaluation()
    inventory = _read(CHECKPOINT_INVENTORY)
    expected_names = {
        f"{mode}/{algorithm}/seed-{seed}" for mode in plan.learner.variants
        for algorithm in plan.learner.learning.algorithms for seed in plan.learner.learning.agent_seeds
    }
    if (inventory["producer_source_sha256"] != PRODUCER_SOURCE_SHA256 or inventory["checkpoint_step"] != 50
            or len(inventory["models"]) != 12 or {_model_name(row) for row in inventory["models"]} != expected_names):
        raise ValueError("the frozen checkpoint inventory must contain the complete historical grid")
    protocol = {**plan.manifest(), "fixed_policy_names": FIXED_POLICY_NAMES, "checkpoint_inventory": inventory,
                "model_contract": model_contract(), "metric_names": METRICS,
                "policy_input": "historical cached observation and owner-local context",
                "method_superiority_assumed": False}
    return plan, inventory, protocol


def _inspect_grid(root, inventory):
    for row in inventory["models"]:
        directory = root / _model_name(row)
        contract = _read(directory / "contract.json")
        entries = inspect_session(directory, contract)
        final, validation = entries[-2:]
        if (len(entries) != 52 or validation["commit_sha256"] != row["last_commit_sha256"]
                or validation["metadata"]["phase"] != "validation" or validation["metadata"]["budget"] != 500
                or final["step_index"] != inventory["checkpoint_step"]
                or final["artifacts"]["agent.pt"] != row["checkpoint_sha256"]
                or final["metadata"]["model_sha256"] != row["model_sha256"]
                or contract["source_sha256"] != PRODUCER_SOURCE_SHA256
                or contract["runtime_identity"] != inventory["producer_runtime_identity"]
                or any(contract[key] != row[key] for key in ("representation_variant", "algorithm", "agent_seed"))):
            raise ValueError(f"{directory} is not the pinned completed source session")


def _phase_records(environment):
    """Read terminal telemetry after decisions have ended."""
    return [{
        "task_id": task.task_id, "user_vehicle_id": task.owner_vehicle_id,
        "arrival_slot": task.arrival_slot, "deadline_s": task.deadline_s,
        "completed_s": task.completion_time_s, "deadline_missed": task.deadline_missed,
        "initial_executor": task.initial_target_kind, "initial_target_id": task.initial_target_id,
        "final_executor": task.final_executor_kind, "final_executor_id": task.final_executor_id,
        "required_cpu_cycles": task.required_cpu_cycles, "fallback": task.fallback_used,
        "latency_s": asdict(environment.ledgers[task.task_id].latency),
        "mobile_energy_j": asdict(environment.ledgers[task.task_id].energy),
        "total_cost": environment.ledgers[task.task_id].total_cost,
    } for task in environment.tasks.values()]


def _rollout(scene, *, encoder, channel_seed, agent=None, fixed_policy=None, audit=None):
    if (agent is None) == (fixed_policy is None):
        raise ValueError("exactly one policy is required")
    if audit is not None and agent is None:
        raise ValueError("return audit requires a learned policy")
    environment = scene.environment()
    adapter = OwnIssuedDecisionAdapter(environment, encoder)
    adapter.reset(seed=channel_seed)
    decisions = []
    while not environment.terminated:
        raw = adapter.raw_observations
        encoded = adapter.observations if agent is not None else {}
        actions = ({uid: agent.act(obs, epsilon=0.) for uid, obs in encoded.items()}
                   if agent is not None else {uid: fixed_policy.act(obs) for uid, obs in raw.items()})
        for uid, action in actions.items():
            obs = raw[uid]
            selected = obs.mec if action == 0 else obs.servers[action - 1].record
            server_records = [server.record for server, valid in zip(obs.servers, obs.action_mask[1:], strict=True)
                              if valid]
            true_service_hz, true_available_hz = None, None
            if action != 0:
                server = environment.server_vehicles[selected.server_vehicle_id]
                true_service_hz = server.cpu_capacity_hz - server.min_self_reserved_cpu_hz - server.self_workload_cpu_hz
                true_available_hz = server.available_service_cpu_hz
            decisions.append({
                "task_id": obs.task_id, "slot": environment.slot, "action": action,
                "snapshot_age_s": obs.snapshot_age_s, "valid_sv_count": len(server_records),
                "selected_cached_cpu_hz": selected.available_cpu_hz,
                "selected_cached_queue_cycles": selected.queue_workload_cycles,
                "selected_sv_true_service_hz_at_decision": true_service_hz,
                "selected_sv_true_available_hz_at_decision": true_available_hz,
            })
            if audit is not None:
                audit.record_decision(obs, encoded[uid], decisions[-1])
        step = adapter.step(actions)
        if audit is not None:
            audit.record_transitions(step.transitions)
    outcomes = _phase_records(environment)
    metrics = terminal_metrics(environment)
    if not math.isclose(math.fsum(adapter.accounting.total_cost.values()), metrics["total_cost"],
                        rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("episode cost ledger does not reconcile")
    if len(decisions) != len(outcomes) or len({d["task_id"] for d in decisions}) != len(outcomes):
        raise RuntimeError("each offered task must receive exactly one initial selection")
    proof = adapter.episode_boundary_metadata()
    if audit is not None:
        audit.finish(adapter.accounting, environment.slot)
    return {"metrics": metrics, "elapsed_slots": environment.slot, "terminal_proof": proof,
            "decisions": decisions, "tasks": outcomes, "interruptions": [
                asdict(event) for event in environment.events if event.kind == "v2v_interrupted"]}


class _CaseRunner:
    def __init__(self, checkpoint_root, inventory):
        import torch
        from risk_aware_v2x.agents.neural import NeuralCostAgent
        from .run_learning_audit import model_fingerprint

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.plan = SVLoadEvaluation()
        self.models = {}
        self.fixed_encoder = self.plan.learner.encoder_for("own_issued_context", max_server_vehicles=4)
        for row in inventory["models"]:
            name = _model_name(row)
            path = checkpoint_root / name / "steps/000050/agent.pt"
            if _sha(path) != row["checkpoint_sha256"]:
                raise ValueError(f"checkpoint bytes changed for {name}")
            encoder = self.plan.learner.encoder_for(row["representation_variant"], max_server_vehicles=4)
            agent, metadata = NeuralCostAgent.load_checkpoint(path, encoder)
            expected_config = self.plan.learner.learning.agent_configuration(row["algorithm"])
            if (agent.seed != row["agent_seed"] or agent.config != expected_config
                    or metadata["completed_training_episodes"] != 500
                    or model_fingerprint(agent) != row["model_sha256"]):
                raise ValueError(f"checkpoint does not match the pinned model {name}")
            agent.online.eval()
            self.models[name] = (encoder, agent, row["model_sha256"])

    def run(self, profile, index, contract_sha256):
        import torch
        from .run_learning_audit import model_fingerprint

        scene, seeds, load_seed = self.plan.case(profile, index)
        kwargs = {"channel_seed": seeds.channel_seed}
        fixed, fixed_config = comparison_policies(scene.configuration, scene.users, scene.servers,
                                                  seed=seeds.policy_seed)
        with torch.inference_mode():
            results = {}
            for name, (encoder, agent, fingerprint) in self.models.items():
                counters = (agent.seen_transitions, agent.gradient_updates, len(agent.replay))
                results[name] = _rollout(scene, encoder=encoder, agent=agent, **kwargs)
                if (counters != (agent.seen_transitions, agent.gradient_updates, len(agent.replay))
                        or model_fingerprint(agent) != fingerprint):
                    raise RuntimeError(f"evaluation changed model weights or learning counters for {name}")
            for name, policy in fixed.items():
                results[name] = _rollout(scene, encoder=self.fixed_encoder, fixed_policy=policy, **kwargs)
        return {"contract_sha256": contract_sha256, "profile": profile, "index": index,
                "episode_id": f"{profile}:validation:{index}", "scenario_fingerprint": scene.fingerprint,
                "server_load_sha256": digest(scene.server_load_trace) if scene.server_load_trace else None,
                "seeds": {**asdict(seeds), "server_load_seed": load_seed},
                "fixed_policy_configuration": fixed_config, "policies": results}


_CASE_RUNNER = None


def _worker_init(root, inventory):
    global _CASE_RUNNER
    _CASE_RUNNER = _CaseRunner(root, inventory)


def _worker(case, contract_sha256):
    return _CASE_RUNNER.run(*case, contract_sha256)


def _case_path(output, case):
    profile, index = case
    return output / "cases" / f"{profile}-{index:02}.json"


def _run_cases(output, root, inventory, pending, contract_sha256, workers):
    # Bound in-flight results and write completed cases before waiting on slow cases.
    cases = iter(pending)
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(root, inventory)) as pool:
        running = {}

        def enqueue():
            case = next(cases, None)
            if case is not None:
                running[pool.submit(_worker, case, contract_sha256)] = case

        for _ in range(workers):
            enqueue()
        completed = 0
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for job in done:
                case = running.pop(job)
                result = job.result()
                _publish(_case_path(output, case), {"sha256": digest(result), "result": result})
                completed += 1
                if completed == 1 or completed % 10 == 0 or completed == len(pending):
                    print(f"Committed validation cases this run: {completed}/{len(pending)}", flush=True)
                enqueue()


def _checked_case(path, identity, contract_sha256, expected_methods, plan):
    payload = _read(path)
    result = payload["result"]
    profile, index = identity
    scene, seeds, load_seed = plan.case(profile, index)
    if (payload["sha256"] != digest(result) or result["contract_sha256"] != contract_sha256
            or (result["profile"], result["index"]) != identity
            or result["episode_id"] != f"{profile}:validation:{index}"
            or result["scenario_fingerprint"] != scene.fingerprint
            or result["server_load_sha256"] != (digest(scene.server_load_trace) if scene.server_load_trace else None)
            or result["seeds"] != {**asdict(seeds), "server_load_seed": load_seed}
            or set(result["policies"]) != expected_methods):
        raise ValueError(f"invalid or changed validation case: {path}")
    return result


def _window_summary(episodes, bounds):
    windows = []
    for start, stop in zip(bounds, bounds[1:]):
        tasks = [task for e in episodes for task in e["tasks"] if start <= task["arrival_slot"] < stop]
        on_time = sum(not task["deadline_missed"] for task in tasks)
        energy = math.fsum(value for task in tasks for value in task["mobile_energy_j"].values())
        windows.append({"arrival_slots": [start, stop], "tasks": len(tasks), "on_time": on_time,
                        "mobile_energy_j": energy, METRIC: energy / on_time if on_time else None,
                        "deadline_compliance_fraction": on_time / len(tasks) if tasks else None})
    return windows


def _summarize(output, plan, cases, contract_sha256, names):
    rows = {}
    hashes = {}
    for profile in plan.profiles:
        episodes = {name: [] for name in sorted(names)}
        for case in cases:
            if case[0] != profile:
                continue
            path = _case_path(output, case)
            result = _checked_case(path, case, contract_sha256, names, plan)
            hashes[path.name] = digest(result)
            for name, entry in result["policies"].items():
                episodes[name].append({"episode_id": result["episode_id"], **entry})
        rows[profile] = {}
        for name, records in episodes.items():
            s = summarize_episodes(records, alpha=plan.base.cvar_alpha)
            d = summarize_deadline_energy(records)
            rows[profile][name] = {
                **s, "deadline_energy": d,
                "arrival_windows": _window_summary(records, plan.arrival_windows_slots),
            }
    return {"status": "complete", "contract_sha256": contract_sha256,
            "training_executed": False, "test_split_accessed": False,
            "validation_cases": len(cases), "physical_episode_executions": len(cases) * len(names),
            "case_sha256": hashes, "profiles": rows,
            **_comparisons(plan, rows)}


def _metrics(row):
    return {key: (row["episode_cost_risk"][key] if key in row["episode_cost_risk"]
                  else row["deadline_energy"][key]) for key in METRICS}


def _differences(candidate, control):
    return {key: candidate[key] - control[key] if None not in (candidate[key], control[key]) else None
            for key in METRICS}


def _stats(values):
    defined = all(value is not None for value in values)
    return {"by_seed": values, "mean": mean(values) if defined else None,
            "sample_sd": stdev(values) if defined else None}


def _comparisons(plan, rows):
    groups, interactions = {}, {}
    seeds = plan.learner.learning.agent_seeds
    for profile, methods in rows.items():
        groups[profile] = {}
        for mode in plan.learner.variants:
            for algo in plan.learner.learning.algorithms:
                stem = f"{mode}/{algo}"
                raw = [_metrics(methods[f"{stem}/seed-{seed}"]) for seed in seeds]
                diffs = [_differences(row, _metrics(methods[GREEDY])) for row in raw]
                groups[profile][stem] = {
                    "agent_seeds": seeds,
                    "metrics": {key: _stats([row[key] for row in raw]) for key in METRICS},
                    "minus_greedy": {key: _stats([row[key] for row in diffs]) for key in METRICS},
                }
    for stress, control in plan.static_comparisons:
        interactions[stress] = {"control_profile": control, "gap_change_by_method": {}}
        for stem, group in groups[stress].items():
            c = groups[control][stem]
            interactions[stress]["gap_change_by_method"][stem] = {
                key: _stats([a - b if None not in (a, b) else None for a, b in zip(
                    group["minus_greedy"][key]["by_seed"], c["minus_greedy"][key]["by_seed"], strict=True)])
                for key in METRICS
            }
    primary = [_differences(_metrics(rows["nominal"][f"own_issued_context/qr_dqn_cvar/seed-{seed}"]),
                            _metrics(rows["nominal"][f"zero_context/qr_dqn_cvar/seed-{seed}"])) for seed in seeds]
    return {"seed_groups": groups, "stress_control_interactions": interactions,
            "primary_nominal_own_minus_zero": {key: _stats([row[key] for row in primary])
                                               for key in METRICS[:2]}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    plan, inventory, protocol = _input_plan()
    if args.plan:
        print(json.dumps({"protocol_sha256": digest(protocol), **protocol}, indent=2))
        return
    if not args.checkpoint_root or not args.output or args.workers < 1:
        parser.error("--evaluate requires --checkpoint-root, --output and a positive worker count")
    root, output = args.checkpoint_root.resolve(), args.output.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        parser.error("output and historical checkpoint directory must be disjoint")
    if not root.is_dir():
        parser.error("checkpoint root does not exist")
    provenance = source_provenance()
    contract = {"protocol_sha256": digest(protocol), "protocol": protocol,
                "evaluation_source_sha256": provenance["source_sha256"],
                "evaluation_runtime": runtime_identity()}
    contract_sha256 = digest(contract)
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
        elif digest(_read(contract_path)) != contract_sha256:
            raise ValueError("existing output uses a different source, runtime or protocol")
        (output / "cases").mkdir(exist_ok=True)
        cases = [(p, i) for p in plan.profiles for i in range(plan.cases_per_profile)]
        names = {*(_model_name(row) for row in inventory["models"]), *FIXED_POLICY_NAMES}
        pending = []
        for case in cases:
            path = _case_path(output, case)
            if path.exists():
                _checked_case(path, case, contract_sha256, names, plan)
            else:
                pending.append(case)
        if pending:
            _run_cases(output, root, inventory, pending, contract_sha256, args.workers)
        if source_provenance()["source_sha256"] != contract["evaluation_source_sha256"]:
            raise RuntimeError("scientific source changed during evaluation")
        _inspect_grid(root, inventory)
        report_path = output / "summary.json"
        report = _summarize(output, plan, cases, contract_sha256, names)
        if not report_path.exists():
            _publish(report_path, report)
        elif digest(_read(report_path)) != digest(report):
            raise ValueError("existing summary differs from committed validation cases")
        print(json.dumps({"status": report["status"], "report": str(report_path),
                          "physical_episode_executions": report["physical_episode_executions"]}))
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
