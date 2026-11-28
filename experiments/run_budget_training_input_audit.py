"""Fixed training-only diagnostics of complete budget journals; never resume.

Initial/final networks see the same tasks from the last K complete training
episodes. Reconstruct replay chronology using the ring cursor and episode
transition counts, then order samples by episode/user/task. Validation files
are read only by the immutable-journal integrity scan, not by analytics.
"""
import argparse
import bisect
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch

from risk_aware_v2x.agents.neural import NeuralCostAgent, encoder_signature
from risk_aware_v2x.agents.updates import masked_cost_actions
from risk_aware_v2x.contracts import model_contract
from risk_aware_v2x.entities._validation import require_positive_int
from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol
from .input_statistics import describe_values
from .learning_budget_protocol import LearningBudgetProtocol, DEFAULT_LEARNING_BUDGET_PROTOCOL, DEFAULT_BUDGET_SCENARIO_PROTOCOL
from .learning_runtime import deterministic_cpu
from .provenance import source_provenance
from .run_learning_audit import model_fingerprint
from .run_learning_budget_session import RUN_KIND, PROGRESS_KEYS, _check_updates
from .run_resumable_development import _canonical, _digest, _progress, _validate_progress
from .run_return_scope_audit import _same_state
from .run_training_input_audit import _agent_state, _global_state, audit_agent_inputs
from .session_journal import inspect_session
from .runtime_preflight import runtime_identity


DIAGNOSTIC_VERSION = 1


def _read(path):
    from .learning_budget_results import _read as read
    return read(path)


def _save(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _contract(contract, plan, scenes, expected_source=None):
    variant, algorithm, seed = (contract[name] for name in ("representation_variant", "algorithm", "agent_seed"))
    if variant not in plan.variants or algorithm not in plan.learning.algorithms or seed not in plan.learning.agent_seeds:
        raise ValueError("undeclared model identity")
    config = plan.learning.agent_configuration(algorithm)
    encoder = plan.encoder_for(variant, max_server_vehicles=scenes.profile(plan.learning.training_profile).max_server_vehicle_slots)
    expected = {"purpose": RUN_KIND, "session_schema_version": 1,
        "model_contract": model_contract(), "learning_budget_protocol_sha256": plan.fingerprint,
        "scenario_protocol_sha256": scenes.fingerprint,
        "learning_budget_protocol": json.loads(_canonical(asdict(plan))),
        "scenario_protocol": json.loads(_canonical(asdict(scenes))),
        "agent_configuration": json.loads(_canonical(asdict(config))), "encoder": json.loads(_canonical(encoder_signature(encoder))),
        "representation_contract": plan.variant_contract(variant), "return_scope": "individual",
        "learning_return_contract": None, "training_behavior": "standard-learned-epsilon",
        "updates_per_new_transition": 1, "warmup_counting": "total-transitions", "selection_rule": plan.selection_rule,
        "centralized_controller": False, "main_training_started": False, "test_split_accessed": False,
        "training_sequence": [asdict(scenes.episode_seeds("train", i)) for i in range(plan.learning.training_episodes)],
        "validation_sequence": [asdict(scenes.episode_seeds("validation", i)) for i in range(plan.learning.validation_cases)]}
    if any(contract.get(key) != value for key, value in expected.items()):
        raise ValueError("budget diagnostic requires the declared individual-return scientific contract")
    source = contract["source_sha256"]
    if not isinstance(source, str) or len(source) != 64 or any(c not in "0123456789abcdef" for c in source):
        raise ValueError("invalid archived source")
    if expected_source is not None and source != expected_source:
        raise ValueError("archived source differs from the explicitly declared source")
    return config, encoder


def training_records(session, entries, contract, plan, config):
    """Validate chunk/budget boundaries and read only training-report analytics."""
    records, trace, validated = [], [], []
    previous = None
    for index, entry in enumerate(entries):
        meta = entry["metadata"]
        _validate_progress(meta)
        phase = meta["phase"]
        if set(meta) != {"phase", *PROGRESS_KEYS} | ({"budget"} if phase == "validation" else set()):
            raise ValueError("unexpected progress metadata")
        if index == 0:
            if phase != "initialized" or any(meta[k] != 0 for k in PROGRESS_KEYS[:5]) or meta["model_sha256"] != meta["initial_model_sha256"]:
                raise ValueError("invalid initialized state")
            if _read(session / "steps" / f'{entry["step_index"]:06d}' / "report.json").get("purpose") != RUN_KIND:
                raise ValueError("invalid initialization report")
        elif phase == "validation":
            # Inspect only committed boundary metadata. No validation outcomes
            # or actions enter any diagnostic computation.
            if (len(validated) >= len(plan.budgets) or meta.get("budget") != plan.budgets[len(validated)]
                    or meta["budget"] != len(records)
                    or any(meta[k] != previous[k] for k in PROGRESS_KEYS)):
                raise ValueError("invalid frozen-validation boundary")
            validated.append(meta["budget"])
        elif phase == "training_chunk":
            completed = len(records)
            if completed in plan.budgets and completed not in validated:
                raise ValueError("training crossed a missing validation boundary")
            limit = plan.next_budget(completed)
            report = _read(session / "steps" / f'{entry["step_index"]:06d}' / "report.json")
            items = report.get("episodes")
            if (limit is None or not isinstance(items, list) or not items
                    or len(items) > plan.checkpoint_interval_episodes or completed + len(items) > limit):
                raise ValueError("invalid training chunk")
            clock, seen, updates = (previous[k] for k in ("training_slots", "seen_transitions", "gradient_updates"))
            for item in items:
                episode, number = item["episode"], len(records)
                elapsed = require_positive_int("elapsed_slots", episode["elapsed_slots"])
                count = episode["transition_count"]
                manifest = item["scenario_manifest"]
                owners = {(task["owner_vehicle_id"], task["task_id"]) for task in manifest["tasks"]}
                actions = episode["actions"]
                if (episode["training"] is not True or episode["seeds"] != contract["training_sequence"][number]
                        or episode["episode_id"] != f'{plan.learning.training_profile}:train:{number}'
                        or episode["environment_seed"] != episode["seeds"]["channel_seed"]
                        or episode["training_slots_before"] != clock or episode["training_slots_after"] != clock + elapsed
                        or episode["metrics"]["cost_model_version"] != model_contract()["cost_model_version"]
                        or episode["metrics"]["arrived_tasks"] != episode["metrics"]["completed_tasks"]
                        or episode["metrics"]["completed_tasks"] != count or count != len(owners) or len(actions) != count
                        or {(a["user_vehicle_id"], a["task_id"]) for a in actions} != owners
                        or "training_behavior" in episode or any("behavior_source" in a for a in actions)):
                    raise ValueError("invalid training episode identity/accounting/action cohort")
                if _digest(manifest) != episode["scenario_fingerprint"]:
                    raise ValueError("training manifest fingerprint mismatch")
                seen, updates = _check_updates(episode, seen_before=seen, updates_before=updates, config=config)
                clock += elapsed
                records.append({"episode_index": number, "transition_count": count, "owners": owners,
                    "episode_id": episode["episode_id"], "seeds": episode["seeds"],
                    "scenario_fingerprint": episode["scenario_fingerprint"]})
                trace.extend(episode["updates"])
            if (meta["training_slots"] != clock or meta["seen_transitions"] != seen or meta["gradient_updates"] != updates
                    or meta["replay_size"] != min(seen, config.replay_capacity)):
                raise ValueError("training learner counters mismatch")
        else:
            raise ValueError("unexpected budget phase")
        expected_artifacts = {"report.json"} if phase == "validation" else {"report.json", "agent.pt"}
        if set(entry["artifacts"]) != expected_artifacts or meta["completed_training_episodes"] != len(records):
            raise ValueError("phase/artifact/progress mismatch")
        if previous and meta["initial_model_sha256"] != previous["initial_model_sha256"]:
            raise ValueError("initial model changed")
        previous = meta
    if len(records) != plan.learning.training_episodes or validated != list(plan.budgets):
        raise ValueError("diagnostic requires a complete fixed-budget chain")
    return records, trace


def select_training_cohort(agent, records, *, cohort_episodes):
    """Map insertion ordinals to episodes; require every last-K task present."""
    require_positive_int("cohort_episodes", cohort_episodes)
    if cohort_episodes > len(records):
        raise ValueError("cohort exceeds training episode count")
    ends, total = [], 0
    for record in records:
        total += record["transition_count"]
        ends.append(total)
    if total != agent.seen_transitions:
        raise ValueError("replay/history transition count mismatch")
    stored = tuple(agent.replay)
    if len(stored) != min(total, agent.replay.capacity) or agent.replay._next != total % agent.replay.capacity:
        raise ValueError("invalid replay ring")
    cursor = agent.replay._next
    chronological = stored[cursor:] + stored[:cursor] if total >= agent.replay.capacity else stored
    first_episode = len(records) - cohort_episodes
    expected = {(i, uid, task) for i in range(first_episode, len(records)) for uid, task in records[i]["owners"]}
    selected = {}
    for offset, sample in enumerate(chronological, total - len(stored)):
        episode = bisect.bisect_right(ends, offset)
        obs = sample.observation
        key = (episode, obs.user_vehicle_id, obs.task_id)
        if episode >= first_episode:
            if key not in expected or key in selected:
                raise ValueError("replay task/episode mapping mismatch")
            selected[key] = sample
    if set(selected) != expected or not expected:
        raise ValueError("complete declared training cohort is not retained; do not shrink or resample it")
    keys = tuple(sorted(expected))
    identity = {"rule": "all-tasks-last-K-complete-training-episodes-episode-user-task-order",
        "cohort_episodes": cohort_episodes, "episode_indices": list(range(first_episode, len(records))),
        "keys": [list(key) for key in keys], "episodes": [
            {k: records[i][k] for k in ("episode_index", "episode_id", "seeds", "scenario_fingerprint")}
            for i in range(first_episode, len(records))]}
    identity["cohort_identity_sha256"] = _digest(identity)
    return tuple(selected[key] for key in keys), identity


def quantile_decision_diagnostics(agent, samples):
    """Descriptive training-replay ranking/crossing/Bellman residuals, no act()."""
    before, global_before = _agent_state(agent), _global_state()
    crossing = pairs = negative = atoms_count = changes = active_changes = replay_disagreements = multiple_actions = 0
    residuals, terminal_residuals = [], []
    with deterministic_cpu(), torch.no_grad():
        for start in range(0, len(samples), agent.config.batch_size):
            batch = samples[start:start + agent.config.batch_size]
            values = torch.tensor([s.observation.values for s in batch], dtype=torch.float32)
            masks = torch.tensor([s.observation.action_mask for s in batch], dtype=torch.bool)
            multiple_actions += int((masks.sum(dim=1) > 1).sum())
            atoms = agent.online(values)
            valid = atoms[masks]
            if not bool(torch.isfinite(valid).all()):
                raise ValueError("non-finite valid-action atoms")
            crossing += int((valid[:, :-1] > valid[:, 1:]).sum())
            pairs += valid.shape[0] * (valid.shape[1] - 1)
            negative += int((valid < 0.).sum())
            atoms_count += valid.numel()
            mean = masked_cost_actions(atoms, masks, alpha=agent.config.alpha, risk_weight=0.)
            half = masked_cost_actions(atoms, masks, alpha=agent.config.alpha, risk_weight=.5)
            actual = masked_cost_actions(atoms, masks, alpha=agent.config.alpha, risk_weight=agent.config.effective_risk_weight)
            for choice in (mean, half, actual):
                if not bool(masks[torch.arange(len(batch)), choice].all()):
                    raise ValueError("diagnostic selected a masked action")
            changes += int((mean != half).sum())
            active_changes += int((mean != actual).sum())
            actions = torch.tensor([s.action for s in batch])
            replay_disagreements += int((actual != actions).sum())
            chosen = atoms[torch.arange(len(batch)), actions]
            targets = agent.targets(batch)
            residuals.extend((chosen.mean(dim=1) - targets.mean(dim=1)).tolist())
            for row, sample in enumerate(batch):
                if sample.bootstrap_discount == 0.:
                    expected = torch.tensor(sample.discounted_cost, dtype=targets.dtype)
                    if not bool(torch.equal(targets[row], expected.expand_as(targets[row]))):
                        raise ValueError("terminal target differs from the recorded interval cost")
                    terminal_residuals.extend((chosen[row] - targets[row]).tolist())
    if not _same_state(before, _agent_state(agent)) or not _same_state(global_before, _global_state()):
        raise RuntimeError("quantile diagnostics mutated learner/RNG/settings")
    return {"observations": len(samples), "valid_action_atom_count": atoms_count,
        "negative_valid_action_atoms": negative, "negative_atom_fraction": negative / atoms_count if atoms_count else None,
        "adjacent_quantile_pairs": pairs, "crossing_pairs": crossing,
        "adjacent_crossing_fraction": crossing / pairs if pairs else None,
        "half_risk_vs_mean_action_disagreements": changes,
        "multiple_valid_action_observations": multiple_actions,
        "half_risk_vs_mean_disagreement_fraction_when_choice_exists": changes / multiple_actions if multiple_actions else None,
        "configured_risk_vs_mean_action_disagreements": active_changes,
        "current_configured_choice_vs_historical_replay_action_disagreements": replay_disagreements,
        "signed_mean_prediction_minus_bootstrap_target": describe_values(residuals),
        "terminal_atom_prediction_minus_recorded_cost": describe_values(terminal_residuals),
        "mutation_checks": {"learner_unchanged": True, "global_rng_and_settings_unchanged": True},
        "interpretation": "Crossings and bootstrap residuals are numerical descriptions, not empirical return calibration or convergence. Historical actions include exploration and earlier network states."}


def audit_budget_training_session(*, session_directory, plan, scenarios, cohort_episodes=20, expected_source=None, output_path=None):
    session = Path(session_directory)
    destination = None if output_path is None else Path(output_path)
    if destination is not None and (destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(session.resolve())):
        raise ValueError("choose a fresh diagnostic path outside the source session")
    global_before = _global_state()
    plan.validate_against(scenarios)
    contract = _read(session / "contract.json")
    config, encoder = _contract(contract, plan, scenarios, expected_source)
    entries = inspect_session(session, contract)
    records, trace = training_records(session, entries, contract, plan, config)
    checkpoints = [entry for entry in entries if "agent.pt" in entry["artifacts"]]
    agents = []
    for entry in (checkpoints[0], checkpoints[-1]):
        agent, saved = NeuralCostAgent.load_checkpoint(session / "steps" / f'{entry["step_index"]:06d}' / "agent.pt", encoder)
        meta = entry["metadata"]
        if (saved != {"run_kind": RUN_KIND, "session_contract_sha256": _digest(contract), "step_index": entry["step_index"], **meta}
                or agent.config != config or agent.seed != contract["agent_seed"] or model_fingerprint(agent) != meta["model_sha256"]
                or _progress(agent, meta["completed_training_episodes"], meta["training_slots"], meta["initial_model_sha256"]) != {k: meta[k] for k in PROGRESS_KEYS}):
            raise ValueError("checkpoint identity/progress mismatch")
        agents.append(agent)
    frozen = [_agent_state(agent) for agent in agents]
    samples, cohort = select_training_cohort(agents[-1], records, cohort_episodes=cohort_episodes)
    networks = [{"input_audit": audit_agent_inputs(agent, samples, encoder.feature_names),
                 "quantile_decisions": quantile_decision_diagnostics(agent, samples)} for agent in agents]
    if not all(_same_state(before, _agent_state(agent)) for before, agent in zip(frozen, agents, strict=True)):
        raise RuntimeError("budget diagnostics mutated learner")
    if entries != inspect_session(session, contract) or not _same_state(global_before, _global_state()):
        raise RuntimeError("budget diagnostic mutated journal/RNG/settings")
    report = {"diagnostic_schema_version": DIAGNOSTIC_VERSION, "purpose": "budget-training-cohort-diagnostics-not-training",
        "representation_variant": contract["representation_variant"], "algorithm": contract["algorithm"], "agent_seed": contract["agent_seed"],
        "archived_session": {"source_sha256": contract["source_sha256"], "runtime_identity": contract["runtime_identity"],
            "contract_sha256": _digest(contract), "last_commit_sha256": entries[-1]["commit_sha256"],
            "initial_checkpoint_sha256": checkpoints[0]["artifacts"]["agent.pt"], "final_checkpoint_sha256": checkpoints[-1]["artifacts"]["agent.pt"]},
        "auditor": {"provenance": source_provenance(), "runtime_identity": runtime_identity()},
        "cohort": cohort, "replay": {"retained": len(agents[-1].replay), "seen": agents[-1].seen_transitions,
            "selected": len(samples), "ring_cursor": agents[-1].replay._next, "complete_training_replay": len(agents[-1].replay) == agents[-1].seen_transitions},
        "initial_network": networks[0], "final_network": networks[1],
        "training_updates": {"count": len(trace), "loss": describe_values(u["loss"] for u in trace),
            "pre_clipping_gradient_norm": describe_values(u["gradient_norm_before_clip"] for u in trace),
            "above_clip_limit": sum(u["gradient_norm_before_clip"] > config.max_grad_norm for u in trace),
            "target_refreshes": sum(u["target_synchronized"] for u in trace)},
        "flags": {"training_executed": False, "evaluation_executed": False, "validation_analytics_used": False,
            "test_split_accessed": False, "feature_scales_changed": False, "method_changed": False},
        "mutation_checks": {"learners_unchanged": True, "source_journal_unchanged": True, "global_rng_and_settings_unchanged": True},
        "limits": ["Same task keys across arms do not imply equal observations/actions/costs; each model used its own training trajectory.",
                   "Fixed-cohort loss is retrospective, not the historical minibatch loss or a generalization estimate.",
                   "Bootstrap-target residuals and quantile crossings do not establish calibration against independent realized returns.",
                   "Read-only checkpoint loading is not experiment resume or a cross-platform bitwise training claim."]}
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        _save(destination, report)
    return report


def run_budget_training_input_study(*, study_directory, output_directory, plan=None, scenarios=None, cohort_episodes=20, expected_source=None):
    require_positive_int("cohort_episodes", cohort_episodes)
    plan = plan or LearningBudgetProtocol.load(DEFAULT_LEARNING_BUDGET_PROTOCOL)
    scenarios = scenarios or DevelopmentProtocol.load(DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    plan.validate_against(scenarios)
    study, output = Path(study_directory), Path(output_directory)
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(study.resolve()):
        raise ValueError("choose a fresh diagnostic output outside the study")
    output.mkdir(parents=True, exist_ok=False)
    source_identity = runtime = cohort_identity = None
    reports = []
    for variant in plan.variants:
        for algorithm in plan.learning.algorithms:
            for seed in plan.learning.agent_seeds:
                session = study / variant / algorithm / f"seed-{seed}"
                path = output / f"{variant}-{algorithm}-seed-{seed}.json"
                result = audit_budget_training_session(session_directory=session, plan=plan, scenarios=scenarios,
                    cohort_episodes=cohort_episodes, expected_source=expected_source, output_path=path)
                archived, cohort = result["archived_session"], result["cohort"]["cohort_identity_sha256"]
                if source_identity is None:
                    source_identity, runtime, cohort_identity = archived["source_sha256"], archived["runtime_identity"], cohort
                if archived["source_sha256"] != source_identity or archived["runtime_identity"] != runtime or cohort != cohort_identity:
                    raise ValueError("source/runtime/declared training task cohort differs across arms; preserve partial diagnostics")
                reports.append({"representation_variant": variant, "algorithm": algorithm, "agent_seed": seed,
                    "path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "selected_samples": result["replay"]["selected"]})
                print(f"Verified training-only diagnostic {len(reports)}/{len(plan.variants)*len(plan.learning.algorithms)*len(plan.learning.agent_seeds)}: {variant}/{algorithm}/{seed}", flush=True)
    manifest = {"purpose": "complete-budget-training-input-diagnostic-study", "diagnostic_schema_version": DIAGNOSTIC_VERSION,
        "cohort_episodes": cohort_episodes, "cohort_identity_sha256": cohort_identity,
        "learning_budget_protocol_sha256": plan.fingerprint, "scenario_protocol_sha256": scenarios.fingerprint,
        "archived_source_sha256": source_identity, "archived_runtime": runtime, "auditor_provenance": source_provenance(),
        "reports": reports, "training_executed": False, "evaluation_executed": False,
        "validation_analytics_used": False, "test_split_accessed": False, "method_changed": False}
    _save(output / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cohort-episodes", type=int, default=20)
    parser.add_argument("--expected-archive-source-sha256")
    args = parser.parse_args(argv)
    result = run_budget_training_input_study(study_directory=args.study_dir, output_directory=args.output_dir,
        cohort_episodes=args.cohort_episodes, expected_source=args.expected_archive_source_sha256)
    print(json.dumps({"reports": len(result["reports"]), "cohort_episodes": result["cohort_episodes"], "training_executed": False}))


if __name__ == "__main__":
    main()
