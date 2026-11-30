"""Read-only own-context journal verification and complete-grid development results.

No trajectory generation, tensor deserialization, learner, RNG or test access.
Incomplete grids expose progress only; the primary endpoint remains cost.
"""

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from statistics import stdev

from risk_aware_v2x.agents.neural import encoder_signature
from risk_aware_v2x.contracts import model_contract
from risk_aware_v2x.entities._validation import require_non_negative_float
from .deadline_energy_metrics import DEFINITION, METRIC, summarize_deadline_energy
from .learning_budget_results import _episode_identity, _read, _validation_reports
from .own_context_protocol import OwnContextProtocol, DEFAULT_OWN_CONTEXT_PROTOCOL, DEFAULT_BUDGET_SCENARIO_PROTOCOL, FIXED_POLICY_NAMES
from .provenance import source_provenance
from .run_own_context_session import RUN_KIND, REFERENCE_KIND, _check_boundary
from .run_resumable_development import _canonical
from .session_journal import inspect_session
from .summarize_learning_audit import summarize_episodes
from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol

GREEDY = "minimum_estimated_combined_cost"


def _same(left, right):
    # Canonical JSON preserves Boolean/integer distinctions in contracts/proofs.
    return _canonical(left) == _canonical(right)


def _plans(protocol, scenarios):
    plan = protocol if protocol is not None else OwnContextProtocol.load(DEFAULT_OWN_CONTEXT_PROTOCOL)
    scenes = scenarios if scenarios is not None else DevelopmentProtocol.load(DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    if not isinstance(plan, OwnContextProtocol):
        raise TypeError("own-context collection requires OwnContextProtocol")
    plan.validate_against(scenes)
    return plan, scenes


def _source_digest(source):
    if not isinstance(source, str) or re.fullmatch(r"[0-9a-f]{64}", source) is None:
        raise ValueError("a recorded producer source digest is required")


def _identity(source, runtime):
    _source_digest(source)
    text_fields = {"python_version", "python_full_version", "python_implementation", "platform_system", "machine", "torch_version", "numpy_version", "device"}
    if (not isinstance(runtime, dict) or set(runtime) != text_fields | {"torch_threads", "deterministic_algorithms"}
            or any(not isinstance(runtime[key], str) or not runtime[key] for key in text_fields)
            or runtime["device"] != "cpu" or type(runtime["torch_threads"]) is not int or runtime["torch_threads"] != 1
            or runtime["deterministic_algorithms"] is not True):
        raise ValueError("a recorded producer runtime identity is required")


def _accounting(episode):
    accounting = episode["accounting"]
    for total, prefix, closed in (("total_cost", "prefix_cost", "closed_transition_cost"),
            ("discounted_total_cost", "discounted_prefix_cost", "discounted_closed_transition_cost")):
        if not isinstance(accounting[total], dict) or set(accounting[total]) != set(accounting[prefix]) or set(accounting[total]) != set(accounting[closed]):
            raise ValueError("owner accounting keys disagree")
        for uid, value in accounting[total].items():
            for bucket in (total, prefix, closed):
                require_non_negative_float(bucket, accounting[bucket][uid])
            if not math.isclose(value, accounting[prefix][uid] + accounting[closed][uid], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("prefix/transition owner costs do not reconcile")
        if not math.isclose(math.fsum(accounting[total].values()), episode["metrics"]["total_cost"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("gamma-one physical and owner cost ledgers disagree")


def _manifest(manifest, episode, scenes, profile, number, split):
    key = scenes.episode_seeds(split, number)
    if (hashlib.sha256(_canonical(manifest).encode("utf-8")).hexdigest() != episode["scenario_fingerprint"]
            or not _same(manifest.get("specification"), asdict(scenes.profile(profile)))
            or not _same(manifest.get("model_contract"), model_contract())
            or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 2
            or manifest.get("scenario_seed") != key.scenario_seed
            or len(manifest["tasks"]) != episode["metrics"]["arrived_tasks"]
            or any(task["output_size_bits"] <= 0 for task in manifest["tasks"])):
        raise ValueError("recorded scenario manifest/fingerprint/task count mismatch")


def _summary(episodes, alpha):
    return {**summarize_episodes(episodes, alpha=alpha),
            "deadline_energy": summarize_deadline_energy(episodes)}


def verify_own_context_session(directory, *, protocol=None, scenarios=None):
    """Verify a committed prefix using bytes/recorded proofs, without loading .pt.

    Returns contract, progress, hash evidence and raw final validation (if due
    and committed). It does not certify tensors or replay physical trajectories.
    """
    plan, scenes = _plans(protocol, scenarios)
    directory = Path(directory)
    contract = _read(directory / "contract.json")
    variant, algorithm, seed = (contract[name] for name in ("representation_variant", "algorithm", "agent_seed"))
    if variant not in plan.variants or algorithm not in plan.learning.algorithms or type(seed) is not int or seed not in plan.learning.agent_seeds:
        raise ValueError("session mode/algorithm/seed is outside the declared grid")
    _identity(contract["source_sha256"], contract["runtime_identity"])
    encoder = plan.encoder_for(variant, max_server_vehicles=scenes.profile(plan.learning.training_profile).max_server_vehicle_slots)
    expected = {"session_schema_version": 1, "purpose": RUN_KIND, "model_contract": model_contract(),
        "source_sha256": contract["source_sha256"], "runtime_identity": contract["runtime_identity"],
        "own_context_protocol": asdict(plan), "own_context_protocol_sha256": plan.fingerprint,
        "scenario_protocol": asdict(scenes), "scenario_protocol_sha256": scenes.fingerprint,
        "algorithm": algorithm, "agent_seed": seed, "representation_variant": variant,
        "representation_contract": plan.variant_contract(variant), "return_scope": "individual",
        "learning_return_contract": None, "encoder": encoder_signature(encoder),
        "agent_configuration": asdict(plan.learning.agent_configuration(algorithm)),
        "training_behavior": "standard-learned-epsilon", "updates_per_new_transition": 1,
        "warmup_counting": "total-transitions", "selection_rule": plan.selection_rule,
        "training_sequence": [asdict(scenes.episode_seeds("train", n)) for n in range(plan.learning.training_episodes)],
        "validation_sequence": [asdict(scenes.episode_seeds("validation", n)) for n in range(plan.learning.validation_cases)],
        "main_training_started": False, "test_split_accessed": False, "centralized_controller": False}
    if not _same(contract, expected):
        raise ValueError("own-context session contract mismatch")

    def validate(episode):
        _check_boundary(episode.get("own_context_boundary"), encoder)
        _summary([episode], scenes.cvar_alpha)
        _accounting(episode)
        if "team_accounting" in episode or "learning_return_contract" in episode:
            raise ValueError("own-context records must retain individual returns")

    entries, budgets, reports = _validation_reports(directory, contract, plan, scenes,
        run_kind=RUN_KIND, episode_validator=validate)
    training, number = [], 0
    for entry in entries:
        record = _read(directory / "steps" / f'{entry["step_index"]:06d}' / "report.json")
        if entry["metadata"]["phase"] == "initialized":
            preflight = record["preflight"]
            if (preflight["provenance"]["source_sha256"] != contract["source_sha256"]
                    or not _same(preflight["runtime_identity"], contract["runtime_identity"])
                    or preflight["ok"] is not True):
                raise ValueError("initial preflight and session identity disagree")
        if entry["metadata"]["phase"] == "training_chunk":
            for item in record["episodes"]:
                episode = item["episode"]
                _manifest(item["scenario_manifest"], episode, scenes, plan.learning.training_profile, number, "train")
                training.append({"episode_id": episode["episode_id"], "seeds": episode["seeds"],
                                 "scenario_fingerprint": episode["scenario_fingerprint"]})
                number += 1
    if inspect_session(directory, contract) != entries:
        raise ValueError("session changed during verification")
    complete = budgets == list(plan.budgets)
    return {"contract": contract, "entries": entries, "training_pairing": training,
        "validation": reports.get(plan.learning.training_episodes),
        "progress": {"representation_variant": variant, "algorithm": algorithm, "agent_seed": seed,
            "status": "complete" if complete else "incomplete", "completed_budget_points": budgets,
            "completed_training_episodes": entries[-1]["metadata"]["completed_training_episodes"],
            "last_commit_sha256": entries[-1]["commit_sha256"]}}


def _references(path, plan, scenes):
    payload = path.read_bytes()
    report = _read(path)
    _identity(report["source_sha256"], report["runtime_identity"])
    expected = {"report_schema_version": 1, "purpose": REFERENCE_KIND, "model_contract": model_contract(),
        "own_context_protocol_sha256": plan.fingerprint, "scenario_protocol_sha256": scenes.fingerprint,
        "physical_episode_executions": plan.execution_plan()["fixed_policy_episode_executions"],
        "training_executed": False, "test_split_accessed": False, "main_training_started": False}
    if any(not _same({"v": report.get(key)}, {"v": value}) for key, value in expected.items()) or set(report["references"]) != set(plan.learning.validation_profiles):
        raise ValueError("fixed references differ from the own-context protocol")
    if report["provenance"]["source_sha256"] != report["source_sha256"]:
        raise ValueError("fixed reference source identities disagree")
    encoder = plan.encoder_for("own_issued_context", max_server_vehicles=scenes.profile(plan.learning.training_profile).max_server_vehicle_slots)
    summaries, cohort = {}, {}
    for profile, audit in report["references"].items():
        if (audit["split"] != "validation" or audit["profile"] != profile
                or audit["cases"] != plan.learning.validation_cases or audit["report_schema_version"] != 3
                or audit["protocol_sha256"] != scenes.fingerprint or not _same(audit["protocol"], asdict(scenes))
                or not _same(audit["model_contract"], model_contract())
                or audit["provenance"]["source_sha256"] != report["source_sha256"]
                or set(audit["policies"]) != set(FIXED_POLICY_NAMES)
                or len(audit["scenarios"]) != plan.learning.validation_cases):
            raise ValueError("fixed-policy profile/cohort identity mismatch")
        cohort[profile] = []
        for number, scene in enumerate(audit["scenarios"]):
            expected_seed = asdict(scenes.episode_seeds("validation", number))
            if scene["episode_id"] != f"{profile}:validation:{number}" or not _same(scene["seeds"], expected_seed):
                raise ValueError("fixed reference scenario seed/order mismatch")
            for policy in FIXED_POLICY_NAMES:
                episodes = audit["policies"][policy]
                if len(episodes) != plan.learning.validation_cases:
                    raise ValueError("fixed-policy episode count mismatch")
                episode = episodes[number]
                if (episode["episode_id"] != scene["episode_id"] or episode["scenario_fingerprint"] != scene["fingerprint"]
                        or "training_behavior" in episode or "team_accounting" in episode
                        or "training" in episode or "updates" in episode or "actions" in episode):
                    raise ValueError("fixed policy used a different scenario or return scope")
                _manifest(scene["manifest"], episode, scenes, profile, number, "validation")
                _check_boundary(episode.get("own_context_boundary"), encoder)
                _accounting(episode)
            cohort[profile].append((scene["fingerprint"], expected_seed))
        summaries[profile] = {policy: _summary(audit["policies"][policy], scenes.cvar_alpha) for policy in FIXED_POLICY_NAMES}
    if path.read_bytes() != payload:
        raise ValueError("reference report changed during verification")
    return report, summaries, cohort, hashlib.sha256(payload).hexdigest()


def _stats(values):
    defined = all(value is not None for value in values)
    return {"values": values, "mean": math.fsum(values) / len(values) if defined else None,
            "sample_sd": stdev(values) if defined and len(values) > 1 else None}


def summarize_own_context(*, study_directory, protocol=None, scenarios=None, output_path=None,
                          expected_source_sha256=None):
    """Keep all declared chains/profiles; missing chains expose progress only."""
    plan, scenes = _plans(protocol, scenarios)
    if expected_source_sha256 is not None:
        _source_digest(expected_source_sha256)
    study = Path(study_directory).resolve()
    destination = None if output_path is None else Path(output_path).resolve()
    if destination is not None and (destination == study or destination.is_relative_to(study)):
        raise ValueError("summary output must be outside input study")
    if destination is not None and destination.exists():
        raise FileExistsError("choose a new summary output path")
    audit_source = source_provenance()
    source, runtime, progress, verified, pairing = None, None, [], {}, []
    for variant in plan.variants:
        for algorithm in plan.learning.algorithms:
            for seed in plan.learning.agent_seeds:
                identity = {"representation_variant": variant, "algorithm": algorithm, "agent_seed": seed}
                session = study / variant / algorithm / f"seed-{seed}"
                if not session.exists():
                    progress.append({**identity, "status": "missing", "completed_budget_points": []})
                    continue
                checked = verify_own_context_session(session, protocol=plan, scenarios=scenes)
                contract = checked["contract"]
                if not _same({k: contract[k] for k in identity}, identity):
                    raise ValueError("session path and mode/algorithm/seed disagree")
                if source is None:
                    source, runtime = contract["source_sha256"], contract["runtime_identity"]
                if source != contract["source_sha256"] or not _same(runtime, contract["runtime_identity"]):
                    raise ValueError("all chains must share exact producer source/runtime")
                training = checked["training_pairing"]
                if not _same({"v": pairing[:len(training)]}, {"v": training[:len(pairing)]}):
                    raise ValueError("training scenes differ across own-context chains")
                if len(training) > len(pairing):
                    pairing = training
                progress.append(checked["progress"])
                verified[(variant, algorithm, seed)] = (session, checked)
    reference_path = study / "references" / "report.json"
    references, reference_summaries, cohort, ref_sha = None, None, None, None
    if reference_path.exists():
        references, reference_summaries, cohort, ref_sha = _references(reference_path, plan, scenes)
        if source is None:
            source, runtime = references["source_sha256"], references["runtime_identity"]
        if references["source_sha256"] != source or not _same(references["runtime_identity"], runtime):
            raise ValueError("fixed references must share the chains' source/runtime identity")
    if source is not None and expected_source_sha256 is not None and source != expected_source_sha256:
        raise ValueError("producer source differs from the explicitly pinned bundle")
    complete = all(row["status"] == "complete" for row in progress)
    report = {"report_schema_version": 1, "purpose": "own-context-complete-grid-results-not-training",
        "status": "incomplete", "own_context_protocol_sha256": plan.fingerprint,
        "scenario_protocol_sha256": scenes.fingerprint, "model_contract": model_contract(),
        "selection_rule": plan.selection_rule, "primary_metric": plan.primary_metric,
        "tail_guard": plan.tail_guard, "supplementary_metric_definition": DEFINITION,
        "producer_source_sha256": source, "producer_runtime_identity": runtime, "auditor_provenance": audit_source,
        "declared_plan": plan.execution_plan(), "progress": progress,
        "primary_comparison": None,
        "model_rows": None, "paired_context_differences": None, "seed_groups": None,
        "fixed_references": None, "references_status": "verified" if references else "missing",
        "reference_report_sha256": ref_sha,
        "fixed_policy_configurations": None if references is None else {
            profile: audit["policy_configuration"] for profile, audit in references["references"].items()},
        "training_executed": False, "evaluation_executed": False,
        "main_training_started": False, "test_split_accessed": False,
        "limits": ["Hashes/proofs/manifests are checked; checkpoint tensors and trajectories are not replayed.",
            "Episode cost risk stays per model/profile; no pooled seed tail or primary-endpoint replacement.",
            "MEC workload is the mean nonempty-episode final-executor share, not utilization.",
            "Development traces are reused; few seeds/cases do not establish superiority or significance."]}
    if complete:
        rows, raw, paired = [], {}, []
        for key, (_, checked) in verified.items():
            for profile in plan.learning.validation_profiles:
                episodes = checked["validation"][profile]
                signature = [(e["scenario_fingerprint"], e["seeds"]) for e in episodes]
                if cohort is None:
                    cohort = {}
                if profile not in cohort:
                    cohort[profile] = signature
                if not _same({"v": signature}, {"v": cohort[profile]}):
                    raise ValueError("validation scenarios differ across models/references")
                raw[(*key, profile)] = episodes
                rows.append({"representation_variant": key[0], "algorithm": key[1], "agent_seed": key[2],
                    "profile": profile, "budget": plan.learning.training_episodes,
                    "metrics": _summary(episodes, scenes.cvar_alpha)})
        groups = []
        for algorithm in plan.learning.algorithms:
            for profile in plan.learning.validation_profiles:
                for seed in plan.learning.agent_seeds:
                    control = raw[("zero_context", algorithm, seed, profile)]
                    candidate = raw[("own_issued_context", algorithm, seed, profile)]
                    by_mode = {mode: next(r["metrics"] for r in rows if (r["representation_variant"], r["algorithm"], r["agent_seed"], r["profile"]) == (mode, algorithm, seed, profile)) for mode in plan.variants}
                    paired.append({"algorithm": algorithm, "agent_seed": seed, "profile": profile,
                        "episode_cost_differences": [{"episode_id": a["episode_id"],
                            "own_minus_zero_cost": b["metrics"]["total_cost"] - a["metrics"]["total_cost"]}
                            for a, b in zip(control, candidate, strict=True)],
                        "mean_cost_own_minus_zero": by_mode["own_issued_context"]["episode_cost_risk"]["mean_episode_total_cost"] - by_mode["zero_context"]["episode_cost_risk"]["mean_episode_total_cost"],
                        "model_cvar_own_minus_zero": by_mode["own_issued_context"]["episode_cost_risk"]["cvar_episode_total_cost"] - by_mode["zero_context"]["episode_cost_risk"]["cvar_episode_total_cost"]})
                for mode in plan.variants:
                    members = [r for r in rows if (r["representation_variant"], r["algorithm"], r["profile"]) == (mode, algorithm, profile)]
                    groups.append({"representation_variant": mode, "algorithm": algorithm, "profile": profile,
                        "agent_seeds": list(plan.learning.agent_seeds),
                        "mean_episode_cost": _stats([r["metrics"]["episode_cost_risk"]["mean_episode_total_cost"] for r in members]),
                        "mean_of_model_cvars": _stats([r["metrics"]["episode_cost_risk"]["cvar_episode_total_cost"] for r in members]),
                        **{name: _stats([r["metrics"]["deadline_energy"][name] for r in members]) for name in (METRIC, "deadline_compliance_fraction", "episode_mean_mec_workload_fraction_nonempty")}})
        report.update(status="complete" if references else "awaiting_references", model_rows=rows,
            paired_context_differences=paired, seed_groups=groups, fixed_references=reference_summaries)
        primary_pairs = [r for r in paired if (r["algorithm"], r["profile"]) == (plan.primary_algorithm, plan.primary_profile)]
        report["primary_comparison"] = {"algorithm": plan.primary_algorithm, "profile": plan.primary_profile,
            "agent_seeds": list(plan.learning.agent_seeds),
            "mean_cost_own_minus_zero": _stats([r["mean_cost_own_minus_zero"] for r in primary_pairs]),
            "model_cvar_own_minus_zero": _stats([r["model_cvar_own_minus_zero"] for r in primary_pairs]),
            "interpretation": "descriptive paired seed differences; no automatic adoption or superiority claim"}
        if references:
            for row in rows:
                baseline = reference_summaries[row["profile"]][GREEDY]
                row["greedy_comparison"] = {"mean_cost_difference": row["metrics"]["episode_cost_risk"]["mean_episode_total_cost"] - baseline["episode_cost_risk"]["mean_episode_total_cost"],
                    "model_cvar_difference": row["metrics"]["episode_cost_risk"]["cvar_episode_total_cost"] - baseline["episode_cost_risk"]["cvar_episode_total_cost"],
                    "energy_per_on_time_difference_j": (row["metrics"]["deadline_energy"][METRIC] - baseline["deadline_energy"][METRIC])
                        if row["metrics"]["deadline_energy"][METRIC] is not None and baseline["deadline_energy"][METRIC] is not None else None}
    for session, checked in verified.values():
        if inspect_session(session, checked["contract"]) != checked["entries"]:
            raise ValueError("source session changed during collection")
    if references and hashlib.sha256(reference_path.read_bytes()).hexdigest() != ref_sha:
        raise ValueError("fixed references changed during collection")
    if source_provenance()["source_sha256"] != audit_source["source_sha256"]:
        raise ValueError("auditor source changed during collection")
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8", newline="\n") as output:
            output.write(payload)
    return report


def render_markdown(report):
    """Human-readable all-row report, with explicit null denominators."""
    lines = ["# Own-context development collection", "", f"Status: {report['status']}.",
        "Primary comparison: nominal QR-CVaR mean episode cost; retain the model-CVaR tail guard.",
        "Energy per on-time result is supplementary. MEC workload is a share, not utilization.", ""]
    if report["model_rows"] is None:
        lines += ["Incomplete grid: progress only; no partial performance comparison.", "",
            "| Mode | Algorithm | Seed | Status | Training episodes |", "| --- | --- | ---: | --- | ---: |"]
        for row in report["progress"]:
            lines.append(f"| {row['representation_variant']} | {row['algorithm']} | {row['agent_seed']} | {row['status']} | {row.get('completed_training_episodes', 0)} |")
        return "\n".join([*lines, ""])
    lines += ["| Mode / fixed policy | Algorithm | Seed | Profile | Mean cost | Model CVaR | mJ/on-time result | Deadline % | MEC workload % |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    def cells(metrics):
        risk, energy = metrics["episode_cost_risk"], metrics["deadline_energy"]
        def num(value, scale):
            return "undefined" if value is None else f"{scale * value:.6f}"
        return (f"{risk['mean_episode_total_cost']:.6f} | {risk['cvar_episode_total_cost']:.6f} | "
            f"{num(energy[METRIC], 1000.)} | {num(energy['deadline_compliance_fraction'], 100.)} | "
            f"{num(energy['episode_mean_mec_workload_fraction_nonempty'], 100.)} |")
    for row in report["model_rows"]:
        lines.append(f"| {row['representation_variant']} | {row['algorithm']} | {row['agent_seed']} | {row['profile']} | {cells(row['metrics'])}")
    for profile, policies in (report["fixed_references"] or {}).items():
        for policy, metrics in policies.items():
            lines.append(f"| {policy} | fixed | shared | {profile} | {cells(metrics)}")
    lines += ["", "All seeds/profiles and undefined ratios remain in the JSON; seed statistics do not pool policy tails.",
        "No automatic best model, significance test or superiority decision is made.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_OWN_CONTEXT_PROTOCOL)
    parser.add_argument("--scenario-protocol", type=Path, default=DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    parser.add_argument("--expected-source-sha256")
    args = parser.parse_args(argv)
    report = summarize_own_context(study_directory=args.study_dir, output_path=args.output,
        protocol=OwnContextProtocol.load(args.protocol), scenarios=DevelopmentProtocol.load(args.scenario_protocol),
        expected_source_sha256=args.expected_source_sha256)
    print(json.dumps({"status": report["status"], "output": str(args.output), "chains": len(report["progress"])}))


if __name__ == "__main__":
    main()
