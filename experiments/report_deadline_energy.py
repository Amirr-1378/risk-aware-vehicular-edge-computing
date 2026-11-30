"""Supplement an existing complete learning-budget grid; never run trajectories.

The old collector verifies the entire declared grid and references unchanged.
This separate report reads existing terminal metrics and preserves producer
source/runtime identities. Generic metric functions also support future
own-context collection without changing that experiment's primary criterion.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import stdev

from .deadline_energy_metrics import DEFINITION, METRIC, summarize_deadline_energy
from .learning_budget_protocol import DEFAULT_BUDGET_SCENARIO_PROTOCOL, DEFAULT_LEARNING_BUDGET_PROTOCOL, LearningBudgetProtocol
from .learning_budget_results import _read, _validation_reports, summarize_learning_budget
from .provenance import source_provenance
from .session_journal import inspect_session
from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol


GREEDY = "minimum_estimated_combined_cost"


def _seed_statistics(values):
    """Never average only the defined/favorable seeds."""
    defined = all(value is not None for value in values)
    return {"values": values, "defined_seeds": sum(value is not None for value in values),
            "mean": math.fsum(values) / len(values) if defined else None,
            "sample_sd": stdev(values) if defined and len(values) > 1 else None}


def _gap(value, reference):
    return {"difference_j": value - reference if value is not None and reference is not None else None,
            "percent": 100. * (value / reference - 1.)
            if value is not None and reference is not None and reference > 0. else None}


def _number(value, scale=1.):
    return "undefined" if value is None else f"{scale * value:.6f}"


def render_markdown(report):
    """Keep all model/seed/budget/profile and shared fixed-policy rows visible."""
    lines = ["# Supplementary energy per on-time result", "",
        "Total modeled vehicle energy through complete drain / results delivered by deadline.",
        "Energy of late tasks, queries, interrupted attempts and fallback stays in the numerator.",
        "This post-hoc development metric does not replace the original cost or selection rule.",
        "Undefined denominators remain visible; no episode, seed or profile is removed.",
        "MEC % is the mean final-MEC CPU-workload share across nonempty episodes, not utilization.", "",
        "| Variant | Algorithm | Seed | Budget | Profile | Energy J | On-time / all | mJ/on-time result | Deadline % | MEC % | Direct MEC % | Fallback % |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]

    def cells(row):
        return (f"{_number(row['total_mobile_energy_j'])} | {row['on_time_tasks']}/{row['arrived_tasks']} | "
            f"{_number(row[METRIC], 1000.)} | {_number(row['deadline_compliance_fraction'], 100.)} | "
            f"{_number(row['episode_mean_mec_workload_fraction_nonempty'], 100.)} | "
            f"{_number(row['direct_mec_task_fraction'], 100.)} | {_number(row['fallback_task_fraction'], 100.)} |")

    for row in report["model_rows"]:
        lines.append(f"| {row['representation_variant']} | {row['algorithm']} | {row['agent_seed']} | "
                     f"{row['budget']} | {row['profile']} | {cells(row)}")
    lines.extend(["", "Fixed policies are physical references shared across learned seeds and budgets.", "",
        "| Policy | Profile | Energy J | On-time / all | mJ/on-time result | Deadline % | MEC % | Direct MEC % | Fallback % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in report["fixed_policy_rows"]:
        lines.append(f"| {row['policy']} | {row['profile']} | {cells(row)}")
    lines.extend(["", "Seed statistics in report.json retain all seeds separately; no pooled seed/profile ratio,",
                  "best checkpoint, significance test or superiority claim is used.", ""])
    return "\n".join(lines)


def report_learning_budget_deadline_energy(*, study_directory, output_directory, protocol=None, scenarios=None):
    """Verify a finished historical grid, then publish a new supplementary report.

    Journal hashes (including checkpoints) are checked, but no checkpoint is
    deserialized. Output must be new and outside all input sessions. A currently
    incomplete grid fails without writing, rerunning or extending its budget.
    """
    study, output = Path(study_directory).resolve(), Path(output_directory).resolve()
    if output == study or output.is_relative_to(study):
        raise ValueError("supplementary output must be outside the input study")
    if output.exists():
        raise FileExistsError("choose a fresh supplementary output directory")
    plan = protocol if protocol is not None else LearningBudgetProtocol.load(DEFAULT_LEARNING_BUDGET_PROTOCOL)
    scenes = scenarios if scenarios is not None else DevelopmentProtocol.load(DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    audit_provenance = source_provenance()
    collected = summarize_learning_budget(study_directory=study, protocol=plan, scenarios=scenes)
    if collected["status"] != "complete":
        raise ValueError("a complete grid and shared references are required; do not drop missing runs")
    reference_path = study / "references" / "report.json"
    reference_bytes = reference_path.read_bytes()
    references = _read(reference_path)
    raw, evidence, sessions = {}, [], []
    for variant in plan.variants:
        for algorithm in plan.learning.algorithms:
            for seed in plan.learning.agent_seeds:
                session = study / variant / algorithm / f"seed-{seed}"
                contract = _read(session / "contract.json")
                entries, budgets, validation = _validation_reports(session, contract, plan, scenes)
                if budgets != list(plan.budgets):
                    raise ValueError("validation grid changed during reporting")
                sessions.append((session, contract, entries))
                evidence.append({"session": str(session.relative_to(study)),
                    "contract_sha256": hashlib.sha256((session / "contract.json").read_bytes()).hexdigest(),
                    "commits": entries})
                for budget, profiles in validation.items():
                    for profile, episodes in profiles.items():
                        raw[(variant, algorithm, seed, budget, profile)] = episodes
    fixed_rows, fixed_by_key = [], {}
    for profile in plan.learning.validation_profiles:
        for policy, episodes in references["references"][profile]["policies"].items():
            row = {"profile": profile, "policy": policy, **summarize_deadline_energy(episodes)}
            fixed_rows.append(row)
            fixed_by_key[(profile, policy)] = row
    rows = []
    keys = ("representation_variant", "algorithm", "agent_seed", "budget", "profile")
    for original in collected["model_curves"]:
        key = tuple(original[name] for name in keys)
        episodes = raw[key]
        reference_episodes = references["references"][original["profile"]]["policies"][GREEDY]
        if [(e["episode_id"], e["scenario_fingerprint"]) for e in episodes] != [
                (e["episode_id"], e["scenario_fingerprint"]) for e in reference_episodes]:
            raise ValueError("supplementary cohort is not paired with greedy")
        row = {**{name: original[name] for name in keys}, **summarize_deadline_energy(episodes),
               "unchanged_primary_cost_risk": original["metrics"]["episode_cost_risk"]}
        row["energy_gap_vs_greedy"] = _gap(row[METRIC], fixed_by_key[(row["profile"], GREEDY)][METRIC])
        rows.append(row)
    if len(rows) != len(raw):
        raise ValueError("supplementary rows do not cover the entire validation grid")
    groups = []
    for variant in plan.variants:
        for algorithm in plan.learning.algorithms:
            for budget in plan.budgets:
                for profile in plan.learning.validation_profiles:
                    members = [row for row in rows if (row["representation_variant"], row["algorithm"],
                               row["budget"], row["profile"]) == (variant, algorithm, budget, profile)]
                    if [row["agent_seed"] for row in members] != list(plan.learning.agent_seeds):
                        raise ValueError("missing or reordered seed in supplementary aggregation")
                    groups.append({"representation_variant": variant, "algorithm": algorithm,
                        "budget": budget, "profile": profile, "agent_seeds": list(plan.learning.agent_seeds),
                        "statistics": {name: _seed_statistics([row[name] for row in members]) for name in (
                            METRIC, "deadline_compliance_fraction", "episode_mean_mec_workload_fraction_nonempty")}})
    # Verify that assembly consumed the same immutable files checked above.
    for session, contract, entries in sessions:
        if inspect_session(session, contract) != entries:
            raise ValueError("input session changed during supplementary reporting")
    if reference_path.read_bytes() != reference_bytes or source_provenance()["source_sha256"] != audit_provenance["source_sha256"]:
        raise ValueError("reference or auditor source changed during supplementary reporting")
    report = {"report_schema_version": 1, "purpose": "supplementary-deadline-energy-not-training",
        "status": "complete", "definition": DEFINITION,
        "post_hoc_metric_on_existing_development_results": True,
        "producer_source_sha256": collected["producer_source_sha256"],
        "producer_runtime_identity": collected["producer_runtime_identity"],
        "auditor_provenance": audit_provenance,
        "learning_budget_protocol_sha256": plan.fingerprint, "scenario_protocol_sha256": scenes.fingerprint,
        "selection_rule": collected["selection_rule"], "model_contract": collected["model_contract"],
        "declared_grid": {"variants": list(plan.variants), "algorithms": list(plan.learning.algorithms),
            "agent_seeds": list(plan.learning.agent_seeds), "budgets": list(plan.budgets),
            "profiles": list(plan.learning.validation_profiles), "validation_cases": plan.learning.validation_cases},
        "model_rows": rows, "fixed_policy_rows": fixed_rows, "seed_groups": groups,
        "input_evidence": {"sessions": evidence,
            "reference_report_sha256": hashlib.sha256(reference_bytes).hexdigest()},
        "training_executed": False, "evaluation_executed": False,
        "main_training_started": False, "test_split_accessed": False,
        "cost_reward_weights_or_primary_selection_changed": False,
        "limits": ["Modeled task-attributable mobile energy, not whole-vehicle battery or traction energy.",
            "Lower energy per on-time result alone does not imply lower cost, better deadlines or less MEC work.",
            "MEC workload is a final-executor share, not CPU utilization or absolute load.",
            "No seed/profile pooling, selection or statistical significance claim."]}
    # Check finite serialization before creating any result directory.
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    markdown = render_markdown(report)
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(payload, encoding="utf-8", newline="\n")
    (output / "summary.md").write_text(markdown, encoding="utf-8", newline="\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_LEARNING_BUDGET_PROTOCOL)
    parser.add_argument("--scenario-protocol", type=Path, default=DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    args = parser.parse_args(argv)
    report = report_learning_budget_deadline_energy(study_directory=args.study_dir, output_directory=args.output_dir,
        protocol=LearningBudgetProtocol.load(args.protocol), scenarios=DevelopmentProtocol.load(args.scenario_protocol))
    print(json.dumps({"status": report["status"], "model_rows": len(report["model_rows"]),
                      "fixed_policy_rows": len(report["fixed_policy_rows"]), "output": str(args.output_dir)}))


if __name__ == "__main__":
    main()
