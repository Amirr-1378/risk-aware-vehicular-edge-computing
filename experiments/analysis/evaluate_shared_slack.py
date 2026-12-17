"""Evaluate the matched shared-SV slack pilot and audit its persisted rollouts."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from experiments.analysis import evaluate_own_log_snr as flat, evaluate_shared_sv as shared
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_own_log_snr_pilot import verify_pairs
from experiments.run_shared_slack_pilot import (
    ARMS, LOWEST, PARENT_EVAL, REFERENCES, SUMMARY_SHA, TRAIN_SHA, comparison_plan, encoder_for,
)
from experiments.run_sv_load_evaluation import METRICS, _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest


def reference_cohort(root, plan):
    """Authenticate the complete parent archive, then retain only registered comparators."""
    parent = root / PARENT_EVAL
    summary = _read(parent / "summary.json")
    contract = _read(parent / "contract.json")
    if (digest(summary) != SUMMARY_SHA or summary["contract_sha256"] != digest(contract)
            or contract["training_sha256"] != TRAIN_SHA):
        raise ValueError("unverified parent evaluation")
    cases = shared.reference_cohort(root, plan)
    if digest(cases) != contract["cohort_sha256"]:
        raise ValueError("mismatched parent cohort")
    methods = list(REFERENCES)
    for seed in plan.learner.learning.agent_seeds:
        name = f"{shared.CANDIDATE}/seed-{seed}"
        shared.attach(cases, name, _read(parent / (name.replace("/", "-") + ".json")))
        methods.append(name)
    if digest(cases) != summary["cases_sha256"]:
        raise ValueError("archived outcomes changed")
    for case in cases:
        case["policies"] = {name: case["policies"][name] for name in methods}
    return cases


def check_counts(row):
    """Reconcile delivered results, actual deadline classes and input-only probes."""
    m, c = row["metrics"], row["counts"]
    classes = ("150ms", "300ms", "600ms")
    if (m["arrived_tasks"] != m["completed_tasks"]
            or m["arrived_tasks"] != sum(c.get(k, 0) for k in classes)
            or m["deadline_misses"] != sum(c.get(k + "_missed", 0) for k in classes)
            or any(not 0 <= c.get(k + "_missed", 0) <= c.get(k, 0) for k in classes)):
        raise ValueError("inconsistent deadline totals")
    n = row["decisions_with_multiple_valid_v2v"]
    if not (0 <= c["tie_switch"] <= c["reversal_switch"] <= n <= m["arrived_tasks"]
            and 0 <= c["quantile_mismatch"] <= n and 0 <= c["deadline_switch"] <= m["arrived_tasks"]):
        raise ValueError("invalid probe counts")


def summarize(cases, seeds, *, arms=ARMS):
    result = flat.summarize(cases, seeds, arms=arms, references=REFERENCES, historical_arms=(shared.CANDIDATE,))
    for case in cases:
        for name, row in case["policies"].items():
            if name not in REFERENCES:
                check_counts(row)
    result["equivariance_check"] = all(
        c["quantile_mismatch"] == 0 and c["reversal_switch"] == c["tie_switch"]
        for profile in result["counts"].values() for name, c in profile.items() if name not in REFERENCES
    )
    return result


def script_hashes():
    return {path.name: _sha(path) for path in (Path(__file__), Path(flat.__file__), Path(shared.__file__))}


def write_csv(path, result, cases):
    sizes = {p: sum(c["profile"] == p for c in cases) for p in result["rows"]}
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["profile", "method", "validation_cases", *METRICS, "fallback_task_fraction"])
        for profile, methods in result["rows"].items():
            for name, row in methods.items():
                writer.writerow([profile, name, sizes[profile], *(row[k] for k in METRICS),
                                 row["fallback_task_fraction"]])


def run(training, archive_root, output, workers):
    plan = SVLoadEvaluation()
    contract = _read(training / "contract.json")
    journal = _read(training / "training.json")
    with deterministic_cpu():
        expected = comparison_plan(archive_root, plan)
    if digest(contract) != digest(expected) or journal["contract_sha256"] != digest(contract):
        raise ValueError("pilot training identity mismatch")
    records, seeds = journal["records"], contract["seeds"]
    verify_pairs(records, seeds, len(contract["training"]), digest(contract), arms=ARMS)
    if records[0]["scenes_sha256"] != contract["scenes_sha256"]:
        raise ValueError("unmatched training scenes")
    cases = reference_cohort(archive_root, plan)
    evaluate_verified(training, contract, journal, cases, output, workers,
                      encoder_factory=encoder_for, summarize_fn=summarize, hashes=script_hashes)


def evaluate_verified(training, contract, journal, cases, output, workers, *, encoder_factory,
                      summarize_fn, hashes):
    """Run only the verified checkpoint records and join archived policies after inference."""
    records, seeds = journal["records"], contract["seeds"]
    identity = {"training_sha256": digest(journal), "cohort_sha256": digest(cases),
                "evaluation_scripts": hashes(), "validation_cases": len(cases),
                "references": REFERENCES, "greedy_reference": LOWEST,
                "new_rollouts": len(cases) * len(records),
                "reused_rollouts": sum(len(c["policies"]) for c in cases),
                "training_executed": False, "main_training_started": False, "test_split_accessed": False}
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", identity)
    inputs = [{k: v for k, v in case.items() if k != "policies"} for case in cases]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(flat._evaluate, training, record, inputs, agent_type=SharedDeadlineAgent,
                            encoder_factory=encoder_factory, probe_fn=shared.probe) for record in records]
        for job in as_completed(jobs):
            name, results = job.result()
            _publish(output / (name.replace("/", "-") + ".json"), results)
            print(f"Completed {name}", flush=True)
    for record in records:
        name = f"{record['arm']}/seed-{record['seed']}"
        shared.attach(cases, name, _read(output / (name.replace("/", "-") + ".json")))
    if (hashes() != identity["evaluation_scripts"]
            or source_provenance()["source_sha256"] != contract["source"]["source_sha256"]):
        raise RuntimeError("evaluation source changed")
    result = summarize_fn(cases, seeds)
    csv_path = output / "profile-results.csv"
    write_csv(csv_path, result, cases)
    _publish(output / "summary.json", {**result, "contract_sha256": digest(identity),
                                       "cases_sha256": digest(cases), "csv_sha256": _sha(csv_path),
                                       "status": "complete"})
    print(result["means"]["nominal"], result["equivariance_check"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    run(**vars(parser.parse_args()))
