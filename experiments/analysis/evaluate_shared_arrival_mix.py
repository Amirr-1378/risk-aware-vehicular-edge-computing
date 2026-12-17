"""Evaluate the trained arrival mixture against the pinned nominal-only slack actor."""

import argparse
from itertools import product
from pathlib import Path

from experiments.analysis import evaluate_shared_slack as parent
from experiments.learning_runtime import deterministic_cpu
from experiments.run_shared_arrival_mix import (
    CANDIDATE, CONTROL, PARENT_EVAL, SUMMARY_SHA, TRAIN_SHA, check_records, comparison_plan, encoder_for,
)
from experiments.run_sv_load_evaluation import _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest


def reference_cohort(root, plan):
    archive = root / PARENT_EVAL
    summary = _read(archive / "summary.json")
    contract = _read(archive / "contract.json")
    if (digest(summary) != SUMMARY_SHA or summary["contract_sha256"] != digest(contract)
            or contract["training_sha256"] != TRAIN_SHA):
        raise ValueError("unverified nominal validation evidence")
    cases = parent.reference_cohort(root, plan)
    if digest(cases) != contract["cohort_sha256"]:
        raise ValueError("validation inputs changed")
    seeds = plan.learner.learning.agent_seeds
    for arm, seed in product(parent.ARMS, seeds):
        name = f"{arm}/seed-{seed}"
        parent.shared.attach(cases, name, _read(archive / (name.replace("/", "-") + ".json")))
    if digest(cases) != summary["cases_sha256"]:
        raise ValueError("nominal results changed")
    # Keep the projected slack checkpoints, the preceding shared network and five references.
    for case in cases:
        for seed in seeds:
            del case["policies"][f"{parent.ARMS[0]}/seed-{seed}"]
    return cases


def summarize(cases, seeds):
    result = parent.summarize(cases, seeds, arms=(CONTROL, CANDIDATE))
    stress = result["means"]["high_load"]
    metric = "cvar_episode_total_cost"
    result["high_load_cvar_lower"] = stress[CANDIDATE][metric] < stress[CONTROL][metric]
    return result


def script_hashes():
    path = Path(__file__)
    return {**parent.script_hashes(), path.name: _sha(path)}


def run(training, archive_root, output, workers):
    plan = SVLoadEvaluation()
    contract = _read(training / "contract.json")
    journal = _read(training / "training.json")
    with deterministic_cpu():
        expected = comparison_plan(archive_root, plan)
    if digest(contract) != digest(expected) or journal["contract_sha256"] != digest(contract):
        raise ValueError("mixed training identity mismatch")
    check_records(contract, journal["records"])
    cases = reference_cohort(archive_root, plan)
    parent.evaluate_verified(training, contract, journal, cases, output, workers,
                             encoder_factory=encoder_for, summarize_fn=summarize, hashes=script_hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
