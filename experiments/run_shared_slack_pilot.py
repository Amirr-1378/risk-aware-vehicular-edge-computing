"""Matched zero versus projected slack in the shared log-SNR QR-CVaR network."""

import argparse
from pathlib import Path

from risk_aware_v2x.agents.neural import encoder_signature
from risk_aware_v2x.agents.own_context import LogDeadlineSlackEncoder
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from .learning_runtime import deterministic_cpu
from .provenance import source_provenance
from .run_objective_selector_pilot import _read_archive
from .run_own_log_snr_pilot import LOWEST, protocol, run_pairs, train_fixed_chain
from .run_shared_sv_pilot import check_records
from .run_sv_load_evaluation import _read
from .runtime_preflight import runtime_identity
from .sv_load_protocol import SVLoadEvaluation, digest

ARMS = ("shared_zero_slack", "shared_projected_slack")
REFERENCES = (LOWEST, "always_mec", "always_v2v", "minimum_estimated_latency", "uniform_random")
PARENT_TRAIN = "shared-sv-development-v1-20261216"
PARENT_EVAL = "shared-sv-validation-v1-20261216"
TRAIN_SHA = "17ac440e80918d643681e8ac910e189cbe03dfd9acd6cfced0f08fd285558dfe"
SUMMARY_SHA = "e94f07ab7d6d162983e5e952adc3c41346633ce041f5b6cce7adce0fd814d060"


def encoder_for(plan, arm):
    if arm not in ARMS:
        raise ValueError("unknown slack arm")
    return LogDeadlineSlackEncoder(
        max_server_vehicles=plan.base.profile("nominal").max_server_vehicle_slots,
        scales=plan.learner.learning.feature_scales, enabled=arm == ARMS[1],
    )


def comparison_plan(root, plan):
    previous = _read(root / PARENT_TRAIN / "contract.json")
    journal = _read(root / PARENT_TRAIN / "training.json")
    if digest(journal) != TRAIN_SHA or journal["contract_sha256"] != digest(previous):
        raise ValueError("unverified shared SV training reference")
    check_records(previous, journal["records"])
    common = protocol(plan, _read_archive(root))
    fixed = {k: v for k, v in common.items() if k not in ("revision", "references", "arms", "guard")}
    if digest(fixed) != digest({k: previous[k] for k in fixed}) or previous["runtime"] != runtime_identity():
        raise ValueError("study settings, exogenous traces or runtime differ")
    return {
        **fixed, "revision": "shared-slack-development-v1",
        "arms": {a: encoder_signature(encoder_for(plan, a)) for a in ARMS},
        "architecture": "shared valid SV mean, MEC projection in context, per-SV projection in each record",
        "control": ARMS[0], "candidate": ARMS[1], "references": REFERENCES, "greedy_reference": LOWEST,
        "guard": "nominal mean of seed CVaRs must not increase versus matched zeros",
        "mechanism_check": "mapped quantiles equal and no physical reversal switches except exact ties",
        "secondary": "150 ms misses, all deadline classes, energy per on-time result, MEC work and fallback",
        "training_parent_sha256": TRAIN_SHA, "reference_summary_sha256": SUMMARY_SHA,
        "scenes_sha256": previous["scenes_sha256"], "runtime": previous["runtime"],
        "source": {"source_sha256": source_provenance()["source_sha256"]},
    }


def train(arm, seed, output, identity, episodes):
    plan = SVLoadEvaluation()
    return train_fixed_chain(plan, encoder_for(plan, arm), SharedDeadlineAgent, arm, seed,
                             output, identity, episodes)


def run(archive_root, output, workers):
    with deterministic_cpu():
        contract = comparison_plan(archive_root, SVLoadEvaluation())
    run_pairs(contract, output, workers, arms=ARMS, train=train)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    run(**vars(parser.parse_args()))
