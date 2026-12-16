"""Train the shared-SV architecture against the pinned flat log-SNR control."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from risk_aware_v2x.agents.neural import NeuralCostAgent
from risk_aware_v2x.agents.shared_sv import SharedSVAgent
from .learning_runtime import deterministic_cpu
from .provenance import source_provenance
from .run_learning_audit import model_fingerprint
from .run_objective_selector_pilot import _read_archive
from .run_own_log_snr_pilot import ARMS, encoder_for, protocol, train_fixed_chain, verify_pairs
from .run_sv_load_evaluation import _publish, _read, _sha
from .runtime_preflight import runtime_identity
from .sv_load_protocol import SVLoadEvaluation, digest

CONTROL = ARMS[1]
CANDIDATE = "shared_sv_log_snr"
PARENT_TRAIN = "own-log-snr-development-v1-20261216"
PARENT_EVAL = "own-log-snr-validation-v1-20261216"
TRAIN_SHA = "891f7a607ed39ad3d24f3e315c28d2624777304a986d51b5ee6baf818c411398"
SUMMARY_SHA = "c6747bf2ab18ea48f841de61303a9c1eb1870939cdb9415679c195a7fee19bc7"


def comparison_plan(root, plan):
    """Match the prior development run before fitting a single new arm."""
    control = root / PARENT_TRAIN
    prior = _read(control / "contract.json")
    journal = _read(control / "training.json")
    parent = _read(root / PARENT_EVAL / "summary.json")
    validation = _read(root / PARENT_EVAL / "contract.json")
    if (digest(journal) != TRAIN_SHA or journal["contract_sha256"] != digest(prior)
            or digest(parent) != SUMMARY_SHA or parent["contract_sha256"] != digest(validation)
            or validation["training_sha256"] != TRAIN_SHA):
        raise ValueError("unverified log-SNR reference")
    common = protocol(plan, _read_archive(root))
    if digest(common) != digest({k: prior[k] for k in common}) or prior["runtime"] != runtime_identity():
        raise ValueError("runtime, representation or study controls differ")
    seeds, episodes = common["seeds"], len(common["training"])
    verify_pairs(journal["records"], seeds, episodes, digest(prior))
    encoder = encoder_for(plan, CONTROL)
    config = plan.learner.learning.agent_configuration("qr_dqn_cvar")
    for record in journal["records"]:
        if record["arm"] == CONTROL:
            seed = record["seed"]
            if (_sha(control / f"{CONTROL}-{seed}.pt") != record["checkpoint_sha256"]
                    or model_fingerprint(NeuralCostAgent(config, encoder, seed=seed)) != record["initial_model_sha256"]):
                raise ValueError("control checkpoint or initialization differs")
    sizes = {name: sum(p.numel() for p in cls(config, encoder, seed=seeds[0]).online.parameters())
             for name, cls in [(CONTROL, NeuralCostAgent), (CANDIDATE, SharedSVAgent)]}
    return {
        **common, "revision": "shared-sv-development-v1",
        "arms": {name: common["arms"][CONTROL] for name in (CONTROL, CANDIDATE)},
        "control": CONTROL, "new_training_arm": CANDIDATE, "parameters": sizes,
        "architecture": "shared task-conditioned SV embedding, valid mean, separate MEC and shared SV heads",
        "guard": "nominal mean of seed CVaRs must not increase versus own_log_snr",
        "mechanism_check": "no physical switches on valid SV reversal except exact score ties",
        "training_parent_sha256": TRAIN_SHA, "reference_summary_sha256": SUMMARY_SHA,
        "scenes_sha256": journal["records"][0]["scenes_sha256"], "runtime": prior["runtime"],
        "source_sha256": source_provenance()["source_sha256"],
    }


def check_records(contract, records):
    if (sorted(r["seed"] for r in records) != sorted(contract["seeds"])
            or any(r["arm"] != CANDIDATE or r["episodes"] != len(contract["training"])
                   or r["scenes_sha256"] != contract["scenes_sha256"]
                   or r["contract_sha256"] != digest(contract) for r in records)):
        raise ValueError("seed grid, training traces or protocol mismatch")


def train(seed, output, identity, episodes):
    plan = SVLoadEvaluation()
    return train_fixed_chain(plan, encoder_for(plan, CONTROL), SharedSVAgent, CANDIDATE, seed,
                             output, identity, episodes)


def run(archive_root, output, workers):
    with deterministic_cpu():
        contract = comparison_plan(archive_root, SVLoadEvaluation())
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", contract)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(train, seed, output, digest(contract), len(contract["training"]))
                for seed in contract["seeds"]]
        for job in as_completed(jobs):
            record = job.result()
            _publish(output / f"{CANDIDATE}-{record['seed']}.json", record)
            records.append(record)
    check_records(contract, records)
    if source_provenance()["source_sha256"] != contract["source_sha256"]:
        raise RuntimeError("scientific sources changed during training")
    _publish(output / "training.json", {"contract_sha256": digest(contract),
                                       "records": sorted(records, key=lambda x: x["seed"])})
    print(f"Verified {len(records)} candidate chains against the pinned training traces", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
