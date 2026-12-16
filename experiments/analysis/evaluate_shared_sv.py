"""Evaluate the shared-SV model on exactly the archived log-SNR validation cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import torch

from risk_aware_v2x.agents.shared_sv import SharedSVAgent
from risk_aware_v2x.agents.updates import cost_scores
from experiments.analysis import evaluate_own_log_snr as flat
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_deadline_diagnosis import _deadline_probe, _reversed_servers
from experiments.run_objective_selector_pilot import _read_archive
from experiments.run_own_log_snr_pilot import ARMS, LOWEST
from experiments.run_shared_sv_pilot import (
    CANDIDATE, CONTROL, PARENT_EVAL, SUMMARY_SHA, check_records, comparison_plan,
)
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest


def attach(cases, name, results):
    if set(results) != {case["episode_id"] for case in cases}:
        raise ValueError("unpaired evaluation cases")
    for case in cases:
        if name in case["policies"]:
            raise ValueError("duplicate model")
        case["policies"][name] = results[case["episode_id"]]


def reference_cohort(root, plan):
    parent = root / PARENT_EVAL
    summary = _read(parent / "summary.json")
    contract = _read(parent / "contract.json")
    if digest(summary) != SUMMARY_SHA or summary["contract_sha256"] != digest(contract):
        raise ValueError("parent report changed")
    cases = flat.cohort(root, plan, _read_archive(root))
    if digest(cases) != contract["cohort_sha256"]:
        raise ValueError("scenario or fixed policy mismatch")
    # Verify the full archived grid before retaining the log-SNR arm and six references.
    seeds = plan.learner.learning.agent_seeds
    attach(cases, LOWEST, _read(parent / f"{LOWEST}.json"))
    for arm, seed in product(ARMS, seeds):
        attach(cases, f"{arm}/seed-{seed}", _read(parent / f"{arm}-seed-{seed}.json"))
    if digest(cases) != summary["cases_sha256"]:
        raise ValueError("archived validation outcomes changed")
    for case in cases:
        for seed in seeds:
            del case["policies"][f"{ARMS[0]}/seed-{seed}"]
    return cases


def probe(adapter, agent, uid, selected):
    """Check all valid quantiles on the original and relabeled input without changing the action."""
    raw, encoded = adapter.raw_observations[uid], adapter.observations[uid]
    history = adapter.own_summary(uid)

    def alternative(changed):
        return adapter.encoder.encode_with_context(changed, history)

    short, long = [agent.act(alternative(_deadline_probe(raw, d)), epsilon=0.) for d in (.15, .60)]
    result = {"deadline_switch": int(short != long), "reversal_switch": 0, "tie_switch": 0,
              "quantile_mismatch": 0}
    if sum(raw.action_mask) < 3:
        return result
    reverse, mapping = _reversed_servers(raw)
    other = alternative(reverse)
    mask = torch.tensor([encoded.action_mask], dtype=torch.bool)
    atoms = agent.online(torch.tensor([encoded.values], dtype=torch.float32), mask)
    changed = agent.online(torch.tensor([other.values], dtype=torch.float32), mask)
    # mapping[new] is the original physical action index. Only eligible positions move.
    result["quantile_mismatch"] = int(not torch.equal(atoms[:, mapping][mask], changed[mask]))
    mapped = mapping[agent.act(other, epsilon=0.)]
    if mapped != selected:
        scores = cost_scores(atoms, alpha=agent.config.alpha, risk_weight=agent.config.effective_risk_weight)
        result["reversal_switch"] = 1
        result["tie_switch"] = int(scores[0, mapped] == scores[0, selected])
    return result


def summarize(cases, seeds):
    result = flat.summarize(cases, seeds, arms=(CONTROL, CANDIDATE))
    diagnostics = [row for group in result["counts"].values()
                   for name, row in group.items() if name.startswith(CANDIDATE + "/")]
    result["equivariance_check"] = all(
        r["quantile_mismatch"] == 0 and r["reversal_switch"] == r["tie_switch"] for r in diagnostics)
    return result


def script_hashes():
    return {path.name: _sha(path) for path in (Path(__file__), Path(flat.__file__))}


def run(training, archive_root, output, workers):
    plan = SVLoadEvaluation()
    contract = _read(training / "contract.json")
    journal = _read(training / "training.json")
    with deterministic_cpu():
        expected = comparison_plan(archive_root, plan)
    if digest(contract) != digest(expected) or journal["contract_sha256"] != digest(contract):
        raise ValueError("training or source identity mismatch")
    records, seeds = journal["records"], contract["seeds"]
    check_records(contract, records)
    cases = reference_cohort(archive_root, plan)
    identity = {"training_sha256": digest(journal), "cohort_sha256": digest(cases),
                "evaluation_scripts": script_hashes(), "validation_cases": len(cases),
                "new_rollouts": len(cases) * len(records),
                "reused_rollouts": sum(len(c["policies"]) for c in cases),
                "training_executed": False, "main_training_started": False, "test_split_accessed": False}
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", identity)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(flat._evaluate, training, record, cases, agent_type=SharedSVAgent,
                            encoder_arm=CONTROL, probe_fn=probe) for record in records]
        for job in as_completed(jobs):
            name, results = job.result()
            attach(cases, name, results)
            _publish(output / (name.replace("/", "-") + ".json"), results)
            print(f"Completed {name}", flush=True)
    if (script_hashes() != identity["evaluation_scripts"]
            or source_provenance()["source_sha256"] != contract["source_sha256"]):
        raise RuntimeError("evaluation source changed")
    result = summarize(cases, seeds)
    _publish(output / "summary.json", {**result, "contract_sha256": digest(identity),
                                       "cases_sha256": digest(cases), "status": "complete"})
    print(result["means"]["nominal"], result["equivariance_check"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
