"""One follow-up to the cached MEC study, using only training replay to set boundaries."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

from risk_aware_v2x.agents.replay_congestion import ReplayCongestionPolicy
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from experiments.analysis import evaluate_mec_congestion as first
from experiments.learning_runtime import deterministic_cpu
from experiments.run_learning_audit import model_fingerprint
from experiments.run_own_log_snr_pilot import RISK
from experiments.run_shared_arrival_mix import CONTROL, PARENT_TRAIN
from experiments.run_shared_slack_pilot import REFERENCES, encoder_for
from experiments.run_sv_load_evaluation import METRICS, _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest

CANDIDATE = "mec_replay_limits"
PREVIOUS = "mec-congestion-v1-20261218"
PREVIOUS_SHA = "aff5459c8101b475ecc2732b9685d5d14fc8f81f16c63d8995eb892a0498f8d8"


def prepare(root, plan):
    records, cases, contract = first.prepare(root, plan)
    archive = root / PREVIOUS
    original = _read(archive / "contract.json")
    summary = _read(archive / "summary.json")
    if (digest(summary) != PREVIOUS_SHA or digest(original) != summary["contract_sha256"]
            or digest({**contract, "source_sha256": original["source_sha256"]}) != digest(original)
            or digest(cases) != original["cohort_sha256"]):
        raise ValueError("unverified congestion study")
    rebuilt = first.collect(archive, cases, original)
    if digest({**rebuilt, "csv_sha256": _sha(archive / "profile-results.csv")}) != PREVIOUS_SHA:
        raise ValueError("congestion outcomes changed")
    required = {}
    for record in records:
        seed = record["seed"]
        name = f"{first.JOINT}/seed-{seed}"
        # No anchor anywhere on the joint trajectory implies identical actions
        # by induction. Deadline and slot probes also keep queue and eligibility.
        required[str(seed)] = [c["episode_id"] for c in cases if c["policies"][name]["counts"]["anchor"]]
    total = sum(map(len, required.values()))
    identity = {k: contract[k] for k in (
        "source_sha256", "runtime", "training_sha256", "seeds", "references", "control",
        "inference_risk_weight", "primary_profile", "primary_metric", "stress_check", "preservation_check",
        "validation_cases", "training_executed", "main_training_started", "test_split_accessed")}
    identity.update(
        revision="replay-congestion-v1", candidate=CANDIDATE, parent_sha256=PREVIOUS_SHA,
        analysis={**contract["analysis"], Path(__file__).name: _sha(Path(__file__))},
        rule="eligible, busy MEC, and wait or pending strictly above matching eligible replay maximum",
        fresh_episode_ids=required, new_policy_rollouts=total,
        identical_by_construction=len(cases)*len(records)-total, cohort_sha256=digest(cases))
    return records, cases, identity


def evaluate(folder, record, inputs):
    plan = SVLoadEvaluation()
    seed = record["seed"]
    path = folder / f"{CONTROL}-{seed}.pt"
    if _sha(path) != record["checkpoint_sha256"]:
        raise ValueError("checkpoint or replay changed")
    with deterministic_cpu():
        encoder = encoder_for(plan, CONTROL)
        agent, metadata = SharedDeadlineAgent.load_checkpoint(path, encoder)
        if (metadata != {k: v for k, v in record.items() if k != "checkpoint_sha256"}
                or model_fingerprint(agent) != record["final_model_sha256"]
                or agent.config != plan.learner.learning.agent_configuration("qr_dqn_cvar") or agent.seed != seed):
            raise ValueError("checkpoint identity mismatch")
        agent.config = replace(agent.config, risk_weight=RISK)
        agent.online.eval()
        policy = ReplayCongestionPolicy(agent, encoder)
        rows = {}
        for case in inputs:
            scene, channel_seed = first.flat.replay_inputs(plan, case)
            rows[case["episode_id"]] = first.episode(scene, channel_seed, policy)
            if len(rows) % 40 == 0:
                print(seed, len(rows), len(inputs), flush=True)
        if (model_fingerprint(agent) != record["final_model_sha256"]
                or agent.gradient_updates != record["updates"] or agent.seen_transitions != record["transitions"]):
            raise RuntimeError("model mutated")
        return seed, {"limits": asdict(policy.limits), "fresh": rows}


def merge(cases, seed, fresh):
    previous = f"{first.JOINT}/seed-{seed}"
    needed = {c["episode_id"] for c in cases if c["policies"][previous]["counts"]["anchor"]}
    if set(fresh) != needed:
        raise ValueError("missing or unexpected replay")
    rows = {}
    for case in cases:
        k = case["episode_id"]
        old = case["policies"][previous]
        if k not in fresh and old["counts"]["changed"]:
            raise ValueError("unanchored decision change")
        rows[k] = fresh[k] if k in fresh else old
        first.parent.check_counts(rows[k])
    first.parent.shared.attach(cases, f"{CANDIDATE}/seed-{seed}", rows)


def collect(output, cases, identity):
    hashes, limits = {}, {}
    for seed in identity["seeds"]:
        data = _read(output / f"{CANDIDATE}-seed-{seed}.json")
        hashes[str(seed)] = digest(data)
        limits[str(seed)] = data["limits"]
        merge(cases, seed, data["fresh"])
    result = first.flat.summarize(cases, identity["seeds"], arms=(CONTROL, CANDIDATE),
                                  references=REFERENCES, historical_arms=(
                                      first.parent.shared.CANDIDATE, first.QUEUE, first.JOINT))
    result["equivariance_check"] = all(
        c["quantile_mismatch"] == 0 and c["tie_switch"] == c["reversal_switch"]
        for methods in result["counts"].values() for c in methods.values())
    checks = {}
    for profile in first.PROFILES:
        means = result["means"][profile]
        for metric in METRICS[:2]:
            a, b = means[CANDIDATE][metric], means[CONTROL][metric]
            checks[f"{profile}/{metric}"] = a < b if profile == "high_load" else a <= b
    return {**result, "checks": checks, "limits": limits, "result_sha256": hashes,
            "contract_sha256": digest(identity), "cases_sha256": digest(cases), "status": "complete"}


def run(archive_root, output, workers):
    records, cases, identity = prepare(archive_root, SVLoadEvaluation())
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", identity)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        for record in records:
            required = set(identity["fresh_episode_ids"][str(record["seed"])])
            inputs = [{k: v for k, v in c.items() if k != "policies"}
                      for c in cases if c["episode_id"] in required]
            jobs.append(pool.submit(evaluate, archive_root / PARENT_TRAIN, record, inputs))
        for job in as_completed(jobs):
            seed, data = job.result()
            _publish(output / f"{CANDIDATE}-seed-{seed}.json", data)
            print("Completed", seed, data["limits"], flush=True)
    result = collect(output, cases, identity)
    current = first.sources()
    current["analysis"][Path(__file__).name] = _sha(Path(__file__))
    if any(identity[k] != v for k, v in current.items()):
        raise RuntimeError("evaluation source changed")
    path = output / "profile-results.csv"
    first.parent.write_csv(path, result, cases)
    _publish(output / "summary.json", {**result, "csv_sha256": _sha(path)})
    print(result["checks"], result["equivariance_check"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
