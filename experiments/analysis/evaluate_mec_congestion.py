"""Frozen shared-slack actors with two cached MEC reference views. Validation only."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
from pathlib import Path

import torch

from risk_aware_v2x.agents import OwnIssuedDecisionAdapter, OwnIssuedSummary
from risk_aware_v2x.agents.congestion import CongestionPolicy, bounded_action, idle_mec_view
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from risk_aware_v2x.environment.evaluation import terminal_metrics
from experiments.analysis import evaluate_shared_arrival_mix as archive
from experiments.analysis import evaluate_shared_slack as parent
from experiments.analysis import evaluate_own_log_snr as flat
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_deadline_diagnosis import _deadline_probe, _reversed_servers
from experiments.run_learning_audit import model_fingerprint
from experiments.run_own_log_snr_pilot import RISK, verify_pairs
from experiments.run_shared_arrival_mix import CONTROL, PARENT_TRAIN, SUMMARY_SHA, TRAIN_SHA
from experiments.run_shared_slack_pilot import ARMS, REFERENCES, comparison_plan, encoder_for
from experiments.run_sv_load_evaluation import METRICS, _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest

QUEUE = "mec_idle_view"
JOINT = "mec_idle_empty_history"
AUDIT = "original_replay"
PROFILES = ("nominal", "high_load")


def diagnose(policy, raw, history, chosen):
    """Within-input contrasts on the original trajectory. No substitutions in the simulator."""
    if not any(raw.action_mask[1:]):
        return {}
    actual = policy.predict(raw, history)
    if actual.action != chosen:
        raise RuntimeError("original policy replay mismatch")
    empty = OwnIssuedSummary(raw.user_vehicle_id, 0, 0.)
    c = Counter(eligible=1, mec=int(chosen == 0))
    if history.issued_unfinished_count:
        owner = policy.predict(raw, empty)
        c.update(pending=1, pending_inverse=int(actual.margin < owner.margin - 1e-6),
                 pending_switch=int(chosen == 0 and owner.margin > 0))
    idle = idle_mec_view(raw)
    if idle is not raw:
        queue = policy.predict(idle, history)
        joint = policy.predict(idle, empty)
        c.update(busy=1, busy_mec=int(chosen == 0),
                 queue_inverse=int(actual.margin < queue.margin - 1e-6),
                 queue_switch=int(chosen == 0 and queue.margin > 0),
                 joint_switch=int(chosen == 0 and joint.margin > 0))
    return c


def decision(policy, raw, history, counts):
    """Probe the deployed two-view decision including both sets of quantiles."""
    views = policy.views(raw, history)
    chosen = bounded_action(*views)
    counts["changed"] += int(chosen != views[0].action)
    counts["anchor"] += int(views[1] is not None)
    if sum(raw.action_mask) > 1:
        short, long = [chosen if raw.deadline_s == d else policy.act(_deadline_probe(raw, d), history)
                       for d in (.15, .60)]
        counts["deadline_switch"] += int(short != long)
    if sum(raw.action_mask) >= 3:
        reverse, mapping = _reversed_servers(raw)
        others = policy.views(reverse, history)
        mask = torch.tensor(raw.action_mask)
        for a, b in zip(views, others, strict=True):
            if (a is None) != (b is None) or (a is not None and not torch.equal(
                    a.atoms[mapping][mask], b.atoms[mask])):
                counts["quantile_mismatch"] += 1
                break
        mapped = mapping[bounded_action(*others)]
        if mapped != chosen:
            counts["reversal_switch"] += 1
            counts["tie_switch"] += int(min(mapped, chosen) > 0 and
                                         views[0].scores[mapped] == views[0].scores[chosen])
    return chosen


@torch.inference_mode()
def episode(scene, channel_seed, policy):
    adapter = OwnIssuedDecisionAdapter(scene.environment(), policy.encoder)
    adapter.reset(seed=channel_seed)
    counts = Counter(deadline_switch=0, reversal_switch=0, tie_switch=0, quantile_mismatch=0,
                     anchor=0, changed=0)
    decisions = []
    while not adapter.environment.terminated:
        actions = {}
        for uid, raw in adapter.raw_observations.items():
            actions[uid] = decision(policy, raw, adapter.own_summary(uid), counts)
            decisions.append({"valid_sv_count": sum(raw.action_mask) - 1})
        adapter.step(actions)
    adapter.episode_boundary_metadata()
    env = adapter.environment
    if len(decisions) != len(env.tasks):
        raise RuntimeError("expected one decision per arrival")
    for task in env.tasks.values():
        key = f"{round(task.deadline_s * 1000)}ms"
        counts[key] += 1
        counts[key + "_missed"] += int(task.deadline_missed)
    row = {**flat._read_metrics({"metrics": terminal_metrics(env), "decisions": decisions}),
           "counts": dict(counts)}
    parent.check_counts(row)
    if not 0 <= counts["changed"] <= counts["anchor"] <= row["decisions_with_valid_v2v"]:
        raise RuntimeError("inconsistent decision accounting")
    return row


def evaluate(training, record, arm, inputs):
    plan = SVLoadEvaluation()
    seed = record["seed"]
    with deterministic_cpu():
        encoder = encoder_for(plan, CONTROL)
        path = training / f"{CONTROL}-{seed}.pt"
        if _sha(path) != record["checkpoint_sha256"]:
            raise ValueError("unverified checkpoint")
        agent, metadata = SharedDeadlineAgent.load_checkpoint(path, encoder)
        if (metadata != {k: v for k, v in record.items() if k != "checkpoint_sha256"}
                or model_fingerprint(agent) != record["final_model_sha256"]
                or agent.config != plan.learner.learning.agent_configuration("qr_dqn_cvar")
                or agent.seed != seed or arm not in (JOINT, QUEUE, AUDIT)):
            raise ValueError("checkpoint identity mismatch")
        agent.config = replace(agent.config, risk_weight=RISK)
        agent.online.eval()
        policy = CongestionPolicy(agent, encoder, clear_history=arm == JOINT)
        name = f"{arm}/seed-{seed}"
        results = {}

        def probe(ad, actor, uid, selected):
            return diagnose(policy, ad.raw_observations[uid], ad.own_summary(uid), selected)

        for case in inputs:
            if arm == AUDIT and case["profile"] not in PROFILES:
                continue
            scene, channel_seed = flat.replay_inputs(plan, case)
            if arm == AUDIT:
                row = flat.evaluate_episode(scene, channel_seed, encoder, agent, probe_fn=probe)
            else:
                row = episode(scene, channel_seed, policy)
            results[case["episode_id"]] = row
            if len(results) % 100 == 0:
                print(name, len(results), flush=True)
        if (model_fingerprint(agent) != record["final_model_sha256"]
                or agent.gradient_updates != record["updates"] or agent.seen_transitions != record["transitions"]):
            raise RuntimeError("frozen checkpoint mutated")
        return name, results

def attach_audit(cases, seed, rows):
    expected = {c["episode_id"] for c in cases if c["profile"] in PROFILES}
    if set(rows) != expected:
        raise ValueError("incomplete diagnostic replay")
    totals = {p: Counter() for p in PROFILES}
    for case in cases:
        if case["profile"] in PROFILES:
            original = case["policies"][f"{CONTROL}/seed-{seed}"]
            row = rows[case["episode_id"]]
            if any(row[k] != original[k] for k in ("metrics", "decisions_with_valid_v2v",
                                                   "decisions_with_multiple_valid_v2v")):
                raise ValueError("original episode outcomes changed")
            totals[case["profile"]].update(row["counts"])
    return totals


def summarize(cases, seeds):
    result = flat.summarize(cases, seeds, arms=(CONTROL, JOINT), references=REFERENCES,
                            historical_arms=(parent.shared.CANDIDATE, QUEUE))
    for case in cases:
        for name, row in case["policies"].items():
            if name not in REFERENCES:
                parent.check_counts(row)
    result["equivariance_check"] = all(
        c["quantile_mismatch"] == 0 and c["tie_switch"] == c["reversal_switch"]
        for methods in result["counts"].values() for c in methods.values())
    result["checks"] = {}
    for arm in (QUEUE, JOINT):
        checks = {}
        for profile in PROFILES:
            means = result["means"][profile]
            for metric in METRICS[:2]:
                a, b = means[arm][metric], means[CONTROL][metric]
                checks[f"{profile}/{metric}"] = a < b if profile == "high_load" else a <= b
        result["checks"][arm] = checks
    return result


def sources():
    return {"source_sha256": source_provenance()["source_sha256"],
            "analysis": {**archive.script_hashes(), Path(__file__).name: _sha(Path(__file__))}}


def prepare(root, plan):
    training = root / PARENT_TRAIN
    previous = _read(training / "contract.json")
    journal = _read(training / "training.json")
    with deterministic_cpu():
        current = comparison_plan(root, plan)
    if (digest(journal) != TRAIN_SHA or journal["contract_sha256"] != digest(previous)
            or digest({**current, "source": previous["source"]}) != digest(previous)):
        raise ValueError("unverified parent training or runtime")
    seeds = previous["seeds"]
    verify_pairs(journal["records"], seeds, len(previous["training"]), digest(previous), arms=ARMS)
    records = [r for r in journal["records"] if r["arm"] == CONTROL]
    cases = archive.reference_cohort(root, plan)
    identity = {
        "revision": "cached-mec-congestion-v1", **sources(), "runtime": previous["runtime"],
        "training_sha256": TRAIN_SHA, "reference_summary_sha256": SUMMARY_SHA,
        "cohort_sha256": digest(cases), "seeds": seeds, "references": REFERENCES,
        "control": CONTROL, "candidate": JOINT, "ablation": QUEUE, "inference_risk_weight": RISK,
        "primary_profile": "nominal", "primary_metric": METRICS[0],
        "stress_check": "lower high_load mean cost and mean seed CVaR versus original",
        "preservation_check": "nonincreasing nominal mean cost and mean seed CVaR versus original",
        "validation_cases": len(cases), "new_policy_rollouts": len(cases)*2*len(seeds),
        "replayed_controls": sum(c["profile"] in PROFILES for c in cases)*len(seeds),
        "reused_rollouts": sum(len(c["policies"]) for c in cases),
        "training_executed": False, "main_training_started": False, "test_split_accessed": False,
    }
    return records, cases, identity


def collect(output, cases, identity):
    audit, hashes = {}, {}
    for arm, seed in product((AUDIT, JOINT, QUEUE), identity["seeds"]):
        name = f"{arm}/seed-{seed}"
        rows = _read(output / f"{arm}-seed-{seed}.json")
        hashes[name] = digest(rows)
        if arm == AUDIT:
            audit[str(seed)] = attach_audit(cases, seed, rows)
        else:
            parent.shared.attach(cases, name, rows)
    result = summarize(cases, identity["seeds"])
    return {**result, "audit": audit, "result_sha256": hashes, "contract_sha256": digest(identity),
            "cases_sha256": digest(cases), "status": "complete"}


def run(archive_root, output, workers):
    records, cases, identity = prepare(archive_root, SVLoadEvaluation())
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", identity)
    inputs = [{k: v for k, v in c.items() if k != "policies"} for c in cases]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(evaluate, archive_root / PARENT_TRAIN, r, arm, inputs)
                for arm, r in product((JOINT, QUEUE, AUDIT), records)]
        for job in as_completed(jobs):
            name, rows = job.result()
            _publish(output / (name.replace("/", "-") + ".json"), rows)
            print("Completed", name, flush=True)
    result = collect(output, cases, identity)
    if any(identity[k] != v for k, v in sources().items()):
        raise RuntimeError("evaluation source changed")
    path = output / "profile-results.csv"
    parent.write_csv(path, result, cases)
    _publish(output / "summary.json", {**result, "csv_sha256": _sha(path)})
    print(result["checks"], result["equivariance_check"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    run(**vars(parser.parse_args()))
