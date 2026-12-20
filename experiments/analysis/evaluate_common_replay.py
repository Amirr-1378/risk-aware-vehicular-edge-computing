"""Evaluate five individual common-replay agents against their archived online fits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import torch

from experiments.analysis import train_common_replay as train
from experiments.analysis.train_common_replay import COHORTS, CONTROL, ONLINE, SOURCE, parent, previous
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy
from risk_aware_v2x.agents.replay_congestion import ReplayCongestionPolicy
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent

MEMBERS = previous.MEMBERS
ANCHOR = str(SOURCE)


def prepare(root, training):
    contract, originals, runs, hashes, archive = train.prepare(root)
    journal = _read(training / "training.json")
    if journal["contract"] != digest(contract) or digest(_read(training / "contract.json")) != digest(contract):
        raise ValueError("unmatched common-replay training")
    train.verify(journal["records"], journal["proofs"], contract, originals)
    proof = journal["proofs"][ANCHOR]
    if digest(journal["blocks"]) != proof["stream"]:
        raise ValueError("changed sampled batches")
    for i, key in enumerate(journal["blocks"]):
        if digest(_read(training / "stream" / f"{i:04}.json")) != key:
            raise ValueError("changed stream block")
    plan = dict(revision="common-replay-eval-v1", script=_sha(Path(__file__)),
                training=digest(journal), contract=digest(contract), controls=train.MANIFEST,
                members=MEMBERS, cases=len(runs), rollouts=len(runs)*len(MEMBERS),
                inference_risk_weight=previous.STUDY.archive.RISK, alpha=.9,
                anchor="exact trajectory and outcome equality for first seed on all cases",
                training_executed=False, main_training_started=False, test_split_accessed=False)
    return plan, runs, hashes, archive["sha256"], journal


def models(training, journal):
    plan = SVLoadEvaluation()
    policies, frozen = {}, []
    for r in journal["records"]:
        seed = str(r["seed"])
        path = training / f"{CONTROL}-{seed}.pt"
        if _sha(path) != r["checkpoint_sha256"]:
            raise ValueError("changed weights")
        encoder = parent.encoder_for(plan, CONTROL)
        agent, metadata = SharedDeadlineAgent.load_checkpoint(path, encoder)
        proof = journal["proofs"][seed]
        if (metadata != {k: v for k, v in r.items() if k != "checkpoint_sha256"}
                or str(agent.seed) != seed or agent.config != plan.learner.learning.agent_configuration("qr_dqn_cvar")
                or previous.pilot.fingerprint(agent.target) != proof["target"]
                or digest(agent.replay.state_dict()) != proof["final_replay"]):
            raise ValueError("checkpoint content mismatch")
        agent.config = replace(agent.config, risk_weight=previous.STUDY.archive.RISK)
        agent.online.eval()
        frozen.append((agent, r))
        policies[seed] = PreparedLocalWaitPolicy(ReplayCongestionPolicy(agent, encoder))
    if (set(policies) != set(MEMBERS) or {a.risk_weight for a in policies.values()} != {.25}
            or len({a.limits for a in policies.values()}) != 1):
        raise ValueError("inconsistent prepared actor or congestion limits")
    previous.STUDY.archive.check_frozen(frozen)
    return policies, frozen


def controls(root, cohort, case, key):
    path = root / train.PARENT_EVAL / previous.relative_name(cohort, case)
    if _sha(path) != key:
        raise ValueError("archived online case changed")
    result = _read(path)
    if result["cohort"] != cohort or result["case"] != case or set(result["rows"]) != set(MEMBERS):
        raise ValueError("unmatched archived inputs")
    return result


def compare_anchor(actual, expected):
    normalized = {**actual, "actions": {str(k): v for k, v in actual["actions"].items()}}
    if normalized != expected:
        raise ValueError("regenerated first seed did not reproduce its online trajectory")


def worker(root, training, output, journal, key, jobs):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        policies, frozen = models(training, journal)
        for i, (cohort, case, sha, old_sha) in enumerate(jobs, 1):
            pair, expected, episode, rate = previous.paired_input(root, cohort, case, sha, plan)
            old = controls(root, cohort, case, old_sha)
            if (old["episode_id"] != episode or old["service_hz"] != rate
                    or old["scene"] != pair.base.fingerprint or old["tasks"] != digest(sorted(expected.items()))):
                raise ValueError("exogenous case mismatch")
            rows = {s: previous.pilot.rollout(pair, policies[s], s, expected) for s in MEMBERS}
            compare_anchor(rows[ANCHOR], old["rows"][ANCHOR][ONLINE])
            _publish(output / previous.relative_name(cohort, case),
                     dict(cohort=cohort, case=case, episode_id=episode, contract=key, original=old_sha,
                          service_hz=rate, tasks=old["tasks"], rows=rows))
            if i % 40 == 0:
                print(cohort, i, "/", len(jobs), flush=True)
        previous.STUDY.archive.check_frozen(frozen)
    return len(jobs)


def run(archive_root, training, output, workers):
    if workers < 1:
        raise ValueError("positive worker count required")
    plan, runs, hashes, archived, journal = prepare(archive_root, training)
    key = digest(plan)
    output.mkdir(parents=True, exist_ok=False)
    for folder in COHORTS:
        (output / folder).mkdir()
    _publish(output / "contract.json", plan)
    jobs = []
    for cohort, c in runs:
        name = previous.relative_name(cohort, c)
        jobs.append((cohort, c, hashes[name], archived[name]))
    print("Fixed comparison", key, plan["rollouts"], flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, archive_root, training, output, journal, key, jobs[i::workers])
                   for i in range(workers)]
        count = sum(f.result() for f in as_completed(futures))
    if count != len(hashes) or digest(prepare(archive_root, training)[0]) != key:
        raise ValueError("incomplete or changed evaluation")
    files = {path: _sha(output / path) for path in hashes}
    _publish(output / "complete.json", dict(contract=key, anchor_matches=count, sha256=files))
    print("Verified", count, "matched cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    run(**vars(parser.parse_args()))
