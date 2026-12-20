"""Evaluate single QR-CVaR policies from the paired-sampler training experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import torch

from experiments.analysis import evaluate_common_replay as prior
from experiments.analysis import train_paired_sampling as train
from experiments.analysis.evaluate_common_replay import ANCHOR, MEMBERS, ONLINE, previous
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy
from risk_aware_v2x.agents.replay_congestion import ReplayCongestionPolicy
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent


def prepare(root, training):
    contract, originals, runs, hashes, archive = train.prepare(root)
    journal = _read(training / "training.json")
    train.verify(training, journal, contract, originals)
    plan = dict(revision="paired-replay-sampling-eval-v1", script=_sha(Path(__file__)),
                shared_checks=_sha(Path(prior.__file__)), contract=digest(contract),
                training=digest(journal), controls=digest(archive), members=MEMBERS,
                cases=len(runs), rollouts=len(runs)*len(MEMBERS),
                new_rollouts=len(runs)*(len(MEMBERS)-1), reference_seed=ANCHOR,
                reuse="online reference seed only after exact network, target and replay checks",
                risk_weight=previous.STUDY.archive.RISK, alpha=.9, training_executed=False,
                main_training_started=False, test_split_accessed=False)
    return plan, runs, hashes, archive["sha256"], journal


def models(root, training, journal):
    plan = SVLoadEvaluation()
    policies, frozen = {}, []
    for r in journal["records"]:
        key = str(r["seed"])
        path = training / f"{train.CONTROL}-{key}.pt"
        if _sha(path) != r["checkpoint_sha256"]:
            raise ValueError("changed model")
        encoder = train.parent.encoder_for(plan, train.CONTROL)
        agent, metadata = SharedDeadlineAgent.load_checkpoint(path, encoder)
        proof = journal["proofs"][key]
        if (metadata != {k: v for k, v in r.items() if k != "checkpoint_sha256"}
                or str(agent.seed) != key or agent.config != plan.learner.learning.agent_configuration("qr_dqn_cvar")
                or previous.pilot.fingerprint(agent.target) != proof["target"]
                or digest(agent.replay.state_dict()) != proof["final_replay"]
                or digest(agent.replay.state_dict()["rng_state"]) != proof["rng"]):
            raise ValueError("invalid fitted agent")
        if key == ANCHOR:
            archive = root / train.base.PARENT_TRAIN / path.name
            original, _ = SharedDeadlineAgent.load_checkpoint(archive, encoder)
            if (original.config != agent.config or previous.pilot.fingerprint(original.online) != r["final_model_sha256"]
                    or previous.pilot.fingerprint(original.target) != proof["target"]
                    or digest(original.replay.state_dict()) != proof["final_replay"]):
                raise ValueError("cannot reuse control outcomes")
        agent.config = replace(agent.config, risk_weight=previous.STUDY.archive.RISK)
        agent.online.eval()
        frozen.append((agent, r))
        policies[key] = PreparedLocalWaitPolicy(ReplayCongestionPolicy(agent, encoder))
    if set(policies) != set(MEMBERS) or {a.risk_weight for a in policies.values()} != {.25}:
        raise ValueError("invalid prepared model roster")
    previous.STUDY.archive.check_frozen(frozen)
    return policies, frozen


def evaluate(pair, expected, episode, rate, old, policies):
    if (old["episode_id"] != episode or old["service_hz"] != rate
            or old["scene"] != pair.base.fingerprint or old["tasks"] != digest(sorted(expected.items()))):
        raise ValueError("exogenous case mismatch")
    control = old["rows"][ANCHOR][ONLINE]
    previous.STUDY.check_outcome(control, expected)
    return {s: control if s == ANCHOR else previous.pilot.rollout(pair, policies[s], s, expected)
            for s in MEMBERS}


def worker(root, training, output, journal, key, jobs):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        policies, frozen = models(root, training, journal)
        for i, (cohort, case, sha, old_sha) in enumerate(jobs, 1):
            inputs = previous.paired_input(root, cohort, case, sha, plan)
            old = prior.controls(root, cohort, case, old_sha)
            rows = evaluate(*inputs, old, policies)
            _publish(output / previous.relative_name(cohort, case),
                     dict(cohort=cohort, case=case, episode_id=old["episode_id"], contract=key, original=old_sha,
                          service_hz=old["service_hz"], tasks=old["tasks"], rows=rows))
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
    for folder in train.base.COHORTS:
        (output / folder).mkdir()
    _publish(output / "contract.json", plan)
    jobs = []
    for cohort, c in runs:
        name = previous.relative_name(cohort, c)
        jobs.append((cohort, c, hashes[name], archived[name]))
    print("Paired sampler evaluation", key, plan["new_rollouts"], flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, archive_root, training, output, journal, key, jobs[i::workers])
                   for i in range(workers)]
        count = sum(f.result() for f in as_completed(futures))
    if count != len(hashes) or digest(prepare(archive_root, training)[0]) != key:
        raise ValueError("changed plan or missing evaluations")
    files = {path: _sha(output / path) for path in hashes}
    _publish(output / "complete.json", dict(contract=key, reused=count, sha256=files))
    print("Verified", count, "matched cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    run(**vars(parser.parse_args()))
