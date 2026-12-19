"""Evaluate the original and midpoint separately on exactly the archived development cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import torch

from experiments.analysis import train_seed_replication as train
from experiments.analysis.train_seed_replication import ARMS, COHORTS, SEEDS, check, pilot
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy
from risk_aware_v2x.agents.replay_congestion import ReplayCongestionPolicy
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent

STUDY = pilot.study
MEMBERS = tuple(map(str, SEEDS))
LAST = "seed-stability-confirm-v1-20261219"
LAST_SHA = "3af470db6daa461ab2c60fba16680f038cd8c7a83d0452eb13bda4e6050d2272"


def relative_name(cohort, case):
    return cohort + "/" + STUDY.archive.filename(case)


def prepare(root, training):
    with deterministic_cpu():
        contract = train.protocol(root)
    records = train.checked_records(training, contract)
    runs, hashes = [], {}
    for cohort in COHORTS:
        folder = LAST if cohort == check.COHORT else cohort
        complete = _read(root / folder / "complete.json")
        expected = LAST_SHA if folder == LAST else pilot.prior.INPUTS[folder]
        if digest(complete) != expected:
            raise ValueError("unmatched evaluation parent")
        for c in check.cases() if folder == LAST else STUDY.cases():
            runs.append((cohort, c))
            hashes[relative_name(cohort, c)] = complete["sha256"][STUDY.archive.filename(c)]
    if len(runs) != len(hashes) or len(runs) != contract["cases"]:
        raise ValueError("wrong development coverage")
    protocol = dict(revision="single-model-replication-eval-v1", training=digest(contract),
                    records=digest(records), source=contract["source"], script=_sha(Path(__file__)),
                    cases=digest(runs), archived_inputs=digest(hashes), models=MEMBERS, methods=ARMS,
                    learned_rollouts=contract["learned_rollouts"], fixed=contract["fixed_means_sha256"],
                    main_training_started=False, test_split_accessed=False)
    return runs, hashes, records, protocol


def models_for(training, records):
    plan = SVLoadEvaluation()
    actors, frozen = {}, []
    for r in records:
        seed = r["seed"]
        path = training / f"{train.CONTROL}-{seed}.pt"
        encoder = train.parent.encoder_for(plan, train.CONTROL)
        if _sha(path) != r["checkpoint_sha256"]:
            raise ValueError("changed model archive")
        agent, metadata = SharedDeadlineAgent.load_checkpoint(path, encoder)
        if (agent.seed != seed or agent.config != plan.learner.learning.agent_configuration("qr_dqn_cvar")
                or metadata != {k: v for k, v in r.items() if k != "checkpoint_sha256"}):
            raise ValueError("unmatched checkpoint content")
        agent.config = replace(agent.config, risk_weight=STUDY.archive.RISK)
        agent.online.eval()
        actors[str(seed)] = ReplayCongestionPolicy(agent, encoder)
        frozen.append((agent, r))
    if set(actors) != set(MEMBERS) or len(frozen) != len(MEMBERS) or STUDY.archive.RISK != .25:
        raise ValueError("missing seed or changed risk rule")
    STUDY.archive.check_frozen(frozen)
    midpoint, signatures = pilot.build(actors)
    return {ARMS[0]: {s: PreparedLocalWaitPolicy(a) for s, a in actors.items()},
            ARMS[1]: midpoint}, frozen, signatures


def paired_input(root, cohort, c, expected_sha, plan):
    last = cohort == check.COHORT
    path = root / (LAST if last else cohort) / "cases" / STUDY.archive.filename(c)
    if _sha(path) != expected_sha:
        raise ValueError("changed archived case")
    archived = _read(path)
    if last:
        scene, seeds, load = check.PLAN.case(c["profile"], c["index"])
        if c["seeds"] != dict(asdict(seeds), server_load_seed=load):
            raise ValueError("changed confirmation input")
        pair = STUDY.archive.PairedCase(scene, seeds.channel_seed)
    else:
        pair = pilot.prior.make_pair(cohort, c, plan)
    expected = {t.task_id: (t.deadline_s, t.energy_budget_j) for t in pair.base.tasks}
    mec = pair.base.mec
    if (archived["profile"] != c["profile"]
            or archived["service_hz"] != mec.cpu_capacity_hz - mec.background_cpu_load_hz):
        raise ValueError("profile or service mismatch")
    if cohort == COHORTS[0]:
        tasks = archived["rows"]["11"][ARMS[0]]["tasks"]
        if {int(k): t["deadline"] for k, t in tasks.items()} != {k: v[0] for k, v in expected.items()}:
            raise ValueError("unmatched original tasks")
    elif (any(archived[k] != c[k] for k in c) or archived["scene"] != pair.base.fingerprint
          or archived["tasks" if last else "task_digest"] != digest(sorted(expected.items()))
          or (not last and archived["gain"] != digest(pair.gains and sorted(pair.gains.items())))):
        raise ValueError("unmatched scene, channel, gain or task stream")
    return pair, expected, archived["episode_id"], archived["service_hz"]


def evaluate(pair, expected, policies):
    # The prepared actor receives only its own observation and queue on each dispatch.
    return {s: {a: pilot.rollout(pair, policies[a][s], s, expected) for a in ARMS} for s in MEMBERS}


def worker(root, training, output, records, key, assignments):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        policies, frozen, signatures = models_for(training, records)
        for i, (cohort, case, sha) in enumerate(assignments, 1):
            pair, expected, episode, rate = paired_input(root, cohort, case, sha, plan)
            rows = evaluate(pair, expected, policies)
            _publish(output / relative_name(cohort, case),
                     dict(cohort=cohort, case=case, contract=key, models=signatures,
                          episode_id=episode, service_hz=rate, scene=pair.base.fingerprint,
                          tasks=digest(sorted(expected.items())), rows=rows))
            if i % 25 == 0:
                print(cohort, i, "/", len(assignments), flush=True)
        STUDY.archive.check_frozen(frozen)
    return signatures


def run(archive_root, training, output, workers):
    if workers < 1:
        raise ValueError("positive worker count required")
    runs, hashes, records, plan = prepare(archive_root, training)
    key = digest(plan)
    output.mkdir(parents=True, exist_ok=False)
    for cohort in COHORTS:
        (output / cohort).mkdir()
    _publish(output / "contract.json", plan)
    jobs = [(cohort, c, hashes[relative_name(cohort, c)]) for cohort, c in runs]
    print("Fixed comparison", key, len(jobs), "cases", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, archive_root, training, output, records, key, jobs[i::workers])
                   for i in range(workers)]
        identities = [f.result() for f in as_completed(futures)]
    if any(m != identities[0] for m in identities) or digest(prepare(archive_root, training)[3]) != key:
        raise ValueError("changed source or snapshot")
    files = {path: _sha(output / path) for path in hashes}
    _publish(output / "complete.json", dict(contract=key, models=identities[0], sha256=files))
    print("Completed", len(files), "cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    run(**vars(parser.parse_args()))
