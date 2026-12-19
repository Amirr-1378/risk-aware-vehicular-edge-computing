"""Prospective paired check on 40 new validation indices at two user arrival rates."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import torch

from experiments.analysis import evaluate_seed_stability as pilot, evaluate_fresh_wait as study
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy

PROFILES = ("nominal", "high_load")
PLAN = SVLoadEvaluation(revision="single-model-interval-validation-v1", master_seed=20261219)
COHORT = "interval-validation-v1"
ARMS = (pilot.CONTROL, pilot.MID)


def cases():
    seeds = PLAN.manifest()["validation_seeds"]
    used = {v for c in study.cases() for v in c["seeds"].values()}
    used.update(v for s in SVLoadEvaluation().manifest()["validation_seeds"]
                for k, v in s.items() if k.endswith("seed"))
    if any(v in used for row in seeds for k, v in row.items() if k.endswith("seed")):
        raise ValueError("previous validation streams reused")
    return [dict(profile=p, index=i, episode_id=f"{COHORT}:{p}:{i}", seeds=keys)
            for i, keys in enumerate(seeds) for p in PROFILES]


def prepare(root):
    _, records, _, base = pilot.prepare(root)
    rows = cases()
    protocol = dict(revision=COHORT, parent=digest(base), script=_sha(Path(__file__)), plan=asdict(PLAN),
                    methods=ARMS, references=study.REFERENCES, seeds=study.SEEDS, cases=rows,
                    rollouts=len(rows)*(len(ARMS)*len(study.SEEDS)+len(study.REFERENCES)),
                    hypothesis="lower range and sample SD of high-load MEC work across all seeds",
                    primary="nominal mean cost and CVaR guard unchanged",
                    guard="retain comparisons against fixed references, report all regressions against original",
                    selection="fixed midpoint, no re-tuning, no seed or checkpoint selection",
                    training_executed=False, main_training_started=False, test_split_accessed=False)
    return rows, records, protocol


def evaluate(case, policies):
    scene, seeds, load = PLAN.case(case["profile"], case["index"])
    if case["seeds"] != dict(asdict(seeds), server_load_seed=load):
        raise ValueError("inconsistent validation seeds")
    pair = study.archive.PairedCase(scene, seeds.channel_seed)
    expected = {t.task_id: (t.deadline_s, t.energy_budget_j) for t in pair.base.tasks}
    fixed = study.archive.references(seeds.policy_seed)
    rows = {s: {arm: pilot.rollout(pair, policies[arm][s], s, expected) for arm in ARMS}
            for s in study.SEEDS}
    rows["fixed"] = {}
    for method in study.REFERENCES:
        row = study.rollout(pair, {}, method, "fixed", fixed)
        study.check_outcome(row, expected)
        rows["fixed"][method] = row
    mec = pair.base.mec
    return dict(**case, scene=scene.fingerprint, tasks=digest(sorted(expected.items())),
                rows=rows, service_hz=mec.cpu_capacity_hz-mec.background_cpu_load_hz)


def worker(root, assignments, records, output, key):
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = study.models_for(records, root)
        midpoint, signatures = pilot.build(actors)
        policies = {pilot.MID: midpoint, pilot.CONTROL: {s: PreparedLocalWaitPolicy(a) for s, a in actors.items()}}
        for i, c in enumerate(assignments, 1):
            row = evaluate(c, policies)
            _publish(output / "cases" / study.archive.filename(c), dict(**row, contract=key, models=signatures))
            if i % 5 == 0:
                print(c["index"], i, "/", len(assignments), flush=True)
        study.archive.check_frozen(frozen)
    return signatures


def run(archive_root, output, workers):
    if workers < 1:
        raise ValueError("positive worker count required")
    rows, records, protocol = prepare(archive_root)
    key = digest(protocol)
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    _publish(output / "contract.json", protocol)
    print("Fixed check", key, protocol["rollouts"], flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, archive_root, [r for r in rows if r["index"] % workers == i],
                            records, output, key) for i in range(workers)]
        identities = [job.result() for job in as_completed(jobs)]
    if (any(m != identities[0] for m in identities) or digest(prepare(archive_root)[2]) != key):
        raise ValueError("changed source or snapshot")
    files = {study.archive.filename(c): _sha(output / "cases" / study.archive.filename(c)) for c in rows}
    _publish(output / "complete.json", dict(contract=key, models=identities[0], sha256=files))
    print("Completed", len(files), "cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
