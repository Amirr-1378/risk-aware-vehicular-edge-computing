"""Interleaved warm CPU check of both snapshots on the prior common inputs."""

import argparse
from pathlib import Path
from random import Random
from time import perf_counter_ns

import torch

from experiments.analysis import benchmark_local_wait as clock, evaluate_seed_replication as study
from experiments.analysis.train_seed_replication import ARMS, pilot
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import digest


def measure(samples, actors):
    rng = Random(study.STUDY.MASTER)
    methods = [(a, s) for s in study.MEMBERS for a in ARMS]
    times = {(a, s, p): [] for a, s in methods for p in clock.SOURCES}
    choices, order = {}, list(range(len(samples)))
    for repeat in range(-1, study.STUDY.REPEATS):
        rng.shuffle(order)
        for i in order[:32] if repeat < 0 else order:
            profile, args = samples[i]
            rng.shuffle(methods)
            for a, s in methods:
                policy = actors[a][s]
                start = perf_counter_ns()
                choice = policy.act(*args)
                elapsed = perf_counter_ns() - start
                if not args[0].action_mask[choice] or choices.setdefault((a, s, i), choice) != choice:
                    raise ValueError("invalid or nonrepeatable destination")
                if repeat >= 0:
                    times[a, s, profile].append(elapsed)
    results = []
    for p in clock.SOURCES:
        indices = [i for i, (name, _) in enumerate(samples) if name == p]
        for a in ARMS:
            destinations = [{choices[a, s, i] for s in study.MEMBERS} for i in indices]
            by_seed = {s: clock.statistics(times[a, s, p]) for s in study.MEMBERS}
            pooled = clock.statistics([ns for s in study.MEMBERS for ns in times[a, s, p]])
            results.append(dict(profile=p, method=a, inputs=len(indices), by_seed=by_seed, pooled=pooled,
                                different_routes=sum(0 in v and len(v) > 1 for v in destinations),
                                different_destinations=sum(len(v) > 1 for v in destinations)))
    return results


def run(archive_root, training, output):
    _, _, records, plan = study.prepare(archive_root, training)
    with deterministic_cpu(), torch.inference_mode():
        _, previous, _, _ = pilot.prepare(archive_root)
        calibration, original = study.STUDY.models_for(previous, archive_root)
        samples = clock.inputs(archive_root, calibration)
        actors, frozen, signatures = study.models_for(training, records)
        results = measure(samples, actors)
        study.STUDY.archive.check_frozen(frozen + original)
    _publish(output, dict(script=_sha(Path(__file__)), contract=digest(plan), methods=ARMS,
                          calibration=clock.MANIFEST, midpoint_models=signatures, results=results,
                          warmup=32, repeats=study.STUDY.REPEATS, shuffle_seed=study.STUDY.MASTER,
                          main_training_started=False, test_split_accessed=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
