"""Confirm single-model warm timing and matched-input disagreement after temporal smoothing."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter_ns

import torch

from experiments.analysis import benchmark_local_wait as clock, confirm_seed_stability as confirm
from experiments.analysis import evaluate_seed_stability as pilot, evaluate_fresh_wait as study
from experiments.analysis.summarize_mec_energy import write_csv
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import digest
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy


def run(archive_root, output):
    _, records, _, protocol = pilot.prepare(archive_root)
    output.mkdir(parents=True, exist_ok=False)
    rng = Random(study.MASTER)
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = study.models_for(records, archive_root)
        previous = {s: PreparedLocalWaitPolicy(actor) for s, actor in actors.items()}
        candidate, fingerprints = pilot.build(actors)
        inputs = clock.inputs(archive_root, actors)
        policies = {pilot.CONTROL: previous, pilot.MID: candidate}
        methods = [(a, s, policies[a][s]) for s in study.SEEDS for a in confirm.ARMS]
        results = {(a, s): [] for a, s, _ in methods}
        actions = {}
        order = list(range(len(inputs)))
        for repeat in range(-1, study.REPEATS):
            rng.shuffle(order)
            for i in order[:32] if repeat < 0 else order:
                profile, args = inputs[i]
                rng.shuffle(methods)
                for arm, seed, actor in methods:
                    start = perf_counter_ns()
                    action = actor.act(*args)
                    ns = perf_counter_ns() - start
                    if not args[0].action_mask[action] or actions.setdefault((arm, seed, i), action) != action:
                        raise ValueError("invalid or nonrepeatable destination")
                    if repeat >= 0:
                        results[arm, seed].append((profile, ns))
        study.archive.check_frozen(frozen)
    table, agreement = [], []
    for arm in confirm.ARMS:
        for p in (*clock.SOURCES, "pooled"):
            indices = [i for i, (name, _) in enumerate(inputs) if name == p or p == "pooled"]
            choices = [[actions[arm, seed, i] for seed in study.SEEDS] for i in indices]
            agreement.append(dict(method=arm, profile=p, observations=len(choices),
                                  destination_disagreements=sum(len(set(row)) > 1 for row in choices),
                                  route_disagreements=sum(0 in row and any(row) for row in choices)))
            for seed in (*study.SEEDS, "all"):
                members = study.SEEDS if seed == "all" else (seed,)
                ns = [t for s in members for profile, t in results[arm, s] if profile == p or p == "pooled"]
                if len(ns) != len(indices)*len(members)*study.REPEATS:
                    raise ValueError("incomplete clock")
                table.append(dict(method=arm, profile=p, seed=seed, **clock.statistics(ns)))
    _publish(output / "samples.json", [dict(method=a, seed=s, samples_ns=values) for (a, s), values in results.items()])
    write_csv(output / "timing.csv", table)
    write_csv(output / "agreement.csv", agreement)
    _publish(output / "clock.json", dict(protocol=digest(protocol), script=_sha(Path(__file__)),
             clock=_sha(Path(clock.__file__)), models=fingerprints, counts=dict(Counter(p for p, _ in inputs)),
             seed=study.MASTER, repeats=study.REPEATS, warmup=32, samples_sha256=_sha(output / "samples.json"),
             timing_sha256=_sha(output / "timing.csv"), agreement_sha256=_sha(output / "agreement.csv"),
             training_executed=False, test_split_accessed=False))
    print("Timed calls", sum(map(len, results.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
