"""Interleaved CPU timing of single-model views and complete destination decisions."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import get_clock_info, perf_counter_ns

import torch

from experiments.analysis import benchmark_fast_wait as prior, evaluate_fresh_wait as study
from experiments.analysis import verify_prepared_wait as verify
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import digest
from risk_aware_v2x.agents.fast_local_wait import FastLocalWaitPolicy
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy

VERSIONS = (study.SINGLE, prior.FAST, verify.PREPARED)
LEARNED = [(a, s) for s in study.SEEDS for a in VERSIONS]
METHODS = {"decision": LEARNED + [(a, "fixed") for a in study.REFERENCES], "views": LEARNED}
WARMUP = 32


def measure(models, samples, scope):
    """Call each implementation on identical raw inputs. Compare after stopping the clock."""
    rng = Random(study.MASTER)
    fixed = study.archive.references(study.MASTER)
    actors = {study.SINGLE: models, prior.FAST: {s: FastLocalWaitPolicy(models[s]) for s in study.SEEDS},
              verify.PREPARED: {s: PreparedLocalWaitPolicy(models[s]) for s in study.SEEDS}}
    methods = [(a, s, actors[a][s] if a in actors else fixed[a], (s,)) for a, s in METHODS[scope]]
    timings = {key: [] for key in METHODS[scope]}
    indices = list(range(len(samples)))
    views = scope == "views"
    for repeat in range(-1, study.REPEATS):
        rng.shuffle(indices)
        for i in (indices[:WARMUP] if repeat < 0 else indices):
            profile, (raw, history, queue, now) = samples[i]
            rng.shuffle(methods)
            outputs = {}
            for arm, seed, actor, members in methods:
                start = perf_counter_ns()
                if views:
                    result = actor.views(raw, history)
                elif seed == "fixed":
                    result = actor.act(raw)
                elif arm == study.SINGLE:
                    result = study.choose(models, members, raw, history, queue, now, True)
                else:
                    result = actor.act(raw, history, queue, now)
                elapsed = perf_counter_ns() - start
                if elapsed <= 0 or (not views and not raw.action_mask[result]):
                    raise ValueError("invalid timed sample")
                outputs[arm, seed] = result
                if repeat >= 0:
                    timings[arm, seed].append((profile, elapsed))
            for s in study.SEEDS:
                reference = outputs[study.SINGLE, s]
                for a in VERSIONS[1:]:
                    if views:
                        verify.prior.check_views(reference, outputs[a, s], raw.action_mask)
                    elif outputs[a, s] != reference:
                        raise ValueError("changed destination during benchmark")
    return [dict(scope=scope, method=a, seed=s, samples_ns=timings[a, s]) for a, s in METHODS[scope]]


def statistics(samples, counts):
    expected = [(scope, a, s) for scope, methods in METHODS.items() for a, s in methods]
    if ([(r["scope"], r["method"], r["seed"]) for r in samples] != expected
            or set(counts) != set(prior.clock.SOURCES) or any(v <= 0 for v in counts.values())):
        raise ValueError("incomplete timing inventory")
    table = []
    for scope, methods in METHODS.items():
        durations = {}
        order = None
        for row in samples:
            if row["scope"] != scope:
                continue
            sequence = [p for p, _ in row["samples_ns"]]
            if (Counter(sequence) != {p: n*study.REPEATS for p, n in counts.items()}
                    or (order is not None and order != sequence)):
                raise ValueError("missing or unpaired timing samples")
            order = sequence
            durations[row["method"], row["seed"]] = row["samples_ns"]
        for a in VERSIONS:
            durations[a, "all"] = [pair for s in study.SEEDS for pair in durations[a, s]]
        for (arm, seed), pairs in durations.items():
            for profile in (*prior.clock.SOURCES, "pooled"):
                ns = [v for p, v in pairs if profile == "pooled" or p == profile]
                table.append(dict(scope=scope, profile=profile, method=arm, seed=seed,
                                  **prior.clock.statistics(ns)))
    return table


def run(archive_root, parity, output):
    _, records, _, contract = verify.prepare(archive_root)
    episodes = prior.verify_replay(parity, contract)
    if digest(episodes) != verify.PRIOR_EPISODES:
        raise ValueError("changed replay inventory")
    output.mkdir(parents=True, exist_ok=False)
    identity = dict(contract=digest(contract), parity=digest(episodes), script=_sha(Path(__file__)),
                    methods=METHODS, repeats=study.REPEATS, warmup=WARMUP, seed=study.MASTER,
                    resolution_s=get_clock_info("perf_counter").resolution,
                    cache_predictions=False, training_executed=False, test_split_accessed=False)
    _publish(output / "contract.json", identity)
    with deterministic_cpu(), torch.inference_mode():
        models, frozen = study.models_for(records, archive_root)
        samples = prior.clock.inputs(archive_root, models)
        counts = dict(Counter(p for p, _ in samples))
        print("Matched inputs", counts, flush=True)
        rows = []
        for scope in METHODS:
            rows.extend(measure(models, samples, scope))
            print("Timed", scope, flush=True)
        study.archive.check_frozen(frozen)
    table = statistics(rows, counts)
    _publish(output / "samples.json", rows)
    _publish(output / "complete.json", dict(identity=digest(identity), samples_sha256=_sha(output / "samples.json"),
                                           counts=counts, table=digest(table)))
    for r in table:
        if r["seed"] == "all" and r["profile"] in ("pooled", "high_load"):
            print(r["scope"], r["profile"], r["method"], "mean ms", round(1000*r["mean_s"], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
