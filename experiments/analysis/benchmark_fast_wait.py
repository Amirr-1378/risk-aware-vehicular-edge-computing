"""Interleaved warm CPU benchmark for the original and compact single-model policy."""

import argparse
from pathlib import Path
from random import Random
from time import get_clock_info, perf_counter_ns

import torch

from experiments.analysis import benchmark_local_wait as clock, verify_fast_wait as verify
from experiments.analysis import evaluate_fresh_wait as study
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest
from risk_aware_v2x.agents.fast_local_wait import FastLocalWaitPolicy

FAST = "fast_local_wait"
METHODS = ([(a, s) for s in study.SEEDS for a in (study.SINGLE, FAST)]
           + [(a, "fixed") for a in study.REFERENCES])


def verify_replay(parity, contract):
    key = digest(contract)
    manifest = _read(parity / "complete.json")
    episodes = _read(parity / "episodes.json")
    if (digest(_read(parity / "contract.json")) != key or manifest["contract"] != key
            or manifest["episodes"] != digest(episodes) or len(episodes) != contract["rollouts"]):
        raise ValueError("unverified parity archive")
    return episodes


def measure(models, samples):
    """Match the original warm clock and check each pair outside of the timed interval."""
    rng = Random(study.MASTER)
    fixed = study.archive.references(study.MASTER)
    fast = {s: FastLocalWaitPolicy(models[s]) for s in study.SEEDS}
    methods = [(a, t, (t,), fixed.get(a)) for a, t in METHODS]
    indices = list(range(len(samples)))
    timings = {key: [] for key in METHODS}
    for repeat in range(-1, study.REPEATS):
        rng.shuffle(indices)
        for i in (indices[:32] if repeat < 0 else indices):
            p, (raw, history, queue, now) = samples[i]
            rng.shuffle(methods)
            decisions = {}
            for arm, team, members, rule in methods:
                start = perf_counter_ns()
                if arm == FAST:
                    action = fast[team].act(raw, history, queue, now)
                elif rule is None:
                    action = study.choose(models, members, raw, history, queue, now, True)
                else:
                    action = rule.act(raw)
                elapsed = perf_counter_ns() - start
                if elapsed <= 0 or not raw.action_mask[action]:
                    raise RuntimeError("invalid timed decision or duration")
                decisions[arm, team] = action
                if repeat >= 0:
                    timings[arm, team].append((p, elapsed))
            if any(decisions[FAST, s] != decisions[study.SINGLE, s] for s in study.SEEDS):
                raise ValueError("destination changed during paired benchmark")
    return [{"arm": a, "team": t, "samples_ns": timings[a, t]} for a, t in METHODS]


def statistics(rows, counts):
    if ([(r["arm"], r["team"]) for r in rows] != METHODS or set(counts) != set(clock.SOURCES)
            or any(v <= 0 for v in counts.values())):
        raise ValueError("incomplete benchmark")
    table = []
    for r in rows:
        for p in (*clock.SOURCES, "pooled"):
            durations = [ns for group, ns in r["samples_ns"] if group == p or p == "pooled"]
            expected = sum(counts.values()) if p == "pooled" else counts[p]
            if len(durations) != expected * study.REPEATS:
                raise ValueError("incomplete timing records")
            table.append(dict(profile=p, method=r["arm"], seed=r["team"], **clock.statistics(durations)))
    return table


def run(archive_root, parity, output):
    _, records, _, contract = verify.prepare(archive_root)
    episodes = verify_replay(parity, contract)
    output.mkdir(parents=True, exist_ok=False)
    identity = dict(parity=digest(episodes), contract=digest(contract), script=_sha(Path(__file__)),
                    methods=METHODS, repeats=study.REPEATS, warmup=32, seed=study.MASTER,
                    resolution_s=get_clock_info("perf_counter").resolution,
                    cache_predictions=False, training_executed=False, test_split_accessed=False)
    _publish(output / "contract.json", identity)
    with deterministic_cpu(), torch.inference_mode():
        models, frozen = study.models_for(records, archive_root)
        samples = clock.inputs(archive_root, models)
        counts = {p: sum(group == p for group, _ in samples) for p in clock.SOURCES}
        print("Matched inputs", counts, flush=True)
        rows = measure(models, samples)
        study.archive.check_frozen(frozen)
        params = list(frozen[0][0].online.parameters())
        size = sum(t.numel()*t.element_size() for t in params)
    table = statistics(rows, counts)
    _publish(output / "samples.json", rows)
    _publish(output / "complete.json", dict(identity=digest(identity), samples_sha256=_sha(output / "samples.json"),
                                           weights_bytes=size, counts=counts, table=digest(table)))
    print("Timed calls", sum(counts.values())*len(METHODS)*study.REPEATS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
