"""Warm, single-thread CPU timing on common archived observations without output caching."""

import argparse
from copy import copy
from pathlib import Path
import platform
from random import Random
from statistics import mean, median
from time import get_clock_info, perf_counter_ns

import torch

from experiments.analysis import evaluate_fresh_wait as study
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.risk.tails import empirical_var

PARENT = "local-wait-v1-20261218"
MANIFEST = "5f3785def314f8e04eb313b0d7f8d451fc8319c298c5895793176daad3c985ac"
SOURCES = ("nominal", "high_load")


def snapshot(raw, history, queue, now):
    # LocalJob and the two observation records are immutable. Never retain the live client.
    state = copy(queue)
    state.pending = queue.pending.copy()
    state._seen = queue._seen.copy()
    return raw, history, state, now


def inputs(root, models):
    parent = root / PARENT
    manifest = _read(parent / "complete.json")
    if digest(manifest) != MANIFEST:
        raise ValueError("unexpected calibration archive")
    plan = SVLoadEvaluation()
    samples = []
    for profile in SOURCES:
        for i in range(study.TIMING_CASES):
            path = parent / "cases" / f"{profile}-{i:02}.json"
            if _sha(path) != manifest["sha256"][path.name]:
                raise ValueError("calibration case changed")
            controls = _read(path)["rows"]
            scene, seeds, _ = plan.case(profile, i)
            pair = study.archive.PairedCase(scene, seeds.channel_seed)
            for s in study.SEEDS:
                def record(*args):
                    samples.append((profile, snapshot(*args)))
                row = study.rollout(pair, models, study.SINGLE, s, {}, observe=record)
                old = controls[s][study.SINGLE]
                expected = sorted((int(tid), (t["slot"], t["action"])) for tid, t in old["tasks"].items())
                if (row["decisions"] != digest(expected) or row["metrics"] != old["metrics"]
                        or row["activity"] != old["activity"]):
                    raise ValueError("calibration trajectories diverged")
    return samples


def measure(models, samples):
    """Time one raw observation plus prepared owner history through final destination."""
    order = Random(study.MASTER)
    fixed = study.archive.references(study.MASTER)
    methods = [(a, t, tuple(t.split("-")), fixed.get(a)) for a, t in study.METHODS]
    times = {(a, t): [] for a, t in study.METHODS}
    indices = list(range(len(samples)))
    for repeat in range(-1, study.REPEATS):
        order.shuffle(indices)
        for i in (indices[:32] if repeat < 0 else indices):
            profile, (raw, history, queue, now) = samples[i]
            order.shuffle(methods)
            for arm, team, members, rule in methods:
                start = perf_counter_ns()
                if rule is None:
                    action = study.choose(models, members, raw, history, queue, now, arm != study.BASE)
                else:
                    action = rule.act(raw)
                elapsed = perf_counter_ns() - start
                if not raw.action_mask[action] or elapsed <= 0:
                    raise RuntimeError("invalid timed choice or timer resolution")
                if repeat >= 0:
                    times[arm, team].append((profile, elapsed))
    return [{"arm": a, "team": t, "samples_ns": times[a, t]} for a, t in study.METHODS]


def statistics(values):
    if not values or min(values) <= 0:
        raise ValueError("positive latency samples in nanoseconds required")
    return dict(calls=len(values), mean_s=mean(values)*1e-9, median_s=median(values)*1e-9,
                p95_s=empirical_var(values, alpha=.95)*1e-9, p99_s=empirical_var(values, alpha=.99)*1e-9,
                max_s=max(values)*1e-9, over_10ms=sum(v > 10_000_000 for v in values))


def summarize(records, counts):
    if (len(records) != len(study.METHODS)
            or {(r["arm"], r["team"]) for r in records} != set(study.METHODS)):
        raise ValueError("incomplete timing cohort")
    output = []
    for r in records:
        if len(r["samples_ns"]) != sum(counts.values()) * study.REPEATS:
            raise ValueError("timing sample count differs")
        for p in (*SOURCES, "pooled"):
            durations = [ns for profile, ns in r["samples_ns"] if profile == p or p == "pooled"]
            if p != "pooled" and len(durations) != counts[p] * study.REPEATS:
                raise ValueError("missing timing stratum")
            output.append(dict(source=p, method=r["arm"], members=r["team"], **statistics(durations)))
    return output


def run(archive_root, output):
    _, records, contract = study.prepare(archive_root)
    output.mkdir(parents=True, exist_ok=False)
    identity = dict(contract=digest(contract), script=_sha(Path(__file__)), calibration=MANIFEST,
                    processor=platform.processor(), resolution_s=get_clock_info("perf_counter").resolution,
                    warmup_per_method=32, inputs="matched prior raw and owner history, no prediction caching",
                    training_executed=False, test_split_accessed=False)
    _publish(output / "contract.json", identity)
    with deterministic_cpu(), torch.inference_mode():
        models, frozen = study.models_for(records, archive_root)
        samples = inputs(archive_root, models)
        counts = {p: sum(source == p for source, _ in samples) for p in SOURCES}
        print("Matched observations", counts, flush=True)
        measured = measure(models, samples)
        study.archive.check_frozen(frozen)
    summary = summarize(measured, counts)
    _publish(output / "samples.json", measured)
    _publish(output / "complete.json", dict(identity=digest(identity), counts=counts, summary=summary,
                                           samples_sha256=_sha(output / "samples.json")))
    print("Timed calls", sum(counts.values())*len(measured)*study.REPEATS, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
