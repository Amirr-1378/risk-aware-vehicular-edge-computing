"""Audit dispatch parity, interleaved timing and fixed-path sensitivity."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from experiments.analysis import benchmark_fast_wait as bench, evaluate_fresh_wait as study
from experiments.analysis import summarize_fresh_wait as prior, verify_fast_wait as verify
from experiments.analysis.summarize_mec_energy import write_csv
from experiments.analysis.summarize_slot_deadline import per_model
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest

COUNTS = ("decisions", "anchors", "valid_scores", "quantiles", "skipped_sv_rows", "total_sv_rows")
VERSIONS = (study.SINGLE, bench.FAST)


def parity_table(episodes, cases):
    expected = {(folder, study.archive.filename(c), s): c["profile"]
                for folder in verify.INPUTS for c in cases for s in study.SEEDS}
    groups = defaultdict(Counter)
    for r in episodes:
        key = r["cohort"], r["case"], r["seed"]
        if (expected.pop(key, None) != r["profile"] or r["valid_scores"]*51 != r["quantiles"]
                or r["valid_scores"] + r["skipped_sv_rows"] != r["total_sv_rows"] + r["decisions"] + r["anchors"]):
            raise ValueError("unmatched trajectory or prediction counts")
        groups[r["cohort"], r["profile"], r["seed"]].update(rollouts=1, **{k: r[k] for k in COUNTS})
    if expected:
        raise ValueError("incomplete replay")
    return [dict(cohort=f, profile=p, seed=s, **counts) for (f, p, s), counts in sorted(groups.items())]


def load_clock(folder, episodes, contract):
    identity = _read(folder / "contract.json")
    done = _read(folder / "complete.json")
    if (identity["parity"] != digest(episodes) or identity["contract"] != digest(contract)
            or identity["script"] != _sha(Path(bench.__file__)) or digest(identity) != done["identity"]
            or done["samples_sha256"] != _sha(folder / "samples.json")):
        raise ValueError("unmatched timing records")
    samples = _read(folder / "samples.json")
    table = bench.statistics(samples, done["counts"])
    if digest(table) != done["table"]:
        raise ValueError("timing statistics changed")
    for p in (*bench.clock.SOURCES, "pooled"):
        for arm in VERSIONS:
            ns = [v for r in samples if r["arm"] == arm for profile, v in r["samples_ns"]
                  if p == "pooled" or p == profile]
            table.append(dict(profile=p, method=arm, seed="all", **bench.clock.statistics(ns)))
    return table, done


def sensitivity(by_profile, table):
    """Reuse unchanged task histories and apply each method's own pooled CPU times."""
    times = {(r["method"], r["seed"]): r for r in table if r["profile"] == "pooled"}
    members = defaultdict(list)
    for p, episodes in by_profile.items():
        for arm, seed in bench.METHODS:
            source = study.SINGLE if arm == bench.FAST else arm
            rows = [e["rows"][seed][source] for e in episodes]
            stats = per_model(episodes, seed, source)
            clock = times[arm, seed]
            for mode in prior.DELAY:
                x = prior.exposure(rows, stats, clock[mode])
                for watts in study.POWERS_W:
                    members[p, arm, mode, watts].append(prior.projected(x, clock["mean_s"], watts))
    means = {k: prior.average(items, prior.SENSITIVITY) for k, items in members.items()}
    for name, profiles in prior.GROUPS.items():
        for arm in (*VERSIONS, *study.REFERENCES):
            for mode in prior.DELAY:
                for watts in study.POWERS_W:
                    items = [means[p, arm, mode, watts] for p in profiles]
                    means[name, arm, mode, watts] = prior.average(items, prior.SENSITIVITY)
    rows = [dict(profile=p, method=a, delay=m, power_w=w, **values)
            for (p, a, m, w), values in means.items()]
    crossings = []
    for p in (*by_profile, *prior.GROUPS):
        for arm in VERSIONS:
            for mode in prior.DELAY:
                def gap(watts):
                    a, b = (means[p, name, mode, watts][prior.SYSTEM] for name in (arm, prior.GREEDY))
                    return None if a is None or b is None else a - b
                intercept, one = gap(0.), gap(1.)
                slope = None if None in (intercept, one) else one - intercept
                crossings.append(dict(profile=p, method=arm, comparator=prior.GREEDY, delay=mode,
                                      delta_at_zero_j=intercept, delta_per_w=slope,
                                      equal_power_w=prior.threshold(intercept, slope)))
    return rows, crossings


def run(archive_root, parity, timing, output):
    cases, _, hashes, contract = verify.prepare(archive_root)
    episodes = bench.verify_replay(parity, contract)
    counts = parity_table(episodes, cases)
    table, done = load_clock(timing, episodes, contract)
    by_profile = {p: [] for p in prior.PROFILES}
    for c in cases:
        path = archive_root / verify.FRESH / "cases" / study.archive.filename(c)
        if _sha(path) != hashes[verify.FRESH][path.name]:
            raise ValueError("modified fresh evidence")
        by_profile[c["profile"]].append(_read(path))
    overlays, crossings = sensitivity(by_profile, table)
    report = dict(contract=digest(contract), source=contract["study"]["source"], episodes=digest(episodes),
                  script=_sha(Path(__file__)), timing=digest(done), observations=done["counts"],
                  timing_calls=sum(r["calls"] for r in table if r["profile"] == "pooled" and r["seed"] != "all"),
                  online_weights_bytes=done["weights_bytes"], rollouts=len(episodes),
                  training_executed=False, test_split_accessed=False,
                  **{k: sum(r[k] for r in counts) for k in COUNTS})
    output.mkdir(parents=True, exist_ok=False)
    for name, records in (("parity", counts), ("clock", table), ("sensitivity", overlays),
                          ("crossovers", crossings)):
        path = output / f"{name}.csv"
        write_csv(path, records)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
