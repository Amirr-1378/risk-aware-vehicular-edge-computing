"""Audit both timing scopes and project inference overhead on fixed validation paths."""

import argparse
from pathlib import Path

from experiments.analysis import benchmark_prepared_wait as bench, summarize_fast_wait as audit
from experiments.analysis import verify_prepared_wait as verify
from experiments.analysis.summarize_mec_energy import write_csv
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest


def read_clock(folder, episodes, contract):
    identity = _read(folder / "contract.json")
    done = _read(folder / "complete.json")
    if (identity["parity"] != digest(episodes) or identity["parity"] != verify.PRIOR_EPISODES
            or identity["contract"] != digest(contract) or identity["script"] != _sha(Path(bench.__file__))
            or digest(identity) != done["identity"] or done["samples_sha256"] != _sha(folder / "samples.json")):
        raise ValueError("unmatched clock archive")
    table = bench.statistics(_read(folder / "samples.json"), done["counts"])
    if digest(table) != done["table"]:
        raise ValueError("changed clock table")
    return table, done


def sensitivity(by_profile, table):
    """Apply the prior paired calculation to each implementation with its own full decision clock."""
    _, fast, prepared = bench.VERSIONS
    rows = [r for r in table if r["scope"] == "decision" and r["seed"] != "all"]
    results = [], []
    for version in (fast, prepared):
        # The prior calculation accepts one alternative alongside the original.
        # Both alternatives have the same archived trajectories as the original.
        inputs = [dict(r, method=fast if r["method"] == version else r["method"])
                  for r in rows if r["method"] not in (fast, prepared) or r["method"] == version]
        if {(r["method"], r["seed"]) for r in inputs if r["profile"] == "pooled"} != set(bench.prior.METHODS):
            raise ValueError("missing full decision timings")
        for out, group in zip(results, audit.sensitivity(by_profile, inputs), strict=True):
            for r in group:
                if r["method"] == fast:
                    out.append(dict(r, method=version))
                elif version == fast:
                    out.append(r)
    return results


def speedups(table):
    times = {(r["scope"], r["profile"], r["method"], r["seed"]): r for r in table}
    comparisons = []
    for key, after in times.items():
        scope, profile, method, seed = key
        if method != verify.PREPARED:
            continue
        for ref in bench.VERSIONS[:-1]:
            before = times[scope, profile, ref, seed]
            if before["calls"] != after["calls"]:
                raise ValueError("unequal timing sample sizes")
            comparisons.append(dict(scope=scope, profile=profile, seed=seed, reference=ref, method=method,
                                    calls_per_version=after["calls"], mean_speedup=before["mean_s"]/after["mean_s"],
                                    mean_time_saved_fraction=1.-after["mean_s"]/before["mean_s"],
                                    p95_time_saved_fraction=1.-after["p95_s"]/before["p95_s"]))
    return comparisons


def run(archive_root, parity, timing, output):
    cases, _, hashes, contract = verify.prepare(archive_root)
    episodes = bench.prior.verify_replay(parity, contract)
    counts = audit.parity_table(episodes, cases)
    table, done = read_clock(timing, episodes, contract)
    by_profile = {p: [] for p in audit.prior.PROFILES}
    for c in cases:
        path = archive_root / verify.prior.FRESH / "cases" / bench.study.archive.filename(c)
        if _sha(path) != hashes[verify.prior.FRESH][path.name]:
            raise ValueError("modified fresh evidence")
        by_profile[c["profile"]].append(_read(path))
    overlays, crossings = sensitivity(by_profile, table)
    calls = {k: len(v)*sum(done["counts"].values())*bench.study.REPEATS for k, v in bench.METHODS.items()}
    report = dict(contract=digest(contract), source=contract["study"]["source"], episodes=digest(episodes),
                  script=_sha(Path(__file__)), timing=digest(done), observations=done["counts"], timed_calls=calls,
                  rollouts=len(episodes), training_executed=False, test_split_accessed=False,
                  **{k: sum(r[k] for r in counts) for k in audit.COUNTS})
    output.mkdir(parents=True, exist_ok=False)
    for name, records in (("parity", counts), ("clock", table), ("speedups", speedups(table)),
                          ("sensitivity", overlays), ("crossovers", crossings)):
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
