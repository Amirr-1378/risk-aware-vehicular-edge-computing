"""Apply the unchanged energy gate and original replay checks to the overlap experiment."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from experiments.analysis import overlap_guard as study
from experiments.analysis import summarize_energy_guard as solo
from experiments.analysis.summarize_energy_guard import queue_report, sampler, stats, write_csv
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import digest


def collect(root, source, remaining):
    experiment = SimpleNamespace(prepare=lambda folder: study.prepare(folder, remaining))
    groups, counts, plan, final = queue_report.collect(root, source, experiment)
    diagnostics = {k: dict(redirects=n, filtered=0, vetoes=0) for k, n in counts.items()}
    for name, sha in final["sha256"].items():
        row = stats.earlier.read_checked(source / name, sha)
        if set(row["counts"]) != set(study.MEMBERS):
            raise ValueError("unmatched guard diagnostics")
        for seed, n in row["counts"].items():
            total = len(row["rows"][seed]["tasks"])
            if not (0 <= n["vetoes"] <= n["filtered"] <= total and row["redirects"][seed]+n["vetoes"] <= total):
                raise ValueError("invalid guard counters")
            target = diagnostics[row["cohort"], row["case"]["profile"], seed]
            for k in ("filtered", "vetoes"):
                target[k] += n[k]
    return groups, diagnostics, dict(contract=plan, manifest=digest(final))


def run(archive_root, source, output, remaining):
    groups, counts, pilot = collect(archive_root, source, False)
    if len(groups) != 3 or any(len(g) != 40 for g in groups.values()):
        raise ValueError("missing high-load profiles")
    extra = None
    if remaining is not None:
        rest, diagnostics, extra = collect(archive_root, remaining, True)
        if len(rest) != 27 or set(groups).intersection(rest):
            raise ValueError("invalid profile grid")
        groups.update(rest)
        counts.update(diagnostics)
    tables = stats.summarize(groups)
    checks, retention = solo.high_checks(tables), sampler.retention(tables)
    passed = all(all(v.values()) for v in checks.values()) and all(r["passed"] for r in retention.values())
    full = None
    if remaining is not None:
        stats.verify_online(tables["members"])
        full = stats.checks(tables)
        passed = passed and sampler.passed(full, retention)
    for r in tables["changes"]:
        r.update(counts[r["cohort"], r["profile"], r["seed"]])
    for name in ("means", "members", "dispersion"):
        for r in tables[name]:
            if r["method"] == stats.COMMON:
                r["method"] = study.NAME
    for r in tables["references"]:
        r["guarded"] = r.pop("common")
        r["guarded_better"] = r.pop("common_better")
    report = dict(revision="single-model-overlap-summary-v1", script=_sha(Path(__file__)),
                  statistics=_sha(Path(stats.__file__)), checks_script=_sha(Path(sampler.__file__)),
                  pairing=_sha(Path(queue_report.__file__)), high_checks_script=_sha(Path(solo.__file__)),
                  high_load=pilot, remaining=extra, checks=checks, retention=retention, full_checks=full,
                  passed=passed, cases=sum(map(len, groups.values())), bootstrap_case_draws=stats.REPS,
                  bootstrap_rng=stats.MASTER, policy_promoted=False, main_training_started=False,
                  test_split_accessed=False)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        path = output / f"{name}.csv"
        write_csv(path, rows)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print("Overlap guard passed", passed, checks, retention)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remaining", type=Path)
    run(**vars(parser.parse_args()))
