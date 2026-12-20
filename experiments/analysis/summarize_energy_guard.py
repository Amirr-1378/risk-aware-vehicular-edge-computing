"""Audit local energy eligibility on all three paired high-load cohorts."""

import argparse
from collections import defaultdict
from pathlib import Path

from experiments.analysis import evaluate_energy_guard as study
from experiments.analysis import summarize_queue_screen as queue_report
from experiments.analysis.summarize_mec_energy import write_csv
from experiments.analysis.summarize_queue_screen import sampler, stats
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest

keys = stats.earlier


def collect(root, source, remaining):
    plan, _, cases, _, archive = study.prepare(root, remaining)
    manifest = _read(source / "complete.json")
    key = digest(plan)
    if (digest(_read(source / "contract.json")) != key or manifest["contract"] != key
            or set(manifest["sha256"]) != {study.previous.relative_name(c, case) for c, case in cases}):
        raise ValueError("unverified energy screen study")
    groups = defaultdict(list)
    totals = defaultdict(lambda: dict(redirects=0, filtered=0, vetoes=0))
    for cohort, case in cases:
        name = study.previous.relative_name(cohort, case)
        r = keys.read_checked(source / name, manifest["sha256"][name])
        if (r["contract"] != key or r["original"] != archive[name] or r["case"] != case or r["cohort"] != cohort
                or set(r["counts"]) != set(study.MEMBERS)):
            raise ValueError("changed control, case or member")
        control = study.prior.controls(root, cohort, case, archive[name])
        groups[cohort, case["profile"]].append(queue_report.matched_rows(r, control))
        for seed in study.MEMBERS:
            n = r["counts"][seed]
            count = len(r["rows"][seed]["tasks"])
            if not (0 <= n["vetoes"] <= n["filtered"] <= count and r["redirects"][seed]+n["vetoes"] <= count):
                raise ValueError("invalid guard counters")
            row = totals[cohort, case["profile"], seed]
            row["redirects"] += r["redirects"][seed]
            for k in ("filtered", "vetoes"):
                row[k] += n[k]
    if any(len({r["episode_id"] for r in group}) != len(group) for group in groups.values()):
        raise ValueError("duplicate cases")
    return groups, totals, dict(contract=plan, manifest=digest(manifest))


def high_checks(tables):
    checks = {}
    for c in stats.COHORTS:
        def high(name):
            return [r for r in tables[name] if r["cohort"] == c and r["profile"] == "high_load"]

        spread = {r["method"]: r for r in high("dispersion") if r["metric"] == keys.WORK}
        means = {r["method"]: r for r in high("means")}
        old, new = means[stats.ONLINE], means[stats.COMMON]
        losses = [r for r in high("references") if r["online_better"] and not r["common_better"]
                  and (r["metric"] in (keys.COST, keys.TAIL, keys.MOBILE, keys.SYSTEM)
                       or (r["reference"] == keys.GREEDY and r["metric"] in (keys.WORK, keys.TIMELY)))]
        checks[c] = dict(cost_lower=new[keys.COST] < old[keys.COST], tail_lower=new[keys.TAIL] < old[keys.TAIL],
                         energy_below_greedy=new[keys.SYSTEM] < float(means[keys.GREEDY][keys.SYSTEM]),
                         work_range_lower=spread[stats.COMMON]["spread"] < spread[stats.ONLINE]["spread"],
                         work_sd_lower=spread[stats.COMMON]["sd"] < spread[stats.ONLINE]["sd"],
                         retained_reference_wins=not losses)
    return checks


def run(archive_root, source, output, remaining):
    groups, counters, pilot = collect(archive_root, source, False)
    if len(groups) != 3 or any(len(g) != 40 for g in groups.values()):
        raise ValueError("incomplete high-load validation")
    extra = None
    if remaining is not None:
        rest, counts, extra = collect(archive_root, remaining, True)
        if (len(rest) != 27 or set(groups).intersection(rest)
                or extra["contract"]["script"] != pilot["contract"]["script"]):
            raise ValueError("incomplete or overlapping follow-up")
        groups.update(rest)
        counters.update(counts)
    tables = stats.summarize(groups)
    checks, retention = high_checks(tables), sampler.retention(tables)
    passed = all(all(v.values()) for v in checks.values()) and all(r["passed"] for r in retention.values())
    full = None
    if remaining is not None:
        stats.verify_online(tables["members"])
        full = stats.checks(tables)
        passed = passed and sampler.passed(full, retention)
    for r in tables["changes"]:
        r.update(counters[r["cohort"], r["profile"], r["seed"]])
    for name in ("means", "members", "dispersion"):
        for r in tables[name]:
            if r["method"] == stats.COMMON:
                r["method"] = study.GUARDED
    for r in tables["references"]:
        r["guarded"] = r.pop("common")
        r["guarded_better"] = r.pop("common_better")
    report = dict(revision="single-model-energy-guard-summary-v1", script=_sha(Path(__file__)),
                  statistics=_sha(Path(stats.__file__)), checks_script=_sha(Path(sampler.__file__)),
                  pairing=_sha(Path(queue_report.__file__)), high_load=pilot, remaining=extra,
                  checks=checks, full_checks=full, retention=retention, passed=passed,
                  cases=sum(map(len, groups.values())), bootstrap_case_draws=stats.REPS, bootstrap_rng=stats.MASTER,
                  policy_promoted=False, main_training_started=False, test_split_accessed=False)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        path = output / f"{name}.csv"
        write_csv(path, rows)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print("Energy guard passed", passed, checks, retention)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remaining", type=Path)
    run(**vars(parser.parse_args()))
