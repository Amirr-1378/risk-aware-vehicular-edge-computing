"""Report the fixed queue pilot and optionally audit the entire single-model evaluation."""

import argparse
from collections import defaultdict
from pathlib import Path

from experiments.analysis import evaluate_queue_screen as study
from experiments.analysis import extend_queue_screen as extension
from experiments.analysis import summarize_paired_sampling as sampler
from experiments.analysis.evaluate_queue_screen import MEMBERS, ONLINE, SCREEN, previous
from experiments.analysis.summarize_mec_energy import write_csv
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest

stats = sampler.stats


def matched_rows(record, original):
    if (set(record["rows"]) != set(MEMBERS) or set(record["redirects"]) != set(MEMBERS)
            or any(record[k] != original[k] for k in ("case", "cohort", "tasks", "episode_id", "service_hz"))):
        raise ValueError("unmatched pilot case")
    expected = {t["id"]: (t["deadline"], t["budget"]) for t in original["rows"][MEMBERS[0]][ONLINE]["tasks"]}
    if digest(sorted(expected.items())) != record["tasks"]:
        raise ValueError("task identity mismatch")
    rows = {}
    for seed in MEMBERS:
        control, candidate = original["rows"][seed][ONLINE], record["rows"][seed]
        for row in (control, candidate):
            previous.STUDY.check_outcome(row, expected)
            if set(map(int, row["actions"])) != set(expected):
                raise ValueError("missing action")
        n = record["redirects"][seed]
        if (type(n) is not int or not 0 <= n <= len(expected)
                or (n == 0) != (candidate["decisions"] == control["decisions"])
                or (n == 0 and candidate != control)):
            raise ValueError("inconsistent decision changes")
        rows[seed] = {ONLINE: control, stats.COMMON: candidate}
    return dict(episode_id=record["episode_id"], service_hz=record["service_hz"], rows=rows)


def collect(archive_root, source, experiment):
    plan, _, cases, _, archive = experiment.prepare(archive_root)
    final = _read(source / "complete.json")
    key = digest(plan)
    if (digest(_read(source / "contract.json")) != key or final["contract"] != key
            or set(final["sha256"]) != {previous.relative_name(c, r) for c, r in cases}):
        raise ValueError("unverified queue pilot")
    groups, redirects = defaultdict(list), defaultdict(int)
    for cohort, case in cases:
        name = previous.relative_name(cohort, case)
        r = stats.earlier.read_checked(source / name, final["sha256"][name])
        if r["contract"] != key or r["original"] != archive[name] or r["case"] != case or r["cohort"] != cohort:
            raise ValueError("changed control or case")
        control = study.prior.controls(archive_root, cohort, case, archive[name])
        groups[cohort, case["profile"]].append(matched_rows(r, control))
        for s in MEMBERS:
            redirects[cohort, case["profile"], s] += r["redirects"][s]
    if any(len({r["episode_id"] for r in group}) != len(group) for group in groups.values()):
        raise ValueError("incomplete or duplicated cases")
    return groups, redirects, plan, final


def run(archive_root, source, output, remaining=None):
    groups, redirects, plan, final = collect(archive_root, source, study)
    if len(groups) != 6 or any(len(group) != 40 for group in groups.values()):
        raise ValueError("incomplete nominal or high load pilot")
    extra = {}
    pilot_keys = set(groups)
    if remaining is not None:
        rest, counts, more, manifest = collect(archive_root, remaining, extension)
        if (len(rest) != 24 or pilot_keys.intersection(rest)
                or more["worker"] != plan["script"] or more["controls"] != plan["controls"]
                or more["source"] != plan["source"] or more["training"] != plan["training"]):
            raise ValueError("unmatched or overlapping profile groups")
        groups.update(rest)
        redirects.update(counts)
        extra = dict(other_protocol=more, other_manifest=digest(manifest))
    tables = stats.summarize(groups)
    if remaining is not None:
        stats.verify_online(tables["members"])
    checks, safeguards = stats.checks(tables), sampler.retention(tables)
    for r in tables["changes"]:
        r["redirects"] = redirects[r["cohort"], r["profile"], r["seed"]]
    for name in ("means", "members", "dispersion"):
        for r in tables[name]:
            if r["method"] == stats.COMMON:
                r["method"] = SCREEN
    for r in tables["references"]:
        r["screen"] = r.pop("common")
        r["screen_better"] = r.pop("common_better")
    report = dict(revision="queue-screen-summary-v1", script=_sha(Path(__file__)),
                  statistics=_sha(Path(stats.__file__)), checks_script=_sha(Path(sampler.__file__)),
                  evaluation_contract=digest(plan), manifest=digest(final), protocol=plan, **extra,
                  cases=sum(map(len, groups.values())), coverage="all" if extra else "pilot",
                  checks=checks, retention=safeguards, passed=sampler.passed(checks, safeguards),
                  bootstrap_case_draws=stats.REPS, bootstrap_rng=stats.MASTER, policy_promoted=False)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        if remaining is not None:
            # The first six profiles and their paired intervals are already in the pilot tables.
            rows = [r for r in rows if (r["cohort"], r["profile"]) not in pilot_keys]
            if not rows:
                continue
        path = output / f"{name}.csv"
        write_csv(path, rows)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print("Queue screen", report["coverage"], "passed", report["passed"], checks, safeguards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--remaining", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
