"""Audit receipt eligibility against both the online and sharing-aware controls."""

import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from experiments.analysis import receipt_guard as study
from experiments.analysis.summarize_overlap_guard import queue_report, sampler, solo, stats, write_csv
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest

keys = stats.earlier


def collect(root, source, remaining):
    experiment = SimpleNamespace(prepare=lambda folder: study.prepare(folder, remaining))
    groups, counts, plan, final = queue_report.collect(root, source, experiment)
    folder, expected = study.ARCHIVES[remaining]
    parent = _read(root / folder / "complete.json")
    if digest(parent) != expected:
        raise ValueError("unverified sharing run")
    shared, reused = defaultdict(list), defaultdict(int)
    for name, sha in final["sha256"].items():
        new = keys.read_checked(source / name, sha)
        old = keys.read_checked(root / folder / name, parent["sha256"][name])
        control = study.prior.controls(root, new["cohort"], new["case"], new["original"])
        if (new["sharing"] != parent["sha256"][name] or old["contract"] != parent["contract"]
                or old["original"] != new["original"]):
            raise ValueError("changed sharing control")
        pair = queue_report.matched_rows(old, control)
        c, p = new["cohort"], new["case"]["profile"]
        shared[c, p].append(pair)
        expected_seeds = []
        for s in study.MEMBERS:
            original = pair["rows"][s][stats.ONLINE]
            if study.reusable(remaining, old["redirects"][s], old["rows"][s], original):
                if new["rows"][s] != original or new["redirects"][s]:
                    raise ValueError("changed reused episode")
                reused[c, p, s] += 1
                expected_seeds.append(s)
        if new["reused"] != expected_seeds:
            raise ValueError("incorrect reuse ledger")
    used = sum(reused.values())
    if (used != final["reused"] or used + final["executed"] != plan["validation_rollouts"]
            or len(groups) != (27 if remaining else 3) or set(groups) != set(shared)):
        raise ValueError("incomplete coverage")
    return groups, shared, counts, reused, dict(contract=plan, manifest=digest(final),
                                                executed=final["executed"], reused=used)


def relative_to_sharing(groups, shared):
    """Use the archived sharing trajectory as the control for a second paired comparison."""
    pairs = {}
    for key, episodes in groups.items():
        parents = {r["episode_id"]: r for r in shared[key]}
        pairs[key] = []
        for r in episodes:
            prior = parents.pop(r["episode_id"])
            rows = {s: {stats.ONLINE: prior["rows"][s][stats.COMMON],
                        stats.COMMON: r["rows"][s][stats.COMMON]} for s in study.MEMBERS}
            pairs[key].append(dict(episode_id=r["episode_id"], service_hz=r["service_hz"], rows=rows))
        if parents:
            raise ValueError("unmatched sharing cases")
    return pairs


def lost_advantages(rows):
    return [dict(cohort=r["cohort"], profile=r["profile"], reference=r["reference"], metric=r["metric"])
            for r in rows if r["online_better"] and not r["common_better"]
            and (r["metric"] in (keys.COST, keys.TAIL, keys.MOBILE, keys.SYSTEM)
                 or (r["reference"] == keys.GREEDY and r["metric"] in (keys.WORK, keys.TIMELY)))]


def run(archive_root, source, output, remaining):
    groups, shared, counts, reused, pilot = collect(archive_root, source, False)
    extra = None
    if remaining is not None:
        rest, old, more, reused_other, extra = collect(archive_root, remaining, True)
        if set(rest).intersection(groups) or extra["contract"]["script"] != pilot["contract"]["script"]:
            raise ValueError("overlapping or inconsistent stages")
        groups.update(rest)
        shared.update(old)
        counts.update(more)
        reused.update(reused_other)
    tables = stats.summarize(groups)
    comparison = stats.summarize(relative_to_sharing(groups, shared))
    checks = solo.high_checks(tables)
    retention = sampler.retention(tables)
    full = None
    if remaining is not None:
        stats.verify_online(tables["members"])
        full = stats.checks(tables)
    prior_pass = (all(all(row.values()) for row in checks.values()) and all(r["passed"] for r in retention.values())
                  and (full is None or sampler.passed(full, retention)))
    losses = lost_advantages(comparison["references"])
    vs_parent = sampler.retention(comparison)
    kept = not losses and all(vs_parent[k]["passed"] for k in ("deadline_misses", "short_misses"))
    for r, p in zip(tables["changes"], comparison["changes"], strict=True):
        idx = r["cohort"], r["profile"], r["seed"]
        r.update(redirects=counts[idx], reused=reused[idx])
        r.update({"vs_sharing_"+k: p[k] for k in ("changed", "rescued", "newly_late", "short_rescued",
                                                  "short_newly_late")})
    for name in ("means", "members", "dispersion"):
        for r in tables[name]:
            if r["method"] == stats.COMMON:
                r["method"] = study.NAME
    for r, p in zip(tables["references"], comparison["references"], strict=True):
        if any(r[k] != p[k] for k in ("cohort", "profile", "reference", "metric", "fixed", "common")):
            raise ValueError("comparison order mismatch")
        r.update(sharing=p["online"], sharing_better=p["online_better"],
                 receipt=r.pop("common"), receipt_better=r.pop("common_better"))
    for label, rows in (("local_wait", tables["paired_intervals"]),
                        ("overlap_guard", comparison["paired_intervals"])):
        for r in rows:
            r["control"] = label
    tables["paired_intervals"].extend(comparison["paired_intervals"])
    report = dict(revision="single-model-receipt-summary-v1", script=_sha(Path(__file__)),
                  statistics=_sha(Path(stats.__file__)), checks_script=_sha(Path(sampler.__file__)),
                  pairing=_sha(Path(queue_report.__file__)), high_checks_script=_sha(Path(solo.__file__)),
                  high_load=pilot, remaining=extra, checks=checks, retention=retention, full_checks=full,
                  vs_sharing={k: dict(sharing=r["online"], receipt=r["paired"]) for k, r in vs_parent.items()},
                  lost_sharing_wins=losses, sharing_preserved=kept, original_checks_passed=prior_pass,
                  passed=prior_pass and kept, cases=sum(map(len, groups.values())), bootstrap_case_draws=stats.REPS,
                  bootstrap_rng=stats.MASTER, policy_promoted=False, main_training_started=False,
                  test_split_accessed=False)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        path = output / f"{name}.csv"
        write_csv(path, rows)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print("Passed", report["passed"], "original", prior_pass, "vs sharing", kept, losses, retention)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remaining", type=Path)
    run(**vars(parser.parse_args()))
