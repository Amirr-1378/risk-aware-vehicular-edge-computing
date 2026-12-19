"""Audit individual trajectories, seed dispersion and preserved advantages for one fixed midpoint."""

import argparse
import csv
from collections import defaultdict
import hashlib
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from experiments.analysis import confirm_seed_stability as confirm, evaluate_seed_stability as pilot
from experiments.analysis import evaluate_fresh_wait as study, probe_seed_stability as audit
from experiments.analysis import summarize_fresh_wait as prior
from experiments.analysis.summarize_mec_energy import write_csv
from experiments.analysis.summarize_slot_deadline import COST, TAIL, MOBILE, TIMELY, WORK, per_model
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest

OLD, MID = confirm.ARMS
SYSTEM, GREEDY = prior.SYSTEM, prior.GREEDY
METRICS = (COST, TAIL, WORK, TIMELY, MOBILE, SYSTEM, "fallback_task_fraction")
DETAILS = ("arrived_tasks", "deadline_misses", "short_tasks", "short_misses", "short_timely_fraction",
           "mean_final_wait_s")
FIXED_HASH = "0d3815257569bed1876a3077db73313f37d946e4dd4e26eaa43b0c80a528b920"
REPS, MASTER = 4000, 20261219


def first_references():
    path = Path(__file__).resolve().parents[2] / "docs" / "local_wait_means_20261218.csv"
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != FIXED_HASH:
        raise ValueError("changed reference means")
    return {(r["profile"], r["method"]): {k: float(r[k]) for k in METRICS}
            for r in csv.DictReader(text.splitlines()) if r["method"] in study.REFERENCES}


def verify_manifest(folder, protocol, models, names):
    final = _read(folder / "complete.json")
    key = digest(protocol)
    if (digest(_read(folder / "contract.json")) != key or final["contract"] != key
            or set(final["sha256"]) != names or final["models"] != models):
        raise ValueError("unmatched trajectories, checkpoint or protocol")
    return final


def read_checked(path, expected):
    if _sha(path) != expected:
        raise ValueError(f"changed evidence in {path}")
    return _read(path)


def read_data(root, source, confirmation):
    cases, records, hashes, protocol = pilot.prepare(root)
    new, _, extra = confirm.prepare(root)
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = study.models_for(records, root)
        _, fingerprints = pilot.build(actors)
        probes, gap = audit.probe(actors)
        study.archive.check_frozen(frozen)
    base = verify_manifest(source, protocol, fingerprints,
                           {folder + "/" + study.archive.filename(c) for folder in pilot.COHORTS for c in cases})
    check = verify_manifest(confirmation, extra, fingerprints, {study.archive.filename(c) for c in new})
    data = defaultdict(list)
    for folder in pilot.COHORTS:
        for c in cases:
            name = study.archive.filename(c)
            path = folder + "/" + name
            prev = read_checked(root / folder / "cases" / name, hashes[folder][name])
            candidate = read_checked(source / path, base["sha256"][path])
            if (candidate["cohort"] != folder or candidate["case"] != name or candidate["profile"] != c["profile"]
                    or candidate["contract"] != base["contract"] or candidate["models"] != fingerprints
                    or any(candidate[k] != prev[k] for k in ("service_hz", "episode_id"))):
                raise ValueError("unpaired earlier results")
            for s in study.SEEDS:
                candidate["rows"][s][OLD] = prev["rows"][s][OLD]
            if folder == pilot.prior.FRESH:
                candidate["rows"]["fixed"] = prev["rows"]["fixed"]
            data[folder, c["profile"]].append(candidate)
    for c in new:
        name = study.archive.filename(c)
        r = read_checked(confirmation / "cases" / name, check["sha256"][name])
        if (r["contract"] != check["contract"] or r["models"] != fingerprints
                or any(c[k] != r[k] for k in c)):
            raise ValueError("unpaired confirmation")
        data[confirm.COHORT, c["profile"]].append(r)
    return data, probes, gap, dict(models=fingerprints, paired_manifest=digest(base),
                                  confirmation_manifest=digest(check), paired_contract=base["contract"],
                                  confirmation_contract=check["contract"])


def tasks(row):
    saved = row["tasks"]
    if isinstance(saved, dict):
        return [dict(id=int(i), **t) for i, t in saved.items()]
    return saved


def matched_counts(episodes, seed):
    new_late = rescued = new_short = saved_short = changed = 0
    for e in episodes:
        before, after = [e["rows"][seed][arm] for arm in confirm.ARMS]
        left, right = [{t["id"]: t for t in tasks(r)} for r in (before, after)]
        if (left.keys() != right.keys() or any(len(tasks(r)) != len(left) or
                r["metrics"]["completed_tasks"] != len(left) or r["metrics"]["arrived_tasks"] != len(left)
                for r in (before, after))):
            raise ValueError("unpaired or missing tasks")
        if "decisions" in before:
            previous = before["decisions"]
        else:
            previous = digest(sorted((i, (v["slot"], v["action"])) for i, v in left.items()))
        changed += previous != after["decisions"]
        for i, b in right.items():
            a = left[i]
            if a["deadline"] != b["deadline"]:
                raise ValueError("unmatched task deadline")
            lost, saved = b["late"] and not a["late"], a["late"] and not b["late"]
            new_late += lost
            rescued += saved
            new_short += lost and b["deadline"] == .15
            saved_short += saved and b["deadline"] == .15
    return dict(changed_trajectories=changed, new_misses=new_late, rescued=rescued,
                new_short_misses=new_short, short_rescued=saved_short)


def member(episodes, seed, arm):
    metrics = per_model(episodes, seed, arm)
    values = [t for e in episodes for t in tasks(e["rows"][seed][arm])]
    short = [t for t in values if t["deadline"] == .15]
    if len(values) != metrics["arrived_tasks"] or sum(t["late"] for t in values) != metrics["deadline_misses"]:
        raise ValueError("task accounting mismatch")
    misses = sum(t["late"] for t in short)
    return {**{k: metrics[k] for k in (*METRICS, "arrived_tasks", "deadline_misses")},
            "short_tasks": len(short), "short_misses": misses,
            "short_timely_fraction": 1. - misses/len(short) if short else None,
            "mean_final_wait_s": mean(t["wait"] for t in values)}


def paired_intervals(episodes, rng):
    """Resample common case indices. The three learned seeds stay fixed and paired."""
    indices = rng.integers(len(episodes), size=(REPS, len(episodes)))
    rows = []
    for metric, field in ((COST, "total_cost"), (WORK, "mec_completed_workload_fraction")):
        values = np.asarray([[[e["rows"][s][a]["metrics"][field] for s in study.SEEDS]
                              for e in episodes] for a in confirm.ARMS])
        if not np.isfinite(values).all():
            raise ValueError("nonfinite costs or empty case in paired comparison")
        # Transform after resampling to retain the dependence across the three seeds.
        for name, reduce in (("mean", np.mean), ("range", np.ptp)):
            draws = reduce(values[:, indices, :].mean(axis=2), axis=-1)
            lower, upper = np.quantile(draws[1]-draws[0], [.025, .975])
            point = reduce(values.mean(axis=1), axis=-1)
            rows.append(dict(metric=metric, statistic=name, midpoint_minus_original=float(point[1]-point[0]),
                             lower=float(lower), upper=float(upper)))
    return rows


def aggregate(data):
    refs = first_references()
    members, means, dispersion, changes, intervals, comparisons = [], [], [], [], [], []
    rng = np.random.default_rng(MASTER)
    for (cohort, profile), episodes in data.items():
        labels = dict(cohort=cohort, profile=profile, cases=len(episodes))
        if profile in confirm.PROFILES:
            intervals.extend(dict(**labels, **r) for r in paired_intervals(episodes, rng))
        for seed in study.SEEDS:
            changes.append(dict(**labels, seed=seed, **matched_counts(episodes, seed)))
        results = {}
        for arm in confirm.ARMS:
            records = [dict(**labels, method=arm, seed=s, **member(episodes, s, arm)) for s in study.SEEDS]
            members.extend(records)
            results[arm] = prior.average(records, METRICS + DETAILS)
            for k in METRICS + DETAILS:
                values = [r[k] for r in records]
                if None not in values:
                    dispersion.append(dict(**labels, method=arm, metric=k, mean=mean(values), sd=stdev(values),
                                           minimum=min(values), maximum=max(values), spread=max(values)-min(values)))
        for method in study.REFERENCES:
            if cohort == pilot.COHORTS[0]:
                results[method] = refs[profile, method]
            else:
                results[method] = member(episodes, "fixed", method)
        for arm, metrics in results.items():
            means.append(dict(**labels, method=arm, **{k: metrics.get(k) for k in METRICS + DETAILS}))
        for k in METRICS:
            for other in study.REFERENCES:
                a, b, ref = (results[name][k] for name in (OLD, MID, other))
                sign = 1 if k == TIMELY else -1
                comparisons.append(dict(**labels, metric=k, reference=other, original=a, midpoint=b, fixed=ref,
                                        original_better=(a-ref)*sign > 0, midpoint_better=(b-ref)*sign > 0))
    return dict(members=members, means=means, dispersion=dispersion, changes=changes,
                paired_intervals=intervals, references=comparisons)


def checks(tables):
    out = {}
    for cohort in (*pilot.COHORTS, confirm.COHORT):
        spreads = {(r["method"], r["metric"]): r for r in tables["dispersion"]
                   if r["cohort"] == cohort and r["profile"] == "high_load"}
        def reduced(k):
            return all(spreads[MID, k][stat] < spreads[OLD, k][stat] for stat in ("spread", "sd"))
        values = {(r["method"], r["profile"]): r for r in tables["means"] if r["cohort"] == cohort}
        refs = [r for r in tables["references"] if r["cohort"] == cohort]
        def lost(k, greedy=False):
            return sum(r["original_better"] and not r["midpoint_better"] for r in refs
                       if r["metric"] == k and (not greedy or r["reference"] == GREEDY))
        out[cohort] = dict(high_load_work_spread_and_sd_lower=reduced(WORK),
                           high_load_cost_spread_and_sd_lower=reduced(COST),
                           high_load_cvar_spread_and_sd_lower=reduced(TAIL),
                           nominal_cost_nonincreasing=values[MID, "nominal"][COST] <= values[OLD, "nominal"][COST],
                           nominal_cvar_nonincreasing=values[MID, "nominal"][TAIL] <= values[OLD, "nominal"][TAIL],
                           lost_cost_wins=lost(COST), lost_cvar_wins=lost(TAIL),
                           lost_system_energy_wins=lost(SYSTEM), lost_vehicle_energy_wins=lost(MOBILE),
                           lost_work_wins_vs_greedy=lost(WORK, True), lost_timely_wins_vs_greedy=lost(TIMELY, True))
    return out


def run(archive_root, source, confirmation, output):
    data, probes, differences, provenance = read_data(archive_root, source, confirmation)
    tables = dict(**aggregate(data), probes=probes, margins=differences)
    report = dict(**provenance, script=_sha(Path(__file__)), probe_script=_sha(Path(audit.__file__)),
                  cases=sum(map(len, data.values())), bootstrap_repetitions=REPS, bootstrap_seed=MASTER,
                  training_executed=False, main_training_started=False, test_split_accessed=False,
                  checks=checks(tables))
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        path = output / f"{name}.csv"
        write_csv(path, rows)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print(report["checks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
