"""Audit fresh paired validation and estimate decision overhead on unchanged trajectories."""

import argparse
import math
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.analysis import benchmark_local_wait as bench, evaluate_fresh_wait as study
from experiments.analysis import summarize_local_wait as previous
from experiments.analysis.evaluate_fresh_wait import BASE, SINGLE, TRIO
from experiments.analysis.summarize_slot_deadline import COST, TAIL, MOBILE, TIMELY, WORK, per_model
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest
from risk_aware_v2x.entities._validation import require_non_negative_float
from risk_aware_v2x.risk.tails import upper_cvar

PROFILES = study.GRID + study.SCREENS
GROUPS = {"grid": study.GRID, "screens": study.SCREENS}
SYSTEM = previous.SYSTEM
GREEDY = study.archive.LOWEST
ENDPOINTS = (*previous.METRICS, "short_timely_fraction", "mean_final_wait_s")
COUNTS = ("arrived_tasks", "deadline_misses", "short_tasks", "short_misses")
SENSITIVITY = (COST, TAIL, TIMELY, "short_timely_fraction", MOBILE, SYSTEM)
DELAY = ("median_s", "p95_s")
BOOTSTRAPS = 4000


def load_timing(folder, key):
    metadata = _read(folder / "contract.json")
    final = _read(folder / "complete.json")
    if (metadata["contract"] != key or metadata["script"] != _sha(Path(bench.__file__))
            or metadata["calibration"] != bench.MANIFEST or digest(metadata) != final["identity"]
            or final["samples_sha256"] != _sha(folder / "samples.json")):
        raise ValueError("unmatched CPU benchmark")
    rows = bench.summarize(_read(folder / "samples.json"), final["counts"])
    if rows != final["summary"]:
        raise ValueError("timing statistics changed")
    return rows, final


def read_cases(root, source):
    cases, _, protocol = study.prepare(root)
    key = digest(protocol)
    manifest = _read(source / "complete.json")
    if (manifest["contract"] != key or digest(_read(source / "contract.json")) != key
            or set(manifest["sha256"]) != {study.archive.filename(c) for c in cases}):
        raise ValueError("incomplete or unmatched rollout manifest")
    by_profile = {p: [] for p in PROFILES}
    for c in cases:
        path = source / "cases" / study.archive.filename(c)
        r = _read(path)
        if (_sha(path) != manifest["sha256"][path.name] or r["contract"] != key
                or any(c[k] != r[k] for k in c)
                or {(a, t) for t, arms in r["rows"].items() for a in arms} != set(study.METHODS)):
            raise ValueError("mismatched episode")
        expected = {t["id"]: (t["deadline"], t["budget"]) for t in r["rows"]["11"][BASE]["tasks"]}
        if digest(sorted(expected.items())) != r["task_digest"]:
            raise ValueError("task cohort changed")
        for a, t in study.METHODS:
            study.check_outcome(r["rows"][t][a], expected)
        by_profile[c["profile"]].append(r)
    for family, field in ((study.BLOCKAGE, "scene"), (study.ARRIVALS, "task_digest")):
        if [r[field] for r in by_profile[family[0]]] != [r[field] for r in by_profile[family[1]]]:
            raise ValueError("unmatched screens")
    return by_profile, key, digest(manifest)


def exposure(rows, stats, delay_s):
    """Fixed-path sensitivity. Add seconds once per task and retain every energy charge."""
    delay = require_non_negative_float("decision latency (s)", delay_s)
    tasks = [t for r in rows for t in r["tasks"]]
    short = [t for t in tasks if t["deadline"] == .15]
    timely = sum(t["margin"] >= delay for t in tasks)
    if len(tasks) != stats["arrived_tasks"] or not tasks:
        raise ValueError("inconsistent decision count")
    return dict(n=len(tasks), timely=timely, short=len(short),
                short_timely=sum(t["margin"] >= delay for t in short),
                vehicle_j=stats["total_mobile_energy_j"], system_j=stats["total_system_j"],
                # The same v2 normalization, additional latency once per dispatch.
                costs=[r["metrics"]["total_cost"] + math.fsum(.60 * delay/t["deadline"] for t in r["tasks"])
                       for r in rows],
                budget_weights=[math.fsum(.25 / t["budget"] for t in r["tasks"]) for r in rows])


def projected(x, seconds, power_w):
    """Charge P times mean wall duration even for a task whose result is late."""
    joules = (require_non_negative_float("mean decision seconds", seconds)
              * require_non_negative_float("incremental power (W)", power_w))
    costs = [c + joules * w for c, w in zip(x["costs"], x["budget_weights"], strict=True)]
    extra = x["n"] * joules
    return {COST: mean(costs), TAIL: upper_cvar(costs, alpha=.9),
            TIMELY: x["timely"] / x["n"],
            "short_timely_fraction": x["short_timely"] / x["short"] if x["short"] else None,
            MOBILE: (x["vehicle_j"] + extra)/x["timely"] if x["timely"] else None,
            SYSTEM: (x["system_j"] + extra)/x["timely"] if x["timely"] else None}


def threshold(delta_at_zero, delta_per_watt):
    """Nonnegative crossover for A minus B. A is better when the difference is negative."""
    if delta_at_zero is None or delta_per_watt is None:
        return None
    if not math.isfinite(delta_at_zero) or not math.isfinite(delta_per_watt):
        raise ValueError("finite intercept and slope required")
    if delta_per_watt == 0:
        return None
    root = -delta_at_zero/delta_per_watt
    return root if root >= 0 else None


def paired_cost(episodes, a, b, indices):
    """Episode pairs within one profile, conditioning on these frozen networks."""
    def value(r, arm):
        return mean(r["rows"][t][arm]["metrics"]["total_cost"] for t in study.GROUPS[arm])
    delta = np.asarray([value(r, a)-value(r, b) for r in episodes])
    left, right = np.quantile(delta[indices].mean(axis=1), [.025, .975])
    return dict(candidate=a, comparator=b, pairs=len(delta), mean_delta=float(delta.mean()),
                lower=float(left), upper=float(right), lower_cost_cases=int((delta < 0).sum()),
                higher_cost_cases=int((delta > 0).sum()))


def average(rows, keys):
    if not rows:
        raise ValueError("missing group")
    return previous.average(rows, keys)


def aggregate(by_profile, timing):
    clock = {(r["method"], r["members"]): r for r in timing if r["source"] == "pooled"}
    members, contrasts, means, totals, sensitivity = [], [], {}, {}, {}
    rng = np.random.default_rng(study.MASTER)
    for p, episodes in by_profile.items():
        means[p], totals[p], sensitivity[p] = {}, {}, {}
        indices = rng.integers(len(episodes), size=(BOOTSTRAPS, len(episodes)))
        for a, b in ((SINGLE, BASE), (TRIO, SINGLE), (TRIO, BASE), (SINGLE, GREEDY), (TRIO, GREEDY)):
            contrasts.append(dict(profile=p, **paired_cost(episodes, a, b, indices)))
        for arm, teams in study.GROUPS.items():
            group = []
            projections = {(mode, watts): [] for mode in DELAY for watts in study.POWERS_W}
            for team in teams:
                stats = per_model(episodes, team, arm)
                rows = [e["rows"][team][arm] for e in episodes]
                clean = exposure(rows, stats, 0.)
                check = projected(clean, 0., 0.)
                for k in (COST, TAIL, MOBILE, TIMELY, SYSTEM):
                    if not math.isclose(stats[k], check[k], abs_tol=1e-12):
                        raise ValueError(f"zero overhead changed {k}")
                row = dict(profile=p, method=arm, members=team, cases=len(rows), **stats,
                           short_tasks=clean["short"], short_misses=clean["short"]-clean["short_timely"],
                           short_timely_fraction=check["short_timely_fraction"],
                           mean_final_wait_s=mean(t["wait"] for r in rows for t in r["tasks"]))
                group.append(row)
                members.append(row)
                times = clock[arm, team]
                for mode in DELAY:
                    x = exposure(rows, stats, times[mode])
                    for watts in study.POWERS_W:
                        projections[mode, watts].append(projected(x, times["mean_s"], watts))
            means[p][arm] = average(group, ENDPOINTS)
            totals[p][arm] = average(group, COUNTS)
            sensitivity[p][arm] = {k: average(rows, SENSITIVITY) for k, rows in projections.items()}
    for name, profiles in GROUPS.items():
        means[name], totals[name], sensitivity[name] = {}, {}, {}
        for arm in study.GROUPS:
            means[name][arm] = average([means[p][arm] for p in profiles], ENDPOINTS)
            totals[name][arm] = {k: sum(totals[p][arm][k] for p in profiles) for k in COUNTS}
            sensitivity[name][arm] = {
                k: average([sensitivity[p][arm][k] for p in profiles], SENSITIVITY)
                for k in sensitivity[profiles[0]][arm]}
    return members, means, totals, sensitivity, contrasts

def crossovers(sensitivity):
    rows = []
    for p, methods in sensitivity.items():
        for arm, other in ((TRIO, GREEDY), (SINGLE, GREEDY), (TRIO, SINGLE), (TRIO, BASE), (SINGLE, BASE)):
            for mode in DELAY:
                for key in (COST, SYSTEM):
                    a, b = methods[arm], methods[other]
                    values = (a[mode, 0.][key], b[mode, 0.][key], a[mode, 1.][key], b[mode, 1.][key])
                    intercept = slope = None
                    if None not in values:
                        intercept = values[0] - values[1]
                        slope = (values[2] - values[3]) - intercept
                    rows.append(dict(profile=p, candidate=arm, comparator=other, delay=mode, metric=key,
                                     delta_at_zero_w=intercept, delta_per_w=slope,
                                     equal_power_w=threshold(intercept, slope)))
    return rows


def run(archive_root, source, timing, output):
    episodes, contract, manifest = read_cases(archive_root, source)
    clock, timed = load_timing(timing, contract)
    members, means, totals, sensitivity, contrasts = aggregate(episodes, clock)
    report = dict(contract=contract, manifest=manifest, timing=digest(timed), script=_sha(Path(__file__)),
                  training_executed=False, test_split_accessed=False,
                  bootstrap_replicates=BOOTSTRAPS, bootstrap_seed=study.MASTER,
                  timing_observations=timed["counts"], total_tasks=sum(r["arrived_tasks"] for r in members),
                  checks={a: previous.checks(means, totals, PROFILES, a) for a in (SINGLE, TRIO)})
    summary = [dict(profile=p, method=a, **v, **{k+"_per_run": val for k, val in totals[p][a].items()})
               for p, methods in means.items() for a, v in methods.items()]
    overlays = [dict(profile=p, method=a, delay=m, power_w=w, **v)
                for p, methods in sensitivity.items() for a, entries in methods.items()
                for (m, w), v in entries.items()]
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (("means", summary), ("members", members), ("clock", clock),
                        ("sensitivity", overlays), ("crossovers", crossovers(sensitivity)),
                        ("paired_cost", contrasts)):
        path = output / f"{name}.csv"
        previous.prev.energy.write_csv(path, table)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print("Unmet checks", {a: [k for k, ok in values.items() if not ok] for a, values in report["checks"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
