"""Report timing accuracy, paired policy changes and sensitivity to member omission."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean, stdev

from experiments.analysis import evaluate_local_wait as study, summarize_slot_deadline as prev
from experiments.analysis.evaluate_local_wait import BASE, WAIT, PAIR, TRIO, BOTH
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest

AUDIT_HASH = "c4e01eb8af80dcaf6a9579745dab5e94f4fdb3987f06e36e7e5ec91a625d560e"
MEANS_HASH = "bd2013e97acaf3b8f29f6568471a003c81ab6e6f45179be4183419d28e94551a"
ARMS = (BASE, WAIT, PAIR, TRIO, BOTH)
SYSTEM = prev.energy.SYSTEM
LATENCY = ("mean_final_wait_s", "cpu_queue_s", "query_radio_s", "short_timely_fraction")
METRICS = (*prev.energy.COLUMNS, *prev.energy.SENSITIVITY.values())
GREEDY = study.archive.LOWEST


def timing(tasks):
    """CPU prediction is compared to CPU waiting, excluding retries on a different resource.

    The query reserve is an allowance conditional on collision, not a mean estimate.
    Retain fallback and all late tasks in the service and policy endpoints.
    """
    clean = [t for t in tasks if not t["fallback"]]
    result = {"total_tasks": len(tasks), "nonfallback_tasks": len(clean)}
    for label, key in (("zero", None), ("cached", "cached"), ("local", "cpu_est")):
        errors = [abs(t["cpu_wait"] - (t[key] if key else 0.)) for t in clean]
        result[label+"_mae_s"] = mean(errors) if errors else None
        result[label+"_rmse_s"] = math.sqrt(mean(e*e for e in errors)) if errors else None
    for name in ("solo", "cpu", "reserve"):
        def flagged(t):
            estimate = t["solo_s"]
            if name != "solo":
                estimate += t["cpu_est"]
            if name == "reserve":
                estimate += t["radio_reserve"]
            return estimate > t["slack"] + 1e-12
        flags = [t for t in tasks if flagged(t)]
        result[name+"_flags"] = len(flags)
        result[name+"_late"] = sum(t["late"] for t in flags)
    return result


def signals(tasks):
    short = [t for t in tasks if t["deadline"] == .15]
    return {"mean_final_wait_s": mean(t["wait"] for t in tasks),
            "cpu_queue_s": mean(t["cpu_wait"] for t in tasks),
            "query_radio_s": mean(t["query_block"] for t in tasks),
            "short_timely_fraction": 1 - sum(t["late"] for t in short)/len(short) if short else None,
            "short_tasks": len(short), "short_misses": sum(t["late"] for t in short),
            "changed_at_dispatch": sum(t["changed"] for t in tasks)}


def initial_decisions(tasks, probes):
    """Count each vehicle at the first decision boundary once, before feedback."""
    first = min((t["slot"] for t in tasks.values()), default=None)
    batch = []
    for tid, task in tasks.items():
        if task["slot"] != first:
            continue
        reference = next(iter(probes.values()))[tid]
        if any(rows[tid]["predictions"] != reference["predictions"] for rows in probes.values()):
            raise ValueError("first dispatch predictions depend on replay path")
        batch.append(reference)
    return batch


def state_audit(folder, seeds, initial_tasks):
    if _sha(folder / "complete.json") != AUDIT_HASH:
        raise ValueError("unverified local observation audit")
    groups, late = {}, []
    for file, fingerprint in _read(folder / "complete.json").items():
        if _sha(folder / file) != fingerprint:
            raise ValueError("observation audit changed")
        profile = file.rsplit("-", 1)[0]
        probes = _read(folder / file)
        if profile in ("nominal", "high_load"):
            if set(probes) != set(map(str, seeds)):
                raise ValueError("missing seed in matched observation audit")
            groups.setdefault(profile+"_first_batch", []).extend(initial_decisions(initial_tasks[file], probes))
        for rows in probes.values():
            late.extend(t for t in rows.values() if t["late"] and t["deadline"] == .15)
            if profile in ("nominal", "high_load"):
                groups.setdefault(profile, []).extend(rows.values())
    result = {}
    for p, rows in groups.items():
        valid = [t["predictions"] for t in rows if t["predictions"][str(seeds[0])]["margin"] is not None]
        result[p] = {
            "observations": len(rows), "sv_eligible": len(valid),
            "disagreement": sum(len({v["action"] for v in obs.values()}) > 1 for obs in valid),
            "route_disagreement": sum(len({v["action"] == 0 for v in obs.values()}) > 1 for obs in valid),
            "route_disagreement_without_anchor": sum(
                len({v["unbounded"] == 0 for v in obs.values()}) > 1 for obs in valid),
            "any_anchor": sum(any(v["anchor"] for v in obs.values()) for obs in valid),
            "by_seed": {s: {
                "direct_mec": sum(t[s]["action"] == 0 for t in valid),
                "without_anchor_mec": sum(t[s]["unbounded"] == 0 for t in valid),
                "mean_actual_mec_minus_best_sv": mean(t[s]["margin"] for t in valid),
            } for s in map(str, seeds)}}
    result["late_short"] = {"total": len(late), **{
        k: sum(t["waits"].get(k, 0) > 0 for t in late)
        for k in ("cpu", "query_radio", "blocked", "upload_radio", "download_radio")}}
    return result


def average(rows, keys):
    return {k: None if any(r[k] is None for r in rows) else mean(r[k] for r in rows) for k in keys}


def dispersion(members, profile, arm):
    """One range and sample SD per endpoint. Pairs overlap. Never emit zero spread for a trio."""
    if len(members) != 3:
        raise ValueError("expected three separate members or three pairs")
    rows = []
    for k in (*prev.METRICS, SYSTEM, *LATENCY):
        values = [r[k] for r in members]
        if None in values:
            raise ValueError("undefined endpoint")
        rows.append(dict(profile=profile, method=arm, metric=k, mean=mean(values), sd=stdev(values),
                         minimum=min(values), maximum=max(values), spread=max(values)-min(values)))
    return rows


def checks(means, totals, profiles, arm):
    fixed = study.archive.slack.REFERENCES
    return {
        "cost": all(means[p][arm][prev.COST] < means[p][r][prev.COST] for p in profiles for r in fixed),
        "cvar": all(means[p][arm][prev.TAIL] < means[p][r][prev.TAIL] for p in profiles for r in fixed),
        "energy": all(means[p][arm][SYSTEM] < means[p][r][SYSTEM]
                      for p in profiles if p != "high_load" for r in fixed),
        "work": all(means[p][arm][prev.WORK] < means[p][GREEDY][prev.WORK] for p in profiles),
        "timely": all(means[p][arm][prev.TIMELY] > means[p][GREEDY][prev.TIMELY]
                      for p in ("nominal", "high_load")),
        **{group+"_"+k: totals[group][arm][k] <= totals[group][BASE][k]
           for group in ("grid", "screens") for k in ("short_misses", "deadline_misses")}}


def run(archive_root, source, audit, output):
    _, cases, contract, hashes, identity = study.prepare(archive_root)
    manifest = _read(source / "complete.json")
    if (digest(_read(source / "contract.json")) != digest(identity) or manifest["contract"] != digest(identity)
            or set(manifest["sha256"]) != {study.archive.filename(c) for c in cases}):
        raise ValueError("unmatched or incomplete validation archive")
    path = prev.PRIOR.with_name("slot_deadline_means_20261218.csv")
    csv_text = path.read_text(encoding="utf-8")
    if hashlib.sha256(csv_text.encode()).hexdigest() != MEANS_HASH:
        raise ValueError("unverified control means")
    previous = {r["profile"]: r for r in csv.DictReader(csv_text.splitlines()) if r["method"] == BASE}
    historical = prev.read_controls()
    models, compared, means, totals, spread, forecast = [], [], {}, {}, [], []
    initial_tasks = {}
    grid = SVLoadEvaluation().profiles
    profiles = identity["profiles"]
    teams = {arm: ["-".join(t) for t in groups] for arm, groups in identity["groups"].items()}
    keys = (*METRICS, *LATENCY)
    counts = ("arrived_tasks", "short_tasks", "short_misses", "deadline_misses", "changed_at_dispatch")
    for p in profiles:
        episodes = []
        for c in cases:
            if c["profile"] != p:
                continue
            path = source / "cases" / study.archive.filename(c)
            if _sha(path) != manifest["sha256"][path.name]:
                raise ValueError("modified rollout")
            r = _read(path)
            if (r["contract"] != digest(identity) or r["profile"] != p or r["episode_id"] != c["episode_id"]
                    or {(a, s) for s, arms in r["rows"].items() for a in arms}
                    != {(a, s) for a, names in teams.items() for s in names}):
                raise ValueError("invalid study row")
            controls = study.audit.original(archive_root, c, contract, hashes)
            for s, row in controls.items():
                study.check_control(r["rows"][s][BASE], row)
            if p in ("nominal", "high_load"):
                initial_tasks[path.name] = r["rows"][str(contract["seeds"][0])][BASE]["tasks"]
            episodes.append(r)
        for a in ARMS:
            for team in teams[a]:
                tasks = [t for r in episodes for t in r["rows"][team][a]["tasks"].values()]
                metrics = prev.per_model(episodes, team, a)
                if len(tasks) != metrics["arrived_tasks"] or sum(t["late"] for t in tasks) != metrics["deadline_misses"]:
                    raise ValueError("late counts differ")
                models.append(dict(profile=p, method=a, members=team, cases=len(episodes),
                                   **metrics, **signals(tasks)))
                if a == BASE:
                    forecast.append(dict(profile=p, seed=team, **timing(tasks)))
                if a in (WAIT, BOTH):
                    ctrl = BASE if a == WAIT else TRIO
                    pairs = [(r["rows"][team][ctrl]["tasks"][tid], t) for r in episodes
                             for tid, t in r["rows"][team][a]["tasks"].items()]
                    compared.append(dict(profile=p, method=a, members=team,
                        rescued=sum(x["late"] and not y["late"] for x, y in pairs),
                        new_misses=sum(y["late"] and not x["late"] for x, y in pairs),
                        short_rescued=sum(x["deadline"] == .15 and x["late"] and not y["late"] for x, y in pairs),
                        short_new=sum(x["deadline"] == .15 and y["late"] and not x["late"] for x, y in pairs)))
    groups = {"grid": grid, "screens": [p for p in profiles if p not in grid]}
    for p, members in [*((p, [p]) for p in profiles), *groups.items()]:
        means[p] = {m: historical[p][m] for m in study.archive.slack.REFERENCES}
        totals[p] = {}
        for a in ARMS:
            per_team = []
            for team in teams[a]:
                rows = [r for r in models if r["method"] == a and r["members"] == team and r["profile"] in members]
                if len(rows) != len(members):
                    raise ValueError("omitted member or profile")
                per_team.append(average(rows, keys))
            # Match the archived arithmetic exactly, including floating point
            # reduction order. Only the spread calculation needs per-team groups.
            means[p][a] = (average([means[q][a] for q in members], keys)
                           if p in groups else average(per_team, keys))
            totals[p][a] = {k: sum(r[k] for r in models if r["profile"] in members and r["method"] == a)
                            / len(teams[a]) for k in counts}
            if len(per_team) == 3:
                spread.extend(dispersion(per_team, p, a))
        for k in METRICS:
            if means[p][BASE][k] != float(previous[p][k]):
                raise ValueError(f"original endpoint changed for {p} / {k}")
    result = dict(contract=digest(identity), manifest=digest(manifest), script=_sha(Path(__file__)),
                  timing_audit=state_audit(audit, contract["seeds"], initial_tasks), counts_per_member=totals,
                  checks={a: checks(means, totals, profiles, a) for a in ARMS},
                  training_executed=False, test_split_accessed=False)
    overview = [{"profile": p, "method": a, **{k: row.get(k) for k in keys}}
                for p, arms in means.items() for a, row in arms.items()]
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("means", overview), ("by_team", models), ("spread", spread),
                       ("changes", compared), ("forecast", forecast)):
        path = output / f"{name}.csv"
        prev.energy.write_csv(path, rows)
        result[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", result)
    print("Unmet checks:", {k: [m for m, ok in c.items() if not ok] for k, c in result["checks"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
