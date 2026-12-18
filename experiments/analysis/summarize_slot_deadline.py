"""Summarize paired deadline changes without reranking any model or changing reward."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

from experiments.analysis import evaluate_slot_deadline as study, summarize_mec_energy as energy
from experiments.analysis.evaluate_slot_deadline import CONTROL, CANDIDATE
from experiments.deadline_energy_metrics import summarize_deadline_energy
from experiments.run_sv_load_evaluation import METRICS, _metrics, _read, _publish, _sha
from experiments.summarize_learning_audit import summarize_episodes
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.models.mec_energy import MECActivity

PRIOR_MEANS = "ffc47c1811e0a101e0069977c6a852359ff0e3f39cf446cb9d083b9844990dc2"
PRIOR = Path(__file__).resolve().parents[2] / "docs" / "mec_energy_averages_20261218.csv"
SHORT = .15
COST, TAIL, MOBILE, TIMELY, WORK = METRICS


def paired_counts(pairs):
    """Fixed task IDs across complete rollouts, including indirect queue effects."""
    short = [(a, b) for a, b in pairs if a["deadline"] == SHORT]
    rescued = [(a, b) for a, b in short if a["late"] and not b["late"]]
    return {
        "short_tasks": len(short),
        "short_before": sum(a["late"] for a, _ in short),
        "short_after": sum(b["late"] for _, b in short),
        "short_rescued": len(rescued),
        "short_rescued_lower_v2_cost": sum(b["cost"] < a["cost"] for a, b in rescued),
        "short_new_misses": sum(not a["late"] and b["late"] for a, b in short),
        "misses_before": sum(a["late"] for a, _ in pairs),
        "misses_after": sum(b["late"] for _, b in pairs),
        "new_misses": sum(not a["late"] and b["late"] for a, b in pairs),
        "rescued": sum(a["late"] and not b["late"] for a, b in pairs),
    }


def diagnose(pairs, dt):
    """Offline timing decomposition on the original path and remaining late paths."""
    def projected(e):
        def slots(s):
            return dt * math.ceil(s / dt - 1e-12)
        return slots(e["up"]) + slots(e["cpu"]) + e["down"]

    short = [a for a, _ in pairs if a["deadline"] == SHORT]
    flagged = [a for a in short if projected(a["estimates"][str(a["action"])]) > a["slack"] + 1e-12
               and any(projected(e) <= a["slack"] + 1e-12 for e in a["estimates"].values())]
    initial = [a for a in short if a["late"]]
    sv = [a for a in initial if a["action"] and not a["fallback"]]
    continuous = 0
    for a in sv:
        e = a["estimates"][str(a["action"])]
        continuous += e["up"] + e["cpu"] + e["wait"] + e["down"] > a["slack"] + 1e-12
    result = {"slot_flags": len(flagged), "slot_flags_late": sum(a["late"] for a in flagged),
              "continuous_sv_flags_late": continuous}
    for arm, pos in ((CONTROL, 0), (CANDIDATE, 1)):
        late = [t[pos] for t in pairs if t[pos]["late"] and t[pos]["deadline"] == SHORT]
        for route in ("mec", "sv", "fallback"):
            selected = [a for a in late if route == (
                "fallback" if a["fallback"] else "sv" if a["action"] else "mec")]
            out = {"count": len(selected)}
            if selected:
                out.update({k: math.fsum(a["latency"][k] for a in selected) / len(selected)
                            for k in selected[0]["latency"]})
            result[f"{arm}_{route}"] = out
    return result


def per_model(rows, seed, arm):
    episodes = []
    meter = {}
    for case in rows:
        key = case["episode_id"]
        row = case["rows"][str(seed)][arm]
        episodes.append({"episode_id": key, "metrics": row["metrics"]})
        meter[key] = MECActivity(**row["activity"]), case["service_hz"]
    base = summarize_episodes(episodes, alpha=.9)
    deadline = summarize_deadline_energy(episodes)
    totals = energy.cohort(episodes, meter, energy.replay.MODELS)
    return {**_metrics({**base, "deadline_energy": deadline}),
            "fallback_task_fraction": deadline["fallback_task_fraction"], **totals}


def read_controls():
    data = PRIOR.read_text(encoding="utf-8")
    if hashlib.sha256(data.encode()).hexdigest() != PRIOR_MEANS:
        raise ValueError("fixed policy controls changed")
    result = {}
    for record in csv.DictReader(data.splitlines()):
        method, profile = record.pop("method"), record.pop("profile")
        result.setdefault(profile, {})[method] = {k: float(v) for k, v in record.items()}
    return result


def verify_row(row, case, contract):
    if (row["contract"] != digest(contract) or row["episode_id"] != case["episode_id"]
            or row["profile"] != case["profile"] or set(row["rows"]) != set(map(str, contract["seeds"]))):
        raise ValueError("unmatched case or seeds")
    for seed, pair in row["rows"].items():
        study.check_pair(pair[CONTROL], pair[CANDIDATE])
        if pair[CONTROL]["metrics"] != case["policies"][f"{CONTROL}/seed-{seed}"]["metrics"]:
            raise ValueError("control no longer matches")


def checks(means, diagnostics, profiles):
    result = {}
    for p in ("nominal", "high_load"):
        d = diagnostics[p]
        result[p+"_short"] = d["short_after"] < d["short_before"]
        result[p+"_all"] = d["misses_after"] < d["misses_before"]
        candidate, greedy = means[p][CANDIDATE], means[p][energy.replay.LOWEST]
        for k in (COST, TAIL, WORK):
            result[p+"_"+k] = candidate[k] < greedy[k]
        if p == "high_load":
            result["high_load_compliance"] = candidate[TIMELY] > greedy[TIMELY]
    for p in profiles:
        if p != "high_load":
            result[p+"_combined_energy"] = all(means[p][CANDIDATE][energy.SYSTEM] < means[p][m][energy.SYSTEM]
                                                for m in energy.replay.slack.REFERENCES)
    return result


def run(archive_root, source, output):
    _, cases, contract, _ = study.prepare(archive_root)
    manifest = _read(source / "complete.json")
    if (digest(contract) != digest(_read(source / "contract.json"))
            or manifest["contract"] != digest(contract)
            or set(manifest["sha256"]) != {study.archive.filename(c) for c in cases}):
        raise ValueError("unmatched or incomplete validation archive")
    previous = read_controls()
    all_rows, diagnostics, counts, means = [], {}, [], {}
    dt = SVLoadEvaluation().base.profile("nominal").slot_duration_s
    for p in contract["profiles"]:
        selected = []
        for case in cases:
            if case["profile"] != p:
                continue
            path = source / "cases" / study.archive.filename(case)
            if _sha(path) != manifest["sha256"][path.name]:
                raise ValueError("case changed after validation")
            row = _read(path)
            verify_row(row, case, contract)
            selected.append(row)
        means[p] = {m: previous[p][m] for m in energy.replay.slack.REFERENCES}
        for arm in contract["arms"]:
            models = []
            for seed in contract["seeds"]:
                metrics = per_model(selected, seed, arm)
                models.append(metrics)
                all_rows.append({"profile": p, "method": arm, "seed": seed,
                                 "validation_cases": len(selected), **metrics})
            means[p][arm] = energy.averaged(models)
        if means[p][CONTROL] != previous[p][CONTROL]:
            raise ValueError("metric definitions changed")
        combined = []
        for seed in contract["seeds"]:
            pairs = []
            for row in selected:
                entry = row["rows"][str(seed)]
                pairs.extend((t, entry[CANDIDATE]["tasks"][tid]) for tid, t in entry[CONTROL]["tasks"].items())
            counts.append({"profile": p, "seed": seed, **paired_counts(pairs)})
            combined.extend(pairs)
        diagnostics[p] = {**paired_counts(combined), **diagnose(combined, dt)}
    grid = SVLoadEvaluation().profiles
    for key, group in (("grid", grid), ("screens", [p for p in contract["profiles"] if p not in grid])):
        means[key] = {m: energy.averaged([means[p][m] for p in group]) for m in means["nominal"]}
    tests = checks(means, diagnostics, contract["profiles"])
    summary = {"contract": digest(contract), "manifest": digest(manifest), "script": _sha(Path(__file__)),
               "energy_script": _sha(Path(energy.__file__)), "checks": tests, "diagnostics": diagnostics,
               "training_executed": False, "test_split_accessed": False}
    table = [{"profile": p, "method": m, **stats} for p, entries in means.items() for m, stats in entries.items()]
    output.mkdir(parents=True, exist_ok=False)
    for name, records in (("by_seed", all_rows), ("deadline_changes", counts), ("means", table)):
        path = output / f"{name}.csv"
        energy.write_csv(path, records)
        summary[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", summary)
    print(f"{sum(tests.values())}/{len(tests)} checks met", [k for k, v in tests.items() if not v])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
