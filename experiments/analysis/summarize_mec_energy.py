"""Report attributable vehicle + infrastructure joules per on-time delivery."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from risk_aware_v2x.models.mec_energy import MECActivity, infrastructure_j
from experiments.analysis import replay_mec_energy as replay
from experiments.deadline_energy_metrics import METRIC as MOBILE, summarize_deadline_energy
from experiments.run_sv_load_evaluation import METRICS, _publish, _read, _sha
from experiments.sv_load_protocol import digest

SYSTEM = "system_j_per_on_time"
INFRA = "infrastructure_j_per_on_time"
COLUMNS = (*METRICS, "fallback_task_fraction", INFRA, SYSTEM)
SENSITIVITY = {name: name + "_system_j_per_on_time" for name in replay.MODELS if name != replay.PRIMARY}


def cohort(episodes, observations, models):
    """Sum energy over all tasks first. An undefined denominator remains explicit."""
    mobile = summarize_deadline_energy(episodes)
    if {r["episode_id"] for r in episodes} != set(observations):
        raise ValueError("unmatched energy records")
    timely = mobile["on_time_tasks"]
    result = {k: mobile[k] for k in ("arrived_tasks", "on_time_tasks", "deadline_misses",
                                     "total_mobile_energy_j", "ratio_status", MOBILE)}
    for name, model in models.items():
        terms = [infrastructure_j(activity, model, hz) for activity, hz in observations.values()]
        components = {k: math.fsum(t[k] for t in terms) for k in terms[0]}
        total = math.fsum(components.values())
        system = math.fsum((total, mobile["total_mobile_energy_j"]))
        if name == replay.PRIMARY:
            result.update(components)
            result.update(total_infrastructure_j=total, total_system_j=system)
            result[INFRA] = total / timely if timely else None
            result[SYSTEM] = system / timely if timely else None
        else:
            result[SENSITIVITY[name]] = system / timely if timely else None
    return result


def averaged(rows):
    """Equal weights for distinct models or profiles, never pool distinct denominators."""
    keys = (*COLUMNS, *SENSITIVITY.values())
    return {k: (None if any(r[k] is None for r in rows) else mean(r[k] for r in rows))
            for k in keys}


def summarize(cases, measurements, identity, parent_rows):
    if (len(cases) != identity["scenarios"] or len(measurements) != len(cases)
            or set(measurements) != {c["episode_id"] for c in cases}):
        raise ValueError("unpaired or missing scenarios")
    rows, means = [], {}
    for profile in identity["profiles"]:
        selected = [c for c in cases if c["profile"] == profile]
        by_name = {}
        for method in identity["methods"]:
            records, observations = [], {}
            for case in selected:
                key = case["episode_id"]
                records.append({"episode_id": key, **case["policies"][method]})
                meter = measurements[key]
                observations[key] = (MECActivity(**meter["activity"][method]), meter["service_hz"])
            energy = cohort(records, observations, replay.MODELS)
            previous = parent_rows[profile][method]
            if energy[MOBILE] != previous[MOBILE]:
                raise ValueError("vehicle energy changed")
            row = {"profile": profile, "method": method, "validation_cases": len(records),
                   **{k: previous[k] for k in (*METRICS, "fallback_task_fraction")}, **energy}
            rows.append(row)
            by_name[method] = row
        means[profile] = {n: averaged([by_name[n]]) for n in replay.slack.REFERENCES}
        for arm in replay.ARMS:
            means[profile][arm] = averaged([by_name[f"{arm}/seed-{s}"] for s in identity["seeds"]])
    groups = {}
    grid = replay.SVLoadEvaluation().profiles
    for label, profiles in (("grid", grid), ("screens", [p for p in means if p not in grid])):
        groups[label] = {n: averaged([means[p][n] for p in profiles]) for n in means["nominal"]}
    return rows, means, groups


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reconstruct(archive_root, source):
    _, cases, identity = replay.prepare(archive_root)
    key = digest(identity)
    manifest = _read(source / "complete.json")
    if (digest(_read(source / "contract.json")) != key or manifest["contract_sha256"] != key
            or manifest["matched_rollouts"] != identity["rollouts"]
            or set(manifest["case_sha256"]) != {replay.filename(c) for c in cases}):
        raise ValueError("incomplete or inconsistent energy replay")
    measurements = {}
    for case in cases:
        row = replay.read_case(source, case, key)
        if digest(row) != manifest["case_sha256"][replay.filename(case)]:
            raise ValueError("case changed after replay")
        measurements[case["episode_id"]] = row
    summary = _read(archive_root / replay.PARENT / "summary.json")
    if digest(summary) != replay.SUMMARY_SHA:
        raise ValueError("archived controls changed")
    rows, means, groups = summarize(cases, measurements, identity, summary["rows"])
    result = {"contract_sha256": key, "manifest_sha256": digest(manifest), "script_sha256": _sha(Path(__file__)),
              "primary_assumption": replay.PRIMARY, "matched_rollouts": identity["rollouts"],
              "training_executed": False, "test_split_accessed": False, "means": means, "groups": groups}
    return rows, result


def run(archive_root, source, output):
    rows, result = reconstruct(archive_root, source)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "profiles.csv"
    write_csv(path, rows)
    averages = [{"profile": p, "method": method, **v}
                for p, methods in {**result["means"], **result["groups"]}.items() for method, v in methods.items()]
    other = output / "averages.csv"
    write_csv(other, averages)
    _publish(output / "summary.json", {**result, "profiles_sha256": _sha(path), "averages_sha256": _sha(other)})
    print(f"Verified {result['matched_rollouts']} matches, {len(rows)} seed/profile rows, {len(averages)} means")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
