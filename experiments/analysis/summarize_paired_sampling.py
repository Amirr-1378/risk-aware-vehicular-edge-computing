"""Audit paired-sampler results against the same validation rows as common replay."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.analysis import evaluate_paired_sampling as study
from experiments.analysis import summarize_common_replay as stats
from experiments.analysis.summarize_mec_energy import write_csv
from experiments.analysis.train_paired_sampling import PAIRED
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest

ONLINE = stats.ONLINE
ARMS = ONLINE, PAIRED


def read_data(root, training, source):
    plan, cases, hashes, archived, journal = study.prepare(root, training)
    complete = _read(source / "complete.json")
    key = digest(plan)
    if (digest(_read(source / "contract.json")) != key or complete["contract"] != key
            or complete["reused"] != len(cases) or set(complete["sha256"]) != set(hashes)):
        raise ValueError("unverified sampling evaluation")
    groups = defaultdict(list)
    for cohort, case in cases:
        name = study.previous.relative_name(cohort, case)
        r = stats.earlier.read_checked(source / name, complete["sha256"][name])
        if (r["contract"] != key or r["original"] != archived[name]
                or r["cohort"] != cohort or r["case"] != case):
            raise ValueError("case identity changed")
        control = study.prior.controls(root, cohort, case, archived[name])
        groups[cohort, case["profile"]].append(stats.paired_rows(r, control))
    if any(len({v["episode_id"] for v in group}) != len(group) for group in groups.values()):
        raise ValueError("duplicate episode")
    return groups, plan, complete, journal


def retention(tables):
    high = [r for r in tables["means"] if r["profile"] == "high_load" and r["method"] in stats.ARMS]
    result = {}
    for k in (stats.earlier.WORK, stats.earlier.SYSTEM):
        before, after = [mean(r[k] for r in high if r["method"] == a) for a in stats.ARMS]
        result[k] = dict(online=before, paired=after, passed=after <= before)
    for k in ("deadline_misses", "short_misses"):
        before, after = [sum(r[k] for r in tables["members"] if r["method"] == a) for a in stats.ARMS]
        result[k] = dict(online=before, paired=after, passed=after <= before)
    return result


def passed(checks, safeguards):
    return (all(r["passed"] for r in safeguards.values())
            and all(c["work_range_lower"] and c["work_sd_lower"] and c["nominal_cost_nonincreasing"]
                    and c["nominal_cvar_nonincreasing"] and not any(c["lost_wins"].values())
                    for c in checks.values()))


def label(tables):
    """Reuse the previous paired calculations, publish the correct intervention name."""
    for name in ("means", "members", "dispersion"):
        for row in tables[name]:
            if row["method"] == stats.COMMON:
                row["method"] = PAIRED
    for row in tables["references"]:
        row["paired"] = row.pop("common")
        row["paired_better"] = row.pop("common_better")


def run(archive_root, training, source, output):
    groups, plan, complete, journal = read_data(archive_root, training, source)
    tables = stats.summarize(groups)
    stats.verify_online(tables["members"])
    checks, safeguards = stats.checks(tables), retention(tables)
    label(tables)
    report = dict(revision="paired-replay-sampling-summary-v1", script=_sha(Path(__file__)),
                  statistics=_sha(Path(stats.__file__)), training_contract=plan["contract"],
                  evaluation_contract=digest(plan), manifest=digest(complete), journal=digest(journal),
                  proofs=journal["proofs"], records=journal["records"], cases=plan["cases"],
                  rollouts=plan["rollouts"], new_rollouts=plan["new_rollouts"], reused=complete["reused"],
                  checks=checks, retention=safeguards, passed=passed(checks, safeguards),
                  bootstrap_case_draws=stats.REPS, bootstrap_rng=stats.MASTER,
                  main_training_started=False, test_split_accessed=False, policy_promoted=False)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        path = output / f"{name}.csv"
        write_csv(path, rows)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print("Paired sampler passed", report["passed"], checks, safeguards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
