"""Report the initialization diagnostic on paired validation, without policy selection."""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from experiments.analysis import evaluate_common_replay as study
from experiments.analysis import summarize_seed_replication as baseline
from experiments.analysis import summarize_seed_stability as earlier
from experiments.analysis.evaluate_common_replay import ANCHOR, MEMBERS, previous
from experiments.analysis.summarize_fresh_wait import average
from experiments.analysis.summarize_mec_energy import write_csv
from experiments.analysis.train_common_replay import COHORTS, COMMON, ONLINE
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest
from risk_aware_v2x.agents.replay_congestion import ReplayLimits

ARMS = ONLINE, COMMON
ENDPOINTS = earlier.METRICS + earlier.DETAILS
MASTER, REPS = 20261220, 4000


def paired_rows(record, original):
    if (set(record["rows"]) != set(MEMBERS) or set(original["rows"]) != set(MEMBERS)
            or any(record[k] != original[k] for k in ("case", "cohort", "tasks", "episode_id", "service_hz"))):
        raise ValueError("unmatched case or incomplete member group")
    study.compare_anchor(record["rows"][ANCHOR], original["rows"][ANCHOR][ONLINE])
    rows = {s: {ONLINE: original["rows"][s][ONLINE], COMMON: record["rows"][s]} for s in MEMBERS}
    tasks = {t["id"]: (t["deadline"], t["budget"]) for t in rows[ANCHOR][ONLINE]["tasks"]}
    if digest(sorted(tasks.items())) != record["tasks"]:
        raise ValueError("case fingerprint mismatch")
    for pair in rows.values():
        for arm in ARMS:
            previous.STUDY.check_outcome(pair[arm], tasks)
            if set(map(int, pair[arm]["actions"])) != set(tasks):
                raise ValueError("incomplete dispatch")
    return dict(episode_id=record["episode_id"], service_hz=record["service_hz"], rows=rows)


def read_data(root, training, source):
    plan, cases, hashes, archived, journal = study.prepare(root, training)
    complete = _read(source / "complete.json")
    if (digest(_read(source / "contract.json")) != digest(plan) or complete["contract"] != digest(plan)
            or complete["anchor_matches"] != len(cases) or set(complete["sha256"]) != set(hashes)):
        raise ValueError("unverified common replay evidence")
    groups = defaultdict(list)
    for cohort, case in cases:
        name = previous.relative_name(cohort, case)
        r = earlier.read_checked(source / name, complete["sha256"][name])
        if r["contract"] != digest(plan) or r["original"] != archived[name]:
            raise ValueError("case identity changed")
        control = study.controls(root, cohort, case, archived[name])
        groups[cohort, case["profile"]].append(paired_rows(r, control))
    if any(len({v["episode_id"] for v in group}) != len(group) for group in groups.values()):
        raise ValueError("duplicate episode")
    return groups, plan, complete, journal


def changes(episodes, seed):
    counts = dict(changed=0, rescued=0, newly_late=0, short_rescued=0, short_newly_late=0)
    for case in episodes:
        before, after = [case["rows"][seed][arm] for arm in ARMS]
        counts["changed"] += before["decisions"] != after["decisions"]
        old, new = [{t["id"]: t for t in row["tasks"]} for row in (before, after)]
        if old.keys() != new.keys() or any(old[k]["deadline"] != new[k]["deadline"] for k in old):
            raise ValueError("task or deadline mismatch")
        for k, t in old.items():
            if t["late"] != new[k]["late"]:
                direction = "rescued" if t["late"] else "newly_late"
                counts[direction] += 1
                if t["deadline"] == .15:
                    counts["short_"+direction] += 1
    return counts


def paired_intervals(episodes, draws):
    """Resample case indices within profile, preserving pairing and all fitted models."""
    result = []
    for metric, field in ((earlier.COST, "total_cost"), (earlier.WORK, "mec_completed_workload_fraction")):
        values = np.asarray([[[e["rows"][s][a]["metrics"][field] for s in MEMBERS]
                              for e in episodes] for a in ARMS])
        if not np.isfinite(values).all():
            raise ValueError("incomplete cost or work data")
        for label, fn in (("mean", np.mean), ("range", np.ptp)):
            center = fn(values.mean(axis=1), axis=-1)
            samples = fn(values[:, draws, :].mean(axis=2), axis=-1)
            lo, hi = np.quantile(samples[1]-samples[0], [.025, .975])
            result.append(dict(metric=metric, statistic=label, delta=center[1]-center[0], lower=lo, upper=hi))
    return result


def compare(metric, online, common, fixed):
    sign = 1 if metric == earlier.TIMELY else -1
    return dict(online=online, common=common, fixed=fixed, online_better=(online-fixed)*sign > 0,
                common_better=(common-fixed)*sign > 0)


def summarize(groups):
    refs = baseline.fixed_means()
    rng = np.random.default_rng(MASTER)
    members, means, dispersion, differences, comparisons, intervals = [], [], [], [], [], []
    for (cohort, profile), episodes in groups.items():
        labels = dict(cohort=cohort, profile=profile, cases=len(episodes))
        if profile in previous.check.PROFILES:
            draws = rng.integers(len(episodes), size=(REPS, len(episodes)))
            intervals.extend(dict(**labels, **row) for row in paired_intervals(episodes, draws))
        differences.extend(dict(**labels, seed=s, **changes(episodes, s)) for s in MEMBERS)
        results = {}
        for arm in ARMS:
            rows = [dict(**labels, method=arm, seed=s, **earlier.member(episodes, s, arm)) for s in MEMBERS]
            results[arm] = average(rows, ENDPOINTS)
            members.extend(rows)
            means.append(dict(**labels, method=arm, **results[arm]))
            for k in ENDPOINTS:
                v = [r[k] for r in rows]
                if None not in v:
                    dispersion.append(dict(**labels, method=arm, metric=k, mean=mean(v),
                                           minimum=min(v), maximum=max(v), spread=max(v)-min(v), sd=stdev(v)))
        for method in previous.STUDY.REFERENCES:
            ref = refs[cohort, profile, method]
            if int(ref["cases"]) != len(episodes):
                raise ValueError("case count differs from reference")
            means.append(dict(**labels, method=method, **{k: ref[k] for k in ENDPOINTS}))
            for k in earlier.METRICS:
                stats = compare(k, results[ONLINE][k], results[COMMON][k], float(ref[k]))
                comparisons.append(dict(**labels, reference=method, metric=k, **stats))
    return dict(members=members, means=means, dispersion=dispersion, changes=differences,
                references=comparisons, paired_intervals=intervals)


def verify_online(rows):
    path = Path(__file__).resolve().parents[2] / "docs" / "seed_replication_members_20261219.csv"
    with path.open(encoding="utf-8") as f:
        control = {(r["cohort"], r["profile"], r["seed"]): r for r in csv.DictReader(f) if r["method"] == ONLINE}
    for r in rows:
        if r["method"] == ONLINE:
            v = control.pop((r["cohort"], r["profile"], r["seed"]))
            for k in ENDPOINTS:
                if r[k] != (float(v[k]) if v[k] else None):
                    raise ValueError(f"unmatched original metric {k}")
    if control:
        raise ValueError("missing online member")


def checks(tables):
    out = {}
    for c in COHORTS:
        high = {r["method"]: r for r in tables["dispersion"]
                if r["metric"] == earlier.WORK and r["profile"] == "high_load" and r["cohort"] == c}
        nominal = {r["method"]: r for r in tables["means"] if r["profile"] == "nominal" and r["cohort"] == c}
        losses = [r for r in tables["references"] if r["cohort"] == c and r["online_better"]
                  and not r["common_better"]]
        out[c] = dict(work_range_lower=high[COMMON]["spread"] < high[ONLINE]["spread"],
                      work_sd_lower=high[COMMON]["sd"] < high[ONLINE]["sd"],
                      nominal_cost_nonincreasing=nominal[COMMON][earlier.COST] <= nominal[ONLINE][earlier.COST],
                      nominal_cvar_nonincreasing=nominal[COMMON][earlier.TAIL] <= nominal[ONLINE][earlier.TAIL],
                      lost_wins={k: sum(r["metric"] == k and (k not in (earlier.WORK, earlier.TIMELY)
                                     or r["reference"] == earlier.GREEDY) for r in losses)
                                 for k in earlier.METRICS if k != "fallback_task_fraction"})
    return out


def training_probe(root, folder, journal):
    """Exploratory score check on old replay states before the queue and congestion screens."""
    with deterministic_cpu(), torch.inference_mode():
        old_folder = root / study.train.PARENT_TRAIN
        control = _read(old_folder / "training.json")
        if digest(control) != study.train.JOURNAL:
            raise ValueError("unmatched probe inputs")
        encoder = study.parent.encoder_for(study.SVLoadEvaluation(), study.CONTROL)
        online = []
        for record in control["records"]:
            path = old_folder / f"{study.CONTROL}-{record['seed']}.pt"
            if _sha(path) != record["checkpoint_sha256"]:
                raise ValueError("original checkpoint changed")
            agent, _ = study.SharedDeadlineAgent.load_checkpoint(path, encoder)
            agent.config = replace(agent.config, risk_weight=previous.STUDY.archive.RISK)
            agent.online.eval()
            online.append((agent, record))
        _, common = study.models(folder, journal)
        obs = [t.observation for agent, _ in online for t in agent.replay if any(t.observation.action_mask[1:])]
        x = torch.tensor([o.values for o in obs], dtype=torch.float32)
        mask = torch.tensor([o.action_mask for o in obs], dtype=torch.bool)
        rows = []
        for method, models in ((ONLINE, online), (COMMON, common)):
            for agent, _ in models:
                limits = ReplayLimits.from_buffer(agent.replay, encoder)
                margin = baseline.route_margins(agent.online(x, mask), mask, agent.config)
                rows.append(dict(method=method, seed=agent.seed, inputs=len(obs),
                                 wait_limit_s=limits.wait_s, pending_limit=limits.pending,
                                 mean_margin=float(margin.double().mean()), mec_choices=int((margin <= 0.).sum())))
            previous.STUDY.archive.check_frozen(models)
        return rows


def run(archive_root, training, source, output):
    groups, plan, complete, journal = read_data(archive_root, training, source)
    tables = summarize(groups)
    verify_online(tables["members"])
    tables["probe"] = training_probe(archive_root, training, journal)
    report = dict(revision="common-replay-summary-v1", script=_sha(Path(__file__)),
                  training_contract=plan["contract"], evaluation_contract=digest(plan),
                  manifest=digest(complete), journal=digest(journal), anchor_matches=complete["anchor_matches"],
                  proofs=journal["proofs"], records=journal["records"], cases=plan["cases"], rollouts=plan["rollouts"],
                  checks=checks(tables), bootstrap_case_draws=REPS, bootstrap_rng=MASTER,
                  main_training_started=False, test_split_accessed=False, policy_promoted=False)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        path = output / f"{name}.csv"
        write_csv(path, rows)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print("Fixed comparison complete", report["checks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
