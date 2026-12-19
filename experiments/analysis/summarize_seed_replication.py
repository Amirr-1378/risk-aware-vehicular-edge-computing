"""Audit the fixed new-seed comparison, retaining every training run and profile."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from experiments.analysis import evaluate_seed_replication as evaluation
from experiments.analysis import summarize_seed_stability as prior
from experiments.analysis.evaluate_seed_replication import MEMBERS, STUDY, relative_name
from experiments.analysis.summarize_fresh_wait import average
from experiments.analysis.summarize_mec_energy import write_csv
from experiments.analysis.train_seed_replication import ARMS, COHORTS, FIXED
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import digest
from risk_aware_v2x.agents.temporal_snapshot import midpoint_network
from risk_aware_v2x.agents.updates import cost_scores

REPS, MASTER = 4000, 20261219
OLD, MID = ARMS


def route_margins(atoms, mask, config):
    """Positive predicted cost differences favor the best eligible SV, before local screens."""
    if not mask[:, 0].all() or not mask[:, 1:].any(dim=1).all():
        raise ValueError("both routes required")
    scores = cost_scores(atoms.masked_fill(~mask.unsqueeze(-1), 0.),
                         alpha=config.alpha, risk_weight=config.effective_risk_weight)
    if not torch.isfinite(scores[mask]).all():
        raise ValueError("nonfinite valid score")
    return scores[:, 0] - scores[:, 1:].masked_fill(~mask[:, 1:], torch.inf).amin(dim=1)


def inspect_last_interval(frozen):
    """Exploratory only. Retained training inputs are common across all frozen agents."""
    observations = [t.observation for agent, _ in frozen for t in agent.replay
                    if any(t.observation.action_mask[1:])]
    x = torch.tensor([o.values for o in observations], dtype=torch.float32)
    mask = torch.tensor([o.action_mask for o in observations], dtype=torch.bool)
    rows = []
    for agent, _ in frozen:
        values = {}
        for label, net in (("last_sync", agent.target), (OLD, agent.online), (MID, midpoint_network(agent))):
            gap = route_margins(net(x, mask), mask, agent.config)
            values[label] = float(gap.double().mean())
        rows.append(dict(seed=agent.seed, inputs=len(observations), **values))
    return rows


def check_rows(rows, task_digest):
    if set(rows) != set(MEMBERS) or any(set(pair) != set(ARMS) for pair in rows.values()):
        raise ValueError("unmatched seed or arm")
    expected = {t["id"]: (t["deadline"], t["budget"]) for t in rows[MEMBERS[0]][OLD]["tasks"]}
    if digest(sorted(expected.items())) != task_digest:
        raise ValueError("changed task population")
    for pair in rows.values():
        for row in pair.values():
            STUDY.check_outcome(row, expected)
            if set(map(int, row["actions"])) != set(expected):
                raise ValueError("missing action")


def read_data(root, training, source):
    runs, hashes, records, plan = evaluation.prepare(root, training)
    with deterministic_cpu(), torch.inference_mode():
        _, frozen, signatures = evaluation.models_for(training, records)
        margins = inspect_last_interval(frozen)
        STUDY.archive.check_frozen(frozen)
    complete = prior.verify_manifest(source, plan, signatures, set(hashes))
    if set(complete["models"]) != set(MEMBERS) or len(set(complete["models"].values())) != len(MEMBERS):
        raise ValueError("missing or duplicate midpoint")
    data = defaultdict(list)
    for cohort, case in runs:
        name = relative_name(cohort, case)
        r = prior.read_checked(source / name, complete["sha256"][name])
        if (r["contract"] != complete["contract"] or r["models"] != complete["models"]
                or r["cohort"] != cohort or r["case"] != case):
            raise ValueError("unexpected comparison record")
        check_rows(r["rows"], r["tasks"])
        data[cohort, case["profile"]].append(r)
    if any(len({e["episode_id"] for e in rows}) != len(rows) for rows in data.values()):
        raise ValueError("duplicate episode")
    return data, records, plan, complete, margins


def bootstrap(values, draws):
    """Resample the same fitted seed indices in both arms. Rows are arms, columns are seeds."""
    values = np.asarray(values, dtype=float)
    if values.shape != (2, len(MEMBERS)) or not np.isfinite(values).all():
        raise ValueError("expected finite values from both complete groups")
    out = []
    for name, reduce in (("mean", np.mean), ("range", np.ptp)):
        observed = reduce(values, axis=-1)
        resampled = reduce(values[:, draws], axis=-1)
        lo, hi = np.quantile(resampled[1] - resampled[0], [.025, .975])
        out.append(dict(statistic=name, original=observed[0], midpoint=observed[1],
                        delta=observed[1]-observed[0], lower=lo, upper=hi))
    return out


def fixed_means():
    with FIXED.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] in STUDY.REFERENCES]
    fixed = {(r["cohort"], r["profile"], r["method"]): r for r in rows}
    if len(fixed) != len(rows) or len(fixed) != 30*len(STUDY.REFERENCES):
        raise ValueError("incomplete or duplicated fixed policy means")
    return fixed


def summarize(data):
    draws = np.random.default_rng(MASTER).integers(len(MEMBERS), size=(REPS, len(MEMBERS)))
    fixed = fixed_means()
    members, means, changes, dispersion, intervals, comparisons = [], [], [], [], [], []
    for (cohort, profile), episodes in data.items():
        labels = dict(cohort=cohort, profile=profile, cases=len(episodes))
        for seed in MEMBERS:
            changes.append(dict(**labels, seed=seed, **prior.matched_counts(episodes, seed)))
        results, group = {}, {}
        for arm in ARMS:
            records = [dict(**labels, method=arm, seed=s, **prior.member(episodes, s, arm)) for s in MEMBERS]
            members.extend(records)
            group[arm] = records
            results[arm] = average(records, prior.METRICS + prior.DETAILS)
            means.append(dict(**labels, method=arm, **results[arm]))
        for metric in prior.METRICS + prior.DETAILS:
            values = [[r[metric] for r in group[arm]] for arm in ARMS]
            if any(None in v for v in values):
                continue
            for arm, v in zip(ARMS, values, strict=True):
                dispersion.append(dict(**labels, method=arm, metric=metric, mean=mean(v), sd=stdev(v),
                                       minimum=min(v), maximum=max(v), spread=max(v)-min(v)))
            if profile in evaluation.check.PROFILES and metric in prior.METRICS:
                intervals.extend(dict(**labels, metric=metric, **r) for r in bootstrap(values, draws))
        for other in STUDY.REFERENCES:
            ref = fixed[cohort, profile, other]
            if int(ref["cases"]) != len(episodes):
                raise ValueError("unmatched fixed policy cohort")
            means.append(dict(**labels, method=other, **{k: ref[k] for k in prior.METRICS + prior.DETAILS}))
            for k in prior.METRICS:
                old, mid, baseline = results[OLD][k], results[MID][k], float(ref[k])
                sign = 1 if k == prior.TIMELY else -1
                comparisons.append(dict(**labels, metric=k, reference=other, original=old, midpoint=mid,
                                        fixed=baseline, original_better=(old-baseline)*sign > 0,
                                        midpoint_better=(mid-baseline)*sign > 0))
    return dict(members=members, means=means, dispersion=dispersion, changes=changes,
                paired_intervals=intervals, references=comparisons)


def adoption(checks):
    return all(r["nominal_cost_nonincreasing"] and r["nominal_cvar_nonincreasing"]
               and r["high_load_work_spread_and_sd_lower"]
               and all(v == 0 for k, v in r.items() if k.startswith("lost_"))
               for r in checks.values()) and set(checks) == set(COHORTS)


def run(archive_root, training, source, output):
    data, records, plan, complete, margins = read_data(archive_root, training, source)
    tables = summarize(data)
    checks = prior.checks(tables)
    report = dict(revision="single-model-replication-summary-v1", training_contract=plan["training"],
                  evaluation_contract=digest(plan), manifest=digest(complete), script=_sha(Path(__file__)),
                  upstream_summary_script=_sha(Path(prior.__file__)), fixed_means=plan["fixed"],
                  records=records, midpoint_models=complete["models"], checks=checks,
                  exploratory_training_margins=margins,
                  passed_all_guards=adoption(checks), bootstrap_training_seed_draws=REPS,
                  bootstrap_rng=MASTER, cases=sum(map(len, data.values())), rollouts=plan["learned_rollouts"],
                  train_episodes=sum(r["episodes"] for r in records),
                  main_training_started=False, test_split_accessed=False)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        path = output / f"{name}.csv"
        write_csv(path, rows)
        report[name+"_sha256"] = _sha(path)
    _publish(output / "summary.json", report)
    print(checks, "All guards passed", report["passed_all_guards"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
