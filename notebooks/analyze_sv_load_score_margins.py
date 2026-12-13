"""Measure decision margins in the verified SV-load validation reports."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from experiments.analysis.sv_load_return_calibration import evaluate_decision
from experiments.provenance import source_provenance
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.risk.tails import empirical_var
from risk_aware_v2x.scenarios.server_load import STRESS_PROFILES

if __package__:
    from .analyze_sv_load_routing import REPORT_HASHES, SOURCE_SHA256
else:
    from analyze_sv_load_routing import REPORT_HASHES, SOURCE_SHA256


_WEIGHT = .5
_MARGIN_THRESHOLDS = (.01, .05)


def decision_margin(decision):
    """Keep the actual runner-up distinct from the displaced mean-only choice."""
    audit = evaluate_decision(decision, weight=_WEIGHT)
    if not (audit["risk_switch_to_mec"] or audit["risk_switch_from_mec"]):
        return "unchanged_mec_group", None
    valid = decision["valid_actions"]
    chosen = min(valid, key=lambda a: (a["score"], a["action"]))
    displaced = min(valid, key=lambda a: (a["mean_cost"], a["action"]))
    alternative = min((a for a in valid if (a["action"] == 0) != (chosen["action"] == 0)),
                      key=lambda a: (a["score"], a["action"]))
    risk_margin = alternative["score"] - chosen["score"]
    displaced_margin = displaced["score"] - chosen["score"]
    mean_premium = chosen["mean_cost"] - displaced["mean_cost"]
    tail_advantage = displaced["upper_cvar_cost"] - chosen["upper_cvar_cost"]
    if (risk_margin < 0 or risk_margin > displaced_margin or mean_premium < 0
            or not math.isclose(displaced_margin, _WEIGHT * tail_advantage - (1 - _WEIGHT) * mean_premium,
                                rel_tol=2e-6, abs_tol=2e-6)):
        raise ValueError("the rank switch does not reconcile with the recorded costs")
    group = "to_mec" if audit["risk_switch_to_mec"] else "from_mec"
    return group, {
        "margin_against_best_opposite_route": risk_margin,
        "margin_against_displaced_destination": displaced_margin,
        "mean_cost_premium_against_displaced": mean_premium,
        "upper_cvar_advantage_against_displaced": tail_advantage,
        "best_opposite_route_is_displaced_destination": alternative["action"] == displaced["action"],
    }


def _statistics(rows):
    stats = {"switches": len(rows)}
    if not rows:
        return stats
    for metric in ("margin_against_best_opposite_route", "margin_against_displaced_destination",
                   "mean_cost_premium_against_displaced", "upper_cvar_advantage_against_displaced"):
        samples = [row[metric] for row in rows]
        stats[metric] = {
            "mean": math.fsum(samples) / len(samples),
            **{name: empirical_var(samples, alpha=q) for name, q in
               (("q10", .1), ("median", .5), ("q90", .9))},
        }
    margins = [row["margin_against_best_opposite_route"] for row in rows]
    stats["below_margin_threshold"] = {
        str(threshold): sum(value < threshold for value in margins) for threshold in _MARGIN_THRESHOLDS
    }
    stats["best_opposite_route_differs_from_displaced_count"] = sum(
        not row["best_opposite_route_is_displaced_destination"] for row in rows
    )
    return stats


def _scope_names(decision):
    yield "all"
    if decision["first_owner_decision"]:
        yield "first_owner_decision"
    if decision["slot"] < 30 and decision["snapshot_age_s"] <= .020 + 1e-12:
        yield "early_fresh"


def analyze(output_root):
    if source_provenance()["source_sha256"] != SOURCE_SHA256:
        raise ValueError("use the original extracted ad1580c Colab source")
    plan = SVLoadEvaluation()
    rollouts = decisions = 0
    models, stress_rows = {}, defaultdict(list)
    stress_counts = Counter()
    for (arm, seed), expected in REPORT_HASHES.items():
        path = output_root / "study" / arm / f"seed-{seed}" / "steps" / "000051" / "report.json"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"validation report differs from the verified receipt: {path}")
        report = json.loads(raw)
        if report["budget"] != 500 or set(report["validation"]) != set(plan.profiles):
            raise ValueError(f"unexpected validation budget or profile cohort: {path}")
        profiles = {}
        for profile in plan.profiles:
            episodes = report["validation"][profile]
            expected_ids = [f"{profile}:validation:{i}" for i in range(plan.cases_per_profile)]
            if [episode["episode_id"] for episode in episodes] != expected_ids:
                raise ValueError(f"unexpected validation cases: {path}/{profile}")
            rollouts += len(episodes)
            samples = defaultdict(list)
            counts = Counter()
            for episode in episodes:
                actions = episode["actions"]
                if len(actions) != episode["metrics"]["arrived_tasks"]:
                    raise ValueError(f"expected exactly one initial action per task: {episode['episode_id']}")
                decisions += len(actions)
                for decision in actions:
                    if len(decision["valid_actions"]) != 1 + decision["valid_sv_count"]:
                        raise ValueError(f"invalid action mask count: {episode['episode_id']}")
                    group, metrics = decision_margin(decision)
                    for scope in _scope_names(decision):
                        counts[scope] += 1
                        if profile in STRESS_PROFILES:
                            stress_counts[arm, scope] += 1
                        if metrics is not None:
                            samples[scope, group].append(metrics)
                            if profile in STRESS_PROFILES:
                                stress_rows[arm, scope, group].append(metrics)
            profiles[profile] = {
                scope: {"decisions": counts[scope], **{group: _statistics(samples[scope, group])
                         for group in ("to_mec", "from_mec")}} for scope in ("all", "first_owner_decision", "early_fresh")
            }
        models[f"{arm}/seed-{seed}"] = profiles
    stress = {
        arm: {scope: {"decisions": stress_counts[arm, scope], **{
            group: _statistics(stress_rows[arm, scope, group]) for group in ("to_mec", "from_mec")
        }} for scope in ("all", "first_owner_decision", "early_fresh")}
        for arm in ("nominal_only", "nominal_sv_mixture")
    }
    return {"status": "complete", "new_rollouts": 0, "test_split_accessed": False, "model_rollouts": rollouts,
            "decisions": decisions, "stress_pooling": "descriptive decision-weighted switch distribution",
            "stress": stress, "models": models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.output_root)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in result.items() if key != "models"}, indent=2))


if __name__ == "__main__":
    main()
