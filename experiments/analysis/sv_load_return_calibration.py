"""Summarize verified replay predictions by model, scenario and decision group."""

import argparse
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.run_sv_load_evaluation import _publish, _read, digest


ALPHA = 0.9
N_QUANTILES = 51
FRESH_S = 0.020
PAIRED_PROFILES = {
    "sv_bursty_moderate": ("nominal", "sv_constant_matched_moderate"),
    "sv_bursty_severe": ("nominal", "sv_constant_matched_severe"),
    "sv_constant_matched_moderate": ("nominal",),
    "sv_constant_matched_severe": ("nominal",),
    "sv_busy_start_moderate": ("nominal",),
    "sv_busy_start_severe": ("nominal",),
}


def distribution_statistics(quantiles, realized=None):
    """Mean, empirical VaR and fractional-mass CVaR, with native-head pinball."""
    if len(quantiles) != N_QUANTILES or not all(map(math.isfinite, quantiles)):
        raise ValueError("expected 51 finite frozen cost quantiles")
    ordered = sorted(quantiles, reverse=True)
    mass = (1 - ALPHA) * N_QUANTILES
    full = math.floor(mass)
    cvar = (math.fsum(ordered[:full]) + (mass - full) * ordered[full]) / mass
    var = ordered[N_QUANTILES - math.ceil(ALPHA * N_QUANTILES)]
    loss = None
    if realized is not None:
        losses = []
        for i, q in enumerate(quantiles):
            tau = (i + 0.5) / N_QUANTILES
            residual = realized - q
            losses.append((tau - (residual < 0)) * residual)
        loss = math.fsum(losses) / N_QUANTILES
    return math.fsum(quantiles) / N_QUANTILES, var, cvar, loss


def _reconcile_score(actual, expected):
    if not math.isclose(actual, expected, rel_tol=2e-6, abs_tol=2e-6):
        raise ValueError("stored score differs from the original quantile heads")


def evaluate_decision(decision, weight):
    actual = decision["realized_remaining_cost"]
    if not math.isfinite(actual) or actual < 0:
        raise ValueError("realized remaining costs must be finite and nonnegative")
    valid = decision["valid_actions"]
    chosen = min(valid, key=lambda a: (a["score"], a["action"]))
    neutral = min(valid, key=lambda a: (a["mean_cost"], a["action"]))
    if chosen["action"] != decision["action"] or len({a["action"] for a in valid}) != len(valid):
        raise ValueError("invalid action or destination ranking in replay")
    for option in valid:
        predicted, var, tail, loss = distribution_statistics(
            option["quantile_costs"], actual if option is chosen else None,
        )
        _reconcile_score(option["mean_cost"], predicted)
        _reconcile_score(option["upper_cvar_cost"], tail)
        _reconcile_score(option["score"], (1 - weight) * predicted + weight * tail)
        if option is chosen:
            realized_stats = (predicted, var, tail, loss)
    predicted, var, tail, loss = realized_stats
    margin = min((a["score"] - chosen["score"] for a in valid if a is not chosen), default=None)
    return {
        "predicted_mean": predicted, "realized_return": actual,
        "underestimation": actual - predicted, "absolute_error": abs(actual - predicted),
        "underestimated": actual > predicted, "empirical_var90": var, "predicted_cvar90": tail,
        "var90_covered": actual <= var, "mean_pinball": loss,
        "direct_mec": chosen["action"] == 0,
        "mean_only_mec": neutral["action"] == 0,
        "risk_switch_to_mec": chosen["action"] == 0 and neutral["action"] != 0,
        "risk_switch_from_mec": chosen["action"] != 0 and neutral["action"] == 0,
        "risk_switch_to_other_sv": chosen["action"] != 0 and neutral["action"] != 0
                                   and chosen["action"] != neutral["action"],
        "chosen_score_margin": margin,
    }


class Totals:
    def __init__(self):
        self.decisions = 0
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, statistics):
        self.decisions += 1
        for key, value in statistics.items():
            if value is not None:
                self.sums[key] += value
                self.counts[key] += 1

    def summary(self):
        return {"decisions": self.decisions,
                **{key: self.sums[key] / count for key, count in self.counts.items()}}


def strata(decision):
    yield "all"
    if decision["first_owner_decision"]:
        yield "first_owner_decision"
    if decision["slot"] < 30:
        yield "dispatch_before_300ms"
    yield "direct_mec" if decision["action"] == 0 else "v2v"
    yield "snapshot_at_most_20ms" if decision["snapshot_age_s"] <= FRESH_S + 1e-12 else "older_snapshot"


def _verify_completed(replay, archive):
    from experiments.run_sv_load_return_audit import PARENT_CONTRACT, PARENT_SUMMARY

    contract, summary = (_read(replay / name) for name in ("contract.json", "summary.json"))
    base = _read(archive / "summary.json")
    if (digest(contract) != summary["contract_sha256"] or digest(base) != PARENT_SUMMARY
            or contract["original_summary_sha256"] != PARENT_SUMMARY
            or contract["original_contract_sha256"] != PARENT_CONTRACT
            or summary["status"] != "complete"
            or any(summary[flag] for flag in ("training_executed", "main_training_started", "test_split_accessed"))
            or len(summary["case_sha256"]) != 400 or set(summary["case_sha256"]) != set(base["case_sha256"])
            or summary["parity_verified_learned_rollouts"] != 4800):
        raise ValueError("calibration requires a complete parity-verified replay")
    return contract, summary, base


def _check_owner_returns(decisions, original):
    task_owners = {entry["task_id"]: entry["user_vehicle_id"] for entry in original["tasks"]}
    owner_records = defaultdict(list)
    for logged, prior in zip(decisions, original["decisions"], strict=True):
        if (any(logged[key] != value for key, value in prior.items())
                or logged["user_vehicle_id"] != task_owners[logged["task_id"]]
                or len(logged["valid_actions"]) != 1 + logged["valid_sv_count"]):
            raise ValueError(f"decision telemetry differs from archive for task {logged['task_id']}")
        owner_records[logged["user_vehicle_id"]].append(logged)
    for series in owner_records.values():
        remaining = []
        stop = original["elapsed_slots"]
        for i, decision in enumerate(reversed(series)):
            remaining.append(decision["decision_interval_cost"])
            if (decision["decision_interval_end_slot_exclusive"] != stop
                    or decision["terminal_interval"] != (i == 0)
                    or decision["first_owner_decision"] != (i == len(series) - 1)
                    or not math.isclose(decision["realized_remaining_cost"], math.fsum(remaining),
                                        rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError("saved owner return does not match the ordered interval ledger")
            stop = decision["slot"]


def summarize(replay, archive):
    contract, summary, base = _verify_completed(replay, archive)
    cells = defaultdict(Totals)
    case_bias = {}
    seen_models = defaultdict(int)
    paired_seeds = {}
    decisions = 0
    for filename, sha in summary["case_sha256"].items():
        result = _read(replay / "cases" / filename)
        source = _read(archive / "cases" / filename)
        case, previous = result["result"], source["result"]
        if (result["sha256"] != sha or digest(case) != sha
                or case["contract_sha256"] != summary["contract_sha256"]
                or case["original_case_sha256"] != base["case_sha256"][filename]
                or source["sha256"] != case["original_case_sha256"] or digest(previous) != source["sha256"]
                or set(case["models"]) != set(contract["models"])):
            raise ValueError(f"replay or original payload hash mismatch: {filename}")
        profile, index = case["profile"], case["index"]
        if case["seeds"] != paired_seeds.setdefault(index, case["seeds"]):
            raise ValueError(f"exogenous seeds differ across profiles at index {index}")
        for model, record in case["models"].items():
            recorded, original = record["decisions"], previous["policies"][model]
            if (record["original_rollout_sha256"] != digest(original)
                    or len(recorded) != len(original["decisions"])):
                raise ValueError(f"rollout identity mismatch: {filename}/{model}")
            _check_owner_returns(recorded, original)
            seen_models[profile, model] += 1
            by_scope = defaultdict(list)
            for decision in recorded:
                stats = evaluate_decision(decision, record["risk_weight"])
                for stratum in strata(decision):
                    cells[profile, model, stratum].add(stats)
                    if stratum in ("all", "first_owner_decision"):
                        by_scope[stratum].append(stats["underestimation"])
                decisions += 1
            for scope, values in by_scope.items():
                case_bias[profile, model, scope, index] = mean(values)

    if decisions != summary["decisions"] or len(seen_models) != 120 or set(seen_models.values()) != {40}:
        raise ValueError("calibration did not retain the complete validation grid")
    rows = [{"profile": profile, "model": model, "stratum": scope, **cell.summary()}
            for (profile, model, scope), cell in sorted(cells.items())]
    shifts = []
    for model in contract["models"]:
        for profile, controls in PAIRED_PROFILES.items():
            for control in controls:
                for scope in ("all", "first_owner_decision"):
                    paired = [
                        case_bias[profile, model, scope, index] - case_bias[control, model, scope, index]
                        for index in range(40)
                    ]
                    shifts.append({
                        "model": model, "profile": profile, "control": control, "stratum": scope,
                        "paired_cases": len(paired), "mean_increase_in_underestimation": mean(paired),
                        "cases_with_increase": sum(delta > 0 for delta in paired),
                    })
    return {
        "purpose": "frozen-validation-selected-action-quantile-calibration",
        "replay_summary_sha256": digest(summary),
        "analysis_source_sha256": hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
        "case_count": summary["validation_cases"], "learned_rollout_count": summary["parity_verified_learned_rollouts"],
        "decision_count": decisions, "positive_underestimation": "realized return exceeds predicted mean",
        "var90_coverage": "fraction of selected realized returns at or below sorted empirical VaR",
        "fresh_snapshot_threshold_s": FRESH_S,
        "early_dispatch_stop_slot_exclusive": 30,
        "training_executed": False, "test_split_accessed": False,
        "model_rows": rows, "paired_case_weighted_shifts": shifts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    output = args.replay / "calibration.json"
    result = summarize(args.replay, args.archive)
    if output.exists():
        if digest(_read(output)) != digest(result):
            raise ValueError("existing calibration output differs from verified cases")
    else:
        _publish(output, result)
    print(f"Verified calibration for {result['decision_count']} decisions. Report: {output}")


if __name__ == "__main__":
    main()
