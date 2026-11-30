"""Supplementary, read-only vehicle energy per result delivered by its deadline.

Inputs are existing full-drain terminal metrics, in joules and task counts.
No objective, reward, policy, simulator state, random stream or cost risk changes.
"""

import math

from risk_aware_v2x.contracts import COST_MODEL_VERSION
from risk_aware_v2x.entities._validation import require_fraction, require_non_negative_float


METRIC = "mobile_energy_per_on_time_task_j"
DEFINITION = {
    "schema_version": 1,
    "name": METRIC,
    "role": "supplementary-only; not an objective or model-selection criterion",
    "unit": "J per task whose result reaches its owner at or before its absolute deadline",
    "numerator": "all task-attributable User Vehicle and Server Vehicle energy through complete drain",
    "included": ["query build/TX/wait/RX", "successful and interrupted attempts",
                 "MEC fallback mobile radio/wait energy", "energy of late tasks"],
    "excluded": ["MEC infrastructure energy", "traction", "unmodeled leakage and background consumption"],
    "denominator": "completed_tasks - deadline_misses, valid only after complete drain",
    "zero_denominator": "JSON null with explicit status; retain energy, counts and the row",
    "cohort_aggregation": "sum energy / sum on-time tasks within one model/budget/profile; not mean episode ratios",
    "seed_aggregation": "retain every seed; arithmetic mean and sample SD of separate seed statistics",
    "mec_load": "mean final-MEC CPU-workload fraction across nonempty episodes; not utilization",
}


def _count(name, value):
    value = require_non_negative_float(name, value)
    if not value.is_integer():
        raise ValueError(f"{name} must be an integer count")
    return int(value)


def episode_deadline_energy(metrics: dict) -> dict:
    """Derive a supplementary row from an unchanged terminal-metrics record.

    Missing or inconsistent data fail closed; zero on-time service is undefined,
    including an empty episode. Equality with the deadline counts as on time.
    The producer classifies completion after final result download, not CPU work.
    """
    if type(metrics["cost_model_version"]) is not int or metrics["cost_model_version"] != COST_MODEL_VERSION:
        raise ValueError("incompatible cost-model version")
    arrived = _count("arrived_tasks", metrics["arrived_tasks"])
    completed = _count("completed_tasks", metrics["completed_tasks"])
    misses = _count("deadline_misses", metrics["deadline_misses"])
    if completed != arrived or misses > completed:
        raise ValueError("complete drain and consistent deadline counts are required")
    energy = require_non_negative_float("mobile_energy_j", metrics["mobile_energy_j"])
    if not arrived and energy != 0.:
        raise ValueError("empty episodes cannot consume task-attributable energy")
    on_time = completed - misses
    for key, expected in (("on_time_task_fraction", on_time / arrived if arrived else None),
                          ("deadline_miss_fraction", misses / arrived if arrived else None)):
        recorded = metrics[key]
        if expected is None:
            if recorded is not None:
                raise ValueError("empty deadline fractions must be null")
        elif not math.isclose(require_fraction(key, recorded), expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("deadline fraction disagrees with counts")
    mec = metrics["mec_completed_workload_fraction"]
    v2v = metrics["v2v_completed_workload_fraction"]
    if arrived:
        mec = require_fraction("mec_completed_workload_fraction", mec)
        v2v = require_fraction("v2v_completed_workload_fraction", v2v)
        if not math.isclose(mec + v2v, 1., rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("completed workload fractions must sum to one")
    elif mec is not None or v2v != 0.:
        raise ValueError("empty workload metrics disagree with the terminal contract")
    destination = {}
    for key in ("direct_mec_task_fraction", "fallback_task_fraction"):
        value = metrics[key]
        if not arrived:
            if value is not None:
                raise ValueError("empty destination fractions must be null")
        else:
            value = require_fraction(key, value)
            count = value * arrived
            if not math.isclose(count, round(count), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("destination fraction does not represent a task count")
        destination[key] = value
    if arrived and sum(destination.values()) > 1. + 1e-12:
        raise ValueError("direct MEC and fallback tasks must be disjoint")
    return {
        "arrived_tasks": arrived, "completed_tasks": completed,
        "deadline_misses": misses, "on_time_tasks": on_time,
        "total_mobile_energy_j": energy,
        METRIC: energy / on_time if on_time else None,
        "ratio_status": "defined" if on_time else "undefined-no-on-time-task",
        "deadline_compliance_fraction": on_time / arrived if arrived else None,
        "mec_completed_workload_fraction": mec, **destination,
    }


def summarize_deadline_energy(episodes: list[dict]) -> dict:
    """Ratio of totals per fixed model/budget/profile; keep zero-service episodes.

    Caller verifies cohort membership/pairing. Counts and energy are additive
    across its episodes. MEC workload keeps the existing nonempty-episode mean,
    since archived metrics do not store absolute total CPU-cycle denominators.
    """
    if not episodes:
        raise ValueError("missing episodes cannot be omitted")
    rows = [{"episode_id": episode["episode_id"], **episode_deadline_energy(episode["metrics"])}
            for episode in episodes]
    if len({row["episode_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate episode identifiers")
    total_energy = math.fsum(row["total_mobile_energy_j"] for row in rows)
    require_non_negative_float("total_mobile_energy_j", total_energy)
    tasks = sum(row["arrived_tasks"] for row in rows)
    on_time = sum(row["on_time_tasks"] for row in rows)
    nonempty = [row for row in rows if row["arrived_tasks"]]
    return {
        "episodes": len(rows), "empty_episodes": len(rows) - len(nonempty),
        "zero_on_time_episodes": sum(row["on_time_tasks"] == 0 for row in rows),
        "arrived_tasks": tasks, "completed_tasks": sum(row["completed_tasks"] for row in rows),
        "on_time_tasks": on_time, "deadline_misses": sum(row["deadline_misses"] for row in rows),
        "total_mobile_energy_j": total_energy,
        METRIC: total_energy / on_time if on_time else None,
        "ratio_status": "defined" if on_time else "undefined-no-on-time-task",
        "deadline_compliance_fraction": on_time / tasks if tasks else None,
        "episode_mean_mec_workload_fraction_nonempty": (
            math.fsum(row["mec_completed_workload_fraction"] for row in nonempty) / len(nonempty)
            if nonempty else None),
        **{key: math.fsum(row[key] * row["arrived_tasks"] for row in nonempty) / tasks if tasks else None
           for key in ("direct_mec_task_fraction", "fallback_task_fraction")},
        "episode_metrics": rows,
    }
