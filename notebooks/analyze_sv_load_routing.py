"""Reconcile route workload and objective terms from verified Colab reports."""

import argparse
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import mean

from experiments.provenance import source_provenance
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.environment.accounting import incremental_cost
from risk_aware_v2x.scenarios.server_load import STRESS_PROFILES


SOURCE_SHA256 = "06146374b75136946cc06366eb19a05bf2a0de2ca8a5e54362100202e8947f2f"
REPORT_HASHES = {
    ("nominal_only", 11): "99b22523cadff657645b6dc79df496235b9bb6680d7f61b900abe5f6000039b5",
    ("nominal_sv_mixture", 11): "2756b4a71354d9356c569623b9e8195798fd48d8e7b7aed19ff97c59cd27b903",
    ("nominal_only", 29): "1401411bd1f92c4d7c7ed6dcbed27db161effe032eff39bef0578b13773d0c69",
    ("nominal_sv_mixture", 29): "7873f62d073502d6ecf1890f83c805dc2ea199d05e2424c1b048ade0caf521e9",
    ("nominal_only", 47): "8c1a5e28eb1d2e137f1401b0c895599625e205647759e2267d882f8ee11b2aae",
    ("nominal_sv_mixture", 47): "f60db46a6355fb4a1782091d862400e7d60ff0fc0fc69353c7fd2c27369757a3",
}
ROUTES = ("direct_mec", "fallback_mec", "completed_v2v")


def reconcile(value, expected, label):
    if not math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{label} mismatch: {value} vs {expected}")


def episode_totals(episode, offered, config):
    tasks, decisions = episode["tasks"], episode["decisions"]
    by_id = {row["task_id"]: row for row in decisions}
    if (len(tasks) != len(decisions) or len(by_id) != len(tasks)
            or {task["task_id"] for task in tasks} != offered.keys() or by_id.keys() != offered.keys()):
        raise ValueError("task ledgers or decisions do not match the offered cohort")
    costs, cycle_totals, task_counts = Counter(), Counter(), Counter()
    measured_energy = 0.
    for row in tasks:
        task = offered[row["task_id"]]
        decision = by_id[task.task_id]
        direct = decision["action"] == 0
        fallback, mec = row["fallback"], row["final_executor"] == "mec"
        if (direct != (row["initial_executor"] == "mec") or (direct and fallback)
                or mec != (direct or fallback)):
            raise ValueError(f"unreconciled route for task {task.task_id}")
        route = "direct_mec" if direct else "fallback_mec" if fallback else "completed_v2v"
        reconcile(row["required_cpu_cycles"], task.required_cpu_cycles, "task CPU cycles")
        reconcile(row["deadline_s"], task.deadline_s, "task deadline")
        cycle_totals[route] += task.required_cpu_cycles
        task_counts[route] += 1
        if direct and decision["valid_sv_count"] > 0:
            task_counts["direct_mec_with_valid_sv"] += 1
        parts = {f"latency:{name}": incremental_cost(task, config, elapsed_s=value)
                 for name, value in row["latency_s"].items()}
        energy = math.fsum(row["mobile_energy_j"].values())
        measured_energy += energy
        parts["mobile_energy"] = incremental_cost(task, config, energy_j=energy)
        parts["mec_direct"] = incremental_cost(task, config, mec_event=direct)
        parts["mec_fallback"] = incremental_cost(task, config, mec_event=fallback)
        reconcile(math.fsum(parts.values()), row["total_cost"], "task combined cost")
        costs.update(parts)
    metrics = episode["metrics"]
    reconcile(len(tasks), metrics["arrived_tasks"], "arrivals")
    reconcile(len(tasks), metrics["completed_tasks"], "completed tasks")
    reconcile(measured_energy, metrics["mobile_energy_j"], "vehicle energy")
    reconcile(math.fsum(costs.values()), metrics["total_cost"], "episode combined cost")
    shares = None
    if tasks:
        total_cycles = math.fsum(cycle_totals.values())
        shares = {route: cycle_totals[route] / total_cycles for route in ROUTES}
        reconcile(shares["direct_mec"] + shares["fallback_mec"],
                  metrics["mec_completed_workload_fraction"], "MEC CPU workload share")
        reconcile(task_counts["direct_mec"] / len(tasks), metrics["direct_mec_task_fraction"], "direct task share")
        reconcile(task_counts["fallback_mec"] / len(tasks), metrics["fallback_task_fraction"], "fallback task share")
    return costs, shares, task_counts


def summarize(rows):
    phase_totals, task_counts = Counter(), Counter()
    workload = []
    for phases, shares, counts in rows:
        phase_totals.update(phases)
        task_counts.update(counts)
        if shares is not None:
            workload.append(shares)
    denominator = sum(task_counts[route] for route in ROUTES)
    return {
        "episode_cost_terms": {key: value / len(rows) for key, value in sorted(phase_totals.items())},
        "mean_episode_route_cpu_share": {
            route: mean(row[route] for row in workload) if workload else None for route in ROUTES},
        "task_route_share": {key: task_counts[key] / denominator if denominator else None
                             for key in (*ROUTES, "direct_mec_with_valid_sv")},
        "episodes": len(rows),
    }


def analyze(output_root):
    if source_provenance()["source_sha256"] != SOURCE_SHA256:
        raise ValueError("use the original extracted ad1580c Colab source")
    design = SVLoadEvaluation()

    @lru_cache(maxsize=400)
    def case_inputs(profile, index):
        scene, seeds, _ = design.case(profile, index)
        return scene.fingerprint, seeds.channel_seed, {task.task_id: task for task in scene.tasks}, scene.configuration

    models = {}
    for (arm, seed), expected in REPORT_HASHES.items():
        path = output_root / "study" / arm / f"seed-{seed}" / "steps" / "000051" / "report.json"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"final report differs from the verified receipt: {path}")
        report = json.loads(raw)
        if report["budget"] != 500 or set(report["validation"]) != set(design.profiles):
            raise ValueError(f"wrong validation budget or profiles: {path}")
        by_profile = {}
        for profile in design.profiles:
            episodes = report["validation"][profile]
            if len(episodes) != design.cases_per_profile:
                raise ValueError(f"incomplete cohort: {path}/{profile}")
            rows = []
            for index, episode in enumerate(episodes):
                fingerprint, channel_seed, offered, config = case_inputs(profile, index)
                if (episode["episode_id"] != f"{profile}:validation:{index}"
                        or episode["scenario_fingerprint"] != fingerprint or episode["environment_seed"] != channel_seed):
                    raise ValueError(f"unexpected validation case: {path}/{profile}/{index}")
                rows.append(episode_totals(episode, offered, config))
            by_profile[profile] = summarize(rows)
        models[f"{arm}/seed-{seed}"] = by_profile
    deltas = {}
    for seed in (11, 29, 47):
        control, mix = (models[f"{arm}/seed-{seed}"] for arm in ("nominal_only", "nominal_sv_mixture"))
        for profile in design.profiles:
            deltas[f"{profile}/seed-{seed}"] = {
                metric: {key: mix[profile][metric][key] - control[profile][metric][key]
                         for key in mix[profile][metric]}
                for metric in ("episode_cost_terms", "mean_episode_route_cpu_share", "task_route_share")
            }
    stress = [deltas[f"{profile}/seed-{seed}"] for profile in STRESS_PROFILES for seed in (11, 29, 47)]
    stress_mean = {metric: {key: mean(row[metric][key] for row in stress) for key in group}
                   for metric, group in stress[0].items()}
    return {"status": "complete", "new_rollouts": 0, "test_split_accessed": False, "model_rollouts": 2400,
            "contrast": "mixture minus nominal-only", "stress_mean_delta": stress_mean,
            "profiles_by_model": models, "paired_deltas": deltas}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.output_root)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("profiles_by_model", "paired_deltas")}, indent=2))


if __name__ == "__main__":
    main()
