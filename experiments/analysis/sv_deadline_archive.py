"""Cross-check archived task costs and every valid quantile against the frozen head bias."""

import argparse
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from experiments.analysis.sv_load_return_calibration import _verify_completed
from experiments.run_sv_load_evaluation import GREEDY, _CaseRunner, _input_plan, _publish, _read
from experiments.run_v2v_blockage_pilot import PROPOSED_PREFIX
from experiments.sv_load_protocol import digest


def task_checks(task):
    """Pinned v2 cohort only, with 10 ms slots, 0.1 J budget and full result receipt."""
    arrival = Decimal(task["arrival_slot"]) / 100
    deadline = Decimal(str(task["deadline_s"]))
    receipt = Decimal(str(task["completed_s"]))
    missed = receipt > arrival + deadline
    cost = (.60 * float((receipt - arrival) / deadline)
            + .25 * math.fsum(task["mobile_energy_j"].values()) / .10
            + .15 * (task["final_executor"] == "mec"))
    if missed != task["deadline_missed"] or not math.isclose(cost, task["total_cost"], rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"task accounting mismatch at {task['task_id']}")


def bias_match(decision, bias):
    """Exact equality for all reported valid actions, including MEC."""
    valid = decision["valid_actions"]
    ids = [row["action"] for row in valid]
    if (len(ids) != 1 + decision["valid_sv_count"] or 0 not in ids or decision["action"] not in ids
            or sorted(set(ids)) != ids or ids[-1] >= len(bias) or ids[0] < 0):
        raise ValueError("invalid action records")
    return all(row["quantile_costs"] == bias[row["action"]] for row in valid)


def analyze(replay, archive, checkpoint_root):
    contract, summary, base = _verify_completed(replay, archive)
    if digest(_read(archive / "contract.json")) != contract["original_contract_sha256"]:
        raise ValueError("unexpected archive contract")
    _, inventory, _ = _input_plan()
    runner = _CaseRunner(checkpoint_root, inventory)
    biases = {name: agent.online.layers[-1].bias.detach().view(agent.action_count, -1).tolist()
              for name, (_, agent, _) in runner.models.items()}
    if set(biases) != set(contract["models"]):
        raise ValueError("checkpoint inventory differs")
    groups, phases = defaultdict(Counter), defaultdict(Counter)
    task_count = 0
    for filename, sha in summary["case_sha256"].items():
        result, source = _read(replay / "cases" / filename), _read(archive / "cases" / filename)
        case, previous = result["result"], source["result"]
        if (result["sha256"] != sha or digest(case) != sha
                or case["contract_sha256"] != summary["contract_sha256"]
                or case["original_case_sha256"] != base["case_sha256"][filename]
                or source["sha256"] != case["original_case_sha256"] or digest(previous) != source["sha256"]
                or set(case["models"]) != set(biases) or len(previous["policies"]) != 17):
            raise ValueError(f"invalid replay or archive payload in {filename}")
        for name, row in previous["policies"].items():
            tasks = {t["task_id"]: t for t in row["tasks"]}
            if len(tasks) != len(row["tasks"]):
                raise ValueError("duplicate task")
            for task in tasks.values():
                task_checks(task)
                task_count += 1
                if name == GREEDY or name.startswith(PROPOSED_PREFIX):
                    group = GREEDY if name == GREEDY else "own_qr_cvar"
                    phases[group]["total"] += task["total_cost"]
                    phases[group]["energy"] += .25 * math.fsum(task["mobile_energy_j"].values()) / .10
                    phases[group]["mec"] += .15 * (task["final_executor"] == "mec")
                    for key, seconds in task["latency_s"].items():
                        phases[group][key] += .60 * seconds / task["deadline_s"]
                    deadline = groups[f"{group}/deadline/{task['deadline_s']}"]
                    deadline.update(tasks=1, missed=int(task["deadline_missed"]))
            if name not in biases:
                continue
            record = case["models"][name]
            if record["original_rollout_sha256"] != digest(row) or len(record["decisions"]) != len(tasks):
                raise ValueError("model rollout differs")
            for decision in record["decisions"]:
                task = tasks.pop(decision["task_id"])
                match = bias_match(decision, biases[name])
                missed = task["deadline_missed"]
                keys = [name]
                if name.startswith(PROPOSED_PREFIX):
                    keys += ["own_qr_cvar", "own_qr_cvar/" + case["profile"]]
                for key in keys:
                    groups[key].update(tasks=1, missed=int(missed), bias_match=int(match),
                                       missed_bias_match=int(match and missed))
    if sum(name.startswith(PROPOSED_PREFIX) for name in biases) != 3:
        raise ValueError("expected three proposed checkpoints")
    gap = {key: (value / 3 - phases[GREEDY][key]) / 400 for key, value in phases["own_qr_cvar"].items()}
    return {"replay_contract_sha256": digest(contract), "archive_summary_sha256": digest(base),
            "checked_tasks": task_count, "groups": groups, "mean_cost_gap_by_component": gap,
            "training_executed": False, "test_split_accessed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = analyze(args.replay, args.archive, args.checkpoint_root)
    _publish(args.output, result)
    print(result["checked_tasks"], "task records checked", result["groups"]["own_qr_cvar"])


if __name__ == "__main__":
    main()
