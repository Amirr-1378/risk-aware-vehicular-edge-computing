"""Verify and join the three frozen diagnostics by episode, model and task."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from experiments.run_sv_load_evaluation import _read
from experiments.sv_load_protocol import digest


def counts(decision, activity, system_cost):
    if (activity["task_id"], activity["action"]) != (decision["task_id"], decision["chosen"]):
        raise ValueError("activation and decision identities differ")
    changed = decision["chosen"] != decision["greedy"]
    if changed != ("branch" in decision):
        raise ValueError("expected exactly one branch per disagreement")
    zero = activity["active"] == 0
    late = decision["missed"]
    multiple = len(decision["valid"]) > 2
    results = Counter(
        decisions=1, zero=zero, zero_reactivated=zero and activity["active_without_snr"] > 0,
        missed=late, missed_zero=late and zero, disagreements=changed,
        multi_sv=multiple, reversed_qr=multiple and decision["relabel_changes_qr"],
        reversed_greedy=multiple and decision["relabel_changes_greedy"],
        deadline_qr=decision["deadline_changes_qr"], deadline_greedy=decision["deadline_changes_greedy"],
    )
    if changed:
        branch = decision["branch"]
        rescued = late and not branch["missed"]
        results.update(
            rescued=rescued, new_miss=not late and branch["missed"],
            lower_system=branch["system_cost"] < system_cost - 1e-9,
            rescued_lower_system=rescued and branch["system_cost"] < system_cost - 1e-9,
            rescued_lower_task=rescued and branch["task_cost"] < decision["task_cost"] - 1e-9,
        )
    return results


def summarize(deadline, activation, order):
    identities, reports = [], []
    for path, file in [(deadline, "manifest.json"), (activation, "trace.json"), (order, "summary.json")]:
        contract, report = _read(path / "contract.json"), _read(path / file)
        if (report["contract_sha256"] != digest(contract) or contract["test_split_accessed"]
                or contract["training_executed"] or contract["inference_risk_weight"] != .25):
            raise ValueError("unverified diagnostic contract")
        reports.append(report)
        identities.append((contract["cases_sha256"], contract["inventory"]))
    if identities.count(identities[0]) != 3:
        raise ValueError("different case or model identities")
    hashes = reports[0]["hashes"]
    trace = {case["episode_id"]: case for case in reports[1]["cases"]}
    averaged = {case["episode_id"]: case for case in reports[2]["cases"]}
    if (len(hashes) != 48 or len(trace) != 48 or trace.keys() != averaged.keys()
            or any(len(report["cases"]) != 48 for report in reports[1:])):
        raise ValueError("expected three complete 48-case reports")
    groups = defaultdict(Counter)
    seen = set()
    for filename, sha in hashes.items():
        if Path(filename).name != filename:
            raise ValueError("invalid case filename")
        case = _read(deadline / filename)
        episode = case["episode_id"]
        traced, avg = trace[episode], averaged[episode]
        if (digest(case) != sha or episode in seen or len(case["models"]) != 3
                or case["models"].keys() != traced["models"].keys()
                or case["models"].keys() != avg["policies"].keys()):
            raise ValueError(f"case mismatch at {filename}")
        seen.add(episode)
        for name, run in case["models"].items():
            totals = Counter()
            for row, obs in zip(run["decisions"], traced["models"][name], strict=True):
                totals.update(counts(row, obs, run["metrics"]["total_cost"]))
            metrics = avg["policies"][name]["metrics"]
            if totals["decisions"] != metrics["arrived_tasks"]:
                raise ValueError("order probe task count differs")
            totals.update(order_misses=int(metrics["deadline_misses"]))
            for group in ("all", case["profile"], name):
                groups[group].update(totals)
    return dict(groups)


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("deadline", "activation", "order"):
        parser.add_argument("--" + key, type=Path, required=True)
    print(json.dumps(summarize(**vars(parser.parse_args())), indent=2, sort_keys=True))
