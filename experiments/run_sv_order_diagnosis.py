"""Evaluate the effect of removing valid SV index preferences from frozen QR scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import torch

from risk_aware_v2x.agents.updates import cost_scores
from . import run_deadline_diagnosis as audit
from .provenance import source_provenance
from .run_learning_audit import model_fingerprint
from .run_objective_selector_pilot import _case_inputs, _read_archive
from .run_sv_load_evaluation import _input_plan, _model_name, _publish, _rollout
from .run_v2v_blockage_pilot import PROPOSED_PREFIX, _mean_group, _read_metrics, _summarize
from .sv_load_protocol import digest


class OrderAverage:
    """Average each physical destination's J over permutations of the valid SV positions."""

    def __init__(self, encoder, agent):
        self.agent = agent
        self.blocks = [tuple(i for i, key in enumerate(encoder.feature_names)
                             if key.startswith(f"server[{slot}]."))
                       for slot in range(encoder.max_server_vehicles)]
        if not self.blocks or not self.blocks[0] or len({len(block) for block in self.blocks}) != 1:
            raise ValueError("server records must have matching feature blocks")
        self.orders = {}

    def _orders(self, mask, width):
        valid = [i for i, present in enumerate(mask[1:]) if present]
        columns, actions = [], []
        for perm in permutations(valid):
            order, inverse = list(range(width)), list(range(len(mask)))
            for slot, physical in zip(valid, perm, strict=True):
                for target, source in zip(self.blocks[slot], self.blocks[physical], strict=True):
                    order[target] = source
                inverse[physical + 1] = slot + 1
            columns.append(order)
            actions.append(inverse)
        return torch.tensor(columns), torch.tensor(actions)

    @torch.inference_mode()
    def act(self, observation, *, epsilon):
        if epsilon != 0.:
            raise ValueError("order averaging is a frozen diagnostic")
        mask = observation.action_mask
        if sum(mask) < 3:
            return self.agent.act(observation, epsilon=epsilon)
        if mask not in self.orders:
            self.orders[mask] = self._orders(mask, len(observation.values))
        columns, actions = self.orders[mask]
        inputs = torch.tensor(observation.values, dtype=torch.float32)[columns]
        atoms = self.agent.online(inputs)
        scores = cost_scores(atoms, alpha=self.agent.config.alpha,
                             risk_weight=self.agent.config.effective_risk_weight)
        aligned = scores.gather(1, actions).double().mean(dim=0)
        valid = torch.tensor(mask, dtype=torch.bool)
        if not bool(torch.isfinite(aligned[valid]).all()):
            raise ValueError("nonfinite valid score")
        return int(aligned.masked_fill(~valid, float("inf")).argmin())


@torch.inference_mode()
def _case(case):
    runner = audit._RUNNER
    scene, _ = _case_inputs(case, runner.plan)
    policies = {}
    for name, (encoder, agent, fingerprint) in runner.models.items():
        actor = OrderAverage(encoder, agent)
        result = _rollout(scene, encoder=encoder, channel_seed=case["seeds"]["channel"], agent=actor)
        if model_fingerprint(agent) != fingerprint:
            raise RuntimeError("model changed during validation")
        policies[name] = _read_metrics(result)
    return {"episode_id": case["episode_id"], "profile": case["profile"], "policies": policies}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cases = _read_archive(args.archive_root)
    _, inventory, _ = _input_plan()
    inventory["models"] = [row for row in inventory["models"] if _model_name(row).startswith(PROPOSED_PREFIX)]
    contract = {"purpose": "frozen-valid-sv-order-average-v1", "inventory": inventory, "cases_sha256": digest(cases),
                "source_sha256": source_provenance()["source_sha256"], "training_executed": False,
                "test_split_accessed": False, "inference_risk_weight": .25}
    args.output.mkdir(parents=True, exist_ok=False)
    _publish(args.output / "contract.json", contract)
    with ProcessPoolExecutor(args.workers, initializer=audit._init, initargs=(args.checkpoint_root, inventory)) as pool:
        results = list(pool.map(_case, cases))
    if source_provenance()["source_sha256"] != contract["source_sha256"]:
        raise RuntimeError("source changed during evaluation")
    for case, result in zip(cases, results, strict=True):
        if case["episode_id"] != result["episode_id"]:
            raise RuntimeError("case identity differs")
    rows = _summarize(results)
    means = {profile: _mean_group(records, PROPOSED_PREFIX) for profile, records in rows.items()}
    _publish(args.output / "summary.json", {"contract_sha256": digest(contract), "rows": rows,
                                           "means": means, "cases": results})
    print(f"Completed {sum(len(r['policies']) for r in results)} order-averaged rollouts")


if __name__ == "__main__":
    main()
