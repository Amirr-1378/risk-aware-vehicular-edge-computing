"""Trace hidden activity on frozen QR-CVaR rollouts without changing deployed inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from . import run_deadline_diagnosis as audit
from .provenance import source_provenance
from .run_learning_audit import model_fingerprint
from .run_objective_selector_pilot import _case_inputs, _read_archive
from .run_sv_load_evaluation import _input_plan, _model_name, _publish, _rollout
from .run_v2v_blockage_pilot import PROPOSED_PREFIX
from .sv_load_protocol import digest


@torch.inference_mode()
def hidden_activity(network, observation, snr_columns):
    """Count active final ReLUs. Zeroed inputs are probes of the hidden layers only."""
    x = torch.tensor([observation.values], dtype=torch.float32)
    hidden, head = network.layers[:-1], network.layers[-1]
    if not isinstance(hidden[-1], torch.nn.ReLU) or not isinstance(head, torch.nn.Linear):
        raise ValueError("the diagnostic requires a ReLU followed by an affine head")
    state = hidden(x)
    if not torch.isfinite(state).all():
        raise ValueError("nonfinite hidden state")
    active = int(torch.count_nonzero(state))
    if active == 0 and not torch.equal(network(x).flatten(), head.bias):
        raise RuntimeError("zero hidden vector did not reproduce the head bias")
    snr = torch.zeros_like(x)
    snr[:, snr_columns] = x[:, snr_columns]
    remainder = x - snr
    mass = x.double().square().sum().item()
    return {
        "task_id": observation.task_id, "active": active,
        "snr_input_mass_fraction": snr.double().square().sum().item() / mass if mass else None,
        "active_without_snr": int(torch.count_nonzero(hidden(remainder))),
        "active_snr_only": int(torch.count_nonzero(hidden(snr))),
    }


class TracedActor:
    def __init__(self, encoder, agent):
        self.agent = agent
        self.columns = [i for i, key in enumerate(encoder.feature_names) if key.endswith(".snr")]
        if not self.columns or len(self.columns) != encoder.max_server_vehicles:
            raise ValueError("expected one linear SNR per SV")
        self.rows = []

    def act(self, observation, *, epsilon):
        if epsilon != 0.:
            raise ValueError("activation trace requires frozen inference")
        action = self.agent.act(observation, epsilon=epsilon)
        self.rows.append({**hidden_activity(self.agent.online, observation, self.columns), "action": action})
        return action


@torch.inference_mode()
def _case(case):
    runner = audit._RUNNER
    scene, _ = _case_inputs(case, runner.plan)
    models = {}
    for name, (encoder, agent, fingerprint) in runner.models.items():
        actor = TracedActor(encoder, agent)
        result = _rollout(scene, encoder=encoder, channel_seed=case["seeds"]["channel"], agent=actor)
        if result["metrics"] != case["policies"][name]["metrics"] or model_fingerprint(agent) != fingerprint:
            raise RuntimeError("archived outcome or frozen model changed")
        if [(r["task_id"], r["action"]) for r in actor.rows] != [
            (r["task_id"], r["action"]) for r in result["decisions"]
        ]:
            raise RuntimeError("decision order differs from trace")
        models[name] = actor.rows
    return {"episode_id": case["episode_id"], "profile": case["profile"], "models": models}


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
    contract = {"purpose": "frozen-sv-hidden-activity-v1", "inventory": inventory, "cases_sha256": digest(cases),
                "source_sha256": source_provenance()["source_sha256"], "training_executed": False,
                "test_split_accessed": False, "inference_risk_weight": .25}
    args.output.mkdir(parents=True, exist_ok=False)
    _publish(args.output / "contract.json", contract)
    with ProcessPoolExecutor(args.workers, initializer=audit._init, initargs=(args.checkpoint_root, inventory)) as pool:
        results = list(pool.map(_case, cases))
    if source_provenance()["source_sha256"] != contract["source_sha256"]:
        raise RuntimeError("source changed during evaluation")
    _publish(args.output / "trace.json", {"contract_sha256": digest(contract), "cases": results})
    print(f"Verified hidden activity on {len(results)} archived cases")


if __name__ == "__main__":
    main()
