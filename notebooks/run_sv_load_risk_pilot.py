"""Evaluate one lower inference risk weight on three frozen mixed-arm models."""

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean

import torch

from experiments.deadline_energy_metrics import summarize_deadline_energy
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_learning_audit import model_fingerprint
from experiments.run_return_scope_audit import _same_state, _training_state
from experiments.run_sv_load_evaluation import METRICS, _metrics, _rollout, _sha
from experiments.runtime_preflight import runtime_identity
from experiments.summarize_learning_audit import summarize_episodes
from experiments.sv_load_protocol import SVLoadEvaluation
from risk_aware_v2x.agents.neural import NeuralCostAgent
from risk_aware_v2x.scenarios.server_load import STRESS_PROFILES

if __package__:
    from .analyze_sv_load_routing import REPORT_HASHES, SOURCE_SHA256
else:
    from analyze_sv_load_routing import REPORT_HASHES, SOURCE_SHA256


ARM = "nominal_sv_mixture"
PROFILES = ("nominal", *STRESS_PROFILES)
RISK_WEIGHT = .25
CHECKPOINT_HASHES = {
    11: "8a7cc54d2553b07b802c328587ddbf6ff89ed1545fff977bb8d44d553f435ea8",
    29: "09511d856542a72271030ace0929a137ebf383ca3d713a3e24b74a0a5c18d6e6",
    47: "487e7a5201a5374ef7c2714e58db60bd702830c20e7d81f866dd48edf3a43f22",
}


def _endpoints(episodes):
    return _metrics({**summarize_episodes(episodes, alpha=.9),
                     "deadline_energy": summarize_deadline_energy(episodes)})


def _trial_episode(scene, channel_seed, encoder, agent):
    with torch.inference_mode():
        return _rollout(scene, encoder=encoder, channel_seed=channel_seed, agent=agent)


def _evaluate_model(root, seed, design, encoder):
    directory = root / "study" / ARM / f"seed-{seed}"
    checkpoint = directory / "steps" / "000050" / "agent.pt"
    report_bytes = (directory / "steps" / "000051" / "report.json").read_bytes()
    if _sha(checkpoint) != CHECKPOINT_HASHES[seed] or hashlib.sha256(report_bytes).hexdigest() != REPORT_HASHES[ARM, seed]:
        raise ValueError(f"checkpoint or validation report differs from the verified receipt for seed {seed}")
    contract = json.loads((directory / "contract.json").read_bytes())
    if contract["runtime_identity"] != runtime_identity():
        raise ValueError(f"seed {seed}: use the same CPU runtime identity as the archived validation")
    report = json.loads(report_bytes)
    if report["budget"] != 500:
        raise ValueError(f"seed {seed}: expected the final budget 500")
    agent, metadata = NeuralCostAgent.load_checkpoint(checkpoint, encoder)
    expected = design.learner.learning.agent_configuration("qr_dqn_cvar")
    fingerprint = model_fingerprint(agent)
    if (agent.seed != seed or agent.config != expected or expected.effective_risk_weight != .5
            or metadata["completed_training_episodes"] != 500 or metadata["model_sha256"] != fingerprint):
        raise ValueError(f"seed {seed}: checkpoint model identity or configuration mismatch")
    agent.online.eval()
    frozen = _training_state(agent)
    agent.config = replace(expected, risk_weight=RISK_WEIGHT)
    profiles = {}
    try:
        for profile in PROFILES:
            baseline = report["validation"][profile]
            if len(baseline) != design.cases_per_profile:
                raise ValueError(f"seed {seed}/{profile}: baseline does not contain 40 cases")
            pilot, tracking = [], []
            for index, old in enumerate(baseline):
                scene, seeds, _ = design.case(profile, index)
                case_id = f"{profile}:validation:{index}"
                if (old["episode_id"] != case_id or old["scenario_fingerprint"] != scene.fingerprint
                        or old["environment_seed"] != seeds.channel_seed):
                    raise ValueError(f"seed {seed}/{case_id}: baseline scenario or seed mismatch")
                result = _trial_episode(scene, seeds.channel_seed, encoder, agent)
                metrics, old_metrics = result["metrics"], old["metrics"]
                if metrics["arrived_tasks"] != old_metrics["arrived_tasks"]:
                    raise ValueError(f"seed {seed}/{case_id}: different offered tasks")
                pilot.append({"episode_id": case_id, "metrics": metrics})
                tracking.append({"episode_id": case_id, "scenario_fingerprint": scene.fingerprint,
                                 "original_metrics": old_metrics, "pilot_metrics": metrics})
            previous, candidate = _endpoints(baseline), _endpoints(pilot)
            profiles[profile] = {
                "original": previous, "pilot": candidate,
                "delta": {key: candidate[key] - previous[key] for key in METRICS},
                "paired_cases": tracking,
            }
            print(f"Completed seed {seed}, {profile} ({len(tracking)} paired cases)", file=sys.stderr, flush=True)
    finally:
        agent.config = expected
    if not _same_state(frozen, _training_state(agent)) or model_fingerprint(agent) != fingerprint:
        raise RuntimeError(f"seed {seed}: frozen learner state changed")
    return profiles


def _mean_delta(rows):
    return {key: mean(row["delta"][key] for row in rows) for key in METRICS}


def evaluate(output_root):
    if source_provenance()["source_sha256"] != SOURCE_SHA256:
        raise ValueError("use the original extracted ad1580c Colab source")
    design = SVLoadEvaluation()
    encoder = design.learner.encoder_for("own_issued_context", max_server_vehicles=4)
    with deterministic_cpu():
        models = {f"seed-{seed}": _evaluate_model(output_root, seed, design, encoder)
                  for seed in CHECKPOINT_HASHES}
    stress = _mean_delta([rows[p] for rows in models.values() for p in STRESS_PROFILES])
    nominal = _mean_delta([rows["nominal"] for rows in models.values()])
    screen = {
        "stress_mean_cost_improves": stress["mean_episode_total_cost"] < 0,
        "stress_cvar_nonincreasing": stress["cvar_episode_total_cost"] <= 0,
        "nominal_mean_cost_nonincreasing": nominal["mean_episode_total_cost"] <= 0,
        "stress_mec_cpu_workload_reduces": stress["episode_mean_mec_workload_fraction_nonempty"] < 0,
    }
    return {
        "status": "complete", "purpose": "frozen-mixed-model-inference-risk-weight-pilot",
        "original_risk_weight": .5, "pilot_risk_weight": RISK_WEIGHT, "alpha": .9,
        "profiles": PROFILES, "agent_seeds": list(CHECKPOINT_HASHES),
        "new_validation_rollouts": len(PROFILES) * design.cases_per_profile * len(models),
        "training_executed": False, "test_split_accessed": False,
        "stress_delta": stress, "nominal_delta": nominal,
        "screening_checks": screen, "passes_all_screening_checks": all(screen.values()), "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh pilot output file")
    result = evaluate(args.output_root)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in result.items() if key != "models"}, indent=2))


if __name__ == "__main__":
    main()
