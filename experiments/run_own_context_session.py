"""Own-context development sessions/references; execution requires an explicit mode."""
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.contracts import model_contract
from .learning_runtime import deterministic_cpu, run_episode
from .own_context_protocol import OwnContextProtocol, DEFAULT_OWN_CONTEXT_PROTOCOL, DEFAULT_BUDGET_SCENARIO_PROTOCOL, FIXED_POLICY_NAMES
from .provenance import source_provenance
from .run_learning_budget_session import _run_learning_session
from .run_resumable_development import _canonical, _check_episode
from .run_scenario_audit import _run_scenario_audit, save_audit_report
from .runtime_preflight import runtime_identity
from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol

RUN_KIND = "resumable-own-issued-context-session-v1"
REFERENCE_KIND = "own-issued-context-fixed-references-not-training"


def _normalized(value):
    return json.loads(_canonical(value))


def _boundary(encoder):
    return _normalized({"own_context_contract": encoder.representation_contract(),
        "episode_fully_drained": True, "client_outstanding_empty": True})


def _check_boundary(value, encoder):
    if _canonical(value) != _canonical(_boundary(encoder)):
        raise ValueError("own-context episode must certify full drain, empty clients and the correct mode contract")


def own_context_episode(scene, seeds, encoder, agent, learning, training_slots, *, training, return_scope="individual"):
    if return_scope != "individual":
        raise ValueError("own-context episodes require independent individual-return actors")
    pristine = scene.fingerprint
    adapter = OwnIssuedDecisionAdapter(scene.environment(), encoder, gamma_per_slot=agent.config.gamma_per_slot)
    report, clock = run_episode(adapter, agent, environment_seed=seeds.channel_seed, training=training,
        schedule=learning.epsilon_schedule, training_slots=training_slots)
    boundary = adapter.episode_boundary_metadata()
    _check_boundary(boundary, encoder)
    if (scene.fingerprint != pristine or not math.isclose(math.fsum(report["accounting"]["total_cost"].values()),
            report["metrics"]["total_cost"], rel_tol=1e-12, abs_tol=1e-12)):
        raise RuntimeError("own-context scene or cost-conservation invariant failed")
    return {**report, "seeds": asdict(seeds), "episode_id": f"{scene.specification.label}:{seeds.split}:{seeds.index}",
        "scenario_fingerprint": pristine, "own_context_boundary": boundary}, clock


def run_own_context_session(*, output_directory, protocol=None, scenarios=None, variant="own_issued_context",
                            algorithm="qr_dqn_cvar", agent_seed=11, resume=False, max_additional_episodes=10):
    plan = protocol if protocol is not None else OwnContextProtocol.load(DEFAULT_OWN_CONTEXT_PROTOCOL)
    scenes = scenarios if scenarios is not None else DevelopmentProtocol.load(DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    if not isinstance(plan, OwnContextProtocol):
        raise TypeError("own-context sessions require OwnContextProtocol")
    plan.validate_against(scenes)
    encoder = plan.encoder_for(variant, max_server_vehicles=scenes.profile(plan.learning.training_profile).max_server_vehicle_slots)

    def validate(report, scene, key, *, clock, training):
        _check_episode(report, scene, key, clock=clock, training=training)
        _check_boundary(report.get("own_context_boundary"), encoder)

    def extras(completed, report):
        if completed == 0:
            proof = {"boundary_kind": "initialization-before-any-episode",
                "own_context_contract": encoder.representation_contract(), "client_outstanding_empty": True}
        else:
            proof = report["episodes"][-1]["episode"].get("own_context_boundary")
            _check_boundary(proof, encoder)
        return _normalized({"own_context_boundary": proof})

    return _run_learning_session(output_directory=output_directory, protocol=plan, scenarios=scenes,
        variant=variant, algorithm=algorithm, agent_seed=agent_seed, resume=resume,
        max_additional_episodes=max_additional_episodes, run_kind=RUN_KIND,
        protocol_key="own_context_protocol", episode_runner=own_context_episode,
        episode_validator=validate, checkpoint_extras=extras)


def run_own_context_references(*, output_directory, protocol=None, scenarios=None):
    plan = protocol if protocol is not None else OwnContextProtocol.load(DEFAULT_OWN_CONTEXT_PROTOCOL)
    scenes = scenarios if scenarios is not None else DevelopmentProtocol.load(DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    if not isinstance(plan, OwnContextProtocol):
        raise TypeError("own-context references require OwnContextProtocol")
    plan.validate_against(scenes)
    encoder = plan.encoder_for("own_issued_context", max_server_vehicles=scenes.profile(plan.learning.training_profile).max_server_vehicle_slots)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    provenance, runtime = source_provenance(), runtime_identity()

    def adapter_factory(environment):
        return OwnIssuedDecisionAdapter(environment, encoder, gamma_per_slot=1.)

    def extras(adapter):
        boundary = adapter.episode_boundary_metadata()
        _check_boundary(boundary, encoder)
        return {"own_context_boundary": boundary}

    with deterministic_cpu():
        references = {profile: _run_scenario_audit(protocol=scenes, profile=profile, split="validation",
            cases=plan.learning.validation_cases, adapter_factory=adapter_factory, episode_extras=extras)
            for profile in plan.learning.validation_profiles}
    if source_provenance()["source_sha256"] != provenance["source_sha256"] or runtime_identity() != runtime:
        raise RuntimeError("source or runtime changed during own-context references")
    if any(set(value["policies"]) != set(FIXED_POLICY_NAMES) for value in references.values()):
        raise RuntimeError("unchanged five-policy reference suite required")
    report = {"report_schema_version": 1, "purpose": REFERENCE_KIND, "model_contract": model_contract(),
        "own_context_protocol_sha256": plan.fingerprint, "scenario_protocol_sha256": scenes.fingerprint,
        "source_sha256": provenance["source_sha256"], "provenance": provenance, "runtime_identity": runtime,
        "references": references, "physical_episode_executions": plan.execution_plan()["fixed_policy_episode_executions"],
        "training_executed": False, "test_split_accessed": False, "main_training_started": False}
    save_audit_report(report, output / "report.json")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run-session", action="store_true")
    mode.add_argument("--references", action="store_true")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_OWN_CONTEXT_PROTOCOL)
    parser.add_argument("--scenario-protocol", type=Path, default=DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--variant", choices=("zero_context", "own_issued_context"), default="own_issued_context")
    parser.add_argument("--algorithm", choices=("qr_dqn", "qr_dqn_cvar"), default="qr_dqn_cvar")
    parser.add_argument("--agent-seed", type=int, default=11)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-additional-episodes", type=int, default=10)
    args = parser.parse_args(argv)
    plan, scenes = OwnContextProtocol.load(args.protocol), DevelopmentProtocol.load(args.scenario_protocol)
    plan.validate_against(scenes)
    if args.plan:
        print(json.dumps(plan.execution_plan(), indent=2, allow_nan=False))
        return
    if args.output_dir is None:
        parser.error("--output-dir is required for an execution mode")
    if args.references:
        if args.resume:
            parser.error("references are fresh-only, not resumable learning")
        result = run_own_context_references(output_directory=args.output_dir, protocol=plan, scenarios=scenes)
    else:
        result = run_own_context_session(output_directory=args.output_dir, protocol=plan, scenarios=scenes,
            variant=args.variant, algorithm=args.algorithm, agent_seed=args.agent_seed,
            resume=args.resume, max_additional_episodes=args.max_additional_episodes)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
