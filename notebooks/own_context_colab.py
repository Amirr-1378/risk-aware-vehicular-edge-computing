"""Opt-in Colab orchestration for a separately pinned, unchanged producer.

This handoff helper is hashed separately from the source ZIP. It changes no
learning/physics formula and imports execution drivers only after action gates.
"""

import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

PRODUCER_COMMIT = "bc5c7ff05e15efa61a15d0c9dc2d073f7825830a"
PRODUCER_SOURCE_SHA256 = "4da136b12ce503e8a43f6912812ff6ede5aee8ed79cd7f7c2816db135f73e2cd"
PROTOCOL_SHA256 = "e1be1e3acc0e1ac817b4e5042bebd22e44b672f23a9814ed87d7d661d3e4da2e"
SCENARIOS_SHA256 = "0ddfa2cb6e9fd6c08362d356f089d4f3af611cb423b8cdb5b9b0d59b45bbac22"
DRIVE_ROOT = Path("/content/drive/MyDrive")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def smoke_protocol(plan):
    """Four fresh train episodes plus one validation case/profile, same learner.

    Eight physical episodes in the default four-profile configuration. Separate
    output/contract; no smoke model, replay or reference is reused by the study.
    """
    return replace(plan, revision="own-context-colab-runtime-smoke-v1",
        learning=replace(plan.learning, revision="own-context-colab-runtime-smoke-controls-v1",
            training_episodes=4, validation_cases=1, agent_seeds=(11,)), checkpoint_interval_episodes=1)


def prepare(namespace):
    """Load pinned metadata only, before any Drive or execution action."""
    namespace["PLAN_READY"] = False
    if namespace.get("PREFLIGHT_READY") is not True:
        raise RuntimeError("Run the verified source/runtime preflight first.")
    from experiments.own_context_protocol import OwnContextProtocol, DEFAULT_OWN_CONTEXT_PROTOCOL, DEFAULT_BUDGET_SCENARIO_PROTOCOL
    from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol
    plan = OwnContextProtocol.load(DEFAULT_OWN_CONTEXT_PROTOCOL)
    scenes = DevelopmentProtocol.load(DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    plan.validate_against(scenes)
    if plan.fingerprint != PROTOCOL_SHA256 or scenes.fingerprint != SCENARIOS_SHA256:
        raise ValueError("Study/scenario protocol differs from the pinned handoff.")
    smoke = smoke_protocol(plan)
    smoke.validate_against(scenes)
    namespace.update(OWN_PROTOCOL=plan, OWN_SCENARIOS=scenes, SMOKE_PROTOCOL=smoke, PLAN_READY=True)
    return {"study": plan.execution_plan(), "runtime_check": {
        "planning_only": True, "model_chains": 1, "variant": "own_issued_context",
        "algorithm": "qr_dqn_cvar", "agent_seed": 11, "training_episodes": 4,
        "validation_cases_per_profile": 1, "profiles": list(plan.learning.validation_profiles),
        "physical_episode_executions": 4 + len(plan.learning.validation_profiles),
        "protocol_sha256": smoke.fingerprint, "fixed_reference_executions": 0,
        "purpose": "runtime mechanics only; fresh independent model, no study credit"},
        "training_started": False, "main_training_started": False, "test_split_accessed": False}


def _subfolder(value):
    path = Path(value)
    drive = DRIVE_ROOT.resolve()
    if not path.is_absolute() or path.resolve() == drive or not path.resolve().is_relative_to(drive):
        raise ValueError("Choose an absolute output subfolder inside Drive MyDrive.")
    return path.resolve()


def _ready(namespace):
    for key, message in (("PREFLIGHT_READY", "Run the source/runtime preflight first."),
                         ("PLAN_READY", "Inspect the fixed plans first."),
                         ("MOUNT_DRIVE", "Explicitly mount Drive first."),
                         ("DRIVE_READY", "Drive is unavailable.")):
        if namespace.get(key) is not True:
            raise RuntimeError(message)
    if not DRIVE_ROOT.is_dir():
        raise RuntimeError("Drive MyDrive is no longer mounted.")
    if sum(namespace.get(key) is True for key in ("RUN_SMOKE", "RUN_STUDY", "RUN_REFERENCES")) > 1:
        raise ValueError("Enable only one execution action at a time.")
    from experiments.provenance import source_provenance
    from experiments.runtime_preflight import runtime_identity
    if namespace.get("EXPECTED_SOURCE_SHA256") != PRODUCER_SOURCE_SHA256 or source_provenance()["source_sha256"] != PRODUCER_SOURCE_SHA256:
        raise ValueError("Producer source changed; keep the original source bundle.")
    runtime = namespace["PREFLIGHT"]["runtime_identity"]
    if _canonical(runtime_identity()) != _canonical(runtime):
        raise ValueError("Runtime changed since preflight; rerun preparation in a fresh compatible runtime.")
    plan, scenes = namespace["OWN_PROTOCOL"], namespace["OWN_SCENARIOS"]
    if plan.fingerprint != PROTOCOL_SHA256 or scenes.fingerprint != SCENARIOS_SHA256:
        raise ValueError("The fixed study/scenario plan changed.")
    if namespace["SMOKE_PROTOCOL"].fingerprint != smoke_protocol(plan).fingerprint:
        raise ValueError("The separate runtime-check protocol changed.")
    smoke, study = _subfolder(namespace["SMOKE_OUTPUT_ROOT"]), _subfolder(namespace["STUDY_OUTPUT_ROOT"])
    if smoke.is_relative_to(study) or study.is_relative_to(smoke):
        raise ValueError("Runtime check and study need disjoint output roots.")
    return plan, scenes, smoke, study


def _session_summary(result):
    return {key: result[key] for key in (
        "status", "completed_training_episodes", "planned_training_episodes",
        "completed_budget_points", "planned_budget_points", "completed_validation_episodes",
        "planned_validation_episodes", "training_slots", "seen_transitions", "gradient_updates",
        "checkpoint", "model_sha256", "main_training_started", "test_split_accessed")}


def _study_path(namespace, plan, root):
    mode, algorithm, seed = (namespace[key] for key in ("VARIANT", "ALGORITHM", "AGENT_SEED"))
    if mode not in plan.variants or algorithm not in plan.learning.algorithms or type(seed) is not int or seed not in plan.learning.agent_seeds:
        raise ValueError("Choose one mode/algorithm/seed in the declared grid.")
    return root / mode / algorithm / f"seed-{seed}"


def run_smoke(namespace):
    if namespace.get("RUN_SMOKE") is not True:
        raise RuntimeError("Explicitly set RUN_SMOKE=True for this bounded runtime check.")
    _, scenes, smoke_root, _ = _ready(namespace)
    from experiments.run_own_context_session import run_own_context_session
    output = smoke_root / "own_issued_context" / "qr_dqn_cvar" / "seed-11"
    result = run_own_context_session(output_directory=output, protocol=namespace["SMOKE_PROTOCOL"], scenarios=scenes,
        variant="own_issued_context", algorithm="qr_dqn_cvar", agent_seed=11,
        resume=namespace["SMOKE_RESUME"], max_additional_episodes=namespace["SMOKE_MAX_ADDITIONAL_EPISODES"])
    namespace.update(SMOKE_RESULT=result, SMOKE_SESSION_PATH=output)
    return _session_summary(result)


def verify_smoke(namespace):
    namespace["SMOKE_VERIFIED"] = False
    _, scenes, root, _ = _ready(namespace)
    from experiments.own_context_results import verify_own_context_session
    checked = verify_own_context_session(root / "own_issued_context" / "qr_dqn_cvar" / "seed-11",
        protocol=namespace["SMOKE_PROTOCOL"], scenarios=scenes)
    contract = checked["contract"]
    if (checked["progress"]["status"] != "complete"
            or contract["source_sha256"] != PRODUCER_SOURCE_SHA256
            or (contract["representation_variant"], contract["algorithm"], contract["agent_seed"]) != ("own_issued_context", "qr_dqn_cvar", 11)
            or _canonical(contract["runtime_identity"]) != _canonical(namespace["PREFLIGHT"]["runtime_identity"])
            or checked["entries"][-1]["metadata"]["gradient_updates"] <= 0):
        raise ValueError("Runtime check requires complete drain/validation, learning updates and the same source/runtime.")
    namespace["SMOKE_VERIFIED"] = True
    return {**checked["progress"], "verification_status": "verified",
        "purpose": "own-context-colab-runtime-check-not-research-training",
        "main_training_started": False, "test_split_accessed": False}


def run_study(namespace):
    if namespace.get("RUN_STUDY") is not True:
        raise RuntimeError("Explicitly set RUN_STUDY=True for one development chain.")
    plan, scenes, _, study_root = _ready(namespace)
    verify_smoke(namespace)  # Re-read proof; a manually set Boolean is insufficient.
    output = _study_path(namespace, plan, study_root)
    from experiments.run_own_context_session import run_own_context_session
    result = run_own_context_session(output_directory=output, protocol=plan, scenarios=scenes,
        variant=namespace["VARIANT"], algorithm=namespace["ALGORITHM"], agent_seed=namespace["AGENT_SEED"],
        resume=namespace["RESUME"], max_additional_episodes=namespace["MAX_ADDITIONAL_EPISODES"])
    namespace.update(STUDY_RESULT=result, STUDY_SESSION_PATH=output)
    return _session_summary(result)


def run_references(namespace):
    if namespace.get("RUN_REFERENCES") is not True:
        raise RuntimeError("Explicitly set RUN_REFERENCES=True for all shared development references.")
    plan, scenes, _, study = _ready(namespace)
    verify_smoke(namespace)
    from experiments.run_own_context_session import run_own_context_references
    report = run_own_context_references(output_directory=study / "references", protocol=plan, scenarios=scenes)
    return {key: report[key] for key in ("purpose", "physical_episode_executions", "source_sha256",
        "training_executed", "main_training_started", "test_split_accessed")}


def export_result(namespace):
    if namespace.get("RUN_EXPORT") is not True:
        raise RuntimeError("Explicitly set RUN_EXPORT=True.")
    plan, scenes, smoke, study = _ready(namespace)
    target = namespace["EXPORT_TARGET"]
    if target == "smoke":
        directory, selected_plan, kind = smoke / "own_issued_context" / "qr_dqn_cvar" / "seed-11", namespace["SMOKE_PROTOCOL"], "session"
    elif target == "study":
        directory, selected_plan, kind = _study_path(namespace, plan, study), plan, "session"
    elif target == "references":
        directory, selected_plan, kind = study / "references", plan, "references"
    else:
        raise ValueError("Export target must be smoke, study or references.")
    saved = json.loads((directory / ("report.json" if kind == "references" else "contract.json")).read_text(encoding="utf-8"))
    if (saved["source_sha256"] != PRODUCER_SOURCE_SHA256
            or _canonical(saved["runtime_identity"]) != _canonical(namespace["PREFLIGHT"]["runtime_identity"])):
        raise ValueError("Selected output belongs to a different producer source/runtime.")
    from experiments.own_context_artifacts import export_own_context_artifact
    archive = Path(namespace["EXPORT_DIRECTORY"]) / f"own-context-{target}-{uuid4().hex}.zip"
    report = export_own_context_artifact(directory, archive, kind=kind, protocol=selected_plan, scenarios=scenes)
    if (report["identity"]["source_sha256"] != PRODUCER_SOURCE_SHA256
            or _canonical(report["identity"]["runtime_identity"]) != _canonical(namespace["PREFLIGHT"]["runtime_identity"])):
        raise ValueError("Export belongs to a different source/runtime; retain it for inspection.")
    receipt = archive.with_suffix(".receipt.json")
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    namespace.update(EXPORTED_ARCHIVE=archive, EXPORTED_RECEIPT=receipt)
    return report


def collect(namespace):
    if namespace.get("RUN_COLLECTION") is not True:
        raise RuntimeError("Explicitly set RUN_COLLECTION=True for read-only collection.")
    plan, scenes, _, study = _ready(namespace)
    from experiments.own_context_results import summarize_own_context, render_markdown
    directory = Path(namespace["EXPORT_DIRECTORY"])
    output = directory / f"own-context-summary-{uuid4().hex}.json"
    result = summarize_own_context(study_directory=study, protocol=plan, scenarios=scenes,
        expected_source_sha256=PRODUCER_SOURCE_SHA256, output_path=output)
    markdown = output.with_suffix(".md")
    with markdown.open("x", encoding="utf-8") as stream:
        stream.write(render_markdown(result))
    return {"status": result["status"], "json": str(output), "markdown": str(markdown),
        "completed_chains": sum(r["status"] == "complete" for r in result["progress"]),
        "planned_chains": len(result["progress"]), "model_rows": len(result["model_rows"] or []),
        "main_training_started": False, "test_split_accessed": False}
