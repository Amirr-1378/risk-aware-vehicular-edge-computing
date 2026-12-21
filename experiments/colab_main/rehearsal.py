"""Plan or exercise an independent 2+2 episode smoke run. No main training command."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import tempfile
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from experiments.colab_main import protocol as p
from experiments.learning_runtime import deterministic_cpu, run_episode
from experiments.run_learning_audit import model_fingerprint
from experiments.runtime_preflight import collect_preflight
from experiments.sv_load_protocol import digest
from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.scenarios.generator import generate_scenario

PLAN_SHA = "22544dee994529ee77434318e219fda309360bf30dee46938b0de5cec418fffb"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    plan = p.verified_plan()
    checks = collect_preflight(require_learning=True)
    if not checks["ok"] or digest(plan) != PLAN_SHA:
        raise ValueError("unapproved plan or incompatible runtime")
    return dict(purpose="independent-colab-smoke-only", candidate=p.COMMIT, protocol_sha256=PLAN_SHA,
                runner_sha256=p.text_hash(Path(__file__)), plan_code_sha256=p.text_hash(Path(p.__file__)),
                runtime=checks["runtime_identity"], seed=plan["smoke"]["seed"],
                main_training_started=False, test_split_accessed=False)


def fresh():
    return p.SharedDeadlineAgent(p.training_config(), p.encoder(), seed=p.seeds()[1])


def advance(agent, start, stop, slots):
    """Only independent smoke scenes, with the frozen nominal training behavior."""
    if agent.seed != p.seeds()[1] or (start, stop) not in ((0, 2), (2, 4), (0, 4)):
        raise ValueError("smoke only")
    specs, learning = p.design()
    enc = p.encoder()
    traces = []
    for i in range(start, stop):
        keys = p.streams("smoke", i)
        scene = generate_scenario(specs["nominal"], seed=keys["scene"])
        adapter = OwnIssuedDecisionAdapter(scene.environment(), enc, gamma_per_slot=agent.config.gamma_per_slot)
        row, slots = run_episode(adapter, agent, environment_seed=keys["channel"], training=True,
                                 schedule=learning.epsilon_schedule, training_slots=slots)
        adapter.episode_boundary_metadata()
        if (row["transition_count"] != len(scene.tasks) or row["metrics"]["completed_tasks"] != len(scene.tasks)
                or not math.isclose(math.fsum(adapter.accounting.total_cost.values()), row["metrics"]["total_cost"],
                                    rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError("incomplete smoke episode")
        traces.append(digest([scene.fingerprint, row["metrics"], model_fingerprint(agent), slots]))
    return slots, traces


def load(root, count, contract, previous):
    record = json.loads((root / f"step-{count}.json").read_bytes())
    if (record["identity"] != contract or record["episodes"] != count or len(record["traces"]) != count
            or record["previous"] != digest(previous)
            or (previous and previous["traces"] != record["traces"][:2])):
        raise ValueError("cannot continue a different smoke session")
    name = record["checkpoint"]
    if len(name) != 35 or not name.endswith(".pt") or any(c not in "0123456789abcdef" for c in name[:-3]):
        raise ValueError("invalid checkpoint path")
    path = root / name
    if path.is_symlink() or sha(path) != record["checkpoint_sha256"]:
        raise ValueError("smoke checkpoint changed")
    agent, metadata = p.SharedDeadlineAgent.load_checkpoint(path, p.encoder())
    if (metadata != {k: v for k, v in record.items() if k != "checkpoint_sha256"}
            or agent.seed != contract["seed"] or agent.config != p.training_config()
            or model_fingerprint(agent) != record["model_sha256"] or agent.gradient_updates != record["updates"]
            or agent.seen_transitions != record["transitions"]):
        raise ValueError("unmatched checkpoint content")
    return agent, record


def checkpoint(root, count, contract):
    if count not in (2, 4):
        raise ValueError("only 2 or 4 smoke episodes")
    root.mkdir(exist_ok=True, parents=True)
    if count == 2:
        previous = None
    else:
        agent, previous = load(root, 2, contract, None)
    marker = root / f"step-{count}.json"
    if marker.exists():
        return load(root, count, contract, previous)
    if previous is None:
        agent = fresh()
    slots, traces = advance(agent, count-2, count, previous["slots"] if previous else 0)
    filename = uuid4().hex + ".pt"
    metadata = dict(identity=contract, episodes=count, slots=slots, previous=digest(previous),
                    checkpoint=filename, model_sha256=model_fingerprint(agent), updates=agent.gradient_updates,
                    transitions=agent.seen_transitions, traces=(previous["traces"] if previous else []) + traces)
    agent.save_checkpoint(root / filename, run_metadata=metadata)
    record = dict(metadata, checkpoint_sha256=sha(root / filename))
    # A partial model file has no completion marker and is never loaded.
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False, encoding="utf-8") as f:
        json.dump(record, f, sort_keys=True, allow_nan=False)
    if marker.exists():
        raise FileExistsError("another writer committed this smoke step")
    Path(f.name).rename(marker)
    return load(root, count, contract, previous)


def probes(agent):
    result = {}
    specs, _ = p.design()
    for i, profile in enumerate(("nominal", "high_load")):
        keys = p.streams("probe", i)
        scene = generate_scenario(specs[profile], seed=keys["scene"])
        pair = p.evaluation.archive.PairedCase(scene, keys["channel"])
        tasks = {t.task_id: (t.deadline_s, t.energy_budget_j) for t in scene.tasks}
        fixed = p.evaluation.archive.references(keys["policy"])
        if set(fixed) != set(p.REFERENCES):
            raise ValueError("unexpected fixed references")
        outcomes = {}
        for label in (p.CONTROL, p.CANDIDATE):
            actor = p.actor(agent, guarded=label == p.CANDIDATE)
            row = p.audit.rollout(pair, actor, str(agent.seed), tasks)
            outcomes[label] = digest(row)
        for label in p.REFERENCES:
            row = p.evaluation.rollout(pair, {}, label, "fixed", fixed)
            p.evaluation.check_outcome(row, tasks)
            outcomes[label] = digest(row)
        result[profile] = dict(tasks=len(tasks), outcomes=outcomes)
    return result


def verify(root, contract):
    _, first = load(root, 2, contract, None)
    agent, final = load(root, 4, contract, first)
    independent = fresh()
    slots, traces = advance(independent, 0, 4, 0)
    if (slots != final["slots"] or traces != final["traces"] or final["updates"] <= 0
            or model_fingerprint(independent) != final["model_sha256"]
            or digest(independent.replay.state_dict()) != digest(agent.replay.state_dict())):
        raise ValueError("split and uninterrupted smoke runs disagree")
    with torch.inference_mode():
        outcomes = probes(agent)
    report = dict(identity=contract, stage="verified", model_sha256=final["model_sha256"],
                  checkpoints=[first, final], probe=outcomes, resumed_matches_uninterrupted=True,
                  smoke_training_episodes=4, repeated_for_verification=4, probe_rollouts=14,
                  study_credit=0, main_training_started=False, test_split_accessed=False)
    out = root / ("smoke-" + uuid4().hex + ".zip")
    with ZipFile(out, "x", ZIP_DEFLATED) as z:
        z.writestr("verification.json", json.dumps(report, sort_keys=True, allow_nan=False))
        z.write(p.LOCK, "protocol_v1.json")
        for r in (first, final):
            z.write(root / r["checkpoint"], r["checkpoint"])
    with ZipFile(out) as z:
        if (z.testzip() or json.loads(z.read("verification.json")) != report
                or digest(json.loads(z.read("protocol_v1.json"))) != PLAN_SHA
                or any(hashlib.sha256(z.read(r["checkpoint"])).hexdigest() != r["checkpoint_sha256"]
                       for r in (first, final))):
            raise ValueError("export verification failed")
    return dict(status="verified", model_sha256=final["model_sha256"], resumed_matches_uninterrupted=True,
                archive=str(out), archive_sha256=sha(out), probe_rollouts=14, study_credit=0)


def run(stage, root=None):
    info = identity()
    if stage == "plan":
        plan = p.verified_plan()
        return dict(**info, planning_only=True, training_started=False, agent_seeds=plan["agent_seeds"],
                    training_episodes_per_model=p.EPISODES, profiles=p.PROFILES, planned=plan["planned"],
                    calibration="synthetic", main_launch_available=False)
    if stage not in ("first", "resume", "verify") or root is None:
        raise ValueError("unknown stage or missing smoke output directory")
    folder = root / ("smoke-" + PLAN_SHA[:12])
    if stage == "verify":
        return dict(**info, **verify(folder, info))
    _, result = checkpoint(folder, 2 if stage == "first" else 4, info)
    return dict(**info, status="incomplete" if stage == "first" else "complete",
                episodes=result["episodes"], updates=result["updates"], model_sha256=result["model_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "first", "resume", "verify"))
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    with deterministic_cpu():
        print(json.dumps(run(args.stage, args.root), indent=2))
