"""Append-only study journal. One writer per Drive directory, one boundary per ten episodes."""

import json
import math
import re
import sys
import tempfile
from uuid import uuid4
from pathlib import Path

from experiments.colab_main import protocol as p
from experiments.colab_main.rehearsal import sha
from experiments.learning_runtime import run_episode
from experiments.run_learning_audit import model_fingerprint
from experiments.sv_load_protocol import digest
from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.scenarios.generator import generate_scenario, canonical_json


def read(path):
    if path.is_symlink():
        raise ValueError("unexpected link in journal")
    envelope = json.loads(path.read_bytes())
    if digest(envelope["record"]) != envelope["sha256"]:
        raise ValueError(f"journal checksum mismatch: {path.name}")
    return envelope["record"]


def publish(path, record):
    """Only a complete renamed JSON file commits work. Ignore interrupted scratch writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_json(dict(record=record, sha256=digest(record))).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as f:
        f.write(data)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    Path(f.name).rename(path)
    if path.read_bytes() != data:
        raise ValueError("Drive read-back failed")


def episode(agent, scene, channel_seed, schedule, slots, encoder):
    adapter = OwnIssuedDecisionAdapter(scene.environment(), encoder, gamma_per_slot=agent.config.gamma_per_slot)
    row, slots = run_episode(adapter, agent, environment_seed=channel_seed, training=True,
                             schedule=schedule, training_slots=slots)
    adapter.episode_boundary_metadata()
    metrics = row["metrics"]
    if (row["transition_count"] != len(scene.tasks) or metrics["completed_tasks"] != len(scene.tasks)
            or not math.isclose(math.fsum(adapter.accounting.total_cost.values()), metrics["total_cost"],
                                rel_tol=1e-12, abs_tol=1e-12)):
        raise ValueError("training episode lost tasks or cost")
    return slots, dict(scene=scene.fingerprint, channel=channel_seed, metrics=metrics,
                       arrivals=[[t.task_id, t.arrival_slot] for t in scene.tasks],
                       decisions=digest(row["actions"]), slots=slots)


def restore(folder, record):
    name = record["checkpoint"]
    if not re.fullmatch(r"[a-f0-9]{32}\.pt", name):
        raise ValueError("invalid checkpoint name")
    path = folder / name
    if path.is_symlink() or sha(path) != record["checkpoint_sha256"]:
        raise ValueError("checkpoint checksum mismatch")
    agent, meta = p.SharedDeadlineAgent.load_checkpoint(path, p.encoder())
    if (meta != {k: v for k, v in record.items() if k != "checkpoint_sha256"}
            or agent.config != p.training_config() or agent.seed != record["seed"]
            or agent.seen_transitions != record["transitions"] or agent.gradient_updates != record["updates"]
            or model_fingerprint(agent) != record["model_sha256"]):
        raise ValueError("checkpoint content mismatch")
    return agent


def history(folder, session, seed, plan, *, full=False):
    interval = plan["checkpoint_every"]
    previous = None
    for n, marker in enumerate(sorted(folder.glob("step-*.json")), 1):
        row = read(marker)
        count = n * interval
        if (marker.name != f"step-{count:04d}.json" or count > plan["train_episodes"]
                or row["session"] != session or row["seed"] != seed or row["episodes"] != count
                or len(row["block"]) != interval or row["previous"] != digest(previous)
                or row["slots"] != row["block"][-1]["slots"]):
            raise ValueError("missing step or incompatible training journal")
        file = folder / row["checkpoint"]
        if (not re.fullmatch(r"[a-f0-9]{32}\.pt", row["checkpoint"]) or file.is_symlink()
                or not file.is_file() or (full and sha(file) != row["checkpoint_sha256"])):
            raise ValueError("missing or corrupted training file")
        previous = row
    if previous:
        return restore(folder, previous), previous
    return None, None


def validate_request(seed, target, plan):
    if (seed not in plan["agent_seeds"] or type(target) is not int or
            not 0 < target <= plan["train_episodes"] or target % plan["checkpoint_every"]):
        raise ValueError("unknown seed or invalid checkpoint boundary")


def train(root, session, seed, target, plan):
    validate_request(seed, target, plan)
    interval = plan["checkpoint_every"]
    folder = root / f"seed-{seed}"
    agent, previous = history(folder, session, seed, plan, full=True)
    start = previous["episodes"] if previous else 0
    slots = previous["slots"] if previous else 0
    specs, learning = p.design()
    enc = p.encoder()
    if agent is None:
        agent = p.SharedDeadlineAgent(p.training_config(), enc, seed=seed)
    for stop in range(start + interval, target + 1, interval):
        block = []
        for i in range(stop - interval, stop):
            keys = p.streams("train", i)
            scene = generate_scenario(specs["nominal"], seed=keys["scene"])
            slots, trace = episode(agent, scene, keys["channel"], learning.epsilon_schedule, slots, enc)
            block.append(trace)
        path = folder / (uuid4().hex + ".pt")
        meta = dict(session=session, seed=seed, episodes=stop, slots=slots, block=block,
                    transitions=agent.seen_transitions, updates=agent.gradient_updates,
                    model_sha256=model_fingerprint(agent), checkpoint=path.name, previous=digest(previous))
        agent.save_checkpoint(path, run_metadata=meta)
        previous = dict(meta, checkpoint_sha256=sha(path))
        agent = restore(folder, previous)
        publish(folder / f"step-{stop:04d}.json", previous)
        print(f"Seed {seed} saved through episode {stop}", file=sys.stderr, flush=True)
    return {k: previous[k] for k in ("seed", "episodes", "slots", "updates", "transitions",
                                      "checkpoint_sha256", "model_sha256")}


def final_models(root, session, plan, *, full=False):
    agents, records = {}, {}
    for seed in plan["agent_seeds"]:
        agent, last = history(root / f"seed-{seed}", session, seed, plan, full=full)
        if not last or last["episodes"] != plan["train_episodes"] or not last["updates"]:
            raise ValueError("all five final checkpoints are required")
        agents[str(seed)], records[str(seed)] = agent, last
    return agents, records
