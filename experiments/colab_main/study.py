"""Dedicated prospective Colab entry point. The default stage only checks the plan."""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from experiments.colab_main import cases, protocol as p, reporting, results, training
from experiments.colab_main.rehearsal import sha
from experiments.learning_runtime import deterministic_cpu
from experiments.runtime_preflight import collect_preflight
from experiments.sv_load_protocol import digest
from risk_aware_v2x.scenarios.generator import canonical_json

REVISION = "overlap-main-v1"


def study_plan():
    plan = reporting.verified_study_plan()
    return {**plan, "scope": "prospective synthetic replication", "execution_revision": REVISION,
            "reporting_sha256": reporting.REPORT_SHA}


def identity(archive, plan):
    checks = collect_preflight(require_learning=True)
    if not checks["ok"] or tuple(p.REFERENCES) != tuple(plan["fixed_references"]):
        raise ValueError("unapproved runtime or fixed references")
    # Bind the extracted driver as well as the smaller historical core fingerprint.
    with ZipFile(archive) as source:
        prefix = f"risk-aware-vehicular-edge-computing-{p.COMMIT}/"
        for file in Path(__file__).parent.glob("*.py"):
            if source.read(prefix + "experiments/colab_main/" + file.name) != file.read_bytes():
                raise ValueError("runner differs from the verified package")
    return dict(revision=REVISION, candidate=p.COMMIT, source_sha256=p.CORE, archive_sha256=sha(archive),
                protocol_sha256=digest(plan), parent_protocol_sha256=plan["parent_protocol_sha256"],
                reporting_sha256=reporting.REPORT_SHA, runtime=checks["runtime_identity"], test_split_accessed=False)


def location(info):
    return REVISION + "-" + info["archive_sha256"][:16]


def model_sources(last):
    """Inference also depends on replay. Bind every paired case to exact checkpoint bytes."""
    return {s: {k: record[k] for k in ("model_sha256", "checkpoint_sha256")}
            for s, record in last.items()}


def export(root, info, plan, last):
    session = digest(info)
    models = model_sources(last)
    rows = cases.committed(root, plan, session, models, verify_inputs=True)
    tables, checks = results.tables(rows, plan)
    summary = dict(identity=info, status="verified", main_training_started=True, test_split_accessed=False,
                   completed=plan["planned"], models=models, checks=checks)
    archive = root / ("study-" + uuid4().hex + ".zip")
    hashes = {}

    def add(name, data):
        hashes[name] = hashlib.sha256(data).hexdigest()
        out.writestr(name, data)

    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as out:
        add("study_plan.json", canonical_json(plan).encode())
        add("summary.json", canonical_json(summary).encode())
        for name, table in tables.items():
            add(name, results.csv_bytes(table))
        for seed, record in last.items():
            folder = root / f"seed-{seed}"
            data = (folder / record["checkpoint"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != record["checkpoint_sha256"]:
                raise ValueError("changed final checkpoint")
            add(f"seed-{seed}/" + record["checkpoint"], data)
            for marker in sorted(folder.glob("step-*.json")):
                add(marker.relative_to(root).as_posix(), marker.read_bytes())
        for file in sorted((root / "cases").glob("case-*.json")):
            add(file.relative_to(root).as_posix(), file.read_bytes())
        out.writestr("hashes.json", canonical_json(hashes))
    with ZipFile(archive) as saved:
        if (json.loads(saved.read("hashes.json")) != hashes or
                any(hashlib.sha256(saved.read(k)).hexdigest() != v for k, v in hashes.items())):
            raise ValueError("export read-back mismatch")
    return dict(status="verified", completed=plan["planned"], archive=str(archive), archive_sha256=sha(archive))


def run(stage, archive, *, root=None, confirm=None, seed=None, target=None):
    plan = study_plan()
    info = identity(archive, plan)
    session = digest(info)
    if stage == "plan":
        return dict(**info, session_sha256=session, directory=location(info), planning_only=True,
                    agent_seeds=plan["agent_seeds"], training_episodes_per_model=plan["train_episodes"],
                    checkpoint_every=plan["checkpoint_every"], profiles=p.PROFILES, planned=plan["planned"],
                    metrics=results.COLUMNS, training_started=False, main_training_started=False)
    if stage not in ("train", "evaluate", "export") or confirm != session or root is None:
        raise ValueError("explicit study stage and current verified session required")
    if root.name != location(info) or root.is_symlink():
        raise ValueError("wrong study directory")
    if stage == "train":
        training.validate_request(seed, target, plan)
    marker = root / "session.json"
    if not marker.exists():
        if (stage != "train" or seed not in plan["agent_seeds"] or
                (root.exists() and any(root.iterdir()))):
            raise ValueError("refusing to adopt a missing or unrecognized study session")
        training.publish(marker, info)
    if training.read(marker) != info:
        raise ValueError("runtime, package or study identity changed")
    if stage == "train":
        result = training.train(root, session, seed, target, plan)
        result["status"] = "complete" if result["episodes"] == plan["train_episodes"] else "incomplete"
    else:
        agents, last = training.final_models(root, session, plan, full=stage == "export")
        if stage == "evaluate":
            models = model_sources(last)
            count = cases.evaluate(root, session, plan, agents, models, target)
            result = dict(status="complete" if count == plan["planned"]["cases"] else "incomplete",
                          completed_cases=count, completed_rollouts=count * (2 * len(models) + len(p.REFERENCES)))
        else:
            result = export(root, info, plan, last)
    return dict(stage=stage, session_sha256=session, main_training_started=True, test_split_accessed=False, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "train", "evaluate", "export"), default="plan", nargs="?")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--confirm")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--target", type=int)
    with deterministic_cpu():
        print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
