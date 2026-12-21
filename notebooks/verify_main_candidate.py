"""Local read-only parity audit for the 48cb81d development archive."""

import argparse
import json
from pathlib import Path

import torch

from experiments.colab_main import protocol as p
from experiments.learning_runtime import deterministic_cpu
from experiments.run_learning_audit import model_fingerprint
from experiments.run_sv_load_evaluation import _read, _sha
from experiments.sv_load_protocol import digest

ARCHIVES = {
    "high": "1918c35846cca83aa1f0150d743b3af1e8a4c96a9b97d852f75bddf484eda583",
    "remaining": "c0ed6cce9fdfc6e3c02a002ce45eb21dde63207ecc0cb2021a3ab1a39e9ff797",
}
JOURNAL = "0075f29f3e74352dbba9ef6ce5b9fb82dc59b8e210bef05377db0b8d8188c804"


def verify(root):
    plan = p.verified_plan()
    training = root / "seed-replication-train-v1-20261219"
    journal = _read(training / "training.json")
    if digest(journal) != JOURNAL:
        raise ValueError("unmatched historical model journal")
    models = {}
    for r in journal["records"]:
        path = training / f"{r['arm']}-{r['seed']}.pt"
        if _sha(path) != r["checkpoint_sha256"]:
            raise ValueError("unmatched historical model")
        agent, metadata = p.SharedDeadlineAgent.load_checkpoint(path, p.encoder())
        if (metadata != {k: v for k, v in r.items() if k != "checkpoint_sha256"}
                or model_fingerprint(agent) != r["final_model_sha256"] or agent.seed != r["seed"]):
            raise ValueError("model state mismatch")
        models[str(agent.seed)] = agent
    if set(models) != set(map(str, p.HISTORY)):
        raise ValueError("incomplete seed grid")
    cases = {}
    for kind, sha in ARCHIVES.items():
        folder = root / f"overlap-guard-{kind}-v1-20261220"
        manifest = _read(folder / "complete.json")
        if digest(manifest) != sha:
            raise ValueError("unmatched evaluation manifest")
        for profile in p.PROFILES:
            if (profile == "high_load") != (kind == "high"):
                continue
            name = f"fresh-wait-v1-20261218/{profile}-00.json"
            if _sha(folder / name) != manifest["sha256"][name]:
                raise ValueError("changed historical outcome")
            old = _read(folder / name)
            pair = p.evaluation.make_pair(old["case"])
            expected = {t.task_id: (t.deadline_s, t.energy_budget_j) for t in pair.base.tasks}
            actions = redirects = 0
            for seed, agent in models.items():
                actor = p.actor(agent)
                row = p.audit.rollout(pair, actor, seed, expected)
                row["actions"] = {str(k): v for k, v in row["actions"].items()}
                if row != old["rows"][seed] or actor.changed != old["redirects"][seed]:
                    raise ValueError(f"actor changed for {profile} and seed {seed}")
                actions += len(row["actions"])
                redirects += actor.changed
            cases[profile] = dict(trajectories=len(models), decisions=actions, redirects=redirects)
    if set(cases) != set(p.PROFILES) or not cases["high_load"]["redirects"]:
        raise ValueError("incomplete parity audit")
    return dict(candidate=p.COMMIT, protocol_sha256=digest(plan), journal=JOURNAL, archives=ARCHIVES,
                cases=cases, matched={key: sum(r[key] for r in cases.values()) for key in cases["nominal"]},
                historical_seeds=p.HISTORY, local_parity=True, training_started=False, test_split_accessed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    args = parser.parse_args()
    with deterministic_cpu(), torch.inference_mode():
        print(json.dumps(verify(args.archive_root), indent=2))
