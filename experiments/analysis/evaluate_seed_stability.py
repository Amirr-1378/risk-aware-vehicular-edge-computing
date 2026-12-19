"""Paired development replay of one within-seed snapshot per pre-existing checkpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.analysis import evaluate_fresh_wait as study, verify_fast_wait as prior
from experiments.learning_runtime import deterministic_cpu
from experiments.run_learning_audit import model_fingerprint
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.local_queue import select_destination
from risk_aware_v2x.agents.temporal_snapshot import midpoint_network, prepared_snapshot

COHORTS = tuple(prior.INPUTS)
MID = "within_seed_midpoint"
CONTROL = study.SINGLE
PROFILES = study.GRID + study.SCREENS


def prepare(root):
    cases, records, hashes, parent = prior.prepare(root)
    protocol = dict(revision="single-model-seed-stability-1", parent=parent, script=_sha(Path(__file__)),
                    arm=MID, control=CONTROL, paired_seeds=study.SEEDS, cohorts=COHORTS,
                    rollouts=len(cases)*len(COHORTS)*len(study.SEEDS),
                    formula="per-agent float64 midpoint of online and last synchronized target, rounded to float32",
                    selection="no seed or weight search, all cases and both cohorts retained",
                    primary="nominal mean episode cost, upper 0.90 episode CVaR guard",
                    sensitivity="high_load MEC work range and sample SD must both fall on both cohorts",
                    checks=["report ranges and SD of all metrics, including regressions",
                            "preserve each prior mean advantage over five references on cost and CVaR",
                            "retain MEC work and deadline advantages over Greedy",
                            "retain system energy wins, report vehicle energy and 150 ms deadline misses",
                            "report raw changes against the prior single model for every seed"],
                    training_executed=False, main_training_started=False, test_split_accessed=False)
    return cases, records, hashes, protocol


def fingerprint(net):
    return model_fingerprint(SimpleNamespace(online=net))


class Dispatch:
    """Check that the packed decision is identical to applying the existing screens to its views."""

    def __init__(self, actor):
        self.actor, self.encoder = actor, actor.encoder
        self.pending = None
        self.decisions = {}

    def observe(self, raw, history, queue, now):
        if self.pending is not None or raw.task_id in self.decisions:
            raise ValueError("unexpected duplicate decision")
        choice, views = self.actor.decision(raw, history, queue, now)
        if choice != select_destination(raw, [views], queue, now):
            raise ValueError("prepared selector diverged")
        self.decisions[raw.task_id] = choice
        self.pending = raw, history, views

    def views(self, raw, history):
        if self.pending is None or self.pending[0] is not raw or self.pending[1] is not history:
            raise ValueError("unmatched decision")
        _, _, views = self.pending
        self.pending = None
        return views


def rollout(pair, actor, seed, expected):
    wrapped = Dispatch(actor)
    row = study.rollout(pair, {seed: wrapped}, CONTROL, seed, {}, observe=wrapped.observe)
    study.check_outcome(row, expected)
    if wrapped.pending is not None or set(wrapped.decisions) != set(expected):
        raise ValueError("incomplete decisions")
    row["actions"] = wrapped.decisions
    return row


def build(actors):
    networks = {seed: midpoint_network(p.agent) for seed, p in actors.items()}
    policies = {seed: prepared_snapshot(actors[seed], net) for seed, net in networks.items()}
    return policies, {s: fingerprint(m) for s, m in networks.items()}


def evaluate(pair, policies, control, cohort, arm):
    expected = {t.task_id: (t.deadline_s, t.energy_budget_j) for t in pair.base.tasks}
    if cohort == prior.FRESH and (control["scene"] != pair.base.fingerprint
                                  or control["task_digest"] != digest(sorted(expected.items()))):
        raise ValueError("unmatched exogenous case")
    if set(policies) != set(study.SEEDS):
        raise ValueError("all independent seeds required")
    mec = pair.base.mec
    hz = mec.cpu_capacity_hz - mec.background_cpu_load_hz
    if hz != control["service_hz"]:
        raise ValueError("MEC capacity changed")
    rows = {}
    for seed, actor in policies.items():
        old = control["rows"][seed][CONTROL]
        if old["metrics"]["arrived_tasks"] != len(expected):
            raise ValueError("changed task population")
        rows[seed] = {arm: rollout(pair, actor, seed, expected)}
    return dict(episode_id=control["episode_id"], service_hz=hz, rows=rows)


def worker(root, cases, records, hashes, output, key):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = study.models_for(records, root)
        policies, models = build(actors)
        for index, c in enumerate(cases, 1):
            name = study.archive.filename(c)
            for cohort in COHORTS:
                path = root / cohort / "cases" / name
                if _sha(path) != hashes[cohort][name]:
                    raise ValueError("modified control case")
                pair = prior.make_pair(cohort, c, plan)
                result = evaluate(pair, policies, _read(path), cohort, MID)
                _publish(output / cohort / name, dict(profile=c["profile"], case=name, cohort=cohort,
                                                       contract=key, models=models, **result))
            if index % 20 == 0:
                print(name, index, "/", len(cases), flush=True)
        study.archive.check_frozen(frozen)
    return models


def run(archive_root, output, workers):
    if workers < 1:
        raise ValueError("positive worker count required")
    cases, records, hashes, protocol = prepare(archive_root)
    key = digest(protocol)
    output.mkdir(parents=True, exist_ok=False)
    for folder in COHORTS:
        (output / folder).mkdir()
    _publish(output / "contract.json", protocol)
    print("Protocol", key, protocol["rollouts"], "candidate rollouts", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, archive_root, cases[i::workers], records, hashes, output, key)
                for i in range(workers)]
        identities = [job.result() for job in as_completed(jobs)]
    if (any(m != identities[0] for m in identities) or digest(prepare(archive_root)[3]) != key):
        raise ValueError("changed source or snapshot")
    files = {f + "/" + study.archive.filename(c): _sha(output / f / study.archive.filename(c))
             for f in COHORTS for c in cases}
    _publish(output / "complete.json", dict(contract=key, models=identities[0], sha256=files))
    print("Completed", len(files), "cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
