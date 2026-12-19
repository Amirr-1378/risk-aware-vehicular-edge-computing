"""Verify the prepared single-model actor against the first fast actor and both archives."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from experiments.analysis import evaluate_fresh_wait as study, verify_fast_wait as prior
from experiments.analysis import summarize_fast_wait as audit
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.fast_local_wait import FastLocalWaitPolicy
from risk_aware_v2x.agents.local_queue import select_destination
from risk_aware_v2x.agents.prepared_local_wait import PreparedLocalWaitPolicy

PREPARED = "prepared_local_wait"
# Covers every per-case trajectory digest and prediction count in the first fast study.
PRIOR_EPISODES = "7bf2194298a75d4f49937a74109723374544b910446bd15b61b2174cdf0f9e1a"


def prepare(root):
    cases, records, hashes, contract = prior.prepare(root)
    contract = dict(contract, revision="prepared-local-wait-parity-v1", arm=PREPARED,
                    reference=audit.bench.FAST, prior_episodes=PRIOR_EPISODES,
                    parent_script=contract["script"], script=_sha(Path(__file__)),
                    audit_script=_sha(Path(audit.__file__)))
    return cases, records, hashes, contract


class CheckedActor:
    """Compare the real dispatch path, then pass its verified views to the archived simulator."""

    def __init__(self, source):
        self.reference = FastLocalWaitPolicy(source)
        self.actor = PreparedLocalWaitPolicy(source)
        self.encoder = self.actor.encoder
        self.pending = None
        self.counts = Counter()

    def observe(self, raw, history, queue, now):
        if self.pending is not None:
            raise ValueError("unconsumed decision")
        before = self.reference.views(raw, history)
        expected = select_destination(raw, [before], queue, now)
        action, after = self.actor.decision(raw, history, queue, now)
        prior.check_views(before, after, raw.action_mask)
        if expected != action:
            raise ValueError("prepared service screen changed the destination")
        self.pending = raw, history, after
        n = sum(raw.action_mask)
        views = 1 + int(before[1] is not None)
        self.counts.update(decisions=1, anchors=views-1, valid_scores=n*views,
                           quantiles=n*views*before[0].atoms.shape[1],
                           skipped_sv_rows=(len(raw.action_mask)-n)*views,
                           total_sv_rows=(len(raw.action_mask)-1)*views)

    def views(self, raw, history):
        if self.pending is None or self.pending[0] is not raw or self.pending[1] is not history:
            raise ValueError("mismatched dispatch observation")
        _, _, views = self.pending
        self.pending = None
        return views


def worker(root, cases, records, hashes):
    plan = SVLoadEvaluation()
    reports = []
    with deterministic_cpu(), torch.inference_mode():
        original, frozen = study.models_for(records, root)
        actors = {s: CheckedActor(original[s]) for s in study.SEEDS}
        for index, case in enumerate(cases, 1):
            name = study.archive.filename(case)
            for folder in prior.INPUTS:
                path = root / folder / "cases" / name
                if _sha(path) != hashes[folder][name]:
                    raise ValueError(f"modified evidence in {path}")
                control = _read(path)
                pair = prior.make_pair(folder, case, plan)
                for seed, actor in actors.items():
                    actor.counts.clear()
                    row = study.rollout(pair, actors, study.SINGLE, seed, {}, observe=actor.observe)
                    prior.check_result(row, control["rows"][seed][study.SINGLE], folder)
                    if actor.pending is not None or actor.counts["decisions"] != len(row["tasks"]):
                        raise ValueError("mismatch between decisions and tasks")
                    reports.append(dict(cohort=folder, case=name, profile=case["profile"], seed=seed,
                                        trajectory=row["decisions"], **actor.counts))
            if index % 20 == 0:
                print(name, index, "/", len(cases), flush=True)
        study.archive.check_frozen(frozen)
    return reports


def run(archive_root, output, workers):
    if workers < 1:
        raise ValueError("positive worker count required")
    cases, records, hashes, contract = prepare(archive_root)
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", contract)
    print("Fixed comparison", digest(contract), flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, archive_root, cases[i::workers], records, hashes) for i in range(workers)]
        for future in as_completed(futures):
            results.extend(future.result())
    results.sort(key=lambda r: (r["cohort"], r["case"], r["seed"]))
    audit.parity_table(results, cases)
    if digest(results) != PRIOR_EPISODES or digest(prepare(archive_root)[3]) != digest(contract):
        raise ValueError("changed trajectory inventory or source")
    _publish(output / "episodes.json", results)
    _publish(output / "complete.json", dict(contract=digest(contract), episodes=digest(results)))
    print("Verified", len(results), "replays and", sum(r["decisions"] for r in results), "decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
