"""Replay both development cohorts and require exact local_wait parity on CPU."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from experiments import run_bursty_arrival_pilot, run_v2v_blockage_pilot
from experiments.analysis import benchmark_local_wait as clock, evaluate_fresh_wait as study
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.fast_local_wait import FastLocalWaitPolicy

FRESH = "fresh-wait-v1-20261218"
INPUTS = {clock.PARENT: clock.MANIFEST,
          FRESH: "f1490b1b0b2769a1bb2dc116e25fa18211895ef8228e6ffbab13ac4fd867fb04"}
PRIOR_SOURCE = "7fdb85d3c47cf38d7cf8824f51ebdd4d6193abaea01d8a816465a80e19d64a17"


def prepare(root):
    cases, records, current = study.prepare(root)
    hashes = {}
    for folder, fingerprint in INPUTS.items():
        path = root / folder
        identity = _read(path / "contract.json")
        manifest = _read(path / "complete.json")
        if (digest(manifest) != fingerprint or manifest["contract"] != digest(identity)
                or identity["source"] != PRIOR_SOURCE or identity["runtime"] != current["runtime"]
                or set(manifest["sha256"]) != {study.archive.filename(c) for c in cases}):
            raise ValueError(f"unmatched original evidence in {folder}")
        if folder == FRESH and digest({**current, "source": PRIOR_SOURCE}) != digest(identity):
            raise ValueError("fresh study design or checkpoints changed")
        hashes[folder] = manifest["sha256"]
    contract = dict(revision="fast-local-wait-parity-v1", original_manifests=INPUTS,
                    study=current, script=_sha(Path(__file__)), calibration_script=_sha(Path(clock.__file__)),
                    arm=study.SINGLE, seeds=study.SEEDS, rollouts=len(cases)*len(INPUTS)*len(study.SEEDS),
                    required="exact valid atoms and scores, view presence, dispatch slots, actions and outcomes",
                    training_executed=False, test_split_accessed=False)
    return cases, records, hashes, contract


def check_views(before, after, mask):
    """Compare every eligible quantile and the entire score vector without tolerance."""
    if len(before) != 2 or len(after) != 2:
        raise ValueError("expected actual and optional anchor")
    for a, b in zip(before, after, strict=True):
        if a is None and b is None:
            continue
        if a is None or b is None or a.scores != b.scores:
            raise ValueError("risk scores or congestion view changed")
        if (a.atoms.dtype != b.atoms.dtype or a.atoms.shape != b.atoms.shape
                or any(not torch.equal(a.atoms[i], b.atoms[i]) for i, ok in enumerate(mask) if ok)):
            raise ValueError("valid quantiles changed")


class CheckedActor:
    """Verify inputs and predictions before feeding only fast scores into the simulator."""

    def __init__(self, source):
        self.original = source
        self.fast = FastLocalWaitPolicy(source)
        self.encoder = self.fast.encoder
        self.counts = Counter()

    def views(self, raw, history):
        before = self.original.views(raw, history)
        after = self.fast.views(raw, history)
        check_views(before, after, raw.action_mask)
        n = sum(raw.action_mask)
        views = 1 + int(before[1] is not None)
        self.counts.update(decisions=1, anchors=views-1, valid_scores=n*views,
                           quantiles=n*views*before[0].atoms.shape[1],
                           skipped_sv_rows=(len(raw.action_mask)-n)*views,
                           total_sv_rows=(len(raw.action_mask)-1)*views)
        return after


def check_result(row, original, folder):
    if folder == FRESH:
        if row != original:
            raise ValueError("changed fresh dispatch digest or task outcomes")
        return
    if folder != clock.PARENT:
        raise ValueError("unknown cohort")
    tasks = original["tasks"]
    expected = sorted((int(i), (t["slot"], t["action"])) for i, t in tasks.items())
    if (row["decisions"] != digest(expected) or row["metrics"] != original["metrics"]
            or row["activity"] != original["activity"] or len(row["tasks"]) != len(tasks)
            or any(t[k] != tasks[str(t["id"])][k] for t in row["tasks"]
                   for k in ("deadline", "late", "fallback", "wait"))):
        raise ValueError("changed prior trajectory, metrics or meter")


def make_pair(folder, case, plan):
    if folder == FRESH:
        return study.make_pair(case)
    p, i = case["profile"], case["index"]
    if p in plan.profiles:
        scene, seeds, _ = plan.case(p, i)
        return study.archive.PairedCase(scene, seeds.channel_seed)
    module = run_v2v_blockage_pilot if p in study.BLOCKAGE else run_bursty_arrival_pilot
    scene, _, meta = module._case_inputs((p, i), plan)
    return study.archive.PairedCase(scene, meta["seeds"]["channel"])


def worker(root, cases, records, hashes):
    plan = SVLoadEvaluation()
    reports = []
    with deterministic_cpu(), torch.inference_mode():
        original, frozen = study.models_for(records, root)
        actors = {s: CheckedActor(original[s]) for s in study.SEEDS}
        for index, case in enumerate(cases, 1):
            name = study.archive.filename(case)
            for folder in INPUTS:
                path = root / folder / "cases" / name
                if _sha(path) != hashes[folder][name]:
                    raise ValueError(f"modified evidence in {path}")
                control = _read(path)
                pair = make_pair(folder, case, plan)
                for seed, actor in actors.items():
                    actor.counts.clear()
                    row = study.rollout(pair, actors, study.SINGLE, seed, {})
                    check_result(row, control["rows"][seed][study.SINGLE], folder)
                    if actor.counts["decisions"] != len(row["tasks"]):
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
    expected = {(folder, study.archive.filename(c), s) for folder in INPUTS for c in cases for s in study.SEEDS}
    results.sort(key=lambda r: (r["cohort"], r["case"], r["seed"]))
    if (len(results) != contract["rollouts"] or {(r["cohort"], r["case"], r["seed"]) for r in results} != expected
            or digest(prepare(archive_root)[3]) != digest(contract)):
        raise ValueError("source changed or incomplete comparison")
    _publish(output / "episodes.json", results)
    _publish(output / "complete.json", dict(contract=digest(contract), episodes=digest(results)))
    print("Verified", len(results), "replays and", sum(r["decisions"] for r in results), "decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
