"""Run the unchanged queue screen on the complementary 736 archived development cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.analysis import evaluate_queue_screen as pilot
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import digest


def prepare(root):
    parent, originals, runs, hashes, archive = pilot.base.prepare(root)
    cases = [(c, r) for c, r in runs if r["profile"] not in pilot.previous.check.PROFILES]
    if len(cases) != 736 or len(runs) != 976:
        raise ValueError("unexpected validation grid")
    plan = dict(revision="local-queue-screen-remaining-v1", script=_sha(Path(__file__)),
                worker=_sha(Path(pilot.__file__)), source=parent["source"], controls=digest(archive),
                training=pilot.base.JOURNAL, seeds=pilot.base.SEEDS, input_cases=digest(cases),
                validation_cases=len(cases), new_rollouts=len(cases)*len(pilot.MEMBERS),
                safeguards=parent["safeguards"], decision="report every profile and check all safeguards jointly",
                training_executed=False, main_training_started=False, test_split_accessed=False)
    return plan, list(originals.values()), cases, hashes, archive["sha256"]


def run(archive_root, output, workers):
    plan, records, cases, hashes, archive = prepare(archive_root)
    key = digest(plan)
    output.mkdir(parents=True, exist_ok=False)
    for folder in {c for c, _ in cases}:
        (output / folder).mkdir()
    _publish(output / "contract.json", plan)
    names = [pilot.previous.relative_name(c, case) for c, case in cases]
    jobs = [(c, r, hashes[n], archive[n]) for (c, r), n in zip(cases, names, strict=True)]
    print("Queue screen remaining", key, plan["new_rollouts"], flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(pilot.worker, archive_root, output, records, key, jobs[i::workers])
                   for i in range(workers)]
        count = sum(f.result() for f in futures)
    if count != len(names) or digest(prepare(archive_root)[0]) != key:
        raise ValueError("missing cases or changed contract")
    _publish(output / "complete.json", dict(contract=key, sha256={n: _sha(output / n) for n in names}))
    print("Verified", count, "additional matched cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    run(**vars(parser.parse_args()))
