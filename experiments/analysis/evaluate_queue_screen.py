"""Prospective local queue eligibility screen on the original independent online agents."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import math
from pathlib import Path

import torch

from experiments.analysis import evaluate_common_replay as prior
from experiments.analysis import train_common_replay as base
from experiments.analysis.evaluate_common_replay import MEMBERS, ONLINE, previous
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.congestion import bounded_action

SCREEN = "local_queue_screen"


def screen(choice, views, valid, pending, slack_s, forecast):
    """Keep only timely options with zero predicted CPU stall during overlapping demand."""
    if pending < 2 or slack_s <= 0 or len(valid) < 2 or forecast(choice).cpu_delay_s <= 0:
        return choice, views
    allowed = set()
    for a in valid:
        if a != choice:
            wait = forecast(a)
            if wait.cpu_delay_s == 0 and wait.projected_s <= slack_s + 1e-12:
                allowed.add(a)
    if not allowed:
        return choice, views

    def restrict(pred):
        if pred is None:
            return None
        return replace(pred, scores=tuple(v if i in allowed else math.inf for i, v in enumerate(pred.scores)))

    narrowed = tuple(restrict(v) for v in views)
    return bounded_action(*narrowed), narrowed


class Screened:
    def __init__(self, policy):
        self.policy = policy
        self.encoder = policy.encoder
        self.changed = 0

    @torch.inference_mode()
    def decision(self, raw, history, queue, now_s):
        if queue.user_id != raw.user_vehicle_id or history.issued_unfinished_count != len(queue.pending):
            raise ValueError("unmatched owner history")
        service, views = self.policy._prepare(raw, history, compare=True)
        chosen = service.select(*views, queue, now_s)

        def forecast(action):
            return queue._forecast_service(raw, now_s, service.service(action, queue.slot_s))

        result = screen(chosen, views, service.valid, len(queue.pending), raw.deadline_slack_s, forecast)
        self.changed += result[0] != chosen
        return result


def prepare(root):
    parent, originals, runs, hashes, archive = base.prepare(root)
    cases = [(c, r) for c, r in runs if r["profile"] in previous.check.PROFILES]
    if len(cases) != 240:
        raise ValueError("expected three paired nominal and high-load cohorts")
    plan = dict(revision="local-queue-screen-pilot-v1", script=_sha(Path(__file__)),
                source=parent["source"], controls=digest(archive), training=base.JOURNAL,
                seeds=base.SEEDS, input_cases=digest(cases), profiles=previous.check.PROFILES,
                validation_cases=len(cases), new_rollouts=len(cases)*len(MEMBERS),
                rule="two or more outstanding owner jobs and positive chosen CPU stall, timely zero-stall subset",
                primary=parent["primary"], sensitivity=parent["sensitivity"], safeguards=parent["safeguards"],
                retention="no increase in total or 150 ms late counts, mean high-load MEC work and system J/timely",
                training_executed=False, main_training_started=False, test_split_accessed=False)
    return plan, list(originals.values()), cases, hashes, archive["sha256"]


def worker(root, output, records, key, jobs):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen, _ = previous.models_for(root / base.PARENT_TRAIN, records)
        for i, (cohort, case, sha, old_sha) in enumerate(jobs, 1):
            pair, expected, episode, rate = previous.paired_input(root, cohort, case, sha, plan)
            old = prior.controls(root, cohort, case, old_sha)
            if (old["episode_id"] != episode or old["service_hz"] != rate
                    or old["scene"] != pair.base.fingerprint or old["tasks"] != digest(sorted(expected.items()))):
                raise ValueError("changed exogenous inputs")
            rows, redirects = {}, {}
            for s in MEMBERS:
                actor = Screened(actors[ONLINE][s])
                rows[s] = previous.pilot.rollout(pair, actor, s, expected)
                redirects[s] = actor.changed
                if actor.changed == 0:
                    prior.compare_anchor(rows[s], old["rows"][s][ONLINE])
            _publish(output / previous.relative_name(cohort, case),
                     dict(cohort=cohort, case=case, episode_id=episode, contract=key, original=old_sha,
                          service_hz=rate, tasks=old["tasks"], rows=rows, redirects=redirects))
            if i % 20 == 0:
                print(cohort, i, "/", len(jobs), flush=True)
        previous.STUDY.archive.check_frozen(frozen)
    return len(jobs)


def run(archive_root, output, workers):
    plan, records, cases, hashes, archive = prepare(archive_root)
    key = digest(plan)
    output.mkdir(parents=True, exist_ok=False)
    for folder in base.COHORTS:
        (output / folder).mkdir()
    _publish(output / "contract.json", plan)
    names = [previous.relative_name(c, case) for c, case in cases]
    jobs = [(c, r, hashes[n], archive[n]) for (c, r), n in zip(cases, names, strict=True)]
    print("Queue screen", key, plan["new_rollouts"], flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, archive_root, output, records, key, jobs[i::workers])
                   for i in range(workers)]
        count = sum(f.result() for f in futures)
    if count != len(names) or digest(prepare(archive_root)[0]) != key:
        raise ValueError("missing cases or changed contract")
    _publish(output / "complete.json", dict(contract=key, sha256={n: _sha(output / n) for n in names}))
    print("Verified", count, "matched cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
