"""Queue redirect energy with two overlapping jobs at a shared MEC."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import torch

from experiments.analysis import evaluate_energy_guard as solo
from experiments.analysis.evaluate_energy_guard import MATCHED, MEMBERS, ONLINE, base, previous, prior
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.models.energy import cpu_energy_j

NAME = "overlap_guard"


def joint_j(standalone_j, *, mec, hz, cycles, backlog_s):
    """J for the new route plus one equivalent incumbent's MEC compute.

    A and B have min(A,B) cycles each at half clock when sharing. Remaining
    cycles use full clock. The forecast converts delay seconds to cycles.
    """
    if (type(mec) is not bool or not math.isfinite(backlog_s) or backlog_s < 0
            or not math.isfinite(cycles) or cycles < 0 or hz <= 0):
        raise ValueError("invalid estimated service or backlog")
    pending = hz * backlog_s
    incumbent = cpu_energy_j(pending, hz, MATCHED.kappa)
    overlap = min(cycles, pending) if mec else 0.
    credit = 2 * (cpu_energy_j(overlap, hz, MATCHED.kappa) - cpu_energy_j(overlap, hz / 2, MATCHED.kappa))
    return standalone_j + incumbent - credit


class OverlapGuard(solo.Guarded):
    @torch.inference_mode()
    def decision(self, raw, history, queue, now_s):
        if queue.user_id != raw.user_vehicle_id or history.issued_unfinished_count != len(queue.pending):
            raise ValueError("unmatched owner history")
        service, views = self.policy._prepare(raw, history, compare=True)
        chosen = service.select(*views, queue, now_s)
        estimates = {}

        def forecast(action):
            if action not in estimates:
                estimates[action] = queue._forecast_service(raw, now_s, service.service(action, queue.slot_s))
            return estimates[action]

        def energy(a):
            return joint_j(solo.projected_j(service, a), mec=a == 0,
                           hz=service.idle_view().mec.available_cpu_hz, cycles=raw.required_cpu_cycles,
                           backlog_s=forecast(0).cpu_delay_s)

        action, narrowed, blocked = solo.restrict(chosen, views, service.valid, len(queue.pending),
                                                  raw.deadline_slack_s, forecast, energy)
        self.changed += action != chosen
        self.filtered += blocked
        self.vetoes += blocked and action == chosen
        return action, narrowed


def prepare(root, remaining=False):
    plan, records, cases, hashes, archive = solo.prepare(root, remaining)
    plan.update(revision="single-model-overlap-energy-v1", parent_script=plan["script"], script=_sha(Path(__file__)),
                rule="timely zero-stall alternatives with estimated two-job J no higher than local_wait",
                backlog="cached and owner forecast, one equivalent job at MEC upload completion",
                sharing="two jobs at half clock for the overlapping cycles, exclusive thereafter")
    return plan, records, cases, hashes, archive


def worker(root, output, records, key, jobs):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen, _ = previous.models_for(root / base.PARENT_TRAIN, records)
        for i, (cohort, case, sha, old_sha) in enumerate(jobs, 1):
            pair, expected, episode, rate = previous.paired_input(root, cohort, case, sha, plan)
            old = prior.controls(root, cohort, case, old_sha)
            if (old["episode_id"] != episode or old["service_hz"] != rate
                    or old["scene"] != pair.base.fingerprint or old["tasks"] != digest(sorted(expected.items()))
                    or pair.base.mec.max_concurrent_tasks != 2):
                raise ValueError("exogenous case or hardware mismatch")
            rows, redirects, counts = {}, {}, {}
            for s in MEMBERS:
                actor = OverlapGuard(actors[ONLINE][s])
                rows[s] = previous.pilot.rollout(pair, actor, s, expected)
                redirects[s] = actor.changed
                counts[s] = dict(filtered=actor.filtered, vetoes=actor.vetoes)
                if actor.changed == 0:
                    prior.compare_anchor(rows[s], old["rows"][s][ONLINE])
            _publish(output / previous.relative_name(cohort, case),
                     dict(cohort=cohort, case=case, episode_id=episode, contract=key, original=old_sha,
                          service_hz=rate, tasks=old["tasks"], rows=rows, redirects=redirects, counts=counts))
            if i % 10 == 0:
                print(cohort, i, "/", len(jobs), flush=True)
        previous.STUDY.archive.check_frozen(frozen)
    return len(jobs)


def run(archive_root, output, workers, remaining):
    plan, records, cases, hashes, archive = prepare(archive_root, remaining)
    key = digest(plan)
    output.mkdir(parents=True, exist_ok=False)
    for folder in base.COHORTS:
        (output / folder).mkdir()
    _publish(output / "contract.json", plan)
    names = [previous.relative_name(c, case) for c, case in cases]
    jobs = [(c, r, hashes[n], archive[n]) for (c, r), n in zip(cases, names, strict=True)]
    print("Overlap guard", key, plan["new_rollouts"], flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, archive_root, output, records, key, jobs[i::workers])
                   for i in range(workers)]
        count = sum(f.result() for f in futures)
    if count != len(names) or digest(prepare(archive_root, remaining)[0]) != key:
        raise ValueError("missing cases or changed contract")
    _publish(output / "complete.json", dict(contract=key, sha256={n: _sha(output / n) for n in names}))
    print("Verified", count, "matched cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--remaining", action="store_true")
    run(**vars(parser.parse_args()))
