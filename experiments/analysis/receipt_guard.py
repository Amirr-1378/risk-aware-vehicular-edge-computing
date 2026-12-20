"""Evaluate the receipt-time ceiling on the fixed development queue and energy study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from experiments.analysis import overlap_guard as parent
from experiments.analysis.overlap_guard import MEMBERS, ONLINE, base, previous, prior, solo
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest

NAME = "receipt_guard"
ARCHIVES = {
    False: ("overlap-guard-high-v1-20261220", "1918c35846cca83aa1f0150d743b3af1e8a4c96a9b97d852f75bddf484eda583"),
    True: ("overlap-guard-remaining-v1-20261220", "c0ed6cce9fdfc6e3c02a002ce45eb21dde63207ecc0cb2021a3ab1a39e9ff797"),
}


def restrict(choice, views, valid, pending, slack_s, forecast, energy):
    """Apply the smaller of the remaining deadline and original projected receipt, in s."""
    if pending < 2 or slack_s <= 0 or len(valid) < 2:
        return choice, views, False
    horizon_s = min(slack_s, forecast(choice).projected_s)
    return solo.restrict(choice, views, valid, pending, horizon_s, forecast, energy)


class ReceiptGuard(solo.Guarded):
    """One local actor. Only the time ceiling differs from OverlapGuard."""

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
            return parent.joint_j(solo.projected_j(service, a), mec=a == 0,
                                  hz=service.idle_view().mec.available_cpu_hz, cycles=raw.required_cpu_cycles,
                                  backlog_s=forecast(0).cpu_delay_s)

        action, narrowed, blocked = restrict(chosen, views, service.valid, len(queue.pending),
                                              raw.deadline_slack_s, forecast, energy)
        if action != chosen:
            if (forecast(action).cpu_delay_s != 0 or energy(action) > energy(chosen)
                    or forecast(action).projected_s > min(raw.deadline_slack_s, forecast(chosen).projected_s) + 1e-12):
                raise ValueError("invalid receipt redirect")
            self.changed += 1
        self.filtered += blocked
        self.vetoes += blocked and action == chosen
        return action, narrowed


def prepare(root, remaining=False):
    plan, records, cases, hashes, archive = parent.prepare(root, remaining)
    folder, expected = ARCHIVES[remaining]
    manifest = _read(root / folder / "complete.json")
    names = {previous.relative_name(c, case) for c, case in cases}
    if (digest(manifest) != expected or manifest["contract"] != digest(plan)
            or digest(_read(root / folder / "contract.json")) != manifest["contract"]
            or set(manifest["sha256"]) != names):
        raise ValueError("sharing study identity mismatch")
    plan.update(revision="single-model-receipt-ceiling-v1", overlap_script=plan["script"],
                script=_sha(Path(__file__)), previous_manifest=expected,
                rule="sharing-aware redirect must also project receipt no later than original, tolerance 1e-12 s",
                preservation="keep previous reference wins and do not increase total or short misses vs sharing",
                reuse="optional only outside high load when prior redirects are zero and trajectory equals online")
    plan["validation_rollouts"] = plan.pop("new_rollouts")
    return plan, records, cases, hashes, archive


def reusable(remaining, prior_redirects, prior_row, control_row):
    """A subset of an empty eligible set stays empty. No redirect implies the same trace by induction."""
    if type(prior_redirects) is not int or prior_redirects < 0:
        raise ValueError("invalid archived redirect count")
    if prior_redirects == 0 and prior_row != control_row:
        raise ValueError("zero-redirect trace differs from control")
    return remaining and prior_redirects == 0


def worker(root, output, records, key, jobs, remaining):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen, _ = previous.models_for(root / base.PARENT_TRAIN, records)
        executed = 0
        for i, (cohort, case, sha, old_sha, parent_sha) in enumerate(jobs, 1):
            name = previous.relative_name(cohort, case)
            path = root / ARCHIVES[remaining][0] / name
            if _sha(path) != parent_sha:
                raise ValueError("changed sharing trajectory")
            shared = _read(path)
            old = prior.controls(root, cohort, case, old_sha)
            if (shared["original"] != old_sha or set(shared["rows"]) != set(MEMBERS)
                    or any(shared[k] != old[k] for k in ("case", "cohort", "tasks", "episode_id", "service_hz"))):
                raise ValueError("unmatched comparison")
            pair = None
            rows, redirects, reused = {}, {}, []
            for s in MEMBERS:
                original = old["rows"][s][ONLINE]
                if reusable(remaining, shared["redirects"][s], shared["rows"][s], original):
                    rows[s], redirects[s] = original, 0
                    reused.append(s)
                    continue
                if pair is None:
                    pair, expected, episode, rate = previous.paired_input(root, cohort, case, sha, plan)
                    if (old["episode_id"] != episode or old["service_hz"] != rate
                            or old["scene"] != pair.base.fingerprint or old["tasks"] != digest(sorted(expected.items()))
                            or pair.base.mec.max_concurrent_tasks != 2):
                        raise ValueError("exogenous case or hardware mismatch")
                actor = ReceiptGuard(actors[ONLINE][s])
                rows[s] = previous.pilot.rollout(pair, actor, s, expected)
                redirects[s] = actor.changed
                executed += 1
                if actor.changed == 0:
                    prior.compare_anchor(rows[s], original)
                if shared["redirects"][s] == 0 and actor.changed:
                    raise ValueError("narrowing introduced a redirect on an unchanged trace")
            _publish(output / name, dict(cohort=cohort, case=case, episode_id=old["episode_id"], contract=key,
                     original=old_sha, sharing=parent_sha, service_hz=old["service_hz"], tasks=old["tasks"],
                     rows=rows, redirects=redirects, reused=reused))
            if i % 20 == 0:
                print(cohort, i, "/", len(jobs), flush=True)
        previous.STUDY.archive.check_frozen(frozen)
    return executed


def run(archive_root, output, workers, remaining):
    plan, records, cases, hashes, archive = prepare(archive_root, remaining)
    key = digest(plan)
    parent_files = _read(archive_root / ARCHIVES[remaining][0] / "complete.json")["sha256"]
    output.mkdir(parents=True, exist_ok=False)
    for folder in base.COHORTS:
        (output / folder).mkdir()
    _publish(output / "contract.json", plan)
    names = [previous.relative_name(c, case) for c, case in cases]
    jobs = [(c, r, hashes[n], archive[n], parent_files[n]) for (c, r), n in zip(cases, names, strict=True)]
    print("Receipt guard", key, len(cases), "cases", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, archive_root, output, records, key, jobs[i::workers], remaining)
                   for i in range(workers)]
        executed = sum(f.result() for f in futures)
    if digest(prepare(archive_root, remaining)[0]) != key:
        raise ValueError("changed contract")
    reused = sum(len(_read(output / n)["reused"]) for n in names)
    if reused + executed != plan["validation_rollouts"] or (not remaining and reused):
        raise ValueError("incomplete evaluation")
    _publish(output / "complete.json", dict(contract=key, executed=executed, reused=reused,
                                            sha256={n: _sha(output / n) for n in names}))
    print("Verified", len(names), "cases", executed, "executed", reused, "identical", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--remaining", action="store_true")
    run(**vars(parser.parse_args()))
