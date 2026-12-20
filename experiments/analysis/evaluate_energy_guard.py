"""One local, single-network change. Bound predicted system joules on queue redirects."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math

import torch

from experiments.analysis import evaluate_queue_screen as queue_study
from experiments.analysis.evaluate_queue_screen import MEMBERS, ONLINE, base, previous, prior
from experiments.analysis.replay_mec_energy import MATCHED
from experiments.learning_runtime import deterministic_cpu
from experiments.run_sv_load_evaluation import _publish, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.models.energy import cpu_energy_j, radio_energy_j

GUARDED = "energy_guard"
# Fixed, public hardware assumptions of the development scenarios, in watts.
USER_MAX_W, USER_RX_W, SV_TX_W, SV_RX_W, MEC_TX_W = 1., .5, 1., .5, 10.


def direct_j(*, mec, tx_fraction, up_s, down_s, cycles, cpu_hz):
    """Standalone active energy in J for one attempt, using continuous packet times."""
    if type(mec) is not bool or not 0 <= tx_fraction <= 1:
        raise ValueError("invalid route or user TX fraction")
    rx_w = MATCHED.rx_power_w if mec else SV_RX_W
    tx_w = MEC_TX_W / MATCHED.pa_efficiency if mec else SV_TX_W
    return math.fsum((radio_energy_j(USER_MAX_W * tx_fraction + rx_w, up_s),
                      radio_energy_j(tx_w + USER_RX_W, down_s),
                      cpu_energy_j(cycles, cpu_hz, MATCHED.kappa)))


def projected_j(service, action):
    """No hidden scheduler state. Estimate exclusive service on each cached route."""
    raw = service.raw
    if type(action) is not int or action not in service.valid:
        raise ValueError("unavailable destination")
    _, up, _, down, _, _ = service.continuous[action]
    hz = (raw.servers[action-1].record.available_cpu_hz if action else
          service.idle_view().mec.available_cpu_hz)
    if hz <= 0 or not math.isfinite(up + down):
        return math.inf
    return direct_j(mec=action == 0, tx_fraction=raw.tx_power_fraction, up_s=up, down_s=down,
                    cycles=raw.required_cpu_cycles, cpu_hz=hz)


def restrict(choice, views, valid, pending, slack_s, forecast, energy):
    """Intersect the prior queue screen with an energy ceiling, without ranking by joules."""
    if pending < 2 or slack_s <= 0 or len(valid) < 2 or forecast(choice).cpu_delay_s <= 0:
        return choice, views, False
    limit = energy(choice)
    allowed = [choice]
    blocked = False
    for a in valid:
        if a == choice:
            continue
        est = forecast(a)
        if est.cpu_delay_s == 0 and est.projected_s <= slack_s + 1e-12:
            joules = energy(a)
            if math.isfinite(joules) and joules <= limit:
                allowed.append(a)
            else:
                blocked = True
    result, narrowed = queue_study.screen(choice, views, allowed, pending, slack_s, forecast)
    return result, narrowed, blocked


class Guarded:
    """One prepared actor. Counters are diagnostic and never enter a decision."""

    def __init__(self, policy):
        self.policy = policy
        self.encoder = policy.encoder
        self.changed = self.filtered = self.vetoes = 0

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

        action, narrowed, blocked = restrict(chosen, views, service.valid, len(queue.pending),
                                              raw.deadline_slack_s, forecast,
                                              lambda a: projected_j(service, a))
        self.changed += action != chosen
        self.filtered += blocked
        self.vetoes += blocked and action == chosen
        return action, narrowed

    def act(self, raw, history, queue, now_s):
        return self.decision(raw, history, queue, now_s)[0]


def prepare(root, remaining=False):
    parent, originals, runs, hashes, archive = base.prepare(root)
    cases = [(c, r) for c, r in runs if (r["profile"] != "high_load") == remaining]
    if len(cases) != (856 if remaining else 120):
        raise ValueError("unexpected study population")
    plan = dict(revision="single-model-energy-guard-v1", script=_sha(Path(__file__)),
                queue=_sha(Path(queue_study.__file__)), source=parent["source"], controls=digest(archive),
                training=base.JOURNAL, seeds=base.SEEDS, input_cases=digest(cases),
                stage="remaining" if remaining else "high_load",
                validation_cases=len(cases), new_rollouts=len(cases)*len(MEMBERS),
                rule="timely zero-stall alternatives with standalone system J no higher than local_wait",
                primary=parent["primary"], sensitivity=parent["sensitivity"], safeguards=parent["safeguards"],
                retention="no increase in total or 150 ms late counts, mean high-load MEC work and system J/timely",
                high_load="lower cost and CVaR than online, energy advantage over Greedy in each cohort",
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
                raise ValueError("exogenous case mismatch")
            rows, redirects, counts = {}, {}, {}
            for s in MEMBERS:
                actor = Guarded(actors[ONLINE][s])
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
    print("Energy guard", key, plan["new_rollouts"], flush=True)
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
