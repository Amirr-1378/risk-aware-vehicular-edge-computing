"""Paired, fresh validation for the local queue forecast. No training or test inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import torch

from experiments.analysis import evaluate_local_wait as prior
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_shared_arrival_mix import TRAIN_SHA
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.runtime_preflight import runtime_identity
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.agents.local_queue import LocalQueue, select_destination
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.models.randomness import RandomStreams
from risk_aware_v2x.scenarios.bursty_arrivals import PROFILES as ARRIVALS, paired_arrival_scenarios
from risk_aware_v2x.scenarios.generator import generate_scenario
from risk_aware_v2x.scenarios.v2v_blockage import PROFILES as BLOCKAGE, with_blockage

archive = prior.archive
BASE, SINGLE, TRIO = prior.BASE, prior.WAIT, prior.BOTH
VERSION = "local-wait-fresh-validation-v1"
MASTER = 20261218
PLAN = SVLoadEvaluation(revision=VERSION + "-grid", master_seed=MASTER)
SEEDS = ("11", "29", "47")
GRID = PLAN.profiles
SCREENS = BLOCKAGE + ARRIVALS
REFERENCES = tuple(archive.references(0))
GROUPS = {BASE: SEEDS, SINGLE: SEEDS, TRIO: ("-".join(SEEDS),),
          **{name: ("fixed",) for name in REFERENCES}}
METHODS = [(arm, team) for arm, members in GROUPS.items() for team in members]
POWERS_W = (0., .1, 1., 5.)
TIMING_CASES = 3
REPEATS = 5


def cases():
    cases = []
    for profile in GRID + SCREENS:
        rng = RandomStreams(MASTER)
        for i in range(40 if profile in GRID else 12):
            if profile in GRID:
                seeds, load = PLAN.case_seeds(i)
                keys = dict(scene=seeds.scenario_seed, channel=seeds.channel_seed,
                            policy=seeds.policy_seed, extra=load)
            else:
                family = "blockage" if profile in BLOCKAGE else "arrivals"
                keys = {k: rng.stream(f"{VERSION}:{family}:{i}:{k}").getrandbits(63)
                        for k in ("scene", "channel", "policy", "extra")}
            cases.append(dict(profile=profile, index=i, episode_id=f"{VERSION}:{profile}:{i}", seeds=keys))
    return cases


def check_seeds(rows):
    """Reuse streams only across matched profiles in the same family and index."""
    from experiments import run_bursty_arrival_pilot as burst, run_v2v_blockage_pilot as blocked

    used = set(map(int, SEEDS))
    for split, count in zip(("train", "validation"), PLAN.base.split_counts[:2], strict=True):
        for i in range(count):
            e = PLAN.base.episode_seeds(split, i)
            used.update([e.scenario_seed, e.channel_seed, e.policy_seed])
    for s in SVLoadEvaluation().manifest()["validation_seeds"]:
        used.update(v for k, v in s.items() if k.endswith("seed"))
    for i in range(12):
        used.update(blocked._case_seeds(i).values())
        used.update(RandomStreams(burst.MASTER_SEED).stream(f"{burst.REVISION}:{i}:{k}").getrandbits(63)
                    for k in ("scene", "channel", "policy", "arrival_timing"))
    seen = {}
    for c in rows:
        p = c["profile"]
        family = GRID if p in GRID else BLOCKAGE if p in BLOCKAGE else ARRIVALS
        key = (family, c["index"])
        values = set(c["seeds"].values())
        if key in seen:
            if c["seeds"] != seen[key]:
                raise ValueError("unpaired profile streams")
        elif len(values) != 4 or values & used:
            raise ValueError("development stream collision")
        else:
            used.update(values)
            seen[key] = c["seeds"]
    if len(seen) != 64 or len(rows) != 448 or len({archive.filename(c) for c in rows}) != 448:
        raise ValueError("incomplete case grid")


def make_pair(c):
    p, s = c["profile"], c["seeds"]
    if p in GRID:
        scene, seeds, load = PLAN.case(p, c["index"])
        if (seeds.scenario_seed, seeds.channel_seed, seeds.policy_seed, load) != (
                s["scene"], s["channel"], s["policy"], s["extra"]):
            raise ValueError("grid input changed")
    elif p in BLOCKAGE:
        base = generate_scenario(PLAN.base.profile("nominal"), seed=s["scene"])
        scene = with_blockage(base, p, seed=s["extra"])
    else:
        pair = paired_arrival_scenarios(PLAN.base.profile("nominal"), scene_seed=s["scene"], timing_seed=s["extra"])
        scene = pair[ARRIVALS.index(p)]
    return archive.PairedCase(scene, s["channel"])


def prepare(root):
    journal = _read(root / archive.PARENT_TRAIN / "training.json")
    if digest(journal) != TRAIN_SHA:
        raise ValueError("frozen checkpoint inventory changed")
    records = [r for r in journal["records"] if r["arm"] == archive.CONTROL]
    if sorted(str(r["seed"]) for r in records) != list(SEEDS):
        raise ValueError("need every original seed")
    rows = cases()
    check_seeds(rows)
    contract = dict(revision=VERSION, source=source_provenance()["source_sha256"], script=_sha(Path(__file__)),
        dependencies={Path(m.__file__).name: _sha(Path(m.__file__)) for m in (prior, prior.audit, archive)},
        runtime=runtime_identity(), master=MASTER, cases_sha256=digest(rows), profiles=GRID + SCREENS,
        groups=GROUPS, rollouts=len(rows)*len(METHODS), checkpoint_records=digest(records),
        training_inventory=TRAIN_SHA, scenario_protocol=PLAN.base.fingerprint,
        primary="nominal mean episode cost, unchanged v2", tail="upper CVaR 0.90 by member then mean",
        comparison="all members and all fixed policies on every case, no selection",
        checks=["cost and CVaR vs five policies by profile", "matched system J/timely vs five by profile",
                "MEC work vs Greedy by profile", "timeliness vs Greedy in nominal and high_load",
                "total and 150 ms late counts per run vs original on grid and screens"],
        sensitivity=dict(timing="old nominal and high_load, first three indices, each seed's local_wait path",
                         repeats=REPEATS, powers_w=POWERS_W, latency="median and p95 additive, fixed trajectories",
                         energy="mean decision wall seconds times assumed incremental watts per dispatch"),
        training_executed=False, test_split_accessed=False)
    return rows, records, contract


def models_for(records, root):
    actors, frozen = archive.load_agents(root, records, PLAN)
    return prior.audit.actors_for(actors, SEEDS), frozen


def choose(models, members, raw, history, queue, now, forecast, cache=None):
    """Member predictions can be reused only within a case on identical inputs."""
    views = []
    for seed in members:
        if cache is None:
            view = models[seed].views(raw, history)
        else:
            key = (seed, raw, history)
            if key not in cache:
                cache[key] = models[seed].views(raw, history)
            view = cache[key]
        views.append(view)
    return select_destination(raw, views, queue, now, forecast=forecast)


def rollout(pair, models, arm, team, fixed, cache=None, observe=None):
    env = pair.environment()
    dt = env.config.slot_duration_s
    members = team.split("-")
    learned = arm not in REFERENCES
    if learned:
        driver = OwnIssuedDecisionAdapter(env, models[members[0]].encoder)
        queues = {u.vehicle_id: LocalQueue(u.vehicle_id, dt) for u in pair.base.users}
    else:
        driver = env
    driver.reset(seed=pair.seed)
    dispatched = {}
    while not env.terminated:
        now = env.current_time_s
        batch = driver.raw_observations if learned else env.observations
        actions = {}
        for uid, raw in batch.items():
            if learned:
                history, queue = driver.own_summary(uid), queues[uid]
                if history.issued_unfinished_count != len(queue.pending):
                    raise ValueError("owner records diverged")
                if observe is not None:
                    observe(raw, history, queue, now)
                action = choose(models, members, raw, history, queue, now, arm != BASE, cache)
            else:
                action = fixed[arm].act(raw)
            if raw.task_id in dispatched:
                raise ValueError("repeat dispatch")
            dispatched[raw.task_id] = (env.slot, action)
            actions[uid] = action
        driver.step(actions)
        if learned:
            for uid, action in actions.items():
                queues[uid].sent(batch[uid], action, now)
            for uid, queue in queues.items():
                queue.received(env.own_result_receipts(uid))
    if learned:
        driver.episode_boundary_metadata()
        if any(q.pending for q in queues.values()):
            raise ValueError("unclosed owner ledger")
    if dispatched.keys() != env.tasks.keys():
        raise ValueError("missing decisions")
    # Terminal fields below never enter any decision.
    tasks = [dict(id=t.task_id, deadline=t.deadline_s, budget=t.energy_budget_j,
                  margin=t.absolute_deadline_s(dt)-t.completion_time_s, late=t.deadline_missed,
                  wait=env.ledgers[t.task_id].latency.queue_wait_s, fallback=t.fallback_used)
             for t in env.tasks.values()]
    return dict(metrics=terminal_metrics(env), activity=asdict(env.infrastructure_activity()),
                decisions=digest(sorted(dispatched.items())), tasks=tasks)

def check_outcome(row, expected):
    tasks, metrics = row["tasks"], row["metrics"]
    if (len(tasks) != len(expected) or {t["id"]: (t["deadline"], t["budget"]) for t in tasks} != expected
            or any(t["late"] != (t["margin"] < 0.) for t in tasks)
            or sum(t["late"] for t in tasks) != metrics["deadline_misses"]
            or metrics["arrived_tasks"] != len(tasks) or metrics["completed_tasks"] != len(tasks)):
        raise ValueError("unmatched tasks, deadline labels or incomplete drain")


def evaluate(c, models):
    pair = make_pair(c)
    fixed = archive.references(c["seeds"]["policy"])
    expected = {t.task_id: (t.deadline_s, t.energy_budget_j) for t in pair.base.tasks}
    cache, results = {}, {}
    for arm, team in METHODS:
        result = rollout(pair, models, arm, team, fixed, cache)
        check_outcome(result, expected)
        results.setdefault(team, {})[arm] = result
    mec = pair.base.mec
    return dict(**c, rows=results, scene=pair.base.fingerprint, gain=digest(pair.gains and sorted(pair.gains.items())),
                task_digest=digest(sorted(expected.items())), service_hz=mec.cpu_capacity_hz-mec.background_cpu_load_hz)


def worker(rows, root, records, output, key):
    with deterministic_cpu(), torch.inference_mode():
        models, frozen = models_for(records, root)
        for i, c in enumerate(rows, 1):
            _publish(output / "cases" / archive.filename(c), dict(contract=key, **evaluate(c, models)))
            if i % 20 == 0:
                print(archive.filename(c), i, "/", len(rows), flush=True)
        archive.check_frozen(frozen)


def run(archive_root, output, workers):
    if workers < 1:
        raise ValueError("at least one worker required")
    rows, records, contract = prepare(archive_root)
    key = digest(contract)
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    _publish(output / "contract.json", contract)
    print("Fixed protocol", key, contract["rollouts"], flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, rows[i::workers], archive_root, records, output, key) for i in range(workers)]
        for future in as_completed(jobs):
            future.result()
    if digest(prepare(archive_root)[2]) != key:
        raise RuntimeError("evaluation source or contract changed")
    hashes = {archive.filename(c): _sha(output / "cases" / archive.filename(c)) for c in rows}
    _publish(output / "complete.json", dict(contract=key, sha256=hashes))
    print("Completed", len(hashes), "cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
