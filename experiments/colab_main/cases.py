"""Paired prospective cases, with independent queues and one commit per complete case."""

import sys

import torch

from experiments.colab_main import protocol as p
from experiments.colab_main.training import publish, read
from experiments.deadline_energy_metrics import episode_deadline_energy
from experiments.run_learning_audit import model_fingerprint
from experiments.sv_load_protocol import BASE_PROFILES, digest
from risk_aware_v2x.scenarios.bursty_arrivals import paired_arrival_scenarios
from risk_aware_v2x.scenarios.generator import generate_scenario
from risk_aware_v2x.scenarios.server_load import with_server_load
from risk_aware_v2x.scenarios.v2v_blockage import with_blockage


def inputs(plan):
    for family, profiles in plan["families"].items():
        for profile in profiles:
            for index in range(plan["cases_per_profile"]):
                yield dict(family=family, profile=profile, index=index,
                           episode_id=f"{family}:{profile}:{index}", seeds=p.streams(family, index))


def make_pair(case, specs):
    name, keys = case["profile"], case["seeds"]
    if name in p.evaluation.ARRIVALS:
        scenes = paired_arrival_scenarios(specs["nominal"], scene_seed=keys["scene"], timing_seed=keys["extra"])
        scene = scenes[p.evaluation.ARRIVALS.index(name)]
    else:
        scene = generate_scenario(specs[name if name in BASE_PROFILES else "nominal"], seed=keys["scene"])
        if name in p.evaluation.BLOCKAGE:
            scene = with_blockage(scene, name, seed=keys["extra"])
        elif name not in BASE_PROFILES:
            scene = with_server_load(scene, name, seed=keys["extra"], design=p.SVLoadEvaluation().load_design)
    return p.evaluation.archive.PairedCase(scene, keys["channel"])


def evidence(pair):
    mec = pair.base.mec
    return dict(scene=pair.base.fingerprint, gain=digest(pair.gains and sorted(pair.gains.items())),
                service_hz=mec.cpu_capacity_hz - mec.background_cpu_load_hz,
                arrivals=[[t.task_id, t.arrival_slot, t.deadline_s, t.energy_budget_j] for t in pair.base.tasks])


def check(row, case, session, models):
    if (row["session"] != session or row["models"] != models or any(row[k] != v for k, v in case.items())
            or set(row["rows"]) != {*models, "fixed"}):
        raise ValueError("unmatched evaluation inputs")
    expected = {uid: (deadline, budget) for uid, _, deadline, budget in row["arrivals"]}
    if len(expected) != len(row["arrivals"]):
        raise ValueError("duplicate task ID")
    for seed, outcomes in row["rows"].items():
        fixed = seed == "fixed"
        if set(outcomes) != (set(p.REFERENCES) if fixed else {p.CANDIDATE, p.CONTROL}):
            raise ValueError("missing or unexpected method")
        for result in outcomes.values():
            p.evaluation.check_outcome(result, expected)
            episode_deadline_energy(result["metrics"])
            if not fixed and set(map(int, result["actions"])) != set(expected):
                raise ValueError("missing model decisions")


def committed(root, plan, session, models, *, verify_inputs=False):
    specs = p.design()[0] if verify_inputs else None
    cases = list(inputs(plan))
    for index, file in enumerate(sorted((root / "cases").glob("case-*.json"))):
        if index >= len(cases) or file.name != f"case-{index:04d}.json":
            raise ValueError("case journal contains gaps or unplanned cases")
        row = read(file)
        check(row, cases[index], session, models)
        if verify_inputs:
            for k, v in evidence(make_pair(cases[index], specs)).items():
                if row[k] != v:
                    raise ValueError("changed scene, task arrivals or channel gain")
        yield row


def paired_rollouts(pair, case, actors):
    expected = {t.task_id: (t.deadline_s, t.energy_budget_j) for t in pair.base.tasks}
    fixed = p.evaluation.archive.references(case["seeds"]["policy"])
    rows = {seed: {name: p.audit.rollout(pair, actor, seed, expected) for name, actor in policies.items()}
            for seed, policies in actors.items()}
    rows["fixed"] = {name: p.evaluation.rollout(pair, {}, name, "fixed", fixed) for name in p.REFERENCES}
    return rows


def evaluate(root, session, plan, agents, models, target):
    cases = list(inputs(plan))
    if type(target) is not int or not 1 <= target <= len(cases):
        raise ValueError("invalid case boundary")
    start = sum(1 for _ in committed(root, plan, session, models))
    specs = p.design()[0]
    actors = {s: {p.CANDIDATE: p.actor(a), p.CONTROL: p.actor(a, guarded=False)} for s, a in agents.items()}
    with torch.inference_mode():
        for i in range(start, target):
            case = cases[i]
            pair = make_pair(case, specs)
            row = dict(**case, **evidence(pair), session=session, models=models,
                       rows=paired_rollouts(pair, case, actors))
            check(row, case, session, models)
            publish(root / "cases" / f"case-{i:04d}.json", row)
            if (i + 1) % 10 == 0:
                print(f"Saved {i + 1} paired cases", file=sys.stderr, flush=True)
    if {s: model_fingerprint(a) for s, a in agents.items()} != {s: v["model_sha256"] for s, v in models.items()}:
        raise ValueError("model changed during inference")
    return max(start, target)
