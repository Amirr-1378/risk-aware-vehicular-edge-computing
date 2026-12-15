"""Screen frozen policies under synchronized arrivals and a task-matched control."""

from collections import Counter

from risk_aware_v2x.models.randomness import RandomStreams
from risk_aware_v2x.scenarios.bursty_arrivals import (
    BUSY_RATE_HZ, BUSY_SLOTS, CYCLE_SLOTS, PROFILES, QUIET_RATE_HZ, paired_arrival_scenarios,
)

from .run_v2v_blockage_pilot import CASES_PER_PROFILE, _parse_args, _run_models, _run_paired_pilot
from .sv_load_protocol import SVLoadEvaluation, digest


REVISION = "bursty-arrivals-development-v1"
MASTER_SEED = 20261215


def _case_inputs(identity, plan):
    profile, index = identity
    streams = RandomStreams(MASTER_SEED)
    seeds = {role: streams.stream(f"{REVISION}:{index}:{role}").getrandbits(63)
             for role in ("scene", "channel", "policy", "arrival_timing")}
    *scenes, phase = paired_arrival_scenarios(plan.base.profile("nominal"),
                scene_seed=seeds["scene"], timing_seed=seeds["arrival_timing"])
    scene = scenes[PROFILES.index(profile)]
    task_attributes = sorted((t.task_id, t.owner_vehicle_id, t.input_size_bits,
                              t.output_size_bits, t.required_cpu_cycles, t.deadline_s, t.energy_budget_j)
                             for t in scene.tasks)
    arrivals = Counter(task.arrival_slot for task in scene.tasks)
    return scene, scene, {
        "profile": profile, "index": index, "episode_id": f"{profile}:validation:{index}",
        "scene_fingerprint": scene.fingerprint, "seeds": seeds, "phase_slot": phase,
        "task_attributes_sha256": digest(task_attributes),
        "arrived_tasks": len(scene.tasks), "multi_user_arrival_slots": sum(n >= 2 for n in arrivals.values()),
        "max_arrivals_in_100ms": max(sum(arrivals[s] for s in range(start, start+10))
                                   for start in range(scene.configuration.arrival_horizon_slots-9)),
    }


def _case(identity, contract_sha):
    scene, base, inputs = _case_inputs(identity, SVLoadEvaluation())
    return {**inputs, "policies": _run_models(scene, base, inputs["seeds"]), "contract_sha256": contract_sha}


def main(argv=None):
    root, output, workers = _parse_args(argv, __doc__)
    _run_paired_pilot(root, output, workers, _case, {
        "revision": REVISION, "master_seed": MASTER_SEED, "cases_per_profile": CASES_PER_PROFILE,
        "profiles": PROFILES, "cycle_slots": CYCLE_SLOTS, "busy_slots_per_cycle": BUSY_SLOTS,
        "busy_rate_hz": BUSY_RATE_HZ, "quiet_rate_hz": QUIET_RATE_HZ,
        "matching_rule": "same owners, tasks and fleet with uniform conditional arrival times in control",
    }, shared_keys=("seeds", "phase_slot", "task_attributes_sha256", "arrived_tasks"))


if __name__ == "__main__":
    main()
