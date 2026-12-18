"""Meter all policies on the frozen 448-case cohort, before comparing energy models."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import torch

from risk_aware_v2x.agents import OwnIssuedDecisionAdapter
from risk_aware_v2x.agents.congestion import CongestionPolicy
from risk_aware_v2x.agents.replay_congestion import ReplayCongestionPolicy
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent, SharedSVAgent
from risk_aware_v2x.baselines.simple import (
    AlwaysMEC, AlwaysV2V, GreedyLowestComputeLoad, MinimumEstimatedLatency, UniformRandom,
)
from risk_aware_v2x.environment.evaluation import terminal_metrics
from risk_aware_v2x.environment.mec_meter import MeteredEnvironment
from risk_aware_v2x.environment.wireless import WirelessState
from risk_aware_v2x.models.mec_energy import MECEnergyModel
from risk_aware_v2x.models.randomness import RandomStreams
from experiments import run_shared_slack_pilot as slack, run_shared_sv_pilot as shared
from experiments.analysis import evaluate_replay_congestion as parent
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_learning_audit import model_fingerprint
from experiments.run_own_log_snr_pilot import LOWEST, RISK
from experiments.run_shared_arrival_mix import CONTROL, PARENT_TRAIN
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest

PARENT = "replay-congestion-v1-20261218"
SUMMARY_SHA = "c7549cba377b4150d3f4d20f68a5e9b8c8036c6f8be6f43ad06502458f6bf2e7"
CANDIDATE = parent.CANDIDATE
ARMS = (shared.CANDIDATE, CONTROL, parent.first.QUEUE, parent.first.JOINT, CANDIDATE)
PRIMARY = "matched"
# Match the existing vehicle-side equipment conventions first. Change CPU
# and BS radio independently before combining the two published assumptions.
MATCHED = MECEnergyModel(1e-28, .5, 1., 0., 0.)
RADIO = MECEnergyModel(1e-28, 0., .39, .8e-9, .1e-9)
MODELS = {
    PRIMARY: MATCHED,
    "published_cpu": replace(MATCHED, kappa=1e-27),
    "published_radio": RADIO,
    "published_both": replace(RADIO, kappa=1e-27),
    "shared_clock": replace(MATCHED, shared_clock=True),
    "no_query_cpu": replace(MATCHED, charge_query_cpu=False),
    "low_cpu": replace(MATCHED, kappa=1e-29),
}


def prepare(root):
    plan = SVLoadEvaluation()
    records, cases, contract = parent.prepare(root, plan)
    archive = root / PARENT
    original = _read(archive / "contract.json")
    if digest({**contract, "source_sha256": original["source_sha256"]}) != digest(original):
        raise ValueError("parent protocol changed")
    result = parent.collect(archive, cases, original)
    if (digest({**result, "csv_sha256": _sha(archive / "profile-results.csv")}) != SUMMARY_SHA
            or digest(_read(archive / "summary.json")) != SUMMARY_SHA):
        raise ValueError("parent evaluation changed")
    earlier = _read(root / slack.PARENT_TRAIN / "training.json")
    if digest(earlier) != slack.TRAIN_SHA:
        raise ValueError("shared SV checkpoint inventory changed")
    records += earlier["records"]
    methods = sorted([*slack.REFERENCES, *(f"{a}/seed-{s}" for a in ARMS for s in contract["seeds"])])
    if len(cases) != 448 or any(sorted(c["policies"]) != methods for c in cases):
        raise ValueError("incomplete matched cohort")
    identity = {
        "revision": "mec-energy-frozen-validation-v1", "parent_sha256": SUMMARY_SHA,
        "source_sha256": source_provenance()["source_sha256"], "script_sha256": _sha(Path(__file__)),
        "parent_scripts": contract["analysis"], "checkpoint_records_sha256": digest(records),
        "runtime": contract["runtime"], "seeds": contract["seeds"], "methods": methods,
        "models": {name: asdict(model) for name, model in MODELS.items()},
        "primary_energy_assumption": PRIMARY, "energy_role": "supplementary-only",
        "primary_metric": contract["primary_metric"], "primary_profile": contract["primary_profile"],
        "profiles": list(dict.fromkeys(c["profile"] for c in cases)),
        "scenarios": len(cases), "rollouts": len(cases)*len(methods),
        "status": "validation-only", "training_executed": False, "test_split_accessed": False,
        "comparison": "unchanged terminal metrics required for every frozen policy and case",
    }
    return records, cases, identity


class _PairedWireless(WirelessState):
    """Reuse only exogenous channel samples at identical geometry within a single case."""

    def __init__(self, env, tape):
        super().__init__(env.config, env.users, env.server_vehicles, env.mec, tape.streams)
        self.tape = tape
        self.index = 0

    def refresh(self, *, v2v_gain_multipliers=None):
        geometry = (tuple(u.position_m for u in self.users.values()),
                    tuple(s.position_m for s in self.servers.values()), v2v_gain_multipliers)
        if self.index == len(self.tape.samples):
            super().refresh(v2v_gain_multipliers=v2v_gain_multipliers)
            self.tape.samples.append((geometry, self.links, frozenset(self.mec.registered_server_vehicle_ids)))
        else:
            previous, self.links, ids = self.tape.samples[self.index]
            if previous != geometry:
                raise RuntimeError("exogenous mobility or blockage diverged")
            self.mec.registered_server_vehicle_ids = set(ids)
        self.index += 1


class _PairedEnvironment(MeteredEnvironment):
    def _begin_slot(self):
        if self.slot == 0:
            self.wireless = _PairedWireless(self, self.tape)
        super()._begin_slot()


class PairedCase:
    """One scenario, one independent channel RNG, fresh endogenous queues per rollout."""

    def __init__(self, scene, seed):
        self.base = getattr(scene, "base", scene)
        self.gains = dict(scene.gain_trace) if hasattr(scene, "gain_trace") else None
        self.seed = seed
        self.streams = RandomStreams(seed)
        self.samples = []

    def environment(self):
        b = self.base
        env = _PairedEnvironment(config=b.configuration, users=b.users, server_vehicles=b.servers,
                                 mec=b.mec, task_trace=b.tasks,
                                 server_load_trace=dict(b.server_load_trace) or None,
                                 v2v_gain_trace=self.gains)
        env.tape = self
        return env


def load_agents(root, records, plan):
    actors, frozen = {}, []
    for r in records:
        seed, arm = r["seed"], r["arm"]
        if arm == CONTROL:
            folder, cls = PARENT_TRAIN, SharedDeadlineAgent
            encoder = slack.encoder_for(plan, CONTROL)
        elif arm == shared.CANDIDATE:
            folder, cls = slack.PARENT_TRAIN, SharedSVAgent
            encoder = shared.encoder_for(plan, shared.CONTROL)
        else:
            raise ValueError("unrecognized checkpoint")
        path = root / folder / f"{arm}-{seed}.pt"
        if _sha(path) != r["checkpoint_sha256"]:
            raise ValueError("checkpoint file changed")
        agent, metadata = cls.load_checkpoint(path, encoder)
        if (metadata != {k: v for k, v in r.items() if k != "checkpoint_sha256"}
                or agent.config != plan.learner.learning.agent_configuration("qr_dqn_cvar")
                or agent.seed != seed):
            raise ValueError("checkpoint identity changed")
        agent.config = replace(agent.config, risk_weight=RISK)
        agent.online.eval()
        frozen.append((agent, r))
        actors[f"{arm}/seed-{seed}"] = (encoder, agent)
        if arm == CONTROL:
            for variant in (parent.first.QUEUE, parent.first.JOINT, CANDIDATE):
                actor = (ReplayCongestionPolicy(agent, encoder) if variant == CANDIDATE else
                         CongestionPolicy(agent, encoder, clear_history=variant == parent.first.JOINT))
                actors[f"{variant}/seed-{seed}"] = (encoder, actor)
    check_frozen(frozen)
    return actors, frozen


def check_frozen(frozen):
    for agent, r in frozen:
        if (model_fingerprint(agent) != r["final_model_sha256"]
                or agent.gradient_updates != r["updates"] or agent.seen_transitions != r["transitions"]):
            raise RuntimeError("frozen weights or learning counters changed")


def references(seed):
    return {LOWEST: GreedyLowestComputeLoad(), "always_mec": AlwaysMEC(), "always_v2v": AlwaysV2V(),
            "uniform_random": UniformRandom(seed=seed), "minimum_estimated_latency": MinimumEstimatedLatency()}

def rollout(case, encoder, actor):
    env = case.environment()
    if encoder is None:
        env.reset(seed=case.seed)
        while not env.terminated:
            env.step({uid: actor.act(obs) for uid, obs in env.observations.items()})
    else:
        adapter = OwnIssuedDecisionAdapter(env, encoder)
        adapter.reset(seed=case.seed)
        while not env.terminated:
            if isinstance(actor, CongestionPolicy):
                actions = {uid: actor.act(raw, adapter.own_summary(uid))
                           for uid, raw in adapter.raw_observations.items()}
            else:
                actions = {uid: actor.act(obs, epsilon=0.) for uid, obs in adapter.observations.items()}
            adapter.step(actions)
        adapter.episode_boundary_metadata()
    return terminal_metrics(env), asdict(env.infrastructure_activity())


def evaluate_case(plan, case, actors):
    scene, seed = parent.first.flat.replay_inputs(plan, case)
    pair = PairedCase(scene, seed)
    fixed_seed = case["seeds"]["policy_seed" if case["profile"] in plan.profiles else "policy"]
    methods = {**{k: (None, v) for k, v in references(fixed_seed).items()}, **actors}
    if set(methods) != set(case["policies"]):
        raise ValueError("unmatched policies")
    activity = {}
    for name, (encoder, actor) in methods.items():
        metrics, activity[name] = rollout(pair, encoder, actor)
        expected = case["policies"][name]["metrics"]
        if metrics != expected:
            keys = [k for k in set(metrics) | set(expected) if metrics.get(k) != expected.get(k)]
            raise RuntimeError(f"unmatched original {case['episode_id']} {name} {keys}")
    mec = pair.base.mec
    return {"episode_id": case["episode_id"], "profile": case["profile"],
            "service_hz": mec.cpu_capacity_hz - mec.background_cpu_load_hz,
            "original_policies_sha256": digest(case["policies"]), "activity": activity}


def filename(case):
    return f"{case['profile']}-{case['index']:02}.json"


def worker(root, output, records, cases, contract_sha, worker_id):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = load_agents(root, records, plan)
        for i, case in enumerate(cases, 1):
            row = evaluate_case(plan, case, actors)
            _publish(output / "cases" / filename(case),
                     {"contract_sha256": contract_sha, "result": row, "sha256": digest(row)})
            if i % 20 == 0 or i == len(cases):
                print(f"Worker {worker_id}: {i}/{len(cases)} matched", flush=True)
        check_frozen(frozen)


def read_case(output, case, contract_sha):
    data = _read(output / "cases" / filename(case))
    row = data["result"]
    if (data["contract_sha256"] != contract_sha or data["sha256"] != digest(row)
            or row["episode_id"] != case["episode_id"] or row["profile"] != case["profile"]
            or row["original_policies_sha256"] != digest(case["policies"])
            or set(row["activity"]) != set(case["policies"])):
        raise ValueError("unpaired or modified meter output")
    return row


def run(archive_root, output, workers, resume):
    if workers < 1:
        raise ValueError("positive worker count required")
    records, cases, identity = prepare(archive_root)
    key = digest(identity)
    if resume:
        if digest(_read(output / "contract.json")) != key or (output / "complete.json").exists():
            raise ValueError("resume requires the original incomplete contract")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "cases").mkdir()
        _publish(output / "contract.json", identity)
    pending = []
    for case in cases:
        if (output / "cases" / filename(case)).exists():
            read_case(output, case, key)
        else:
            pending.append(case)
    print(f"Validation only. {len(pending)} cases x {len(identity['methods'])} policies. {key}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, archive_root, output, records, pending[i::workers], key, i)
                for i in range(min(len(pending), workers))]
        for job in as_completed(jobs):
            job.result()
    if (source_provenance()["source_sha256"] != identity["source_sha256"]
            or _sha(Path(__file__)) != identity["script_sha256"]):
        raise RuntimeError("source changed during metering")
    hashes = {filename(c): digest(read_case(output, c, key)) for c in cases}
    _publish(output / "complete.json", {"contract_sha256": key, "case_sha256": hashes,
                                       "matched_rollouts": identity["rollouts"]})
    print(f"Matched {identity['rollouts']} archived terminal metric records", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    run(**vars(parser.parse_args()))
