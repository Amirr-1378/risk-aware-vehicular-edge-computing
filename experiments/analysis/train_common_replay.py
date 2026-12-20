"""Replay a verified QR-CVaR training stream with five initializations and identical batches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from experiments.analysis import evaluate_seed_replication as previous
from experiments.analysis.train_seed_replication import COHORTS, CONTROL, SEEDS, parent
from experiments.learning_runtime import deterministic_cpu
from experiments.run_learning_audit import model_fingerprint
from experiments.run_own_log_snr_pilot import train_fixed_chain
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.replay import ReplayBuffer, transition_from_record, transition_record
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from risk_aware_v2x.models.randomness import RandomStreams

SOURCE = SEEDS[0]
PARENT_TRAIN = "seed-replication-train-v1-20261219"
PARENT_EVAL = "seed-replication-eval-v1-20261219"
MANIFEST = "7b820f0b3a1efebcb899e04460145427e5e9729c171426b3572ed0536a1c4bb8"
JOURNAL = "0075f29f3e74352dbba9ef6ce5b9fb82dc59b8e210bef05377db0b8d8188c804"
BATCH_SEED = RandomStreams(SOURCE).stream("replay-seed").getrandbits(63)
ONLINE, COMMON = "local_wait", "common_replay"
BLOCK = 400


def prepare(root):
    runs, hashes, records, old = previous.prepare(root, root / PARENT_TRAIN)
    archive = _read(root / PARENT_EVAL / "complete.json")
    if (digest(_read(root / PARENT_TRAIN / "training.json")) != JOURNAL
            or archive["contract"] != digest(old) or digest(archive) != MANIFEST
            or set(archive["sha256"]) != set(hashes)):
        raise ValueError("unverified online control")
    protocol = dict(revision="common-replay-initialization-v1", source=old["source"], script=_sha(Path(__file__)),
                    parent_training=JOURNAL, parent_evaluation=MANIFEST, parent_plan=digest(old),
                    generator_seed=SOURCE, replay_seed=BATCH_SEED, initializations=SEEDS, block=BLOCK,
                    behavior="first listed independent seed, replay its complete nominal training trace",
                    arms=[ONLINE, COMMON], episodes=500, transitions=8930, updates=8899,
                    validation_cases=len(runs), cohorts=COHORTS, references=old["fixed"],
                    primary="nominal mean cost and mean seed CVaR(0.90) must each not increase per cohort",
                    sensitivity="compare high_load MEC work range and sample SD in every cohort",
                    safeguards="keep cost, tail and both energy wins vs all five and work and timing wins vs Greedy",
                    interpretation="conditional diagnostic only, never rank or promote a model",
                    main_training_started=False, test_split_accessed=False)
    return protocol, {r["seed"]: r for r in records}, runs, hashes, archive


class LoggedReplay(ReplayBuffer):
    """Record actual sampled insertion IDs, including wraparound and multi-insert slots."""

    def __init__(self, capacity, emit):
        super().__init__(capacity=capacity, seed=BATCH_SEED)
        self.emit = emit
        self.ids = {}
        self.insertions = 0
        self.batches = 0
        self.last = None

    def append(self, item):
        evicted = self._items[self._next] if len(self) == self.capacity else None
        super().append(item)
        if evicted is not None:
            del self.ids[id(evicted)]
        if id(item) in self.ids:
            raise ValueError("one identity per insertion required")
        self.ids[id(item)] = self.insertions
        self.insertions += 1
        if self.emit:
            self.emit(transition_record(item))

    def sample(self, size):
        items = super().sample(size)
        self.batches += 1
        self.last = [self.ids[id(item)] for item in items]
        if self.emit:
            self.emit(self.last)
        return items


class Blocks:
    def __init__(self, folder):
        self.folder = folder
        self.pending = []
        self.hashes = []

    def emit(self, event):
        self.pending.append(event)
        if len(self.pending) == BLOCK:
            self.flush()

    def flush(self):
        if self.pending:
            key = digest(self.pending)
            _publish(self.folder / f"{len(self.hashes):04}.json", self.pending)
            self.hashes.append(key)
            self.pending = []


def apply_events(agent, events):
    for event in events:
        if isinstance(event, dict):
            agent.observe(transition_from_record(event))
        elif isinstance(event, list):
            if agent.learn() is None or agent.replay.last != event:
                raise ValueError("minibatch membership or ordering changed")
        else:
            raise ValueError("unknown replay event")


def consume(folder, event_count, agent):
    hashes = []
    for i in range(0, event_count, BLOCK):
        path = folder / f"{len(hashes):04}.json"
        start = time.monotonic()
        while not path.exists():
            if (folder / "aborted.json").exists() or time.monotonic() - start > 600:
                raise RuntimeError("incomplete replay stream")
            time.sleep(.2)
        events = _read(path)
        if len(events) != min(BLOCK, event_count-i):
            raise ValueError("incomplete event block")
        hashes.append(digest(events))
        apply_events(agent, events)
    return digest(hashes)


def build(plan, seed, emit=None):
    agent = SharedDeadlineAgent(plan.learner.learning.agent_configuration("qr_dqn_cvar"),
                                parent.encoder_for(plan, CONTROL), seed=seed)
    agent.replay = LoggedReplay(agent.config.replay_capacity, emit)
    return agent


def identity(agent, stream, original):
    if (agent.gradient_updates != original["updates"] or agent.seen_transitions != original["transitions"]
            or agent.replay.batches != agent.gradient_updates or agent.replay.insertions != agent.seen_transitions):
        raise ValueError("incomplete optimizer budget")
    return dict(stream=stream, final_replay=digest(agent.replay.state_dict()),
                target=previous.pilot.fingerprint(agent.target))


def follower(output, plan, seed, source, original):
    with deterministic_cpu():
        agent = build(SVLoadEvaluation(), seed)
        initial = model_fingerprint(agent)
        if initial != original["initial_model_sha256"]:
            raise ValueError("unmatched initialization")
        stream = consume(output / "stream", plan["transitions"] + plan["updates"], agent)
        record = dict(arm=CONTROL, seed=seed, contract_sha256=digest(plan), episodes=plan["episodes"],
                      scenes_sha256=source["scenes_sha256"], training_slots=source["training_slots"],
                      transitions=agent.seen_transitions, updates=agent.gradient_updates,
                      initial_model_sha256=initial, final_model_sha256=model_fingerprint(agent))
        path = output / f"{CONTROL}-{seed}.pt"
        agent.save_checkpoint(path, run_metadata=record)
        return {**record, "checkpoint_sha256": _sha(path)}, identity(agent, stream, original)


def replay_generator(root, output, plan, original, blocks):
    scene = SVLoadEvaluation()
    agent = build(scene, SOURCE, blocks.emit)

    def factory(config, encoder, *, seed):
        if seed != SOURCE or config != agent.config or encoder.schema_version != agent.signature["schema_version"]:
            raise ValueError("unexpected generator")
        return agent

    record = train_fixed_chain(scene, parent.encoder_for(scene, CONTROL), factory, CONTROL,
                               SOURCE, output, digest(plan), plan["episodes"])
    blocks.flush()
    proof = identity(agent, digest(blocks.hashes), original)
    reference, _ = SharedDeadlineAgent.load_checkpoint(
        root / PARENT_TRAIN / f"{CONTROL}-{SOURCE}.pt", parent.encoder_for(scene, CONTROL))
    if (any(record[k] != original[k] for k in record if k not in ("contract_sha256", "checkpoint_sha256"))
            or digest(reference.replay.state_dict()) != proof["final_replay"]
            or previous.pilot.fingerprint(reference.target) != proof["target"]):
        raise ValueError("generator does not reproduce the archived model, replay and target")
    return record, proof


def verify(records, proofs, protocol, originals):
    if (len(records) != len(SEEDS) or {r["seed"] for r in records} != set(SEEDS)
            or set(proofs) != set(map(str, SEEDS))):
        raise ValueError("incomplete seed grid")
    for record in records:
        seed = record["seed"]
        if (record["initial_model_sha256"] != originals[seed]["initial_model_sha256"]
                or record["contract_sha256"] != digest(protocol)
                or any(record[k] != protocol[k] for k in ("episodes", "transitions", "updates"))
                or any(record[k] != originals[SOURCE][k] for k in ("scenes_sha256", "training_slots"))
                or (seed == SOURCE and record["final_model_sha256"] != originals[seed]["final_model_sha256"])):
            raise ValueError("training identities changed")
    for k in ("stream", "final_replay"):
        if len({v[k] for v in proofs.values()}) != 1:
            raise ValueError("replay or sampled batches differ")


def run(archive_root, output, plan_only):
    plan, originals, *_ = prepare(archive_root)
    print("Fixed common replay", digest(plan), SEEDS, flush=True)
    if plan_only:
        return
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", plan)
    blocks = Blocks(output / "stream")
    blocks.folder.mkdir()
    with ProcessPoolExecutor(max_workers=len(SEEDS)-1) as pool:
        jobs = [pool.submit(follower, output, plan, s, originals[SOURCE], originals[s]) for s in SEEDS[1:]]
        try:
            with deterministic_cpu():
                generator = replay_generator(archive_root, output, plan, originals[SOURCE], blocks)
        except BaseException:
            _publish(blocks.folder / "aborted.json", {"aborted": True})
            raise
        results = [generator, *(job.result() for job in jobs)]
    records = [r for r, _ in results]
    proofs = {str(r["seed"]): proof for r, proof in results}
    verify(records, proofs, plan, originals)
    if digest(prepare(archive_root)[0]) != digest(plan):
        raise ValueError("training plan changed")
    _publish(output / "training.json", dict(contract=digest(plan), records=records,
                                            proofs=proofs, blocks=blocks.hashes))
    print("Verified 5 initializations", proofs[str(SOURCE)]["stream"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    run(**vars(parser.parse_args()))
