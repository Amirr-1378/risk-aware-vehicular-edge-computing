"""Online QR-CVaR with a common random stream for replay sampling only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.analysis import train_common_replay as base
from experiments.analysis.train_common_replay import BATCH_SEED, CONTROL, SEEDS, SOURCE, parent
from experiments.run_own_log_snr_pilot import train_fixed_chain, verify_pairs
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.shared_sv import SharedDeadlineAgent
from risk_aware_v2x.models.randomness import RandomStreams

HISTORY = "common-replay-train-v1-20261220"
STREAM = "56faa85c9328bd17db7e43ebb899bac34846716434db34804c16596abf13286e"
PAIRED = "paired_sampling"


def size_schedule(root, capacity):
    """Only use sizes to advance the reference RNG, never read another learner's inputs into replay."""
    folder = root / HISTORY
    blocks = _read(folder / "training.json")["blocks"]
    if digest(blocks) != STREAM:
        raise ValueError("unverified reference stream")
    sizes, n = [], 0
    for i, key in enumerate(blocks):
        events = _read(folder / "stream" / f"{i:04}.json")
        if digest(events) != key:
            raise ValueError("reference block changed")
        for event in events:
            if isinstance(event, list):
                sizes.append(min(n, capacity))
            else:
                n += 1
        if n >= capacity:
            break
    if n < capacity:
        raise ValueError("reference never filled the ring")
    return sizes


def prepare(root):
    plan, originals, runs, hashes, archive = base.prepare(root)
    config = SVLoadEvaluation().learner.learning.agent_configuration("qr_dqn_cvar")
    sizes = size_schedule(root, config.replay_capacity)
    del plan["block"], plan["generator_seed"]
    plan.update(revision="paired-replay-sampling-v1", script=_sha(Path(__file__)),
                replay_helpers=_sha(Path(base.__file__)), arms=[base.ONLINE, PAIRED],
                behavior="online, separate exploration, decisions, experiences and thresholds for each seed",
                reference_seed=SOURCE, reference_schedule=STREAM, size_prefix=sizes,
                capacity=config.replay_capacity, batch=config.batch_size, warmup=config.learning_starts,
                alignment="reference RNG state before each update, sample uniformly in each local buffer",
                retention="no increase in total or 150 ms misses, high-load mean MEC work or system J/timely",
                interpretation="development only, paired draws, one sampler, no model selection")
    return plan, originals, runs, hashes, archive


class PairedReplay(base.LoggedReplay):
    """Advance the common RNG as if it sampled the reference size, regardless of local insert timing."""

    def __init__(self, capacity, size_prefix):
        super().__init__(capacity, None)
        self.schedule = size_prefix
        self.draws = []

    def sample(self, size):
        i = self.batches
        reference_size = self.schedule[i] if i < len(self.schedule) else self.capacity
        if reference_size < size:
            raise ValueError("invalid reference size")
        before = self._rng.getstate() if len(self) != reference_size else None
        batch = super().sample(size)
        if before is not None:
            self._rng.setstate(before)
            self._rng.sample(range(reference_size), size)
        self.draws.append([self.insertions, [k % self.capacity for k in self.last]])
        return batch


def audit(draws, protocol, anchor=False):
    """Reconstruct every ordered sample of physical slots from the common stream."""
    rng = RandomStreams(BATCH_SEED).stream("replay")
    capacity, batch, prefix = protocol["capacity"], protocol["batch"], protocol["size_prefix"]
    if len(draws) != protocol["updates"]:
        raise ValueError("missing replay update")
    different = 0
    previous = 0
    for i, (n, slots) in enumerate(draws):
        if not max(previous, protocol["warmup"] + i) <= n <= protocol["transitions"]:
            raise ValueError("invalid number of local insertions")
        previous = n
        actual = min(n, capacity)
        ref = prefix[i] if i < len(prefix) else capacity
        state = rng.getstate() if actual != ref else None
        if rng.sample(range(actual), batch) != slots:
            raise ValueError("incorrect replay positions")
        if state is not None:
            different += 1
            rng.setstate(state)
            rng.sample(range(ref), batch)
    if anchor and different:
        raise ValueError("reference update schedule changed")
    return different, digest(rng.getstate())


@base.deterministic_cpu()
def fit(output, plan, seed, original):
    scene = SVLoadEvaluation()
    encoder = parent.encoder_for(scene, CONTROL)
    agent = SharedDeadlineAgent(scene.learner.learning.agent_configuration("qr_dqn_cvar"), encoder, seed=seed)
    agent.replay = PairedReplay(plan["capacity"], plan["size_prefix"])

    def factory(config, encoder, *, seed):
        if config != agent.config or seed != agent.seed or encoder.schema_version != agent.signature["schema_version"]:
            raise ValueError("unexpected online agent")
        return agent

    row = train_fixed_chain(scene, encoder, factory, CONTROL, seed, output, digest(plan), plan["episodes"])
    draws = agent.replay.draws
    count, rng = audit(draws, plan, seed == SOURCE)
    if digest(agent.replay.state_dict()["rng_state"]) != rng:
        raise ValueError("unmatched final replay RNG")
    proof = base.identity(agent, digest(draws), original)
    _publish(output / f"draws-{seed}.json", draws)
    return row, dict(**proof, different_sizes=count, rng=rng)


def verify(folder, journal, plan, originals):
    rows, proofs = journal["records"], journal["proofs"]
    if (journal["contract"] != digest(plan) or digest(_read(folder / "contract.json")) != digest(plan)
            or set(proofs) != set(map(str, SEEDS))):
        raise ValueError("unmatched sampling study")
    verify_pairs(rows, SEEDS, plan["episodes"], digest(plan), arms=(CONTROL,))
    if len({v["final_replay"] for v in proofs.values()}) != len(SEEDS):
        raise ValueError("expected independent experience")
    for row in rows:
        seed = row["seed"]
        proof, original = proofs[str(seed)], originals[seed]
        draws = _read(folder / f"draws-{seed}.json")
        fields = ["initial_model_sha256", "scenes_sha256", "updates", "transitions"]
        if seed == SOURCE:
            fields += ["training_slots", "final_model_sha256"]
        if (any(row[k] != original[k] for k in fields)
                or _sha(folder / f"{CONTROL}-{seed}.pt") != row["checkpoint_sha256"]
                or digest(draws) != proof["stream"]
                or audit(draws, plan, seed == SOURCE) != (proof["different_sizes"], proof["rng"])):
            raise ValueError("unmatched fit or minibatches")


def run(archive_root, output, workers, plan_only):
    plan, originals, *_ = prepare(archive_root)
    print("Paired sampler", digest(plan), SEEDS, plan["validation_cases"], flush=True)
    if plan_only:
        return
    output.mkdir(parents=True, exist_ok=False)
    _publish(output / "contract.json", plan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fit, output, plan, s, originals[s]) for s in SEEDS]
        results = [job.result() for job in jobs]
    journal = dict(contract=digest(plan), records=[r for r, _ in results],
                   proofs={str(r["seed"]): proof for r, proof in results})
    verify(output, journal, prepare(archive_root)[0], originals)
    _publish(output / "training.json", journal)
    print("All five independent fits and sampling records verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--plan-only", action="store_true")
    run(**vars(parser.parse_args()))
