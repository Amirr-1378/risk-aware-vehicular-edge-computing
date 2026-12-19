"""Prospective independent-agent replication of the two single-network snapshots."""

import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path

from experiments import run_shared_slack_pilot as parent
from experiments.analysis import confirm_seed_stability as check, evaluate_seed_stability as pilot
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_own_log_snr_pilot import run_pairs, verify_pairs
from experiments.run_shared_arrival_mix import CONTROL, PARENT_TRAIN, TRAIN_SHA
from experiments.run_sv_load_evaluation import _read, _sha
from experiments.runtime_preflight import runtime_identity
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.neural import encoder_signature
from risk_aware_v2x.contracts import model_contract
from risk_aware_v2x.models.randomness import RandomStreams

SEEDS = (883494, 517547, 251480, 503907, 757057)
COHORTS = (*pilot.COHORTS, check.COHORT)
ARMS = check.ARMS
FIXED = Path(__file__).resolve().parents[2] / "docs" / "seed_stability_means_20261219.csv"
FIXED_SHA = "880d14eef938013591a55cb55e1f2ee20c53ff6c52659a6f2df762e5d5fc7eff"


def protocol(root):
    plan = SVLoadEvaluation()
    original = _read(root / PARENT_TRAIN / "contract.json")
    journal = _read(root / PARENT_TRAIN / "training.json")
    if digest(journal) != TRAIN_SHA or journal["contract_sha256"] != digest(original):
        raise ValueError("unmatched training parent")
    stream = RandomStreams(20261219).stream("replication:training-seeds:v1")
    if (SEEDS != tuple(stream.randrange(100000, 1000000) for _ in range(5))
            or len(set(SEEDS)) != 5 or set(SEEDS).intersection(original["seeds"])):
        raise ValueError("unexpected training seeds")
    training = [asdict(plan.base.episode_seeds("train", i)) for i in range(500)]
    agent = asdict(plan.learner.learning.agent_configuration("qr_dqn_cvar"))
    encoder = encoder_signature(parent.encoder_for(plan, CONTROL))
    if (training != original["training"] or plan.learner.fingerprint != original["learner_sha256"]
            or original["model_contract"] != model_contract() or original["training_profile"] != "nominal"
            or digest(agent) != digest(original["agent"]) or digest(encoder) != digest(original["arms"][CONTROL])
            or original["inference_risk_weight"] != .25 or runtime_identity() != original["runtime"]):
        raise ValueError("training design or runtime changed")
    if hashlib.sha256(FIXED.read_text(encoding="utf-8").encode()).hexdigest() != FIXED_SHA:
        raise ValueError("archived reference means changed")
    base, _, _, paired = pilot.prepare(root)
    extra = check.cases()
    count = len(base)*2 + len(extra)
    if count != 976 or any(s in SEEDS for row in training for s in row.values()):
        raise ValueError("case count or seed collision")
    return dict(revision="single-model-new-agent-seeds-v1", seeds=SEEDS, parent=TRAIN_SHA,
                source={"source_sha256": source_provenance()["source_sha256"]},
                runtime=runtime_identity(), script=_sha(Path(__file__)), trainer=_sha(Path(parent.__file__)),
                training=training, training_profile="nominal", scenes_sha256=original["scenes_sha256"],
                transitions=8930, updates=8899, agent=agent, encoder=encoder, arm=CONTROL,
                model_contract=model_contract(), inference_risk_weight=.25, methods=ARMS,
                paired=digest(paired), confirmation_cases=digest(extra), cohorts=COHORTS,
                cases=count, learned_rollouts=count*len(ARMS)*len(SEEDS),
                fixed=pilot.study.REFERENCES, fixed_means_sha256=FIXED_SHA,
                selection="All fixed final snapshots. Equal weight on every new seed, no tuning or pooling.",
                primary="Nominal mean episode cost and mean seed CVaR(0.90) must each not increase in each cohort.",
                sensitivity="High-load MEC work range and sample SD must both fall in each cohort.",
                preservation="Preserve per-profile mean wins on cost, CVaR and both J/timely vs five references, "
                             "work and compliance vs Greedy. Report changes in all and 150 ms deadline misses.",
                bootstrap="4000 paired draws of training seeds, environments fixed, RNG 20261219",
                training_scope="development", main_training_started=False, test_split_accessed=False)


def checked_records(folder, contract):
    journal = _read(folder / "training.json")
    key = digest(contract)
    if journal["contract_sha256"] != key or digest(_read(folder / "contract.json")) != key:
        raise ValueError("changed training contract")
    records = journal["records"]
    verify_pairs(records, SEEDS, 500, key, arms=(CONTROL,))
    for field in ("initial_model_sha256", "final_model_sha256"):
        if len({r[field] for r in records}) != len(SEEDS):
            raise ValueError("duplicated model")
    for r in records:
        if (any(r[k] != contract[k] for k in ("updates", "transitions", "scenes_sha256"))
                or _sha(folder / f"{CONTROL}-{r['seed']}.pt") != r["checkpoint_sha256"]):
            raise ValueError("checkpoint or budget mismatch")
    return records


def run(archive_root, output, workers, plan_only):
    with deterministic_cpu():
        contract = protocol(archive_root)
    print("Fixed protocol", digest(contract), SEEDS, contract["learned_rollouts"], flush=True)
    if plan_only:
        return
    run_pairs(contract, output, workers, arms=(CONTROL,), train=parent.train)
    checked_records(output, contract)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--plan-only", action="store_true")
    run(**vars(parser.parse_args()))
