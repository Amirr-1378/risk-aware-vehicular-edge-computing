"""One fixed validation comparison of the slot deadline screen against its frozen parent."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from experiments.analysis import audit_short_deadlines as audit, replay_mec_energy as archive
from experiments.learning_runtime import deterministic_cpu
from experiments.provenance import source_provenance
from experiments.run_sv_load_evaluation import _publish, _read, _sha
from experiments.sv_load_protocol import SVLoadEvaluation, digest
from risk_aware_v2x.agents.slot_deadline import SlotDeadlinePolicy

ENERGY = "mec-energy-frozen-v1-20261218"
CONTRACT = "cdce0cb73ccb6d3d0036b79a5d361c792dc2352696a727f14d89d8ac97215062"
MANIFEST = "73b06116f4acc7a43eeb2184abcf52045569dd3a64a8aa6e337e698054934dce"
CONTROL = archive.CANDIDATE
CANDIDATE = "slot_deadline"


def prepare(root):
    records, cases, parent = archive.prepare(root)
    old = _read(root / ENERGY / "contract.json")
    manifest = _read(root / ENERGY / "complete.json")
    if (digest(old) != CONTRACT or digest(manifest) != MANIFEST
            or digest({**parent, "source_sha256": old["source_sha256"]}) != CONTRACT):
        raise ValueError("unverified energy archive or changed study settings")
    contract = {
        "revision": "slot-deadline-v1", "source_sha256": parent["source_sha256"],
        "script": _sha(Path(__file__)), "audit": _sha(Path(audit.__file__)),
        "energy_contract": CONTRACT, "energy_manifest": MANIFEST,
        "arms": [CONTROL, CANDIDATE], "seeds": parent["seeds"], "runtime": parent["runtime"],
        "profiles": parent["profiles"], "cohort": digest(cases), "cases": len(cases),
        "rollouts": len(cases)*len(parent["seeds"])*2,
        "intervention": "solo slot projection, no queue or padding, preserve QR choice if timely or none timely",
        "primary_metric": parent["primary_metric"], "primary_profile": parent["primary_profile"],
        "deadline_checks": "fewer 150 ms and total misses for nominal and high_load separately",
        "preservation": "retain advantages over Greedy on cost, CVaR and MEC share in nominal and high_load, "
                        "high_load compliance and 13 profile energy wins over all fixed policies",
        "report": "all seeds, all profile changes against control including regressions, matched energy and sensitivities",
        "training_executed": False, "test_split_accessed": False,
    }
    return records, cases, contract, manifest["case_sha256"]


def check_pair(before, after):
    if (set(before["tasks"]) != set(after["tasks"])
            or any(t["deadline"] != after["tasks"][key]["deadline"] for key, t in before["tasks"].items())):
        raise ValueError("task cohort changed")
    for row in (before, after):
        if (len(row["tasks"]) != row["metrics"]["arrived_tasks"]
                or sum(t["late"] for t in row["tasks"].values()) != row["metrics"]["deadline_misses"]):
            raise ValueError("task counts inconsistent")


def worker(root, output, records, cases, hashes, contract):
    plan = SVLoadEvaluation()
    with deterministic_cpu(), torch.inference_mode():
        actors, frozen = archive.load_agents(root, records, plan)
        for i, case in enumerate(cases, 1):
            filename = archive.filename(case)
            meter = archive.read_case(root / ENERGY, case, CONTRACT)
            if digest(meter) != hashes[filename]:
                raise ValueError("original energy measurements changed")
            pair = audit.pair_for(plan, case)
            rows = {}
            for seed in contract["seeds"]:
                name = f"{CONTROL}/seed-{seed}"
                base = actors[name][1]
                guarded = SlotDeadlinePolicy(base, pair.base.configuration.slot_duration_s)
                before = audit.measured_episode(pair, base, track=True)
                if (before["metrics"] != case["policies"][name]["metrics"]
                        or before["activity"] != meter["activity"][name]):
                    raise ValueError("original metrics or infrastructure counters diverged")
                after = audit.measured_episode(pair, guarded)
                check_pair(before, after)
                rows[str(seed)] = {CONTROL: before, CANDIDATE: after}
            data = dict(contract=digest(contract), episode_id=case["episode_id"], profile=case["profile"],
                        service_hz=meter["service_hz"], rows=rows)
            _publish(output / "cases" / filename, data)
            if i % 25 == 0:
                print(f"{filename} matched {i}/{len(cases)}", flush=True)
        archive.check_frozen(frozen)


def run(archive_root, output, workers):
    if workers < 1:
        raise ValueError("positive worker count required")
    records, cases, contract, hashes = prepare(archive_root)
    output.mkdir(parents=True, exist_ok=False)
    (output / "cases").mkdir()
    _publish(output / "contract.json", contract)
    print(f"Frozen validation {digest(contract)}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, archive_root, output, records, cases[i::workers], hashes, contract)
                for i in range(workers)]
        for job in as_completed(jobs):
            job.result()
    if (contract["source_sha256"] != source_provenance()["source_sha256"]
            or contract["script"] != _sha(Path(__file__)) or contract["audit"] != _sha(Path(audit.__file__))):
        raise RuntimeError("evaluation code changed")
    _publish(output / "complete.json", {"contract": digest(contract), "sha256": {
        archive.filename(c): _sha(output / "cases" / archive.filename(c)) for c in cases}})
    print(f"Completed {contract['rollouts']} paired validation rollouts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
