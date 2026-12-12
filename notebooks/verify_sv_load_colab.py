"""Verify the six completed Colab journals from the original extracted source."""

import argparse
import json
from pathlib import Path

from experiments.provenance import source_provenance
from experiments.run_sv_load_training_session import validation_summary
from experiments.session_journal import inspect_session
from experiments.sv_load_protocol import digest


SOURCE_SHA256 = "06146374b75136946cc06366eb19a05bf2a0de2ca8a5e54362100202e8947f2f"
# Each row binds the session contract, last journal commit and reported validation summary.
EXPECTED = {
    ("nominal_only", 11): (
        "4662d6248fecfe0c8677e8703848f7e2b135f354ee734f8c121f94779b10df8e",
        "2f0e4780dbe2e5ec8453237518032514c61d4ffaa83766762db1fd892e939377",
        "f236a3779f4f5faaf74b0f7241fc3d5a7bd1a30266063a0e117987ed97a5439a",
    ),
    ("nominal_sv_mixture", 11): (
        "d4ef41d5df80ffac76d3bd9ae1ab9292cff0bf217908e1e297b060042b18ee6f",
        "b3616e838ac91a706e075e41470ae23f98c16723b031ee4135c0082abf0df36d",
        "a504f55b7c08716f55b4f44368d11709118a735cfedd6eb05b3384baa642352e",
    ),
    ("nominal_only", 29): (
        "e88643d34f4e0ff28abcd4efecb013b391b46d3706264eeea00ea04373d9c0ec",
        "af76348380146ef49aa72320aa18c1b1cf02d60395d08e099de5af646168e953",
        "f9ae94a7dfa6571fef0e93d3584ff05576cba11a9bc06e6ffc93f25ce5632539",
    ),
    ("nominal_sv_mixture", 29): (
        "e77977017d3c3b7317fc8aa0be8cdcbade9652137979a1a0aa22f9be685138dd",
        "d8023e3f9529e88698fc45a55ebb6cad9b3f82f1c8d7069879085973ca9ce13c",
        "eb54e650458b0a68c4a66f5dd0bf6b48eed2318bf37c0357c457acbc61dbe0de",
    ),
    ("nominal_only", 47): (
        "83ed4e3693798b2ec21dcd1a8232c04d62ef49205457bbdba471838910131372",
        "103b3dba8e5845cd7524f6bef076c72596f8a6bf03439a491d73234aa9102d45",
        "75d584dbd8f8c7a2b66cabdab56e8fc3f68f397d202e6347474399747bd43410",
    ),
    ("nominal_sv_mixture", 47): (
        "c9b5b7209ec70d43a2d7d63ffb810181dfc9a311409f93a49423b0d284deefb5",
        "b9e476d326cb0ec155b75ceeb3967c808529c77783edcb0f5504e3951685e6c7",
        "cb7c208f4c3b63c5bc2861a87400ed1def67f64eb05d8c5daca2437d640ea831",
    ),
}


def audit(output_root):
    if source_provenance()["source_sha256"] != SOURCE_SHA256:
        raise ValueError("use the original extracted ad1580c Colab source")
    receipt = []
    for (arm, seed), (contract_sha, commit_sha, summary_sha) in EXPECTED.items():
        path = output_root / "study" / arm / f"seed-{seed}"
        contract = json.loads((path / "contract.json").read_bytes())
        if digest(contract) != contract_sha:
            raise ValueError(f"{path}: contract differs from the reported run")
        entries = inspect_session(path, contract)
        if len(entries) != 52 or entries[-1]["commit_sha256"] != commit_sha:
            raise ValueError(f"{path}: journal differs from the reported run")
        checkpoint, final = entries[-2:]
        progress = final["metadata"]
        if (progress["phase"], progress["budget"], progress["completed_training_episodes"]) != (
            "validation", 500, 500
        ):
            raise ValueError(f"{path}: missing final validation at budget 500")
        report = json.loads((path / "steps" / f'{final["step_index"]:06d}' / "report.json").read_bytes())
        validation = report["validation"]
        if len(validation) != 10 or any(len(cases) != 40 for cases in validation.values()):
            raise ValueError(f"{path}: expected 40 validation cases for each of 10 profiles")
        if digest(validation_summary(validation)) != summary_sha:
            raise ValueError(f"{path}: recomputed validation summary differs from the supplied summary")
        receipt.append({
            "arm": arm, "seed": seed, "journal_steps_verified": len(entries),
            "checkpoint_files_verified": sum("agent.pt" in step["artifacts"] for step in entries),
            "final_checkpoint_sha256": checkpoint["artifacts"]["agent.pt"],
            "final_report_sha256": final["artifacts"]["report.json"],
            "last_commit_sha256": commit_sha, "validation_summary_sha256": summary_sha,
        })
    return {"status": "verified", "verified_chains": len(receipt), "chains": receipt,
            "new_rollouts": 0, "test_split_accessed": False, "source_sha256": SOURCE_SHA256}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.output_root), indent=2))


if __name__ == "__main__":
    main()
