"""Build an offline handoff from an immutable, already committed producer.

Only git archive/read operations are used. No remote, publishing, learning or
dependency installation. The handoff helper/notebook have separate digests.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

from notebooks.own_context_colab import PRODUCER_COMMIT, PRODUCER_SOURCE_SHA256, PROTOCOL_SHA256, SCENARIOS_SHA256
from experiments.colab_source import _source_sha256

ROOT = Path(__file__).resolve().parents[1]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_bundle(destination):
    """Create a fresh transfer folder, preserving all earlier source bundles."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("choose a new handoff destination")
    revision = subprocess.run(["git", "-c", "safe.directory=" + ROOT.as_posix(), "rev-parse", PRODUCER_COMMIT + "^{commit}"],
        cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    if revision != PRODUCER_COMMIT:
        raise ValueError("pinned producer commit is unavailable")
    destination.mkdir(parents=True, exist_ok=False)
    archive = destination / "source.zip"
    prefix = "risk-aware-vehicular-edge-computing-" + PRODUCER_COMMIT + "/"
    subprocess.run(["git", "-c", "safe.directory=" + ROOT.as_posix(), "archive", "--format=zip",
        "--prefix=" + prefix, "--output=" + str(archive), PRODUCER_COMMIT], cwd=ROOT, check=True)
    with ZipFile(archive) as source:
        files = {name[len(prefix):]: source.read(name) for name in source.namelist() if not name.endswith("/")}
    if _source_sha256(files) != PRODUCER_SOURCE_SHA256:
        raise ValueError("archived Python sources differ from the trusted producer")
    from experiments.own_context_protocol import OwnContextProtocol
    from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol
    with tempfile.TemporaryDirectory(prefix="own-context-protocol-check-") as temporary:
        own, scenario = Path(temporary) / "own.json", Path(temporary) / "scenes.json"
        own.write_bytes(files["experiments/configs/own_context_v1.json"])
        scenario.write_bytes(files["experiments/configs/development_budget_v1.json"])
        plan, scenes = OwnContextProtocol.load(own), DevelopmentProtocol.load(scenario)
        plan.validate_against(scenes)
        if plan.fingerprint != PROTOCOL_SHA256 or scenes.fingerprint != SCENARIOS_SHA256:
            raise ValueError("archived protocol differs from the trusted study")
    helper = destination / "own_context_colab.py"
    helper.write_bytes((ROOT / "notebooks/own_context_colab.py").read_bytes())
    notebook = json.loads((ROOT / "notebooks/colab_own_context.ipynb").read_text(encoding="utf-8"))
    configuration = next(cell for cell in notebook["cells"] if cell["id"] == "configuration")
    source = "".join(configuration["source"])
    for name, digest in (("EXPECTED_ARCHIVE_SHA256", _sha(archive)), ("EXPECTED_HELPER_SHA256", _sha(helper))):
        old = name + ' = ""'
        if source.count(old) != 1:
            raise ValueError("notebook needs exactly one empty transfer-digest placeholder")
        source = source.replace(old, name + " = " + repr(digest))
    configuration["source"] = source.splitlines(keepends=True)
    target_notebook = destination / "colab_own_context.ipynb"
    target_notebook.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    guide = destination / "START_HERE_FA.md"
    guide.write_bytes((ROOT / "notebooks/own_context_colab_guide_fa.md").read_bytes())
    manifest = {"schema_version": 1, "purpose": "own-context-colab-development-handoff-not-main-training",
        "producer_commit": PRODUCER_COMMIT, "producer_source_sha256": PRODUCER_SOURCE_SHA256,
        "own_context_protocol_sha256": PROTOCOL_SHA256, "scenario_protocol_sha256": SCENARIOS_SHA256,
        "files": {p.name: _sha(p) for p in (archive, helper, target_notebook, guide)},
        "producer_archive_excludes_new_handoff_files": True,
        "helper_identity": "separate SHA256; orchestration only, no model updates or source rewriting",
        "research_training_started": False, "main_training_started": False, "test_split_accessed": False}
    with (destination / "manifest.json").open("x", encoding="utf-8", newline="\n") as output:
        json.dump(manifest, output, indent=2, allow_nan=False)
        output.write("\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = build_bundle(args.output_dir)
    print(json.dumps({"output": str(args.output_dir), "producer_commit": manifest["producer_commit"],
        "producer_source_sha256": manifest["producer_source_sha256"], "training_started": False}, indent=2))


if __name__ == "__main__":
    main()
