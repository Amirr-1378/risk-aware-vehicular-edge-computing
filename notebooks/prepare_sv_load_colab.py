"""Build the SV-load Colab notebook and source ZIP from an immutable commit."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from textwrap import dedent
from zipfile import ZipFile

from experiments.colab_source import _source_sha256


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_SHA256 = "d3ded079da578674a6b31bb49996454232e92c0ec8acfc5688e6533392c8653f"
NOTEBOOK = "colab_sv_load_mixture.ipynb"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cell(identifier, contents, *, markdown=False):
    cell = {"id": identifier, "cell_type": "markdown" if markdown else "code",
            "source": dedent(contents).strip().splitlines(keepends=True), "metadata": {}}
    if not markdown:
        cell.update(execution_count=None, outputs=[])
    return cell


def _notebook(commit, source_sha, zip_sha, verifier):
    tag = commit[:8]
    intro = _cell("intro", """
        # Colab – آزمایش بار داخلی SV
        برای اولین نوبت فقط سلول‌های ۱ و ۲ را اجرا کنید. فایل `source.zip` کنار این
        نوت‌بوک را در پنل Files به `/content/source.zip` بارگذاری کنید.
        فعال‌کردن Drive، آزمون کوچک و مطالعه در سلول‌های جداست.
        """, markdown=True)
    configuration = _cell("configuration", f"""
        # ۱. هویت بسته و مسیرها
        from pathlib import Path
        import hashlib
        import json
        import os
        import subprocess
        import sys

        EXPECTED_COMMIT = {commit!r}
        EXPECTED_SOURCE = {source_sha!r}
        EXPECTED_ARCHIVE = {zip_sha!r}
        EXPECTED_PLAN = {PROTOCOL_SHA256!r}
        ARCHIVE_PATH = Path("/content/source.zip")
        SOURCE_ROOT = Path("/content/risk-aware-v2x-sv-load-{tag}")
        DRIVE_ROOT = Path("/content/drive/MyDrive")
        OUTPUT_ROOT = DRIVE_ROOT / "risk-aware-v2x" / "sv-load-mixture-{tag}"
        READY = False
        DRIVE_READY = False
        """)
    verify = _cell("preflight-and-plan", f"""
        # ۲. تأیید فایل، پیش‌نیازها و طرح
        if hashlib.sha256(ARCHIVE_PATH.read_bytes()).hexdigest() != EXPECTED_ARCHIVE:
            raise ValueError("This source.zip belongs to a different package.")
        verifier = {{"__name__": "sv_load_archive_verifier"}}
        exec({verifier!r}, verifier)
        verifier["extract_source_archive"](ARCHIVE_PATH, SOURCE_ROOT,
            expected_commit=EXPECTED_COMMIT, expected_source_sha256=EXPECTED_SOURCE)

        def project(module, *arguments):
            environment = dict(os.environ)
            environment["PYTHONPATH"] = os.pathsep.join(map(str, (SOURCE_ROOT / "src", SOURCE_ROOT)))
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            process = subprocess.run([sys.executable, "-m", module, *map(str, arguments)],
                cwd=SOURCE_ROOT, env=environment, capture_output=True, text=True)
            if process.returncode:
                raise RuntimeError(process.stdout + process.stderr)
            return json.loads(process.stdout)

        preflight = project("experiments.runtime_preflight", "--require-learning")
        plan = project("experiments.sv_load_training_plan", "--plan")
        if not preflight["ok"] or preflight["provenance"]["source_sha256"] != EXPECTED_SOURCE:
            raise ValueError("The runtime or scientific source does not match the setup.")
        if plan["protocol_sha256"] != EXPECTED_PLAN or not plan["planning_only"]:
            raise ValueError("The training protocol does not match the reviewed plan.")
        READY = True
        print(json.dumps({{"preflight": preflight, "plan": {{
            key: plan[key] for key in ("protocol_sha256", "agent_seeds", "model_chains",
                "training_episodes_per_chain", "planned_learned_validation_rollouts",
                "planned_total_rollouts", "training_started", "test_split_accessed")
            }}}}, indent=2))
        """)
    mount = _cell("mount-drive", """
        # ۳. اتصال Drive
        MOUNT_DRIVE = False
        if MOUNT_DRIVE:
            if not READY:
                raise RuntimeError("Run cell 2 first.")
            from google.colab import drive
            drive.mount("/content/drive")
            DRIVE_READY = DRIVE_ROOT.is_dir()
            if not DRIVE_READY:
                raise RuntimeError("MyDrive is unavailable.")
            print(OUTPUT_ROOT)
        """)
    smoke = _cell("runtime-smoke", """
        # ۴. آزمون کوچک و آزمون ادامه از checkpoint
        RUN_SMOKE = False
        SMOKE_RESUME = False

        def run_session(mode, arm, seed, resume, cap):
            if not READY or not DRIVE_READY or not DRIVE_ROOT.is_dir():
                raise RuntimeError("Complete the verified setup and Drive mount first.")
            if project("experiments.runtime_preflight", "--require-learning")["provenance"]["source_sha256"] != EXPECTED_SOURCE:
                raise ValueError("Scientific source changed after setup.")
            arguments = ["--mode", mode, "--arm", arm, "--agent-seed", seed,
                         "--output-root", OUTPUT_ROOT, "--max-additional-episodes", cap]
            if resume:
                arguments.append("--resume")
            return project("experiments.run_sv_load_training_session", *arguments)

        if RUN_SMOKE:
            result = run_session("smoke", "nominal_sv_mixture", 11, SMOKE_RESUME, 2)
            fields = ("mode", "status", "completed_training_episodes", "completed_validation_episodes",
                      "gradient_updates", "checkpoint", "initial_model_sha256", "model_sha256",
                      "last_commit_sha256", "study_protocol_sha256", "main_training_started", "test_split_accessed")
            print(json.dumps({key: result[key] for key in fields}, indent=2))
        """)
    study = _cell("development-study", """
        # ۵. مطالعهٔ توسعه‌ای پس از بررسی آزمون کوچک
        RUN_STUDY = False
        STUDY_ARM = "nominal_only"
        AGENT_SEED = 11
        STUDY_RESUME = False
        MAX_ADDITIONAL_EPISODES = 10

        if RUN_STUDY:
            result = run_session("study", STUDY_ARM, AGENT_SEED, STUDY_RESUME, MAX_ADDITIONAL_EPISODES)
            print(json.dumps(result, indent=2))
        """)
    return {"cells": [intro, configuration, verify, mount, smoke, study],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def build_bundle(destination, commit):
    """Package one exact commit and bind the archived configuration with the ZIP hash."""
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("provide a full lowercase Git commit SHA")
    git = ["git", "-c", "safe.directory=" + ROOT.as_posix()]
    revision = subprocess.check_output([*git, "rev-parse", commit + "^{commit}"], cwd=ROOT, text=True).strip()
    if revision != commit:
        raise ValueError("requested commit could not be resolved")
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    archive = destination / "source.zip"
    prefix = f"risk-aware-vehicular-edge-computing-{commit}/"
    subprocess.run([*git, "archive", "--format=zip", "--prefix=" + prefix, "--output=" + str(archive), commit],
                   cwd=ROOT, check=True)
    with ZipFile(archive) as source:
        files = {path[len(prefix):]: source.read(path) for path in source.namelist() if not path.endswith("/")}
    verifier = files["experiments/colab_source.py"].decode("utf-8")
    runner = files["experiments/run_sv_load_training_session.py"].decode("utf-8")
    if PROTOCOL_SHA256 not in runner:
        raise ValueError("archived session driver is not for the declared protocol")
    source_sha = _source_sha256(files)
    notebook = destination / NOTEBOOK
    notebook.write_text(json.dumps(_notebook(commit, source_sha, _sha(archive), verifier),
                                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    guide = destination / "START_HERE_FA.md"
    guide.write_bytes(files["notebooks/sv_load_colab_guide_fa.md"])
    manifest = {"schema_version": 1, "purpose": "sv-load-mixture-colab-handoff-not-training",
                "producer_commit": commit, "producer_source_sha256": source_sha,
                "study_protocol_sha256": PROTOCOL_SHA256,
                "files": {p.name: _sha(p) for p in (archive, notebook, guide)},
                "training_started": False, "main_training_started": False, "test_split_accessed": False}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build_bundle(args.output_dir, args.commit), indent=2))


if __name__ == "__main__":
    main()
