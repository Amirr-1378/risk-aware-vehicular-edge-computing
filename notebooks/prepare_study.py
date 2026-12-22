"""Build a self-contained study bundle without running a study or mounting Drive."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from experiments.colab_main import study
from experiments.sv_load_protocol import digest
from notebooks import prepare_main_colab as base
from notebooks.prepare_main_colab import _cell

NOTEBOOK = "colab_main_overlap_v1.ipynb"
SOURCE = "main_source.zip"
EXTRA = ("reporting_v2.json", "reporting.py", "training.py", "cases.py", "results.py", "study.py")


def notebook(archive_hash, plan_hash):
    cells = [
        _cell("intro", """
            # مطالعهٔ اصلی QR-DQN + CVaR
            **در اولین اجرا فقط سلول‌های کد ۱ و ۲ را به ترتیب اجرا کن.**
            محیط CPU و فایل `main_source.zip` کنار همین نوت‌بوک لازم‌اند.
            از Run all استفاده نکن. هر پوشهٔ Drive فقط یک اجراکننده داشته باشد.
        """, True),
        _cell("config", f"""
            # ۱. مسیر و شناسه‌های بستهٔ اصلی
            import hashlib, json, os, subprocess, sys, tempfile
            from pathlib import Path
            from zipfile import ZipFile

            ARCHIVE = Path("/content/{SOURCE}")
            DRIVE = Path("/content/drive/MyDrive")
            EXPECTED_ZIP = {archive_hash!r}
            COMMIT = {base.COMMIT!r}
            CORE = {base.CORE!r}
            PLAN = {plan_hash!r}
            READY = DRIVE_READY = False
            print(COMMIT, PLAN)
        """),
        _cell("plan", """
            # ۲. بررسی یکپارچگی و نمایش برنامه، بدون آموزش
            READY = DRIVE_READY = False

            def project(stage, *args):
                if stage != "plan" and not (READY and DRIVE_READY and DRIVE.is_dir()):
                    raise RuntimeError("Run cells 1, 2 and 3 first.")
                if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED_ZIP:
                    raise ValueError("Wrong main_source.zip. Use the original matching package.")
                with tempfile.TemporaryDirectory() as work:
                    with ZipFile(ARCHIVE) as archive:
                        code = archive.read(f"risk-aware-vehicular-edge-computing-{COMMIT}/experiments/colab_source.py")
                    verifier = {"__name__": "offline_verifier"}
                    exec(code, verifier)
                    root = verifier["extract_source_archive"](ARCHIVE, Path(work) / "study",
                        expected_commit=COMMIT, expected_source_sha256=CORE)
                    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (root / "src", root))))
                    cmd = [sys.executable, "-B", "-u", "-m", "experiments.colab_main.study",
                           stage, "--archive", str(ARCHIVE)]
                    if stage != "plan":
                        cmd += ["--root", str(OUTPUT), "--confirm", SESSION, *map(str, args)]
                    lines = []
                    with subprocess.Popen(cmd, cwd=root, env=env, text=True, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT) as proc:
                        for line in proc.stdout:
                            if line.startswith(("Seed ", "Saved ")):
                                print(line.rstrip(), flush=True)
                            else:
                                lines.append(line)
                    if proc.returncode:
                        raise RuntimeError("".join(lines))
                    result = json.loads("".join(lines))
                    if result["test_split_accessed"] or (stage != "plan" and result["session_sha256"] != SESSION):
                        raise ValueError("Unexpected session")
                    return result

            preflight = project("plan")
            if (not preflight["planning_only"] or preflight["main_training_started"]
                    or preflight["protocol_sha256"] != PLAN or preflight["archive_sha256"] != EXPECTED_ZIP
                    or preflight["candidate"] != COMMIT or len(preflight["metrics"]) != 6):
                raise ValueError("Plan mismatch")
            SESSION = preflight["session_sha256"]
            OUTPUT = DRIVE / "risk-aware-v2x" / preflight["directory"]
            READY = True
            print(json.dumps(preflight, indent=2))
        """),
        _cell("pause", """
            **اینجا توقف کن و خروجی سلول ۲ را بررسی کن.**
            سلول ۴ آموزش اصلی را آغاز می‌کند. پس از تأیید، هر مرحله را جداگانه فعال کن.
            برای ادامه پس از قطع اتصال، با همین دو فایل از سلول ۱ شروع کن.
        """, True),
        _cell("drive", """
            # ۳. اتصال به Drive پس از تأیید برنامه
            CONNECT_DRIVE = False
            if CONNECT_DRIVE:
                if not READY:
                    raise RuntimeError("Verify the plan first.")
                from google.colab import drive
                drive.mount("/content/drive")
                DRIVE_READY = DRIVE.is_dir()
                if not DRIVE_READY:
                    raise RuntimeError("Drive unavailable")
                print(OUTPUT)
        """),
        _cell("train", """
            # ۴. آموزش اصلی یک مدل تا شمارهٔ اپیزود مشخص
            RUN_TRAINING = False
            MODEL_INDEX = 1  # 1 ... 5
            TARGET_EPISODES = 10  # 10, 100, 500
            if RUN_TRAINING:
                if not 1 <= MODEL_INDEX <= 5 or TARGET_EPISODES not in (10, 100, 500):
                    raise ValueError("Check model and episode target")
                seed = preflight["agent_seeds"][MODEL_INDEX - 1]
                if input(f"Start or resume MAIN training for seed {seed}? Type TRAIN: ") == "TRAIN":
                    result = project("train", "--seed", seed, "--target", TARGET_EPISODES)
                    print(json.dumps(result, indent=2))
        """),
        _cell("evaluate", """
            # ۵. ارزیابی جفت‌شده، فقط پس از تکمیل هر پنج مدل
            RUN_EVALUATION = False
            TARGET_CASES = 40  # 40, 80, ... 560
            if RUN_EVALUATION:
                result = project("evaluate", "--target", TARGET_CASES)
                print(json.dumps(result, indent=2))
        """),
        _cell("export", """
            # ۶. اعتبارسنجی، گزارش شش معیار و دریافت آرشیو
            RUN_EXPORT = False
            if RUN_EXPORT:
                result = project("export")
                print(json.dumps(result, indent=2))
                from google.colab import files
                files.download(result["archive"])
        """),
    ]
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})


def build(output):
    files = base._files()
    for name in EXTRA:
        relative = "experiments/colab_main/" + name
        files[relative] = (base.ROOT / relative).read_text(encoding="utf-8").encode()
    plan = study.study_plan()
    output.mkdir(parents=True, exist_ok=False)
    archive = output / SOURCE
    with ZipFile(archive, "x") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(f"risk-aware-vehicular-edge-computing-{base.COMMIT}/{name}")
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
    nb = notebook(sha256(archive.read_bytes()).hexdigest(), digest(plan))
    for name, obj in ((NOTEBOOK, nb), ("study_plan.json", plan)):
        (output / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                  encoding="utf-8", newline="\n")
    guide = (base.ROOT / "notebooks" / "study_fa.md").read_text(encoding="utf-8")
    (output / "START_HERE_FA.md").write_text(guide, encoding="utf-8", newline="\n")
    manifest = dict(candidate_commit=base.COMMIT, source_sha256=base.CORE, protocol_sha256=digest(plan),
                    parent_protocol_sha256=base.PLAN, reporting_sha256=plan["reporting_sha256"],
                    files={f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(output.iterdir())},
                    driver={name: sha256(files["experiments/colab_main/" + name]).hexdigest()
                            for name in base.DRIVER + EXTRA}, main_training_started=False, test_split_accessed=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(build(parser.parse_args().output), indent=2))
