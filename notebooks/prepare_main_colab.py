"""Build the offline, smoke-only handoff from the fixed research tree and separate reviewed driver."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from textwrap import dedent
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from experiments.colab_source import _source_sha256

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "48cb81dc1a68112da8c3397e3a079d2e52038a53"
PLAN = "22544dee994529ee77434318e219fda309360bf30dee46938b0de5cec418fffb"
CORE = "59073e9abf61b8e5a9adbe43170e45fc20ff3880c74f4aceb6127b065827d771"
NOTEBOOK = "colab_overlap_48cb81d.ipynb"
DRIVER = ("protocol.py", "protocol_v1.json", "rehearsal.py")


def _files():
    raw = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=zip", COMMIT,
                                   "--", "src", "experiments",
                                   "AGENTS.md", "README.md", "pyproject.toml"], cwd=ROOT)
    with ZipFile(BytesIO(raw)) as archive:
        files = {f: archive.read(f) for f in archive.namelist()
                 if f.endswith(".py") or f in {"AGENTS.md", "README.md", "pyproject.toml"}
                 or (f.startswith("experiments/configs/") and f.endswith(".json"))}
    if _source_sha256(files) != CORE:
        raise ValueError("archive source mismatch")
    for name in DRIVER:
        relative = "experiments/colab_main/" + name
        files[relative] = (ROOT / relative).read_text(encoding="utf-8").encode()
    obj = json.loads(files["experiments/colab_main/protocol_v1.json"])
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if sha256(canonical.encode()).hexdigest() != PLAN or obj["candidate_commit"] != COMMIT:
        raise ValueError("protocol mismatch")
    for path, key in obj["files"].items():
        if sha256(files[path]).hexdigest() != key:
            raise ValueError("unapproved actor or scenario configuration")
    return files


def _cell(name, source, markdown=False):
    cell = dict(id=name, cell_type="markdown" if markdown else "code",
                source=dedent(source).strip().splitlines(keepends=True), metadata={})
    if not markdown:
        cell.update(execution_count=None, outputs=[])
    return cell


def notebook(archive_hash):
    cells = [
        _cell("intro", """
            # بررسی نسخهٔ تک‌مدلی QR-DQN + CVaR
            **فعلاً فقط دو سلول کد اول را اجرا کن.** فایل `source.zip` کنار نوت‌بوک را
            در پنل Files به `/content/source.zip` بفرست. فایل را باز نکن.
            این نوت‌بوک آموزش اصلی را اجرا نمی‌کند. شماره‌ها مربوط به سلول‌های کد هستند.
        """, True),
        _cell("config", f"""
            # ۱. مسیر و شناسه‌های ثابت
            import hashlib, json, os, subprocess, sys, tempfile
            from pathlib import Path
            from zipfile import ZipFile

            COMMIT = {COMMIT!r}
            EXPECTED_ZIP = {archive_hash!r}
            PLAN = {PLAN!r}
            CORE = {CORE!r}
            ARCHIVE = Path("/content/source.zip")
            DRIVE = Path("/content/drive/MyDrive")
            OUTPUT = DRIVE / "risk-aware-v2x" / ("candidate-48cb81d-" + EXPECTED_ZIP[:12])
            READY = DRIVE_READY = False
            print(COMMIT, PLAN)
        """),
        _cell("verified-plan", """
            # ۲. کنترل یکپارچگی و نمایش پروتکل
            READY = DRIVE_READY = False
            def project(stage):
                if stage != "plan" and not (READY and DRIVE_READY and DRIVE.is_dir()):
                    raise RuntimeError("Run cells 1, 2 and 3 first.")
                if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED_ZIP:
                    raise ValueError("Wrong source.zip. Upload the matching archive unchanged.")
                with tempfile.TemporaryDirectory() as work:
                    root = Path(work) / "candidate"
                    with ZipFile(ARCHIVE) as z:
                        code = z.read("risk-aware-vehicular-edge-computing-" + COMMIT + "/experiments/colab_source.py")
                    verifier = {"__name__": "offline_verifier"}
                    exec(code, verifier)
                    verifier["extract_source_archive"](ARCHIVE, root, expected_commit=COMMIT, expected_source_sha256=CORE)
                    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (root / "src", root))))
                    command = [sys.executable, "-B", "-m", "experiments.colab_main.rehearsal", stage]
                    if stage != "plan":
                        command.extend(["--root", str(OUTPUT)])
                    process = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
                    if process.returncode:
                        raise RuntimeError(process.stdout + process.stderr)
                    report = json.loads(process.stdout)
                    if (report["protocol_sha256"] != PLAN or report["candidate"] != COMMIT
                            or report["main_training_started"] or report["test_split_accessed"]):
                        raise ValueError("Unexpected protocol or execution scope")
                    return report

            preflight = project("plan")
            READY = preflight["planning_only"] and not preflight["training_started"]
            print(json.dumps(preflight, indent=2))
        """),
        _cell("smoke-info", """
            ### فقط پس از بررسی خروجی سلول ۲
            برای آزمون فنی، در هر سلول بعدی مقدار کلید همان سلول را به `True` تغییر بده.
            در صورت قطع ارتباط، سلول‌های ۱ تا ۳ را با همین فایل‌ها اجرا کن و از آخرین مرحله ادامه بده.
            اجرای دوبارهٔ سلول‌های ۴ و ۵ نتیجهٔ سالم قبلی را می‌خواند.
        """, True),
        _cell("mount", """
            # ۳. اتصال Drive
            CONNECT_DRIVE = False
            if CONNECT_DRIVE:
                if not READY:
                    raise RuntimeError("Verify the plan first.")
                from google.colab import drive
                drive.mount("/content/drive")
                DRIVE_READY = DRIVE.is_dir()
                if not DRIVE_READY:
                    raise RuntimeError("MyDrive is unavailable.")
                print(OUTPUT)
        """),
        _cell("smoke-first", """
            # ۴. دو اپیزود آزمایشی مستقل
            RUN_FIRST = False
            if RUN_FIRST:
                print(json.dumps(project("first"), indent=2))
        """),
        _cell("smoke-resume", """
            # ۵. بازیابی از Drive و ادامه تا اپیزود چهارم
            RUN_RESUME = False
            if RUN_RESUME:
                print(json.dumps(project("resume"), indent=2))
        """),
        _cell("smoke-verify", """
            # ۶. مقایسه با اجرای بدون وقفه، کنترل مقصدها و دریافت خروجی
            VERIFY_EXPORT = False
            if VERIFY_EXPORT:
                result = project("verify")
                print(json.dumps(result, indent=2))
                from google.colab import files
                files.download(result["archive"])
        """),
    ]
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})


def build(output):
    files = _files()
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "source.zip"
    with ZipFile(archive, "x") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(f"risk-aware-vehicular-edge-computing-{COMMIT}/{name}")
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
    nb = notebook(sha256(archive.read_bytes()).hexdigest())
    (output / NOTEBOOK).write_text(json.dumps(nb, ensure_ascii=False, indent=1)+"\n", encoding="utf-8", newline="\n")
    (output / "protocol_v1.json").write_bytes(files["experiments/colab_main/protocol_v1.json"])
    guide = (ROOT / "notebooks" / "main_candidate_fa.md").read_text(encoding="utf-8")
    (output / "START_HERE_FA.md").write_text(guide, encoding="utf-8", newline="\n")
    report = dict(candidate_commit=COMMIT, source_sha256=CORE, protocol_sha256=PLAN,
                  purpose="synthetic-replication-plan-and-smoke-only",
                  hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())},
                  driver={f: sha256(files["experiments/colab_main/"+f]).hexdigest() for f in DRIVER},
                  main_training_started=False, test_split_accessed=False)
    (output / "manifest.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(build(parser.parse_args().output), indent=2))
