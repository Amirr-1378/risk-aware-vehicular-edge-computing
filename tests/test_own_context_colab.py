"""Pinned Colab handoff, opt-in execution, separate smoke budget and cold study."""

import ast
import builtins
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from notebooks import own_context_colab as handoff
from notebooks.prepare_own_context_colab import build_bundle

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/colab_own_context.ipynb"
HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))


def cells(path=NOTEBOOK):
    return {cell["id"]: "".join(cell["source"]) for cell in json.loads(path.read_text(encoding="utf-8"))["cells"] if cell["cell_type"] == "code"}


def configuration():
    namespace = {}
    exec(cells()["configuration"], namespace)
    return namespace


class OwnContextColabNotebookTests(unittest.TestCase):
    def test_cells_compile_output_empty_and_all_actions_default_off(self):
        record = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(record["nbformat"], 4)
        self.assertEqual(len({c["id"] for c in record["cells"]}), len(record["cells"]))
        for cell in record["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                compile("".join(cell["source"]), cell["id"], "exec")
        ns = configuration()
        for flag in ("RUN_TESTS", "MOUNT_DRIVE", "RUN_SMOKE", "RUN_VERIFY_SMOKE", "RUN_STUDY", "RUN_REFERENCES", "RUN_EXPORT", "RUN_COLLECTION", "DOWNLOAD", "PREFLIGHT_READY", "PLAN_READY", "DRIVE_READY", "SMOKE_VERIFIED", "RESUME", "SMOKE_RESUME"):
            self.assertIs(ns[flag], False)
        self.assertEqual(ns["EXPECTED_COMMIT"], handoff.PRODUCER_COMMIT)
        self.assertEqual(ns["EXPECTED_SOURCE_SHA256"], handoff.PRODUCER_SOURCE_SHA256)
        self.assertEqual(ns["EXPECTED_ARCHIVE_SHA256"], "")
        self.assertEqual(ns["EXPECTED_HELPER_SHA256"], "")
        self.assertEqual(ns["SMOKE_MAX_ADDITIONAL_EPISODES"], 1)
        self.assertEqual(ns["MAX_ADDITIONAL_EPISODES"], 10)

    def test_default_action_cells_never_call_helper_mount_download_or_subprocess(self):
        ns = configuration()
        helper = Mock()
        ns["HANDOFF"] = helper
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.startswith("google.colab"):
                raise AssertionError("no Drive/download by default")
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=guarded), patch("subprocess.run") as run, patch("builtins.print"):
            for name in ("offline-checks", "drive-opt-in", "smoke-opt-in", "verify-smoke-opt-in", "study-opt-in", "references-opt-in", "export-opt-in", "download-opt-in", "collection-opt-in"):
                exec(cells()[name], ns)
        self.assertEqual(helper.mock_calls, [])
        run.assert_not_called()

    def test_embedded_source_verifier_is_exact_and_setup_checks_do_not_train(self):
        parsed = ast.parse(cells()["verified-source"])
        assignment = next(n for n in parsed.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SOURCE_HELPER_CODE" for t in n.targets))
        self.assertEqual(ast.literal_eval(assignment.value), (ROOT / "experiments/colab_source.py").read_text(encoding="utf-8"))
        ns = configuration()
        ns.update(RUN_TESTS=True, REPO=ROOT, sys=sys)
        with patch("subprocess.run") as run:
            exec(cells()["offline-checks"], ns)
        self.assertEqual([c.args[0][-2] for c in run.call_args_list], ["test_colab_source.py", "test_runtime_preflight.py"])
        self.assertTrue(all(c.kwargs["check"] for c in run.call_args_list))

    def test_source_bootstrap_rejects_missing_hash_or_stale_imports_before_extraction(self):
        ns = configuration()
        with self.assertRaisesRegex(RuntimeError, "fresh runtime"):
            exec(cells()["verified-source"], ns)


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies for metadata and handoff tests")
class OwnContextHandoffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.drive = self.root / "drive"
        self.drive.mkdir()
        self.patch_drive = patch.object(handoff, "DRIVE_ROOT", self.drive)
        self.patch_drive.start()
        self.addCleanup(self.patch_drive.stop)
        # These mocked handoff executions represent the historical bundle.
        # The separate clean-process tests exercise its real source check.
        producer = patch("experiments.provenance.source_provenance", return_value={
            "source_sha256": handoff.PRODUCER_SOURCE_SHA256,
            "git_commit": handoff.PRODUCER_COMMIT,
            "git_dirty": False,
        })
        producer.start()
        self.addCleanup(producer.stop)
        from experiments.runtime_preflight import collect_preflight
        self.ns = configuration()
        self.ns.update(PREFLIGHT_READY=True, PREFLIGHT=collect_preflight(require_learning=True),
            MOUNT_DRIVE=True, DRIVE_READY=True, EXPORT_DIRECTORY=str(self.root),
            SMOKE_OUTPUT_ROOT=str(self.drive / "runtime-check"), STUDY_OUTPUT_ROOT=str(self.drive / "study"))
        handoff.prepare(self.ns)

    def fake_result(self):
        return {"status": "incomplete", "completed_training_episodes": 1, "planned_training_episodes": 4,
            "completed_budget_points": [], "planned_budget_points": [4], "completed_validation_episodes": 0,
            "planned_validation_episodes": 4, "training_slots": 200, "seen_transitions": 20,
            "gradient_updates": 0, "checkpoint": "steps/000001/agent.pt", "model_sha256": "a" * 64,
            "main_training_started": False, "test_split_accessed": False}

    def proof(self):
        return {"contract": {"source_sha256": handoff.PRODUCER_SOURCE_SHA256,
            "runtime_identity": self.ns["PREFLIGHT"]["runtime_identity"], "representation_variant": "own_issued_context",
            "algorithm": "qr_dqn_cvar", "agent_seed": 11}, "progress": {"status": "complete"},
            "entries": [{"metadata": {"gradient_updates": 30}}]}

    def test_preparation_is_metadata_only_and_small_plan_preserves_learning_controls(self):
        from dataclasses import asdict
        with patch("risk_aware_v2x.agents.neural.NeuralCostAgent.__init__", side_effect=AssertionError("no learner")), \
             patch("risk_aware_v2x.scenarios.generate_scenario", side_effect=AssertionError("no scene")):
            result = handoff.prepare(self.ns)
        self.assertEqual(result["study"]["total_physical_episode_executions"], 7360)
        self.assertEqual(result["runtime_check"]["physical_episode_executions"], 8)
        self.assertEqual(result["runtime_check"]["model_chains"], 1)
        before, after = asdict(self.ns["OWN_PROTOCOL"].learning), asdict(self.ns["SMOKE_PROTOCOL"].learning)
        self.assertEqual({k for k in before if before[k] != after[k]}, {"revision", "training_episodes", "validation_cases", "agent_seeds"})
        self.assertNotEqual(self.ns["OWN_PROTOCOL"].fingerprint, self.ns["SMOKE_PROTOCOL"].fingerprint)

    def test_action_preconditions_fail_before_driver_and_output(self):
        with patch("experiments.run_own_context_session.run_own_context_session") as run:
            for missing in ("PREFLIGHT_READY", "PLAN_READY", "MOUNT_DRIVE", "DRIVE_READY"):
                ns = dict(self.ns, RUN_SMOKE=True)
                ns[missing] = False
                with self.subTest(missing=missing), self.assertRaises(RuntimeError):
                    handoff.run_smoke(ns)
            ns = dict(self.ns, RUN_SMOKE=True, RUN_STUDY=True)
            with self.assertRaisesRegex(ValueError, "one execution"):
                handoff.run_smoke(ns)
            ns = dict(self.ns, RUN_SMOKE=True, SMOKE_OUTPUT_ROOT=self.ns["STUDY_OUTPUT_ROOT"])
            with self.assertRaisesRegex(ValueError, "disjoint"):
                handoff.run_smoke(ns)
            ns = dict(self.ns, RUN_SMOKE=True, STUDY_OUTPUT_ROOT=str(self.root / "outside-drive"))
            with self.assertRaisesRegex(ValueError, "MyDrive"):
                handoff.run_smoke(ns)
            run.assert_not_called()
        self.assertEqual(list(self.drive.iterdir()), [])

    def test_source_or_runtime_change_blocks_execution(self):
        self.ns["RUN_SMOKE"] = True
        with patch("experiments.run_own_context_session.run_own_context_session") as run:
            with patch("experiments.provenance.source_provenance", return_value={"source_sha256": "0" * 64}), self.assertRaisesRegex(ValueError, "source"):
                handoff.run_smoke(self.ns)
            identity = {**self.ns["PREFLIGHT"]["runtime_identity"], "torch_version": "changed"}
            with patch("experiments.runtime_preflight.runtime_identity", return_value=identity), self.assertRaisesRegex(ValueError, "Runtime"):
                handoff.run_smoke(self.ns)
            run.assert_not_called()

    def test_small_invocation_and_explicit_resume_only_use_separate_protocol(self):
        self.ns["RUN_SMOKE"] = True
        with patch("experiments.run_own_context_session.run_own_context_session", return_value=self.fake_result()) as run:
            handoff.run_smoke(self.ns)
            self.assertEqual(run.call_args.kwargs["protocol"], self.ns["SMOKE_PROTOCOL"])
            self.assertEqual(run.call_args.kwargs["max_additional_episodes"], 1)
            self.assertIs(run.call_args.kwargs["resume"], False)
            self.assertTrue(run.call_args.kwargs["output_directory"].is_relative_to(Path(self.ns["SMOKE_OUTPUT_ROOT"])))
            self.ns["SMOKE_RESUME"] = True
            handoff.run_smoke(self.ns)
            self.assertIs(run.call_args.kwargs["resume"], True)

    def test_study_rechecks_actual_smoke_proof_and_cannot_warm_start_from_it(self):
        self.ns.update(RUN_STUDY=True, SMOKE_VERIFIED=True)
        for change in (lambda p: p["progress"].update(status="incomplete"),
                       lambda p: p["contract"].update(source_sha256="0" * 64),
                       lambda p: p["contract"].update(representation_variant="zero_context"),
                       lambda p: p["entries"][-1]["metadata"].update(gradient_updates=0)):
            proof = copy.deepcopy(self.proof())
            change(proof)
            with patch("experiments.own_context_results.verify_own_context_session", return_value=proof), \
                 patch("experiments.run_own_context_session.run_own_context_session") as run, self.assertRaises(ValueError):
                handoff.run_study(self.ns)
            run.assert_not_called()
        with patch("experiments.own_context_results.verify_own_context_session", return_value=self.proof()), \
             patch("experiments.run_own_context_session.run_own_context_session", return_value=self.fake_result()) as run:
            handoff.run_study(self.ns)
            options = run.call_args.kwargs
            self.assertEqual(options["protocol"], self.ns["OWN_PROTOCOL"])
            self.assertIs(options["resume"], False)
            self.assertEqual(set(options), {"output_directory", "protocol", "scenarios", "variant", "algorithm", "agent_seed", "resume", "max_additional_episodes"})
            self.assertFalse(options["output_directory"].is_relative_to(Path(self.ns["SMOKE_OUTPUT_ROOT"])))

    def test_shared_references_use_full_fixed_plan_and_fresh_reference_directory(self):
        self.ns["RUN_REFERENCES"] = True
        report = {"purpose": "own-issued-context-fixed-references-not-training", "physical_episode_executions": 400,
            "source_sha256": handoff.PRODUCER_SOURCE_SHA256, "training_executed": False,
            "main_training_started": False, "test_split_accessed": False}
        with patch("experiments.own_context_results.verify_own_context_session", return_value=self.proof()), \
             patch("experiments.run_own_context_session.run_own_context_references", return_value=report) as run:
            self.assertEqual(handoff.run_references(self.ns)["physical_episode_executions"], 400)
            self.assertEqual(run.call_args.kwargs["protocol"], self.ns["OWN_PROTOCOL"])
            self.assertEqual(run.call_args.kwargs["output_directory"], Path(self.ns["STUDY_OUTPUT_ROOT"]) / "references")

    def test_read_only_collection_of_empty_study_creates_no_input_or_performance_rows(self):
        self.ns["RUN_COLLECTION"] = True
        with patch("torch.load", side_effect=AssertionError("no tensor loading")), \
             patch("experiments.run_own_context_session.own_context_episode", side_effect=AssertionError("no episodes")):
            result = handoff.collect(self.ns)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual((result["completed_chains"], result["planned_chains"], result["model_rows"]), (0, 12, 0))
        self.assertFalse(Path(self.ns["STUDY_OUTPUT_ROOT"]).exists())
        self.assertTrue(Path(result["markdown"]).is_file())

    def test_export_rejects_foreign_source_before_writing_and_uses_fresh_archives(self):
        self.ns["RUN_EXPORT"] = True
        directory = Path(self.ns["SMOKE_OUTPUT_ROOT"]) / "own_issued_context/qr_dqn_cvar/seed-11"
        directory.mkdir(parents=True)
        contract = directory / "contract.json"
        identity = {"source_sha256": "0" * 64, "runtime_identity": self.ns["PREFLIGHT"]["runtime_identity"]}
        contract.write_text(json.dumps(identity))
        with patch("experiments.own_context_artifacts.export_own_context_artifact") as export, self.assertRaisesRegex(ValueError, "different producer"):
            handoff.export_result(self.ns)
        export.assert_not_called()
        identity["source_sha256"] = handoff.PRODUCER_SOURCE_SHA256
        contract.write_text(json.dumps(identity))
        def fake_export(source, archive, **options):
            archive.write_bytes(b"fixture")
            return {"archive": str(archive), "identity": identity}
        with patch("experiments.own_context_artifacts.export_own_context_artifact", side_effect=fake_export) as export:
            first = handoff.export_result(self.ns)
            second = handoff.export_result(self.ns)
        self.assertNotEqual(first["archive"], second["archive"])
        self.assertEqual(export.call_args.kwargs["protocol"], self.ns["SMOKE_PROTOCOL"])
        self.assertTrue(Path(first["archive"]).with_suffix(".receipt.json").is_file())
        self.assertTrue(Path(second["archive"]).with_suffix(".receipt.json").is_file())


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies for metadata-only bundle bootstrap")
class OwnContextBundleTests(unittest.TestCase):
    def test_bad_transfer_digests_fail_in_clean_process_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            bundle = base / "handoff"
            build_bundle(bundle)
            script = '''import json,sys
from pathlib import Path
base=Path(sys.argv[1]); mode=sys.argv[2]; destination=base.parent/('bad-source-'+mode)
n=json.loads((base/'colab_own_context.ipynb').read_text(encoding='utf-8'))
sources={c['id']:''.join(c['source']) for c in n['cells'] if c['cell_type']=='code'}
ns={};exec(sources['configuration'],ns)
ns.update(ARCHIVE_PATH=str(base/'source.zip'),HELPER_PATH=str(base/'own_context_colab.py'),SOURCE_DESTINATION=str(destination))
ns['EXPECTED_'+mode+'_SHA256']='0'*64
try:exec(sources['verified-source'],ns)
except ValueError as error:assert 'checksum' in str(error)
else:raise AssertionError('bad checksum accepted')
assert not destination.exists() and 'experiments' not in sys.modules
'''
            for mode in ("ARCHIVE", "HELPER"):
                result = subprocess.run([sys.executable, "-c", script, str(bundle), mode],
                    cwd=base, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_rendered_bundle_bootstraps_in_clean_process_without_training_or_drive(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            bundle = base / "handoff"
            manifest = build_bundle(bundle)
            import hashlib
            for name, digest in manifest["files"].items():
                self.assertEqual(hashlib.sha256((bundle / name).read_bytes()).hexdigest(), digest)
            with self.assertRaises(FileExistsError):
                build_bundle(bundle)
            ns = {}
            exec(cells(bundle / "colab_own_context.ipynb")["configuration"], ns)
            self.assertEqual(ns["EXPECTED_ARCHIVE_SHA256"], manifest["files"]["source.zip"])
            self.assertEqual(ns["EXPECTED_HELPER_SHA256"], manifest["files"]["own_context_colab.py"])
            script = '''import json,sys
from pathlib import Path
base=Path(sys.argv[1]); extracted=Path(sys.argv[2])
n=json.loads((base/'colab_own_context.ipynb').read_text(encoding='utf-8'))
sources={c['id']:''.join(c['source']) for c in n['cells'] if c['cell_type']=='code'}
ns={}; exec(sources['configuration'],ns)
ns.update(ARCHIVE_PATH=str(base/'source.zip'),HELPER_PATH=str(base/'own_context_colab.py'),SOURCE_DESTINATION=str(extracted))
for name in ('verified-source','runtime-preflight','plans','offline-checks','drive-opt-in','smoke-opt-in','verify-smoke-opt-in','study-opt-in','references-opt-in','export-opt-in','download-opt-in','collection-opt-in'):
 exec(sources[name],ns)
assert ns['PREFLIGHT_READY'] is True and ns['PLAN_READY'] is True
assert ns['DRIVE_READY'] is False and not list(extracted.rglob('agent.pt'))
assert ns['PLAN']['study']['total_physical_episode_executions']==7360
assert ns['PLAN']['runtime_check']['physical_episode_executions']==8
print('CLEAN_BOOTSTRAP_NO_TRAINING_OK')
'''
            result = subprocess.run([sys.executable, "-c", script, str(bundle), str(base / "source")],
                cwd=base, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("CLEAN_BOOTSTRAP_NO_TRAINING_OK", result.stdout)
