"""Offline ZIP receipt/export with preserved bytes and no traversal/overwrites."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

HAS_LEARNING = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy"))
if HAS_LEARNING:
    from experiments.own_context_artifacts import ROOT, export_own_context_artifact, receive_own_context_artifact
    from experiments.run_own_context_session import run_own_context_session, run_own_context_references
    from test_own_context_results import result_plans
    from test_learning_budget_results import _snapshot


@unittest.skipUnless(HAS_LEARNING, "install learning dependencies for artifact fixtures")
class OwnContextArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.plan, cls.scenes = result_plans()
        cls.session = cls.root / "session"
        run_own_context_session(output_directory=cls.session, protocol=cls.plan, scenarios=cls.scenes,
                               max_additional_episodes=2)
        cls.references = cls.root / "references"
        run_own_context_references(output_directory=cls.references, protocol=cls.plan, scenarios=cls.scenes)

    def setUp(self):
        self.temp_case = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_case.cleanup)
        self.base = Path(self.temp_case.name)
        self.archive, self.destination = self.base / "result.zip", self.base / "received"

    def export(self, **kwargs):
        return export_own_context_artifact(kwargs.pop("directory", self.session), self.archive,
            protocol=self.plan, scenarios=self.scenes, **kwargs)

    def receive(self, **kwargs):
        return receive_own_context_artifact(self.archive, self.destination,
            expected_archive_sha256=kwargs.pop("expected_archive_sha256", hashlib.sha256(self.archive.read_bytes()).hexdigest()),
            protocol=self.plan, scenarios=self.scenes, **kwargs)

    def rewrite_zip(self, mutate):
        with ZipFile(self.archive) as source:
            files = [(info, source.read(info)) for info in source.infolist()]
        files = mutate(files)
        self.archive.write_bytes(b"")
        with ZipFile(self.archive, "w") as output, warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for info, payload in files:
                output.writestr(info, payload)

    def test_session_export_receipt_is_byte_identical_and_never_loads_tensors(self):
        before = _snapshot(self.session)
        with patch("torch.load", side_effect=AssertionError("no tensor deserialization")), \
             patch("experiments.run_own_context_session.own_context_episode", side_effect=AssertionError("no training")):
            exported = self.export()
            received = self.receive(expected_source_sha256=exported["identity"]["source_sha256"])
        self.assertEqual(received["kind"], "session")
        self.assertEqual(before, _snapshot(self.destination))
        self.assertEqual(before, _snapshot(self.session))
        with self.assertRaises(FileExistsError):
            self.receive()
        with self.assertRaises(FileExistsError):
            self.export()

    def test_shared_reference_report_round_trip_preserves_exact_bytes(self):
        before = _snapshot(self.references)
        self.export(directory=self.references, kind="references")
        received = self.receive()
        self.assertEqual(received["kind"], "references")
        self.assertEqual(received["identity"]["physical_episode_executions"], 20)
        self.assertEqual(before, _snapshot(self.destination))

    def test_archive_hash_or_pinned_source_mismatch_cannot_publish_destination(self):
        self.export()
        for options in ({"expected_archive_sha256": "0" * 64}, {"expected_source_sha256": "0" * 64}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.receive(**options)
            self.assertFalse(self.destination.exists())

    def test_unsafe_paths_duplicate_case_paths_and_symlinks_fail_before_destination(self):
        mutations = (
            lambda files: files + [(ROOT + "/payload/../outside", b"bad")],
            lambda files: files + [(ROOT + "\\payload\\outside", b"bad")],
            lambda files: files + [(files[-1][0].filename, files[-1][1])],
            lambda files: files + [(ROOT + "/payload/Contract.json", b"bad")],
        )
        for index, mutation in enumerate(mutations):
            with self.subTest(index=index):
                self.archive = self.base / f"bad-{index}.zip"
                self.export()
                self.rewrite_zip(mutation)
                with self.assertRaises(ValueError):
                    self.receive()
                self.assertFalse(self.destination.exists())
        self.archive = self.base / "symlink.zip"
        self.export()
        link = ZipInfo(ROOT + "/payload/steps/000001/agent.pt")
        link.create_system = 3
        link.external_attr = 0o120777 << 16
        self.rewrite_zip(lambda files: [(link, b"outside") if info.filename == link.filename else (info, payload) for info, payload in files])
        with self.assertRaises(ValueError):
            self.receive()
        self.assertFalse(self.destination.exists())

    def test_payload_or_manifest_identity_corruption_fails_before_destination(self):
        for kind in ("payload", "manifest"):
            with self.subTest(kind=kind):
                self.archive = self.base / f"corrupt-{kind}.zip"
                self.export()
                def mutate(files):
                    output = []
                    for info, data in files:
                        if kind == "payload" and info.filename.endswith("agent.pt"):
                            data += b"bad"
                        if kind == "manifest" and info.filename.endswith("manifest.json"):
                            manifest = json.loads(data)
                            manifest["identity"]["progress"]["completed_training_episodes"] = 999
                            data = json.dumps(manifest).encode()
                        output.append((info, data))
                    return output
                self.rewrite_zip(mutate)
                with self.assertRaises(ValueError):
                    self.receive()
                self.assertFalse(self.destination.exists())

    def test_incomplete_uncommitted_chunk_cannot_be_exported(self):
        import shutil
        broken = self.base / "broken"
        shutil.copytree(self.session, broken)
        (broken / "steps/000003").mkdir()
        with self.assertRaises(ValueError):
            self.export(directory=broken)
        self.assertFalse(self.archive.exists())

    def test_extraction_size_limit_and_source_output_overlap_fail(self):
        self.export()
        with patch("experiments.own_context_artifacts.MAX_BYTES", 1), self.assertRaises(ValueError):
            self.receive()
        self.assertFalse(self.destination.exists())
        with self.assertRaisesRegex(ValueError, "outside"):
            export_own_context_artifact(self.session, self.session / "bad.zip", protocol=self.plan, scenarios=self.scenes)

    def test_committed_partial_session_exports_without_finishing_its_budget(self):
        partial = self.base / "partial"
        result = run_own_context_session(output_directory=partial, protocol=self.plan, scenarios=self.scenes,
            max_additional_episodes=1)
        self.assertEqual(result["status"], "incomplete")
        before = _snapshot(partial)
        exported = self.export(directory=partial)
        self.assertEqual(exported["identity"]["progress"]["completed_training_episodes"], 1)
        self.assertEqual(exported["identity"]["progress"]["status"], "incomplete")
        self.receive()
        self.assertEqual(_snapshot(self.destination), before)
        self.assertEqual(_snapshot(partial), before)
