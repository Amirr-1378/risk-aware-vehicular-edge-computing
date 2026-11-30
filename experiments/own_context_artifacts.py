"""Offline export/receipt of own-context committed sessions or fixed references.

The original producer bytes/source identity remain unchanged. SHA256 detects
accidental corruption; it is not authentication. No tensors are deserialized.
"""

import argparse
import hashlib
import io
import json
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .colab_source import _member_path
from .own_context_protocol import OwnContextProtocol, DEFAULT_OWN_CONTEXT_PROTOCOL, DEFAULT_BUDGET_SCENARIO_PROTOCOL
from .own_context_results import _plans, _references, _same, verify_own_context_session
from .run_resumable_development import _canonical
from risk_aware_v2x.scenarios.protocol import DevelopmentProtocol

ROOT = "own-context-artifacts-v1"
MAX_BYTES = 256 * 1024 * 1024
MAX_FILES = 4096


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _verify(directory, kind, plan, scenes):
    if kind == "session":
        checked = verify_own_context_session(directory, protocol=plan, scenarios=scenes)
        contract = checked["contract"]
        hashes = {"contract.json": _sha((directory / "contract.json").read_bytes())}
        for entry in checked["entries"]:
            prefix = f'steps/{entry["step_index"]:06d}/'
            hashes[prefix + "commit.json"] = entry["commit_sha256"]
            hashes.update({prefix + name: digest for name, digest in entry["artifacts"].items()})
        identity = {"source_sha256": contract["source_sha256"], "runtime_identity": contract["runtime_identity"],
            "contract_sha256": _sha(_canonical(contract).encode("utf-8")), "progress": checked["progress"]}
    elif kind == "references":
        if not directory.is_dir() or {p.name for p in directory.iterdir()} != {"report.json"}:
            raise ValueError("reference directory must contain only the completed report.json")
        report, _, _, digest = _references(directory / "report.json", plan, scenes)
        hashes = {"report.json": digest}
        identity = {"source_sha256": report["source_sha256"], "runtime_identity": report["runtime_identity"],
            "physical_episode_executions": report["physical_episode_executions"]}
    else:
        raise ValueError("artifact kind must be session or references")
    return hashes, identity


def export_own_context_artifact(directory, archive, *, kind="session", protocol=None, scenarios=None):
    """Export an immutable committed prefix or all references to a fresh ZIP."""
    plan, scenes = _plans(protocol, scenarios)
    directory, archive = Path(directory).resolve(), Path(archive).resolve()
    if archive.is_relative_to(directory):
        raise ValueError("archive must be outside its input directory")
    if archive.exists():
        raise FileExistsError("choose a new archive path")
    hashes, identity = _verify(directory, kind, plan, scenes)
    if len(hashes) > MAX_FILES or sum((directory / name).stat().st_size for name in hashes) > MAX_BYTES:
        raise ValueError("artifact exceeds bounded export limits")
    files = {name: (directory / name).read_bytes() for name in hashes}
    if any(_sha(files[name]) != digest for name, digest in hashes.items()):
        raise ValueError("artifact changed during export")
    manifest = {"schema_version": 1, "purpose": ROOT, "kind": kind,
        "own_context_protocol_sha256": plan.fingerprint, "scenario_protocol_sha256": scenes.fingerprint,
        "identity": identity, "files": hashes}
    payload = json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=1) as output:
        output.writestr(ROOT + "/manifest.json", payload)
        for name in sorted(files):
            output.writestr(ROOT + "/payload/" + name, files[name])
    # Source paths/progress must still refer to the exported committed prefix.
    if _verify(directory, kind, plan, scenes) != (hashes, identity):
        raise ValueError("source changed during export; retain archive for inspection")
    return {"archive": str(archive), "sha256": _sha(archive.read_bytes()), "kind": kind,
            "files": len(files), "bytes": archive.stat().st_size, "identity": identity,
            "training_executed": False, "test_split_accessed": False}


def receive_own_context_artifact(archive, destination, *, expected_archive_sha256,
                                 expected_source_sha256=None, protocol=None, scenarios=None):
    """Validate ZIP paths/limits/bytes and journal semantics before receipt.

    Destination must be fresh. A write failure preserves partial destination
    evidence; retry into another new path. Original archive is never edited.
    A separately supplied producer source digest can pin the expected bundle.
    """
    plan, scenes = _plans(protocol, scenarios)
    archive, destination = Path(archive).resolve(), Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("choose a fresh received-artifact destination")
    if not isinstance(expected_archive_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_archive_sha256) is None:
        raise ValueError("a trusted archive SHA256 is required")
    if archive.stat().st_size > MAX_BYTES + 1024 * 1024:
        raise ValueError("received archive exceeds compressed-size limit")
    archive_bytes = archive.read_bytes()
    if len(archive_bytes) > MAX_BYTES + 1024 * 1024 or _sha(archive_bytes) != expected_archive_sha256:
        raise ValueError("received archive hash mismatch")
    files, seen = {}, set()
    payload_bytes = 0
    with ZipFile(io.BytesIO(archive_bytes)) as source:
        members = source.infolist()
        if len(members) > MAX_FILES + 1 or sum(item.file_size for item in members) > MAX_BYTES + 1024 * 1024:
            raise ValueError("received archive exceeds extraction limits")
        for item in members:
            name = _member_path(item, ROOT)
            if item.is_dir() or name.casefold() in seen:
                raise ValueError("archive requires unique regular files only")
            seen.add(name.casefold())
            if name != "manifest.json" and re.fullmatch(r"payload/(?:contract\.json|report\.json|steps/[0-9]{6}/(?:commit\.json|report\.json|agent\.pt))", name) is None:
                raise ValueError("unexpected artifact member path")
            if name == "manifest.json":
                if item.file_size > 1024 * 1024:
                    raise ValueError("manifest exceeds size limit")
            else:
                payload_bytes += item.file_size
                if payload_bytes > MAX_BYTES:
                    raise ValueError("payload exceeds extraction limit")
            files[name] = source.read(item)  # CRC checked before writes.
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate manifest JSON key")
            result[key] = value
        return result
    manifest = json.loads(files.pop("manifest.json"), object_pairs_hook=unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite manifest")))
    if (set(manifest) != {"schema_version", "purpose", "kind", "own_context_protocol_sha256", "scenario_protocol_sha256", "identity", "files"}
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or manifest["purpose"] != ROOT or manifest["kind"] not in ("session", "references")
            or manifest["own_context_protocol_sha256"] != plan.fingerprint
            or manifest["scenario_protocol_sha256"] != scenes.fingerprint):
        raise ValueError("received manifest protocol/kind mismatch")
    hashes = manifest["files"]
    if not isinstance(hashes, dict) or set(files) != {"payload/" + name for name in hashes}:
        raise ValueError("received archive inventory mismatch")
    if any(_sha(files["payload/" + name]) != digest for name, digest in hashes.items()):
        raise ValueError("received file hash mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="own-context-receipt-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        for name in hashes:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(files["payload/" + name])
        checked_hashes, identity = _verify(stage, manifest["kind"], plan, scenes)
        if not _same(checked_hashes, hashes) or not _same(identity, manifest["identity"]):
            raise ValueError("received manifest and actual journal/reference identity disagree")
        if expected_source_sha256 is not None and identity["source_sha256"] != expected_source_sha256:
            raise ValueError("received producer source differs from the pinned bundle")
        destination.mkdir(exist_ok=False)
        for name in hashes:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(files["payload/" + name])
    if _verify(destination, manifest["kind"], plan, scenes) != (hashes, identity):
        raise ValueError("received destination changed; preserve it for inspection")
    return {"destination": str(destination), "archive_sha256": expected_archive_sha256,
            "kind": manifest["kind"], "identity": identity, "files": len(hashes),
            "training_executed": False, "test_split_accessed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "receive"))
    parser.add_argument("--directory", type=Path, required=True, help="source directory for export; fresh destination for receipt")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--kind", choices=("session", "references"), default="session")
    parser.add_argument("--expected-archive-sha256")
    parser.add_argument("--expected-source-sha256")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_OWN_CONTEXT_PROTOCOL)
    parser.add_argument("--scenario-protocol", type=Path, default=DEFAULT_BUDGET_SCENARIO_PROTOCOL)
    args = parser.parse_args(argv)
    plan, scenes = _plans(OwnContextProtocol.load(args.protocol), DevelopmentProtocol.load(args.scenario_protocol))
    if args.action == "export":
        result = export_own_context_artifact(args.directory, args.archive, kind=args.kind, protocol=plan, scenarios=scenes)
    else:
        result = receive_own_context_artifact(args.archive, args.directory,
            expected_archive_sha256=args.expected_archive_sha256, expected_source_sha256=args.expected_source_sha256,
            protocol=plan, scenarios=scenes)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
