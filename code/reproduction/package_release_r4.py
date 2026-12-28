"""Post-freeze R4 publication, preserving all R2/R3 evidence and failures.

This tool is deliberately outside the frozen robot-source naming convention.
It packages files, not installed virtual environments or nested release ZIPs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

import package_ub4_r3 as preserved_publisher
import validation_ub4_r4 as validation

ROOT = Path(__file__).resolve().parent
archive_tools = preserved_publisher.archive_tools
RUNNER_SOURCE = "validation_ub4_r4.py"
EVIDENCE_ROOT = "output/research/ub4_r4"
R3_PROTOCOL_NAME = validation.R3_PROTOCOL.relative_to(ROOT).as_posix()
HISTORICAL_PREFIXES = ("output/research/ub4_r3/development/", "output/research/ub4_r3/clean_runtime/",
    "output/research/ub4_r3/components/", "output/research/ub4_r3_development/",
    "output/research/ub4_r4/development/", "output/research/ub4_r4/clean_runtime/",
    "output/research/ub4_r4/components/", "output/research/ub4_r4_development/components/")


def registered_evidence_bindings(protocol_name, read, digest, exists):
    """Bind actual R4 startup/report/decisions/results; not unrelated hashes.

    The internal candidate alias is r3, but protocol mapping, actual schema and
    release, plus the new runner's startup digest, must all identify R4.
    """
    protocol_name = archive_tools.normalized_relative(protocol_name)
    directory = PurePosixPath(protocol_name).parent
    protocol, protocol_digest = read(protocol_name), digest(protocol_name)
    if (protocol.get("release") != validation.RELEASE or
            protocol.get("candidate_engine_alias") != validation.CANDIDATE_ALIAS or
            protocol.get("implementation_mapping") != validation.IMPLEMENTATION_MAPPING or
            not protocol.get("source_sha256", {}).get(RUNNER_SOURCE)):
        raise ValueError("Formal protocol does not explicitly identify the actual R4 release and runner")
    progress, summary = read((directory / "progress.json").as_posix()), read((directory / "summary.json").as_posix())
    rows = summary["cases"]
    if (progress.get("complete") is not True or progress.get("rows") != rows or
            progress.get("protocol_sha256") != protocol_digest or
            summary.get("reference_protocol_sha256") != protocol_digest or len(rows) != len(protocol["cases"])):
        raise ValueError("Formal protocol, progress and summary disagree")
    by_label = {row["spec"]["label"]: row for row in rows}
    if len(by_label) != len(rows) or set(by_label) != {spec["label"] for spec in protocol["cases"]}:
        raise ValueError("Duplicate or mismatched formal case results")
    cache_bindings, opaque_reports = {}, set()
    for spec in protocol["cases"]:
        if spec["implementation"] not in validation.IMPLEMENTATION_MAPPING:
            raise ValueError("Unknown implementation alias in formal R4 protocol")
        row = by_label[spec["label"]]
        prefix = (directory / "cases" / spec["label"]).as_posix()
        if row["spec"] != spec or read(prefix + ".result.json") != row:
            raise ValueError(f"Formal result differs from summary or protocol: {prefix}")
        if row.get("protocol_sha256") != protocol_digest or digest(prefix + ".log") != row["log_sha256"]:
            raise ValueError(f"Formal log/protocol binding mismatch: {prefix}")
        started = read(prefix + ".started.json")
        if (started.get("spec") != spec or started.get("protocol_sha256") != protocol_digest or
                started.get("role") != progress.get("role") or started.get("run_token") != row.get("run_token") or
                started.get("launcher_pid") != row.get("launcher_pid")):
            raise ValueError(f"Formal startup does not bind to this result: {prefix}")
        source = started.get("source_sha256", {})
        # Unlike historical R3, the R4 adapter snapshots the same complete
        # closure for both methods. A proper subset would silently omit a
        # required dependency and must not qualify as the frozen startup.
        if not source or source != protocol["source_sha256"]:
            raise ValueError(f"Formal startup refers to another code revision: {prefix}")
        handshake_path = prefix + ".handshake.json"
        if row.get("handshake_sha256"):
            handshake = read(handshake_path)
            if (digest(handshake_path) != row["handshake_sha256"] or handshake != row.get("worker_handshake") or
                    row.get("worker_pid") != handshake.get("worker_pid") or started.get("handshake_path") != handshake_path):
                raise ValueError(f"Formal startup handshake mismatch: {prefix}")
        elif row.get("passed"):
            raise ValueError("Passing formal result has no startup handshake")
        layout = row.get("initial_layout_cache") or {}
        if layout.get("present"):
            name = archive_tools.normalized_relative(layout["relative_path"])
            if digest(name) != layout["sha256"]:
                raise ValueError(f"Actual initial layout was modified: {prefix}")
            cache_bindings[name] = layout["sha256"]
        raw_path = prefix + ".json"
        if bool(row.get("report_present")) != exists(raw_path):
            raise ValueError(f"Formal raw-report presence changed: {prefix}")
        if not row.get("report_present"):
            if row.get("passed"):
                raise ValueError("Passing result cannot lack a raw report")
            continue
        if digest(raw_path) != row["report_sha256"]:
            raise ValueError(f"Formal raw-report bytes changed: {prefix}")
        try:
            raw = read(raw_path)
            if not isinstance(raw, dict):
                raise ValueError("Report root must be a JSON object")
        except (ValueError, TypeError):
            if not row.get("invalid_report_error") or row.get("passed"):
                raise
            opaque_reports.add(raw_path)
            continue
        for field, payload in (("semantic_sha256", validation.semantic_payload(raw)),
                               ("decision_physics_sha256", validation.decision_physics_payload(raw))):
            if field in row:
                actual = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
                if row[field] != actual:
                    raise ValueError(f"Formal derived digest disagrees with raw report: {prefix} {field}")
        if "summary" in row and row["summary"] != raw.get("summary"):
            raise ValueError(f"Formal summary disagrees with raw report: {prefix}")
        identity = raw.get("r3_validation_identity", {})
        if not row.get("passed"):
            continue
        if (raw.get("seed") != spec["seed"] or identity.get("initial_layout_cache") != layout or
                identity.get("handshake_sha256") != row.get("handshake_sha256") or
                identity.get("run_token") != row.get("run_token")):
            raise ValueError(f"Passing report is not from this startup and layout: {prefix}")
        recomputed = validation.report_checks(raw, spec["mode"], 1 if spec.get("single") else 3, spec["implementation"])
        if (row.get("returncode") != 0 or row.get("timed_out") is not False or row.get("source_unchanged") is not True or
                row.get("report_processing_valid") is not True or row.get("task_complete") is not True or
                row.get("safety_checks_passed") is not True or row.get("cleanup_unconfirmed") or
                not all(recomputed.values()) or not row.get("semantic_sha256") or not row.get("decision_physics_sha256")):
            raise ValueError(f"Passing formal result fails recomputed process/report checks: {prefix}")
        expected = {"role": progress["role"], "protocol_sha256": protocol_digest,
            **{name: spec.get(name, default) for name, default in (("implementation", None), ("seed", None),
                ("mode", None), ("single", False), ("label", None), ("hash_seed", 0), ("query_delay_ms", 0.))}}
        binding = validation.engine.worker_binding_checks(row.get("worker_handshake"), identity,
            expected=expected, run_token=row["run_token"], launcher_pid=row["launcher_pid"],
            handshake_digest=row["handshake_sha256"], runner_digest=protocol["source_sha256"][RUNNER_SOURCE])
        # Keep original interpreter/source binding; verification itself may run
        # from another interpreter or an extracted installation.
        binding.pop("startup_runner_and_environment")
        if row["worker_handshake"].get("validation_runner_sha256") != protocol["source_sha256"][RUNNER_SOURCE] or not all(binding.values()):
            raise ValueError(f"Passing report fails R4 startup binding verification: {prefix}")
    computed = validation.aggregate(protocol, rows, {"passed": True})
    if computed["checks"] != summary["checks"] or computed["passed"] != summary["passed"]:
        raise ValueError("Formal aggregate does not follow declared R4 case outcomes")
    if (summary.get("release") != validation.RELEASE or summary.get("candidate_engine_alias") != validation.CANDIDATE_ALIAS or
            summary.get("implementation_mapping") != validation.IMPLEMENTATION_MAPPING):
        raise ValueError("Formal summary misidentifies the R4 candidate alias")
    return cache_bindings, opaque_reports


def _local_bindings(protocol_path):
    return registered_evidence_bindings(protocol_path.relative_to(ROOT).as_posix(),
        lambda name: validation.read_json(archive_tools.checked_project_file(ROOT, name)),
        lambda name: validation.sha(archive_tools.checked_project_file(ROOT, name)), lambda name: (ROOT / name).is_file())


def collect(protocol_path, include_wheels=True):
    protocol_path = validation.project_path(protocol_path)
    identity = validation.verify(protocol_path)
    if not identity["passed"]:
        raise RuntimeError(identity)
    protocol, summary = validation.read_json(protocol_path), validation.read_json(protocol_path.parent / "summary.json")
    cache_bindings, opaque = _local_bindings(protocol_path)
    # Reuse the full R3 collector rather than embedding its old ZIP. This also
    # rechecks the complete R3 case graph, R2 graph, locks and exact 21 wheels.
    preserved = preserved_publisher.collect(validation.R3_PROTOCOL, include_wheels)
    collector = archive_tools.EvidenceCollector(ROOT)
    historical = set(preserved["historical_provenance_json"])
    opaque.update(preserved["opaque_formal_invalid_reports"])
    for name, info in preserved["files"].items():
        collector.add(name, info["sha256"], "preserved complete R3/R2 evidence, dependencies and failures")
    collector._parsed.update(historical | opaque)
    relative = protocol_path.relative_to(ROOT).as_posix()
    collector.add(relative, identity["protocol_sha256"], "frozen R4 formal protocol")
    collector.add(protocol["source_bundle"], protocol["source_bundle_sha256"], "R4 frozen source bundle, not an old release ZIP")
    for name in ("progress.json", "summary.json"):
        collector.add((protocol_path.parent / name).relative_to(ROOT).as_posix(), reason="every R4 formal outcome, including failure")
    for row in summary["cases"]:
        prefix = (protocol_path.parent / "cases" / row["spec"]["label"]).relative_to(ROOT).as_posix()
        for suffix in (".started.json", ".result.json", ".log"):
            collector.add(prefix + suffix, reason="registered R4 provenance and unedited output")
        if row.get("handshake_sha256"):
            collector.add(prefix + ".handshake.json", row["handshake_sha256"], "actual R4 worker handshake")
        if row.get("report_present"):
            collector.add(prefix + ".json", row["report_sha256"], "unedited raw R4 report")
    for name, digest in cache_bindings.items():
        collector.add(name, digest, "actual R4 paired input, including failed cases without reports")
    collector._parsed.update(opaque)
    for directory in (f"{EVIDENCE_ROOT}/development", f"{EVIDENCE_ROOT}/components", f"{EVIDENCE_ROOT}/clean_runtime",
                      "output/research/ub4_r4_development/components"):
        if (ROOT / directory).is_dir():
            before = set(collector.entries)
            collector.add_bounded_directory(directory, suffixes=(".json", ".log", ".txt", ".prof"), maximum=512)
            old_json = {name for name in set(collector.entries) - before if name.endswith(".json")}
            historical.update(old_json)
            collector._parsed.update(old_json)
    optional = ("package_release_r4.py", "validate_r4_publication.py", "reproduce_published_package.py",
        "reproduce_release_package.py", "summarize_release_acceptance.py", "summarize_release_r4.py",
        "report_release_r4.py", "development_r4_recovery_ablation.py",
        "analyze_recovery_ablation.py",
        "analyze_navigation_failure.py",
        "validate_release_launcher.py",
        "output/research/ub4_r4/development/recovery_ablation_analysis.md",
        "output/research/ub4_r4/development/navigation_corner_diagnosis.md",
        "REPRODUCIBILITY_UB4_R4.md", "external_reproduction_ub4_r4.md",
        "output/research/ub4_r4_completion_report.md", "output/research/ub4_r4/clean_runtime_summary.json")
    for name in optional:
        if (ROOT / name).is_file():
            collector.add(name, reason="R4 release, installation, audit and explicit evidence boundaries")
    collector.follow_hash_graph()
    parent = validation.preserved_R3_identity()
    if not parent["passed"]:
        raise ValueError("R3 parent evidence changed during R4 collection")
    return {"schema_version": 2, "release": "U-B4.9-R4", "validation_runner_source": RUNNER_SOURCE,
        "candidate_engine_alias": validation.CANDIDATE_ALIAS, "implementation_mapping": validation.IMPLEMENTATION_MAPPING,
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "qualification_protocol": relative, "qualification_protocol_sha256": identity["protocol_sha256"],
        "qualification_complete": True, "qualification_passed": summary["passed"],
        "preserved_R3_protocol": R3_PROTOCOL_NAME, "preserved_R3_protocol_sha256": validation.R3_PROTOCOL_SHA256,
        "preserved_R3_artifact_count": validation.R3_ARTIFACT_COUNT,
        "preserved_R3_artifact_graph_sha256": validation.R3_ARTIFACT_GRAPH_SHA256,
        "offline_windows_cp314_wheels_included": include_wheels, "installed_venv_included": False,
        "external_independent_reproduction": False, "hardware_validation_executed": False,
        "file_count": len(collector.entries), "payload_bytes": sum(info["bytes"] for info in collector.entries.values()),
        "files": {name: collector.entries[name] for name in sorted(collector.entries)},
        "historical_provenance_json": sorted(historical), "opaque_formal_invalid_reports": sorted(opaque),
        "historical_hash_policy": preserved["historical_hash_policy"],
        "integrity_note": "Content integrity is not sender authenticity. R3 and R4 formal failures remain included."}


def build(protocol_path, destination, include_wheels=True):
    manifest = collect(protocol_path, include_wheels)
    destination = validation.project_path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    archive_path = destination / "UB4_9_R4_reproduction.zip"
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with zipfile.ZipFile(archive_path, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, metadata in manifest["files"].items():
            source = archive_tools.checked_project_file(ROOT, name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, (stat.S_IFREG | 0o644) << 16
            digest, size = hashlib.sha256(), 0
            with source.open("rb") as handle, archive.open(info, "w", force_zip64=True) as output:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
                    output.write(chunk)
            if digest.hexdigest() != metadata["sha256"] or size != metadata["bytes"]:
                raise RuntimeError(f"File changed while packaging; partial archive preserved: {name}")
        archive.writestr(archive_tools.INDEX_NAME, manifest_bytes)
    with (destination / archive_tools.INDEX_NAME).open("xb") as handle:
        handle.write(manifest_bytes)
    digest = validation.sha(archive_path)
    with archive_path.with_name(archive_path.name + ".sha256").open("x", encoding="ascii") as handle:
        handle.write(digest + "\n")
    return {"archive": str(archive_path), "archive_sha256": digest, "file_count": manifest["file_count"],
        "verification": verify_archive(archive_path)}


def verify_archive(archive_path):
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        members, folded, total = {}, set(), 0
        for info in archive.infolist():
            name = archive_tools.normalized_relative(info.filename)
            if name in members or name.casefold() in folded or info.is_dir():
                raise ValueError("Duplicate, ambiguous or directory archive entry")
            if stat.S_ISLNK(info.external_attr >> 16) or info.file_size > archive_tools.MAX_SINGLE_FILE_BYTES:
                raise ValueError("Unsafe or oversized archive member")
            if any(part.casefold() in {"venv", ".venv", "site-packages"} for part in PurePosixPath(name).parts):
                raise ValueError("Installed virtual environments must not be packaged")
            if PurePosixPath(name).name == "UB4_9_R3_reproduction.zip":
                raise ValueError("Preserve R3 files directly, not a nested old release ZIP")
            members[name] = info
            folded.add(name.casefold())
            total += info.file_size
        if len(members) > archive_tools.MAX_FILES + 1 or total > archive_tools.MAX_TOTAL_BYTES:
            raise ValueError("Archive exceeds bounded inspection limits")
        index = members.get(archive_tools.INDEX_NAME)
        if index is None or index.file_size > archive_tools.MAX_JSON_BYTES:
            raise ValueError("Missing or oversized package index")
        manifest = json.loads(archive.read(index).decode("utf-8"), parse_constant=validation.engine.reject_constant)
        if (manifest.get("release") != "U-B4.9-R4" or manifest.get("validation_runner_source") != RUNNER_SOURCE or
                manifest.get("candidate_engine_alias") != validation.CANDIDATE_ALIAS or
                manifest.get("implementation_mapping") != validation.IMPLEMENTATION_MAPPING or
                manifest.get("installed_venv_included") is not False):
            raise ValueError("Package index misidentifies R4, its runner or installation boundary")
        expected = manifest["files"]
        if set(members) != set(expected) | {archive_tools.INDEX_NAME} or manifest["file_count"] != len(expected):
            raise ValueError("Package membership differs from index")
        if manifest.get("payload_bytes") != sum(metadata["bytes"] for metadata in expected.values()):
            raise ValueError("Package payload byte total differs from index")
        digests = {}
        for name, metadata in expected.items():
            digest = hashlib.sha256()
            with archive.open(members[name]) as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if members[name].file_size != metadata["bytes"] or digest.hexdigest() != metadata["sha256"]:
                raise ValueError(f"Archived file identity mismatch: {name}")
            digests[name] = digest.hexdigest()
        protocol_name = archive_tools.normalized_relative(manifest["qualification_protocol"])
        if manifest.get("preserved_R3_protocol") != R3_PROTOCOL_NAME:
            raise ValueError("The R3 formal root must be preserved explicitly")
        def read(name):
            name = archive_tools.normalized_relative(name)
            if members[name].file_size > archive_tools.MAX_JSON_BYTES:
                raise ValueError("JSON exceeds bounded graph inspection limit")
            return json.loads(archive.read(members[name]).decode("utf-8-sig"), parse_constant=validation.engine.reject_constant)
        historical = set(manifest.get("historical_provenance_json", []))
        formal_prefixes = tuple(PurePosixPath(name).parent.as_posix() + "/" for name in (protocol_name, R3_PROTOCOL_NAME))
        if (not historical <= set(expected) or any(not name.endswith(".json") or not name.startswith(HISTORICAL_PREFIXES)
                or name.startswith(formal_prefixes) for name in historical)):
            raise ValueError("Formal records cannot be exempted as historical development provenance")
        _, r4_opaque = registered_evidence_bindings(protocol_name, read, lambda name: digests[name], lambda name: name in members)
        _, r3_opaque = preserved_publisher.registered_evidence_bindings(R3_PROTOCOL_NAME, read,
            lambda name: digests[name], lambda name: name in members)
        opaque = set(manifest.get("opaque_formal_invalid_reports", []))
        if opaque != r4_opaque | r3_opaque:
            raise ValueError("Opaque failure artifacts do not match formal parse failures")
        r3_directory = PurePosixPath(R3_PROTOCOL_NAME).parent.as_posix() + "/"
        preserved_graph = {name: value for name, value in sorted(digests.items()) if name.startswith(r3_directory)}
        graph_sha = hashlib.sha256(json.dumps(preserved_graph, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if (len(preserved_graph) != validation.R3_ARTIFACT_COUNT or graph_sha != validation.R3_ARTIFACT_GRAPH_SHA256 or
                digests.get(R3_PROTOCOL_NAME) != validation.R3_PROTOCOL_SHA256 or
                manifest.get("preserved_R3_protocol_sha256") != validation.R3_PROTOCOL_SHA256 or
                manifest.get("preserved_R3_artifact_graph_sha256") != validation.R3_ARTIFACT_GRAPH_SHA256 or
                manifest.get("preserved_R3_artifact_count") != validation.R3_ARTIFACT_COUNT):
            raise ValueError("Preserved R3 formal 125-file identity differs from the fixed original")
        edges = 0
        for name, info in members.items():
            if name == archive_tools.INDEX_NAME or not name.endswith(".json") or name in historical or name in opaque:
                continue
            payload = read(name)
            for relative, digest, _ in archive_tools.declared_hashes(payload):
                if digests.get(relative) != digest:
                    raise ValueError(f"Frozen graph mismatch: {name} -> {relative}")
                edges += 1
            sidecar = PurePosixPath(name).with_suffix(".sha256").as_posix()
            if sidecar in members and archive.read(sidecar).decode("ascii").strip() != digests[name]:
                raise ValueError(f"JSON sidecar mismatch: {name}")
        if digests.get(protocol_name) != manifest["qualification_protocol_sha256"]:
            raise ValueError("R4 frozen protocol differs from index")
        frozen = read(protocol_name)
        if digests.get(frozen["source_bundle"]) != frozen["source_bundle_sha256"]:
            raise ValueError("R4 frozen source bundle differs from protocol")
        if manifest.get("qualification_complete") is not True or manifest.get("qualification_passed") != read(
                (PurePosixPath(protocol_name).parent / "summary.json").as_posix())["passed"]:
            raise ValueError("Package must report the actual completed R4 qualification outcome")
        if manifest.get("offline_windows_cp314_wheels_included") is True:
            wheel_root = "output/research/ub4_r3/clean_environment/"
            wheels = read(wheel_root + "wheelhouse_manifest.json")["packages"]
            if len(wheels) != 21:
                raise ValueError("Offline publication must contain the exact 21 locked dependency wheels")
            for row in wheels.values():
                filename = row["filename"]
                if PurePosixPath(filename).name != filename or "\\" in filename or not filename.endswith(".whl") or "/" in filename:
                    raise ValueError("Wheel must be a plain .whl basename")
                if digests.get(wheel_root + "wheelhouse/" + filename) != row["sha256"]:
                    raise ValueError("Offline wheel identity differs from published installation provenance")
    digest = validation.sha(archive_path)
    sidecar = archive_path.with_name(archive_path.name + ".sha256")
    if sidecar.is_file() and sidecar.read_text(encoding="ascii").strip() != digest:
        raise ValueError("External archive SHA256 mismatch")
    return {"passed": True, "release": "U-B4.9-R4", "file_count": len(expected),
        "declared_frozen_graph_edges_checked": edges, "historical_json_records_byte_verified": len(historical),
        "preserved_R3_formal_artifacts_checked": len(preserved_graph), "archive_sha256": digest,
        "extracted": False, "executed": False, "external_independent_reproduction": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--build", action="store_true")
    action.add_argument("--verify", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--without-wheels", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify_archive(args.verify)
    else:
        if args.protocol is None:
            parser.error("--protocol is required for --plan and --build")
        if args.build:
            if args.output_root is None:
                parser.error("--build requires a new --output-root")
            result = build(args.protocol, args.output_root, not args.without_wheels)
        else:
            manifest = collect(args.protocol, not args.without_wheels)
            result = {key: manifest[key] for key in ("release", "validation_runner_source", "qualification_complete",
                "qualification_passed", "file_count", "payload_bytes", "offline_windows_cp314_wheels_included")}
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
