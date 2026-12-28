"""Package the complete R3 evidence and optional offline wheels, never a venv.

Preserved R2 audit dependencies and all registered failures are included.
This creates only a new release directory and never replaces an old artifact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

import package_ub4_r2 as archive_tools
import validation_ub4_r3 as validation


ROOT = Path(__file__).resolve().parent
EVIDENCE_ROOT = "output/research/ub4_r3"


def registered_evidence_bindings(protocol_name, read, digest, exists):
    """Cross-check the formal evidence graph, not just unrelated file hashes."""
    protocol_name = archive_tools.normalized_relative(protocol_name)
    directory = PurePosixPath(protocol_name).parent
    protocol, protocol_digest = read(protocol_name), digest(protocol_name)
    progress = read((directory / "progress.json").as_posix())
    summary = read((directory / "summary.json").as_posix())
    rows = summary["cases"]
    if (progress.get("complete") is not True or progress.get("rows") != rows or
            progress.get("protocol_sha256") != protocol_digest or
            summary.get("reference_protocol_sha256") != protocol_digest or
            len(rows) != len(protocol["cases"])):
        raise ValueError("Formal protocol, progress and summary disagree")
    by_label = {row["spec"]["label"]: row for row in rows}
    if len(by_label) != len(rows):
        raise ValueError("Duplicate formal case results")
    expected_labels = {spec["label"] for spec in protocol["cases"]}
    if set(by_label) != expected_labels:
        raise ValueError("Summary cases differ from the frozen protocol")
    cache_bindings, opaque_reports = {}, set()
    for spec in protocol["cases"]:
        row = by_label[spec["label"]]
        prefix = (directory / "cases" / spec["label"]).as_posix()
        if row["spec"] != spec or read(prefix + ".result.json") != row:
            raise ValueError(f"Formal result differs from summary or protocol: {prefix}")
        if row.get("protocol_sha256") != protocol_digest or digest(prefix + ".log") != row["log_sha256"]:
            raise ValueError(f"Formal log/protocol binding mismatch: {prefix}")
        started = read(prefix + ".started.json")
        if (started.get("spec") != spec or started.get("protocol_sha256") != protocol_digest or
                started.get("role") != progress.get("role") or
                started.get("run_token") != row.get("run_token") or
                started.get("launcher_pid") != row.get("launcher_pid")):
            raise ValueError(f"Formal startup does not bind to this result: {prefix}")
        source = started.get("source_sha256", {})
        if not source or any(protocol["source_sha256"].get(name) != value for name, value in source.items()):
            raise ValueError(f"Formal startup refers to another code revision: {prefix}")
        handshake_path = prefix + ".handshake.json"
        if row.get("handshake_sha256"):
            handshake = read(handshake_path)
            if (digest(handshake_path) != row["handshake_sha256"] or
                    handshake != row.get("worker_handshake") or
                    row.get("worker_pid") != handshake.get("worker_pid") or
                    started.get("handshake_path") != handshake_path):
                raise ValueError(f"Formal startup handshake mismatch: {prefix}")
        elif row.get("passed"):
            raise ValueError("A passing formal result must include its startup handshake")
        layout = row.get("initial_layout_cache") or {}
        if layout.get("present"):
            name = archive_tools.normalized_relative(layout["relative_path"])
            if digest(name) != layout["sha256"]:
                raise ValueError(f"Actual initial layout was modified: {prefix}")
            cache_bindings[name] = layout["sha256"]
        raw_path = prefix + ".json"
        if bool(row.get("report_present")) != exists(raw_path):
            raise ValueError(f"Formal raw-report presence changed: {prefix}")
        if row.get("report_present"):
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
                    actual = hashlib.sha256(json.dumps(payload, sort_keys=True,
                        ensure_ascii=False, allow_nan=False).encode()).hexdigest()
                    if row[field] != actual:
                        raise ValueError(f"Formal derived digest disagrees with raw report: {prefix} {field}")
            if "summary" in row and row["summary"] != raw.get("summary"):
                raise ValueError(f"Formal summary disagrees with raw report: {prefix}")
            identity = raw.get("r3_validation_identity", {})
            if row.get("passed") and (raw.get("seed") != spec["seed"] or
                    identity.get("initial_layout_cache") != layout or
                    identity.get("handshake_sha256") != row.get("handshake_sha256") or
                    identity.get("run_token") != row.get("run_token")):
                raise ValueError(f"Passing report is not from this startup and layout: {prefix}")
            if row.get("passed"):
                recomputed = validation.report_checks(raw, spec["mode"],
                    1 if spec.get("single") else 3, spec["implementation"])
                if (row.get("returncode") != 0 or row.get("timed_out") is not False or
                        row.get("source_unchanged") is not True or
                        row.get("report_processing_valid") is not True or
                        row.get("task_complete") is not True or
                        row.get("safety_checks_passed") is not True or
                        not all(recomputed.values()) or
                        not row.get("semantic_sha256") or not row.get("decision_physics_sha256")):
                    raise ValueError(f"Passing formal result fails recomputed runtime/report checks: {prefix}")
                expected = {"role": progress["role"], "protocol_sha256": protocol_digest,
                    **{name: spec.get(name, default) for name, default in (
                        ("implementation", None), ("seed", None), ("mode", None),
                        ("single", False), ("label", None), ("hash_seed", 0), ("query_delay_ms", 0.))}}
                binding = validation.worker_binding_checks(row.get("worker_handshake"), identity,
                    expected=expected, run_token=row["run_token"], launcher_pid=row["launcher_pid"],
                    handshake_digest=row["handshake_sha256"],
                    runner_digest=protocol["source_sha256"]["validation_ub4_r3.py"])
                # Archive verification may run under another interpreter path.
                # The original source+handshake prefix/executable stay bound;
                # do not compare them to the verifier's local Python path.
                binding.pop("startup_runner_and_environment")
                if (row["worker_handshake"].get("validation_runner_sha256") !=
                        protocol["source_sha256"]["validation_ub4_r3.py"] or not all(binding.values())):
                    raise ValueError(f"Passing report fails startup binding verification: {prefix}")
    computed = validation.aggregate(protocol, rows, {"passed": True})
    if computed["checks"] != summary["checks"] or computed["passed"] != summary["passed"]:
        raise ValueError("Formal aggregate does not follow its declared case outcomes")
    return cache_bindings, opaque_reports


def collect(protocol_path, include_wheels=True):
    protocol_path = validation.project_path(protocol_path)
    checked = validation.verify(protocol_path)
    if not checked["passed"]:
        raise RuntimeError(checked)
    protocol = validation.read_json(protocol_path)
    completed = validation.read_json(protocol_path.parent / "progress.json")
    summary = validation.read_json(protocol_path.parent / "summary.json")
    if completed.get("complete") is not True or len(summary["cases"]) != len(protocol["cases"]):
        raise RuntimeError("Registered evaluation must finish before packaging")
    if completed.get("protocol_sha256") != checked["protocol_sha256"]:
        raise RuntimeError("Evaluation and source protocol identities differ")
    collector = archive_tools.EvidenceCollector(ROOT)
    historical_json = set()
    preserved = archive_tools.collect_manifest(ROOT)
    for name, info in preserved["files"].items():
        collector.add(name, info["sha256"], "preserved complete R2 reproduction dependencies")
    relative = protocol_path.relative_to(ROOT).as_posix()
    cache_bindings, opaque_reports = registered_evidence_bindings(relative,
        lambda name: validation.read_json(archive_tools.checked_project_file(ROOT, name)),
        lambda name: validation.sha(archive_tools.checked_project_file(ROOT, name)),
        lambda name: (ROOT / name).is_file())
    collector.add(relative, checked["protocol_sha256"], "frozen R3 evaluation protocol")
    collector.add(protocol["source_bundle"], protocol["source_bundle_sha256"], "R3 pinned source bundle")
    for name in ("progress.json", "summary.json"):
        collector.add((protocol_path.parent / name).relative_to(ROOT).as_posix(),
                      reason="all registered outcomes, including failures")
    results = {row["spec"]["label"]: row for row in summary["cases"]}
    for spec in protocol["cases"]:
        label = spec["label"]
        row = results[label]
        prefix = (protocol_path.parent / "cases" / label).relative_to(ROOT).as_posix()
        for suffix in (".started.json", ".result.json", ".log"):
            collector.add(prefix + suffix, reason="registered case provenance and unedited output")
        if row.get("handshake_sha256"):
            collector.add(prefix + ".handshake.json", row["handshake_sha256"], "actual worker startup handshake")
        if row.get("report_present"):
            collector.add(prefix + ".json", row["report_sha256"], "case result pins raw report")
    collector._parsed.update(opaque_reports)
    for name, value in cache_bindings.items():
        collector.add(name, value, "actual paired initial layout, including failed cases without reports")
    for directory in (f"{EVIDENCE_ROOT}/development", "output/research/ub4_r3_development",
                      "output/research/ub4_r3_development/components",
                      "output/research/ub4_r3_development/profiles",
                      f"{EVIDENCE_ROOT}/components", f"{EVIDENCE_ROOT}/clean_runtime"):
        if (ROOT / directory).is_dir():
            before = set(collector.entries)
            collector.add_bounded_directory(directory,
                suffixes=(".json", ".log", ".txt", ".prof"), maximum=256)
            # Development snapshots legitimately refer to earlier revisions.
            # Preserve and byte-hash them, but never resolve their historical
            # source hashes against the final candidate's live source files.
            historical = {name for name in set(collector.entries) - before
                          if name.endswith(".json")}
            historical_json.update(historical)
            collector._parsed.update(historical)
    clean = ROOT / EVIDENCE_ROOT / "clean_environment"
    for name in ("clean_environment.json", "clean_environment_verified.json", "wheelhouse_manifest.json",
                 "create_venv.log", "pip_install.log", "pip_install_report.json",
                 "pip_check.log", "pip_check_verified.log", "inventory.log", "inventory_verified.log"):
        collector.add((clean / name).relative_to(ROOT).as_posix(), reason="clean dependency installation provenance")
    wheels = validation.read_json(clean / "wheelhouse_manifest.json")["packages"]
    if include_wheels:
        for row in wheels.values():
            filename = row["filename"]
            if (PurePosixPath(filename).name != filename or "/" in filename or "\\" in filename or
                    not filename.endswith(".whl")):
                raise ValueError("Offline wheel must be a plain .whl basename")
            collector.add((clean / "wheelhouse" / row["filename"]).relative_to(ROOT).as_posix(),
                          row["sha256"], "exact offline dependency wheel; not installed site-packages")
    for name in ("package_ub4_r3.py", "validate_publication_evidence.py",
                 "reproduce_published_package.py", "summarize_release_acceptance.py",
                 "external_reproduction_ub4_r3.md", "REPRODUCIBILITY_UB4_R3.md",
                 "output/research/ub4_r3_completion_report.md",
                 "output/research/ub4_r3/clean_runtime_summary.json"):
        if (ROOT / name).is_file():
            collector.add(name, reason="R3 installation, results and evidence boundaries")
    collector.follow_hash_graph()
    return {
        "schema_version": 1, "release": "U-B4.9-R3",
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "qualification_protocol": relative,
        "qualification_protocol_sha256": checked["protocol_sha256"],
        "qualification_complete": True, "qualification_passed": summary["passed"],
        "offline_windows_cp314_wheels_included": include_wheels,
        "installed_venv_included": False,
        "external_independent_reproduction": False,
        "hardware_validation_executed": False,
        "file_count": len(collector.entries),
        "payload_bytes": sum(info["bytes"] for info in collector.entries.values()),
        "files": {name: collector.entries[name] for name in sorted(collector.entries)},
        "historical_provenance_json": sorted(historical_json),
        "opaque_formal_invalid_reports": sorted(opaque_reports),
        "historical_hash_policy": (
            "Development artifacts are byte-verified historical records; their source hash maps "
            "are not asserted to bind the final live source. Frozen protocols and formal cases "
            "remain subject to complete declared dependency-graph verification."),
        "integrity_note": "Hashes establish content integrity, not sender authenticity. Keep all failed registered cases.",
    }


def build(protocol_path, destination, include_wheels=True):
    manifest = collect(protocol_path, include_wheels)
    destination = validation.project_path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    archive_path = destination / "UB4_9_R3_reproduction.zip"
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2,
                                 allow_nan=False) + "\n").encode("utf-8")
    with zipfile.ZipFile(archive_path, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, metadata in manifest["files"].items():
            source = archive_tools.checked_project_file(ROOT, name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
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
    return {"archive": str(archive_path), "archive_sha256": digest,
            "file_count": manifest["file_count"],
            "verification": verify_archive(archive_path)}


def verify_archive(archive_path):
    """Verify bytes and current frozen graphs without rewriting old evidence."""
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        members, folded, total = {}, set(), 0
        for info in archive.infolist():
            name = archive_tools.normalized_relative(info.filename)
            if name in members or name.casefold() in folded or info.is_dir():
                raise ValueError("Duplicate, ambiguous or directory archive entry")
            if stat.S_ISLNK(info.external_attr >> 16) or info.file_size > archive_tools.MAX_SINGLE_FILE_BYTES:
                raise ValueError("Unsafe or oversized archive member")
            members[name] = info
            folded.add(name.casefold())
            total += info.file_size
        if len(members) > archive_tools.MAX_FILES + 1 or total > archive_tools.MAX_TOTAL_BYTES:
            raise ValueError("Archive exceeds bounded inspection limits")
        index = members.get(archive_tools.INDEX_NAME)
        if index is None or index.file_size > archive_tools.MAX_JSON_BYTES:
            raise ValueError("Missing or oversized package index")
        manifest = json.loads(archive.read(index).decode("utf-8"))
        expected = manifest["files"]
        if set(members) != set(expected) | {archive_tools.INDEX_NAME} or manifest["file_count"] != len(expected):
            raise ValueError("Package membership differs from the index")
        digests = {}
        for name, metadata in expected.items():
            digest = hashlib.sha256()
            with archive.open(members[name]) as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
            if members[name].file_size != metadata["bytes"] or actual != metadata["sha256"]:
                raise ValueError(f"Archived file identity mismatch: {name}")
            digests[name] = actual
        historical = set(manifest.get("historical_provenance_json", []))
        protocol_name = manifest["qualification_protocol"]
        protocol_directory = PurePosixPath(protocol_name).parent.as_posix() + "/"
        if any(name.startswith(protocol_directory) for name in historical):
            raise ValueError("Formal protocol, progress, summary and cases cannot be historical exemptions")
        allowed_prefixes = (
            "output/research/ub4_r3/development/", "output/research/ub4_r3/clean_runtime/",
            "output/research/ub4_r3/components/", "output/research/ub4_r3_development/")
        if not historical <= set(expected) or any(
                not name.endswith(".json") or not name.startswith(allowed_prefixes) for name in historical):
            raise ValueError("Historical provenance exemption outside development evidence")
        _, actual_opaque = registered_evidence_bindings(protocol_name,
            lambda name: json.loads(archive.read(members[name]).decode("utf-8-sig"),
                                    parse_constant=validation.reject_constant),
            lambda name: digests[name], lambda name: name in members)
        opaque = set(manifest.get("opaque_formal_invalid_reports", []))
        if opaque != actual_opaque:
            raise ValueError("Opaque failure artifacts do not match the recorded parse failures")
        graph_edges = 0
        for name, info in members.items():
            if name == archive_tools.INDEX_NAME or not name.endswith(".json") or name in historical or name in opaque:
                continue
            if info.file_size > archive_tools.MAX_JSON_BYTES:
                raise ValueError("JSON exceeds bounded graph inspection limit")
            payload = json.loads(archive.read(info).decode("utf-8-sig"))
            for relative, digest, _ in archive_tools.declared_hashes(payload):
                if digests.get(relative) != digest:
                    raise ValueError(f"Frozen graph mismatch: {name} -> {relative}")
                graph_edges += 1
            sidecar_name = str(Path(name).with_suffix(".sha256")).replace("\\", "/")
            if sidecar_name in members and archive.read(sidecar_name).decode("ascii").strip() != digests[name]:
                raise ValueError(f"JSON sidecar mismatch: {name}")
        if protocol_name in historical or digests[protocol_name] != manifest["qualification_protocol_sha256"]:
            raise ValueError("The frozen protocol cannot be exempted as development provenance")
        frozen = json.loads(archive.read(protocol_name).decode("utf-8-sig"))
        if digests.get(frozen["source_bundle"]) != frozen["source_bundle_sha256"]:
            raise ValueError("R3 frozen source bundle identity mismatch")
    digest = validation.sha(archive_path)
    sidecar = archive_path.with_name(archive_path.name + ".sha256")
    if sidecar.is_file() and sidecar.read_text(encoding="ascii").strip() != digest:
        raise ValueError("External archive SHA256 mismatch")
    return {"passed": True, "file_count": len(expected),
            "declared_frozen_graph_edges_checked": graph_edges,
            "historical_json_records_byte_verified": len(historical),
            "archive_sha256": digest, "extracted": False, "executed": False,
            "external_independent_reproduction": False}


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
            result = {key: manifest[key] for key in (
                "release", "qualification_complete", "qualification_passed",
                "file_count", "payload_bytes", "offline_windows_cp314_wheels_included")}
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
