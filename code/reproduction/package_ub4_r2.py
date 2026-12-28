"""Build/inspect the complete R2 reproduction artifact, never changing a freeze.

The source bundle alone is deliberately insufficient: R1 verification reads a
bounded graph of historical manifests and reports. This packager follows only
declared hash maps and an explicit list of R2 qualification artifacts. It does
not scan the workspace, install dependencies, extract archives or run physics.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import zipfile


ROOT = Path(__file__).resolve().parent
DEFAULT_QUALIFICATION = "output/research/ub4_r2_repair"
HASH_FIELDS = frozenset(("files", "frozen_files_sha256", "files_sha256",
                         "source_sha256", "report_sha256"))
R1_MANIFESTS = ("output/research/data/ub4_final_release_manifest.json",
                "output/research/data/ub4_final_release_manifest_v2.json")
COMPONENTS = ("speed", "execution", "task_search", "boundaries", "alias", "coverage", "payload")
DOCUMENTS = (
    "REPRODUCIBILITY_UB4_R2.md",
    "output/research/bench_validation_plan.md",
    "output/research/bench_validation_protocol_template.json",
    "package_ub4_r2.py",
)
BEFORE_EVIDENCE = (
    "output/research/revalidation_20261024/summary.json",
    "output/research/revalidation_20261024/speed_contract.json",
    "output/research/revalidation_20261024/arm_abort_contract.json",
    "output/research/revalidation_20261024/contact_snapshot.json",
    "output/research/ub4_r2_repair/before/audit.json",
)
OPTIONAL_DOCUMENTS = ("output/research/ub4_r2_repair_report.md",)
INDEX_NAME = "PACKAGE_MANIFEST.json"
DIGEST_RE = re.compile(r"^[0-9a-fA-F]{64}$")
MAX_FILES = 8192
MAX_SINGLE_FILE_BYTES = 512 * 1024 * 1024
MAX_TOTAL_BYTES = 4 * 1024 * 1024 * 1024
MAX_JSON_BYTES = 128 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024


def sha_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            value.update(chunk)
    return value.hexdigest()


def normalized_relative(name):
    """Reject absolute/drive/traversal names, including Windows forms on Linux."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid relative file name: {name!r}")
    normalized = name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (path.is_absolute() or PureWindowsPath(name).drive or
            any(part in ("", ".", "..") for part in normalized.split("/")) or
            ":" in normalized):
        raise ValueError(f"Unsafe archive/project relative path: {name!r}")
    return path.as_posix()


def checked_project_file(root, name):
    name = normalized_relative(name)
    root = Path(root).resolve(strict=True)
    candidate = (root / name).resolve(strict=True)
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError(f"Expected a regular file inside the project: {name}")
    if candidate.stat().st_size > MAX_SINGLE_FILE_BYTES:
        raise ValueError(f"Artifact exceeds the individual-file limit: {name}")
    return candidate


def json_file(path):
    path = Path(path)
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError(f"JSON exceeds the parsing limit: {path.name}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def declared_hashes(value, prefix=""):
    """Only inspect approved hash-map fields, never arbitrary strings/paths."""
    if isinstance(value, dict):
        for key, item in value.items():
            location = f"{prefix}.{key}" if prefix else str(key)
            if key in HASH_FIELDS and isinstance(item, dict):
                for relative, digest in item.items():
                    if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
                        raise ValueError(f"Malformed hash map at {location}: {relative!r}")
                    yield normalized_relative(relative), digest.lower(), location
            else:
                yield from declared_hashes(item, location)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from declared_hashes(item, f"{prefix}[{index}]")


class EvidenceCollector:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.entries = {}
        self._pending = []
        self._parsed = set()
        self._casefold = {}

    def add(self, name, expected=None, reason="explicit artifact"):
        name = normalized_relative(name)
        conflict = self._casefold.get(name.casefold())
        if conflict is not None and conflict != name:
            raise ValueError(f"Case-insensitive file-name collision: {conflict} / {name}")
        self._casefold[name.casefold()] = name
        if name in self.entries:
            actual = self.entries[name]["sha256"]
            if expected is not None and actual != expected.lower():
                raise ValueError(f"Conflicting declared hash for {name}")
            if reason not in self.entries[name]["included_because"]:
                self.entries[name]["included_because"].append(reason)
            return name
        path = checked_project_file(self.root, name)
        digest = sha_file(path)
        if expected is not None and digest != expected.lower():
            raise ValueError(f"Frozen/evidence hash mismatch: {name}")
        self.entries[name] = {"sha256": digest, "bytes": path.stat().st_size,
                              "included_because": [reason]}
        if len(self.entries) > MAX_FILES:
            raise ValueError("Declared evidence graph exceeds file-count limit")
        if sum(entry["bytes"] for entry in self.entries.values()) > MAX_TOTAL_BYTES:
            raise ValueError("Declared artifact graph exceeds total-size limit")
        if path.suffix.lower() == ".json":
            self._pending.append(name)
            sidecar = str(PurePosixPath(name).with_suffix(".sha256"))
            sidecar_path = self.root / sidecar
            if sidecar_path.is_file():
                content = sidecar_path.read_text(encoding="ascii").strip()
                if not DIGEST_RE.fullmatch(content) or content.lower() != digest:
                    raise ValueError(f"JSON SHA256 sidecar mismatch: {sidecar}")
                self.add(sidecar, reason=f"sidecar of {name}")
        return name

    def follow_hash_graph(self):
        while self._pending:
            name = self._pending.pop()
            if name in self._parsed:
                continue
            self._parsed.add(name)
            payload = json_file(checked_project_file(self.root, name))
            for relative, digest, location in declared_hashes(payload):
                self.add(relative, digest, f"{name}:{location}")

    def add_bounded_directory(self, relative, suffixes=(".json", ".log"), maximum=256):
        """One approved directory level, not a recursive workspace scan."""
        directory = (self.root / normalized_relative(relative)).resolve(strict=True)
        if not directory.is_relative_to(self.root) or not directory.is_dir():
            raise ValueError(f"Artifact directory is outside the project: {relative}")
        files = sorted(path for path in directory.iterdir()
                       if path.is_file() and path.suffix.lower() in suffixes)
        if len(files) > maximum:
            raise ValueError(f"Too many artifacts in the explicit directory: {relative}")
        for path in files:
            self.add(path.relative_to(self.root).as_posix(), reason=f"bounded directory {relative}")


def collect_manifest(project_root=ROOT, qualification_root=DEFAULT_QUALIFICATION):
    """Read-only: validate and enumerate the complete, finished release payload."""
    root = Path(project_root).resolve(strict=True)
    qualification = normalized_relative(str(qualification_root))
    collector = EvidenceCollector(root)
    protocol_name = f"{qualification}/qualification_protocol.json"
    collector.add(protocol_name, reason="R2 frozen qualification protocol")
    frozen = json_file(root / protocol_name)
    if frozen.get("release") != "U-B4.9-R2":
        raise ValueError("Unexpected R2 protocol identity")
    if not frozen.get("source_sha256") or not frozen.get("cases"):
        raise ValueError("R2 protocol is missing source identity or planned cases")
    collector.add(frozen["source_bundle"], frozen["source_bundle_sha256"], "R2 pinned source bundle")
    for name in R1_MANIFESTS:
        collector.add(name, reason="R1 original frozen-audit root")
        sidecar = str(PurePosixPath(name).with_suffix(".sha256"))
        collector.add(sidecar, reason="R1 required audit sidecar")
    collector.follow_hash_graph()

    progress_name = f"{qualification}/qualification_progress.json"
    summary_name = f"{qualification}/qualification_summary.json"
    collector.add(progress_name, reason="qualification completion and all outcomes")
    collector.add(summary_name, reason="qualification summary, including failures and limitations")
    progress, summary = json_file(root / progress_name), json_file(root / summary_name)
    if progress.get("complete") is not True:
        raise RuntimeError("Qualification is not complete; no release package is created")
    protocol_digest = collector.entries[protocol_name]["sha256"]
    if progress.get("protocol_sha256") != protocol_digest or summary.get("protocol_sha256") != protocol_digest:
        raise ValueError("Qualification results do not identify this frozen protocol")
    for component in COMPONENTS:
        collector.add(f"{qualification}/components/{component}.json", reason="required R2 component outcome")
        collector.add(f"{qualification}/components/{component}.log", reason="required R2 component log")
    collector.add_bounded_directory(f"{qualification}/components")
    for spec in frozen["cases"]:
        label = spec["label"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
            raise ValueError(f"Invalid protocol case label: {label!r}")
        result_name = f"{qualification}/qualification/{label}.result.json"
        collector.add(result_name, reason="required qualification case result")
        result = json_file(root / result_name)
        report_name = f"{qualification}/qualification/{label}.json"
        expected_report = result.get("report_sha256")
        if not isinstance(expected_report, str) or not DIGEST_RE.fullmatch(expected_report):
            raise ValueError(f"Qualification case has no verifiable report: {label}")
        collector.add(report_name, expected_report, "case result pins this raw report")
        collector.add(f"{qualification}/qualification/{label}.log", reason="raw task execution log")
        collector.add(f"{qualification}/qualification/{label}.parent.log", reason="qualification worker log")
    for key in ("R1_report", "R2_report"):
        collector.add(frozen["additional_preflight_diagnostic"][key], reason="retained RGB physical preflight failure")
    collector.add_bounded_directory(f"{qualification}/preflight_tasks")
    for name in (*DOCUMENTS, *BEFORE_EVIDENCE):
        collector.add(name, reason="reproduction instructions, bench design or before/after evidence")
    for name in OPTIONAL_DOCUMENTS:
        if (root / name).is_file():
            collector.add(name, reason="final repair report")
    collector.follow_hash_graph()
    return {
        "schema_version": 1,
        "release": "U-B4.9-R2",
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "purpose": "Complete simulation reproduction package including R1 audit dependencies",
        "qualification_protocol": protocol_name,
        "qualification_protocol_sha256": protocol_digest,
        "qualification_complete": True,
        "qualification_passed": summary.get("passed") is True,
        "external_independent_reproduction": False,
        "hardware_validation_executed": False,
        "qualification_role": frozen.get("role"),
        "retained_limitations": summary.get("limitations", []),
        "file_count": len(collector.entries),
        "payload_bytes": sum(value["bytes"] for value in collector.entries.values()),
        "files": {name: collector.entries[name] for name in sorted(collector.entries)},
        "integrity_note": "Hashes check integrity, not authorship or authenticity; verify the shared package SHA256 separately.",
    }


def build_package(project_root=ROOT, qualification_root=DEFAULT_QUALIFICATION, release_dir=None):
    """Create a new directory and ZIP; reject existing targets, never overwrite."""
    root = Path(project_root).resolve(strict=True)
    manifest = collect_manifest(root, qualification_root)
    if release_dir is None:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
        release_dir = f"output/research/release/UB4_R2_reproduction_{stamp}"
    relative = normalized_relative(str(release_dir))
    destination = (root / relative).resolve()
    if not destination.is_relative_to(root) or destination == root:
        raise ValueError("Release destination must be a new directory inside the project")
    destination.mkdir(parents=True, exist_ok=False)
    archive_path = destination / "UB4_9_R2_reproduction.zip"
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # Exclusive creation is atomic on both Windows and POSIX. A failed build
    # leaves its incomplete ZIP for inspection; it never deletes or replaces it.
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, metadata in manifest["files"].items():
            source = checked_project_file(root, name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            digest, size = hashlib.sha256(), 0
            with source.open("rb") as handle, archive.open(info, "w", force_zip64=True) as output:
                for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
                    digest.update(chunk)
                    size += len(chunk)
                    output.write(chunk)
            if digest.hexdigest() != metadata["sha256"] or size != metadata["bytes"]:
                raise RuntimeError(f"File changed while packaging; partial archive retained: {name}")
        archive.writestr(INDEX_NAME, manifest_bytes)
    with (destination / INDEX_NAME).open("xb") as handle:
        handle.write(manifest_bytes)
    digest = sha_file(archive_path)
    with (destination / "UB4_9_R2_reproduction.zip.sha256").open("x", encoding="ascii") as handle:
        handle.write(digest + "\n")
    verified = verify_archive(archive_path)
    return {"archive": str(archive_path), "archive_sha256": digest,
            "package_manifest": str(destination / INDEX_NAME),
            "file_count": manifest["file_count"], "qualification_passed": manifest["qualification_passed"],
            "read_only_archive_verification": verified}


def verify_archive(archive_path):
    """Stream-check a ZIP without extracting files or executing its contents."""
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path, "r") as archive:
        infos = archive.infolist()
        if len(infos) > MAX_FILES + 1:
            raise ValueError("Archive contains too many entries")
        members, folded, total = {}, set(), 0
        for info in infos:
            name = normalized_relative(info.filename)
            if name in members or name.casefold() in folded or info.is_dir():
                raise ValueError(f"Duplicate, ambiguous or directory archive entry: {name}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Symbolic-link archive entries are not accepted: {name}")
            if info.file_size > MAX_SINGLE_FILE_BYTES:
                raise ValueError(f"Archive member exceeds size limit: {name}")
            members[name] = info
            folded.add(name.casefold())
            total += info.file_size
        if total > MAX_TOTAL_BYTES:
            raise ValueError("Archive exceeds total decompressed-size limit")
        if INDEX_NAME not in members or members[INDEX_NAME].file_size > MAX_JSON_BYTES:
            raise ValueError("Missing or oversized package manifest")
        manifest = json.loads(archive.read(INDEX_NAME).decode("utf-8"))
        expected = manifest.get("files")
        if not isinstance(expected, dict) or not expected:
            raise ValueError("Package manifest has no file index")
        if set(members) != set(expected) | {INDEX_NAME}:
            raise ValueError("Archive contains missing or unsigned extra files")
        if manifest.get("file_count") != len(expected):
            raise ValueError("Package file count is inconsistent")
        digests = {}
        for name, metadata in expected.items():
            normalized_relative(name)
            if members[name].file_size != metadata["bytes"]:
                raise ValueError(f"Archive size mismatch: {name}")
            digest = hashlib.sha256()
            with archive.open(members[name], "r") as handle:
                for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
            if actual != metadata["sha256"]:
                raise ValueError(f"Archive SHA256 mismatch: {name}")
            digests[name] = actual
        # Recheck all declared frozen-source/evidence links inside the archive.
        # Do not treat the package index's richer metadata as an old hash map.
        graph_edges = 0
        for name, info in members.items():
            if name == INDEX_NAME or not name.lower().endswith(".json"):
                continue
            if info.file_size > MAX_JSON_BYTES:
                raise ValueError(f"JSON graph member exceeds size limit: {name}")
            payload = json.loads(archive.read(info).decode("utf-8-sig"))
            for relative, declared, _ in declared_hashes(payload):
                if relative not in digests or digests[relative] != declared:
                    raise ValueError(f"Archived frozen/evidence graph mismatch: {name} -> {relative}")
                graph_edges += 1
            sidecar = str(PurePosixPath(name).with_suffix(".sha256"))
            if sidecar in members:
                content = archive.read(sidecar).decode("ascii").strip().lower()
                if content != digests[name]:
                    raise ValueError(f"Archived sidecar mismatch: {sidecar}")
        protocol_name = normalized_relative(manifest["qualification_protocol"])
        frozen = json.loads(archive.read(protocol_name).decode("utf-8-sig"))
        bundle = normalized_relative(frozen["source_bundle"])
        if digests.get(bundle) != frozen["source_bundle_sha256"]:
            raise ValueError("Archived R2 source bundle hash mismatch")
        if digests[protocol_name] != manifest["qualification_protocol_sha256"]:
            raise ValueError("Archived R2 protocol identity mismatch")
    sidecar = archive_path.with_name(archive_path.name + ".sha256")
    actual_archive = sha_file(archive_path)
    if sidecar.is_file() and sidecar.read_text(encoding="ascii").strip().lower() != actual_archive:
        raise ValueError("External ZIP SHA256 sidecar mismatch")
    return {"passed": True, "file_count": len(expected), "declared_graph_edges_checked": graph_edges,
            "archive_sha256": actual_archive, "extracted": False, "executed": False,
            "external_independent_reproduction": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true", help="read-only complete-payload check; no ZIP is created")
    group.add_argument("--build", action="store_true", help="create a new release directory and full ZIP")
    group.add_argument("--verify", type=Path, metavar="ZIP", help="read-only verification without extraction")
    parser.add_argument("--qualification-root", default=DEFAULT_QUALIFICATION,
                        help="project-relative completed qualification directory")
    parser.add_argument("--release-dir", help="new project-relative release directory; cannot already exist")
    args = parser.parse_args()
    if args.verify:
        result = verify_archive(args.verify)
    elif args.build:
        result = build_package(ROOT, args.qualification_root, args.release_dir)
    else:
        manifest = collect_manifest(ROOT, args.qualification_root)
        result = {key: manifest[key] for key in ("release", "qualification_complete", "qualification_passed",
                   "qualification_protocol_sha256", "file_count", "payload_bytes", "retained_limitations")}
        result["files"] = list(manifest["files"])
        result["created_archive"] = False
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
