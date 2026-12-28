"""Freeze or verify the ASCII-safe final release packaging manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import ub4_final_release_audit as parent


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
MANIFEST = DATA / "ub4_final_release_manifest_v2.json"
SIDECAR = DATA / "ub4_final_release_manifest_v2.sha256"
FILES = (
    "run_reproduction_ub4_final_v2.ps1",
    "ub4_final_release_audit_v2.py",
    "output/research/data/ub4_final_release_manifest.json",
    "output/research/data/ub4_final_release_manifest.sha256",
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parent_result():
    result = parent.verify()
    if not result["passed"]:
        raise RuntimeError(f"parent release manifest failed: {result}")
    return result


def freeze():
    if MANIFEST.exists() or SIDECAR.exists():
        raise RuntimeError("packaging v2 manifest exists; use --verify")
    missing = [relative for relative in FILES
               if not (ROOT / relative).is_file()]
    if missing:
        raise RuntimeError(f"missing packaging files: {missing}")
    parent_result = _parent_result()
    payload = {
        "schema_version": 2,
        "frozen_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "software_release": "U-B4.9-R1",
        "scientific_method_changed": False,
        "simulation_evidence_changed": False,
        "supersedes_packaging_manifest_sha256": parent_result[
            "manifest_sha256"],
        "correction": (
            "replace the UTF-8-no-BOM PowerShell convenience launcher with "
            "an ASCII-only launcher compatible with Windows PowerShell 5"),
        "recommended_reproduction_launcher": (
            "run_reproduction_ub4_final_v2.ps1"),
        "files_sha256": {
            relative: _sha(ROOT / relative) for relative in FILES},
        "parent_release_verification": parent_result,
    }
    MANIFEST.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    SIDECAR.write_text(_sha(MANIFEST) + "\n", encoding="ascii")
    return payload


def verify():
    if not (MANIFEST.exists() and SIDECAR.exists()):
        raise RuntimeError("packaging v2 manifest is missing")
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    actual = _sha(MANIFEST)
    expected = SIDECAR.read_text(encoding="ascii").strip()
    mismatches = [
        relative for relative, digest in payload["files_sha256"].items()
        if not (ROOT / relative).is_file() or
        _sha(ROOT / relative) != digest]
    parent_result = _parent_result()
    return {
        "manifest_sha256": actual,
        "manifest_sidecar_matches": actual == expected,
        "file_mismatches": mismatches,
        "parent_release_passed": parent_result["passed"],
        "passed": (
            actual == expected and not mismatches and
            parent_result["passed"]),
        "release": payload["software_release"],
        "recommended_reproduction_launcher": payload[
            "recommended_reproduction_launcher"],
    }


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        payload = freeze()
        print(json.dumps({
            "manifest": str(MANIFEST),
            "manifest_sha256": _sha(MANIFEST),
            "release": payload["software_release"],
        }, ensure_ascii=False, indent=2))
        return
    result = verify()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
