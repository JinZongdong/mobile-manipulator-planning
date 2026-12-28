"""Freeze or verify the final U-B4.9-R1 release evidence graph."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
MANIFEST = DATA / "ub4_final_release_manifest.json"
SIDECAR = DATA / "ub4_final_release_manifest.sha256"

FILES = (
    "main_ub4_9_release.py",
    "nav_ub4_9_release.py",
    "run_project_final.py",
    "run_project_final.ps1",
    "ub4_v9_release_holdout.py",
    "ub4_v9_release_holdout_v2.py",
    "validate_ub4_v9_release.py",
    "ub4_v9_release_feedback_regression.py",
    "ub4_final_release_audit.py",
    "requirements-lock.txt",
    "requirements-reproduction-v3.txt",
    "scene.xml",
    "output/research/data/ub4_v6_joint_model.json",
    "output/research/data/ub4_v7_dependency_manifest.json",
    "output/research/data/ub4_v7_dependency_manifest.sha256",
    "output/research/data/ub4_v7_disturbance_holdout_v2_protocol.json",
    "output/research/data/ub4_v7_disturbance_holdout_v2_protocol.sha256",
    "output/research/data/ub4_v7_disturbance_holdout_v2.json",
    "output/research/data/ub4_v9_paired_holdout_protocol.json",
    "output/research/data/ub4_v9_paired_holdout_protocol.sha256",
    "output/research/data/ub4_v9_paired_holdout.json",
    "output/research/data/ub4_v9_paired_holdout_review.json",
    "output/research/data/ub4_v9_release_validation.json",
    "output/research/data/ub4_v9_release_holdout_protocol.json",
    "output/research/data/ub4_v9_release_holdout_protocol.sha256",
    "output/research/data/ub4_v9_release_holdout.json",
    "output/research/data/ub4_v9_release_holdout.sha256",
    "output/research/data/ub4_v9_release_holdout_v2_protocol.json",
    "output/research/data/ub4_v9_release_holdout_v2_protocol.sha256",
    "output/research/data/ub4_v9_release_holdout_v2.json",
    "output/research/data/ub4_v9_release_holdout_v2.sha256",
    "output/research/data/ub4_v9_release_feedback_regression.json",
    "output/research/ub4_final_version_decision.md",
    "REPRODUCIBILITY_UB4_FINAL.md",
    "run_reproduction_ub4_final.ps1",
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def _evidence_checks():
    old = _load("output/research/data/ub4_v9_paired_holdout.json")
    validation = _load(
        "output/research/data/ub4_v9_release_validation.json")
    v1 = _load("output/research/data/ub4_v9_release_holdout.json")
    v2 = _load("output/research/data/ub4_v9_release_holdout_v2.json")
    feedback = _load(
        "output/research/data/ub4_v9_release_feedback_regression.json")
    v2_reports = v2.get("report_sha256") or {}
    report_hashes_match = bool(v2_reports) and all(
        (ROOT / relative).is_file() and _sha(ROOT / relative) == expected
        for relative, expected in v2_reports.items())
    return {
        "original_u_b4_9_promotion_gate_passed": bool(
            old.get("promotion_gate_passed")),
        "release_contract_and_scope_validation_passed": bool(
            validation.get("passed")),
        "v1_invalid_gate_is_preserved_as_failed": (
            v1.get("release_gate_passed") is False),
        "v2_release_gate_passed": bool(v2.get("release_gate_passed")),
        "v2_all_report_hashes_match": report_hashes_match,
        "feedback_inheritance_regression_passed": bool(
            feedback.get("passed")),
        "v2_protocol_sidecar_matches": _sha(
            DATA / "ub4_v9_release_holdout_v2_protocol.json") == (
                DATA / "ub4_v9_release_holdout_v2_protocol.sha256").read_text(
                    encoding="ascii").strip(),
        "v2_result_sidecar_matches": _sha(
            DATA / "ub4_v9_release_holdout_v2.json") == (
                DATA / "ub4_v9_release_holdout_v2.sha256").read_text(
                    encoding="ascii").strip(),
    }


def freeze():
    if MANIFEST.exists() or SIDECAR.exists():
        raise RuntimeError("final manifest already exists; use --verify")
    missing = [relative for relative in FILES
               if not (ROOT / relative).is_file()]
    if missing:
        raise RuntimeError(f"missing final release files: {missing}")
    checks = _evidence_checks()
    if not all(checks.values()):
        raise RuntimeError(f"release evidence check failed: {checks}")
    v2 = _load("output/research/data/ub4_v9_release_holdout_v2.json")
    old = _load("output/research/data/ub4_v9_paired_holdout.json")
    payload = {
        "schema_version": 1,
        "frozen_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "paper_method_name": "Proposed U-B4",
        "mechanics_core": "U-B4.4-frozen",
        "integrated_scientific_version": "U-B4.9",
        "software_release": "U-B4.9-R1",
        "release_entry": "run_project_final.py",
        "selection": {
            "u_b4_7_role": "closed-loop parent and ablation",
            "u_b4_8_role": "unpromoted cache performance experiment",
            "u_b4_9_role": "final integrated scientific method",
            "u_b4_9_r1_role": "final API-hardened software release",
            "u_b4_10_created": False,
        },
        "evidence_summary": {
            "original_u_b4_9_vs_u_b4_7": old.get("aggregates"),
            "original_u_b4_9_paired_results": old.get("paired_results"),
            "release_v2": v2.get("aggregates"),
            "release_v2_paired_results": v2.get("paired_results"),
        },
        "evidence_checks": checks,
        "frozen_files_sha256": {
            relative: _sha(ROOT / relative) for relative in FILES},
        "known_limits": [
            "simulation evidence",
            "no-render holdouts use simulator-truth degraded perception",
            "assisted transport in final task holdouts",
            "small descriptive paired samples",
            "external independent reproduction not yet executed",
            "onboard state estimation remains a conditional extension",
        ],
    }
    MANIFEST.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    SIDECAR.write_text(_sha(MANIFEST) + "\n", encoding="ascii")
    return payload


def verify():
    if not (MANIFEST.exists() and SIDECAR.exists()):
        raise RuntimeError("final release manifest is missing")
    expected_manifest = SIDECAR.read_text(encoding="ascii").strip()
    actual_manifest = _sha(MANIFEST)
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mismatches = [
        relative for relative, expected in
        payload["frozen_files_sha256"].items()
        if not (ROOT / relative).is_file() or
        _sha(ROOT / relative) != expected]
    checks = _evidence_checks()
    result = {
        "manifest_sha256": actual_manifest,
        "manifest_sidecar_matches": actual_manifest == expected_manifest,
        "frozen_file_count": len(payload["frozen_files_sha256"]),
        "frozen_file_mismatches": mismatches,
        "evidence_checks": checks,
        "passed": (
            actual_manifest == expected_manifest and not mismatches and
            all(checks.values())),
        "release": payload.get("software_release"),
    }
    return result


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
            "frozen_file_count": len(payload["frozen_files_sha256"]),
        }, ensure_ascii=False, indent=2))
        return
    result = verify()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
