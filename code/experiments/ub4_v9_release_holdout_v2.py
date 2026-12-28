"""Corrected preregistered U-B4.9-R1 release holdout.

V1 incorrectly classified the application's documented nonzero exit after an
incomplete task as an infrastructure failure, even though a complete JSON
report had been written.  V2 changes only that outcome-classification rule
and uses six new seeds.  No planner, controller, mechanics, or safety source
is changed after the V1 results were observed.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import ub4_v9_release_holdout as base


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "research"
DATA = OUT / "data"


def _configure_v2_globals():
    base.REPORTS = OUT / "reports_ub4_v9_release_holdout_v2"
    base.PROTOCOL = DATA / "ub4_v9_release_holdout_v2_protocol.json"
    base.PROTOCOL_SIDECAR = (
        DATA / "ub4_v9_release_holdout_v2_protocol.sha256")
    base.OUTPUT = DATA / "ub4_v9_release_holdout_v2.json"
    base.OUTPUT_SIDECAR = DATA / "ub4_v9_release_holdout_v2.sha256"
    base.REPORT = OUT / "ub4_v9_release_holdout_v2.md"
    base.SEEDS = (102107, 102223, 102337, 102451, 102563, 102679)


_configure_v2_globals()
_base_source_paths = base._source_paths
_base_freeze_protocol = base.freeze_protocol


def _source_paths_v2():
    sources = set(_base_source_paths())
    sources.update({
        "ub4_v9_release_holdout_v2.py",
        "output/research/data/ub4_v9_release_holdout_protocol.json",
        "output/research/data/ub4_v9_release_holdout_protocol.sha256",
        "output/research/data/ub4_v9_release_holdout.json",
        "output/research/data/ub4_v9_release_holdout.sha256",
    })
    return sorted(sources)


base._source_paths = _source_paths_v2


def _freeze_protocol_v2():
    existed = base.PROTOCOL.exists()
    payload, _ = _base_freeze_protocol()
    if not existed:
        payload["schema_version"] = 2
        payload["role"] = "fresh U-B4.9-R1 release qualification v2"
        payload["protocol_correction"] = {
            "v1_protocol_sha256": base._sha(
                DATA / "ub4_v9_release_holdout_protocol.json"),
            "v1_verdict": "invalid_automatic_gate_due_exit_code_classifier",
            "changed_rule": (
                "a nonzero application exit with a parseable, identity-"
                "matching report is a task outcome; timeout, missing report, "
                "malformed report, or identity mismatch is infrastructure "
                "failure"),
            "algorithm_or_threshold_changed": False,
            "new_unobserved_seeds_required": True,
        }
        payload["reporting_rules"][
            "nonzero_exit_with_valid_report_is_task_outcome"] = True
        payload["reporting_rules"][
            "incomplete_tasks_remain_in_denominator"] = True
        base.PROTOCOL.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        digest = base._sha(base.PROTOCOL)
        base.PROTOCOL_SIDECAR.write_text(digest + "\n", encoding="ascii")
        return payload, digest
    return payload, base._sha(base.PROTOCOL)


base.freeze_protocol = _freeze_protocol_v2


def _run_one_v2(mode, seed, protocol_hash):
    path = base._report_path(mode, seed)
    existing = base._valid(path, mode, seed, protocol_hash)
    if existing is not None:
        return base._row(mode, seed, existing, None, None), None
    spec = base.MODES[mode]
    command = [
        sys.executable, str(ROOT / spec["entry"]),
        "--no-render", "--auto", "--random", "--seed", str(seed),
        "--planner", "ustable", "--tracking", "stopgo",
        "--task-planner", "full", "--carry-mode", "assisted",
        "--operation-hold", "brake", "--retries", "1",
        "--v2-experiment-label", mode, "--report", str(path),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        process = subprocess.run(
            command, cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=1800)
    except subprocess.TimeoutExpired as exc:
        return None, {
            "mode": mode, "seed": seed, "reason": "timeout",
            "stdout_tail": (exc.stdout or "")[-2000:]}
    wall = time.perf_counter() - started
    if not path.exists():
        return None, {
            "mode": mode, "seed": seed, "reason": "missing_report",
            "returncode": process.returncode,
            "stdout_tail": process.stdout[-2000:],
            "stderr_tail": process.stderr[-2000:]}
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, {
            "mode": mode, "seed": seed, "reason": "malformed_report",
            "returncode": process.returncode,
            "error": type(exc).__name__}
    base._attach_identity(path, mode, protocol_hash)
    payload = base._valid(path, mode, seed, protocol_hash)
    if payload is None:
        return None, {
            "mode": mode, "seed": seed,
            "reason": "report_identity_mismatch",
            "returncode": process.returncode}
    return base._row(
        mode, seed, payload, wall, process.returncode), None


base._run_one = _run_one_v2


if __name__ == "__main__":
    base.main()
