"""Frozen paired task confirmation for U-B4.1 and U-B4.4 variants."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from mechanics_v6 import MODEL_SHA256


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
REPORTS = ROOT / "output" / "research" / "reports_ub4_v6_task"
PROTOCOL = DATA / "ub4_v6_task_benchmark_protocol.json"
SIDECAR = DATA / "ub4_v6_task_benchmark_protocol.sha256"
OUTPUT = DATA / "ub4_v6_task_benchmark.json"
CSV_OUTPUT = DATA / "ub4_v6_task_benchmark.csv"
REPORT = ROOT / "output" / "research" / "ub4_v6_task_benchmark.md"
SEEDS = (16001, 17011, 18013, 19001, 20011)
MODES = {
    "u_b4_1": "main_v3.py",
    "u_b4_4_open_loop": "main_v6_open_loop.py",
    "u_b4_4_feedback": "main_v6.py",
    "fixed_low_055": "main_v6_fixed_low.py",
}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_protocol():
    if PROTOCOL.exists() or SIDECAR.exists():
        if not (PROTOCOL.exists() and SIDECAR.exists()):
            raise RuntimeError("task benchmark protocol/sidecar mismatch")
        digest = _sha(PROTOCOL)
        if digest != SIDECAR.read_text(encoding="ascii").strip():
            raise RuntimeError("task benchmark protocol hash mismatch")
        payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        if payload["model_sha256"] != MODEL_SHA256:
            raise RuntimeError("task benchmark model mismatch")
        return payload, digest
    source_hashes = {
        name: _sha(ROOT / name) for name in (
            "main_v3.py", "main_v6.py", "main_v6_open_loop.py",
            "main_v6_fixed_low.py", "mechanics_v6.py", "nav_v6.py",
            "ub4_v6_task_benchmark.py", "scene.xml")}
    payload = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "outcomes_observed_before_freeze": False,
        "role": "small paired task-level confirmation; not powered final inference",
        "model_sha256": MODEL_SHA256, "source_sha256": source_hashes,
        "seeds": list(SEEDS), "modes": MODES,
        "common_configuration": {
            "random_layout": True, "auto_three_block_task": True,
            "planner": "ustable", "task_planner": "full",
            "tracking": "stopgo", "carry_mode": "assisted",
            "operation_hold": "brake", "retries": 1,
        },
        "reporting_rules": {
            "all_layouts_remain_in_denominator": True,
            "same_seed_is_paired_across_modes": True,
            "no_post_benchmark_model_tuning": True,
            "feedback_state_source": "mujoco_truth",
        },
    }
    PROTOCOL.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    digest = _sha(PROTOCOL); SIDECAR.write_text(digest + "\n", encoding="ascii")
    return payload, digest


def _report_path(mode, seed):
    return REPORTS / f"{mode}_seed{seed}.json"


def _valid(path, seed):
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return payload if int(payload.get("seed", -1)) == int(seed) else None


def _row(mode, seed, payload, wall_s, returncode):
    summary = payload["summary"]
    planning = payload.get("planning", {})
    execution = planning.get("execution_feedback", {})
    records = planning.get("records", [])
    return {
        "mode": mode, "seed": int(seed),
        "layout_complete": int(summary.get("successes", 0) == 3),
        "block_successes": int(summary.get("successes", 0)),
        "block_trials": int(summary.get("trials", 0)),
        "simulated_task_s": summary.get("simulated_task_s"),
        "process_wall_s": wall_s,
        "max_lateral_slip_mps": summary.get("max_abs_lateral_slip_proxy_mps"),
        "minimum_wheel_load_p05_n": summary.get("minimum_wheel_load_p05_n"),
        "persistent_contact_loss_s": summary.get("total_wheel_contact_loss_s"),
        "payload_drop_count": summary.get("payload_drop_event_count"),
        "planning_failures": summary.get("planning_failures"),
        "minimum_recommended_speed_scale": planning.get(
            "min_recommended_speed_scale"),
        "mechanics_rejections": int(sum(
            int(record.get("mechanics_rejections", 0)) for record in records)),
        "route_calls": int(planning.get("calls", len(records))),
        "feedback_slowdowns": int(execution.get("slowdown_count", 0)),
        "feedback_replans": int(execution.get("replan_count", 0)),
        "minimum_feedback_scale": execution.get("minimum_feedback_scale"),
        "returncode": returncode,
    }


def _run_one(mode, seed):
    path = _report_path(mode, seed)
    existing = _valid(path, seed)
    if existing is not None:
        return _row(mode, seed, existing, None, None), None
    command = [
        sys.executable, str(ROOT / MODES[mode]), "--no-render", "--auto",
        "--random", "--seed", str(seed), "--planner", "ustable",
        "--tracking", "stopgo", "--task-planner", "full",
        "--carry-mode", "assisted", "--operation-hold", "brake",
        "--retries", "1", "--v2-experiment-label", mode,
        "--report", str(path),
    ]
    started = time.perf_counter()
    try:
        process = subprocess.run(
            command, cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=1200)
    except subprocess.TimeoutExpired as exc:
        return None, {"mode": mode, "seed": seed, "reason": "timeout",
                      "stdout_tail": (exc.stdout or "")[-1200:]}
    payload = _valid(path, seed)
    if payload is None:
        return None, {"mode": mode, "seed": seed,
                      "reason": "missing_or_invalid_report",
                      "returncode": process.returncode,
                      "stdout_tail": process.stdout[-1200:],
                      "stderr_tail": process.stderr[-1200:]}
    return _row(mode, seed, payload, time.perf_counter() - started,
                process.returncode), None


def _aggregate(rows):
    result = {}
    for mode in MODES:
        subset = [row for row in rows if row["mode"] == mode]
        complete = [row for row in subset if row["layout_complete"]]
        def mean(key, selected=subset):
            values = [float(row[key]) for row in selected if row.get(key) is not None]
            return float(np.mean(values)) if values else None
        result[mode] = {
            "layouts": len(subset),
            "complete_layouts": sum(row["layout_complete"] for row in subset),
            "block_successes": sum(row["block_successes"] for row in subset),
            "block_trials": sum(row["block_trials"] for row in subset),
            "mean_simulated_task_s_complete": mean("simulated_task_s", complete),
            "mean_max_lateral_slip_mps": mean("max_lateral_slip_mps"),
            "mean_minimum_wheel_load_p05_n": mean("minimum_wheel_load_p05_n"),
            "total_mechanics_rejections": sum(row["mechanics_rejections"] for row in subset),
            "layouts_with_adaptive_slowdown": sum(
                row.get("minimum_recommended_speed_scale") is not None and
                float(row["minimum_recommended_speed_scale"]) < 0.999
                for row in subset),
            "feedback_slowdowns": sum(row["feedback_slowdowns"] for row in subset),
            "feedback_replans": sum(row["feedback_replans"] for row in subset),
            "payload_drops": sum(int(row.get("payload_drop_count") or 0)
                                 for row in subset),
        }
    return result


def write_result(protocol, digest, rows, failures):
    aggregates = _aggregate(rows)
    result = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "protocol_sha256": digest, "model_sha256": MODEL_SHA256,
        "scope": protocol["role"],
        "complete": len(rows) == len(SEEDS) * len(MODES) and not failures,
        "execution_failures": failures, "aggregates": aggregates, "rows": rows,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    if rows:
        with CSV_OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    lines = [
        "# U-B4.4小规模配对完整任务确认", "",
        "> 五个新随机布局；用于确认系统行为，不作为有统计功效的最终任务推断。", "",
        "| 方法 | 完整布局 | 物块成功 | 完成布局仿真时间(s) | 平均峰值侧滑(m/s) | 自适应降速布局 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, item in aggregates.items():
        time_value = item["mean_simulated_task_s_complete"]
        slip_value = item["mean_max_lateral_slip_mps"]
        lines.append(
            f"| {mode} | {item['complete_layouts']}/{item['layouts']} | "
            f"{item['block_successes']}/{item['block_trials']} | "
            f"{'—' if time_value is None else f'{time_value:.1f}'} | "
            f"{'—' if slip_value is None else f'{slip_value:.3f}'} | "
            f"{item['layouts_with_adaptive_slowdown']} |")
    lines.extend(["", f"- 执行失败：{len(failures)}。", ""])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    protocol, digest = freeze_protocol()
    if args.freeze_only:
        print(json.dumps({"protocol_sha256": digest, "seeds": list(SEEDS),
                          "modes": MODES}, ensure_ascii=False, indent=2))
        return
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    # Generate each seed's shared layout cache with the baseline first.
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        futures = {pool.submit(_run_one, "u_b4_1", seed): seed for seed in SEEDS}
        for future in concurrent.futures.as_completed(futures):
            row, failure = future.result()
            (rows if row else failures).append(row if row else failure)
            print(f"[task-v6] baseline seed={futures[future]} done", flush=True)
    tasks = [(mode, seed) for seed in SEEDS for mode in MODES if mode != "u_b4_1"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(_run_one, *task): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            row, failure = future.result()
            (rows if row else failures).append(row if row else failure)
            print(f"[task-v6] {futures[future]} done", flush=True)
    rows.sort(key=lambda row: (SEEDS.index(row["seed"]),
                               list(MODES).index(row["mode"])))
    result = write_result(protocol, digest, rows, failures)
    print(json.dumps({"complete": result["complete"],
                      "aggregates": result["aggregates"],
                      "execution_failures": failures},
                     ensure_ascii=False, indent=2))
    if not result["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
