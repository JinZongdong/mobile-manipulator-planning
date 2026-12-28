"""Preregistered fresh four-method task holdout for U-B4.4R."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import ub4_v6_task_benchmark as base
from mechanics_v6 import MODEL_SHA256


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
base.REPORTS = ROOT / "output" / "research" / "reports_ub4_v6_taskfix_holdout"
base.PROTOCOL = DATA / "ub4_v6_taskfix_holdout_protocol.json"
base.SIDECAR = DATA / "ub4_v6_taskfix_holdout_protocol.sha256"
base.OUTPUT = DATA / "ub4_v6_taskfix_holdout.json"
base.CSV_OUTPUT = DATA / "ub4_v6_taskfix_holdout.csv"
base.REPORT = ROOT / "output" / "research" / "ub4_v6_taskfix_holdout.md"
base.SEEDS = (
    53017, 54001, 55009, 56003, 57037, 58013,
    59021, 60013, 61001, 62003, 63011, 64007,
)
base.MODES = {
    "u_b4_1": "main_v3.py",
    "u_b4_4": "main_v6_frozen.py",
    "u_b4_4_r": "main_v6_taskfix.py",
    "fixed_low_055": "main_v6_fixed_low.py",
}
base.MODEL_SHA256 = MODEL_SHA256


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_protocol():
    if base.PROTOCOL.exists() or base.SIDECAR.exists():
        if not (base.PROTOCOL.exists() and base.SIDECAR.exists()):
            raise RuntimeError("holdout protocol/sidecar mismatch")
        digest = _sha(base.PROTOCOL)
        if digest != base.SIDECAR.read_text(encoding="ascii").strip():
            raise RuntimeError("holdout protocol hash mismatch")
        payload = json.loads(base.PROTOCOL.read_text(encoding="utf-8"))
        if payload["model_sha256"] != MODEL_SHA256:
            raise RuntimeError("frozen mechanics model mismatch")
        for name, expected in payload["source_sha256"].items():
            if _sha(ROOT / name) != expected:
                raise RuntimeError(f"frozen source changed: {name}")
        return payload, digest

    sources = (
        "main_v3.py", "main_v6.py", "main_v6_frozen.py",
        "main_v6_taskfix.py", "main_v6_fixed_low.py", "mechanics_v6.py",
        "nav_v6.py", "ub4_v6_taskfix_holdout.py", "scene.xml",
    )
    payload = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "outcomes_observed_before_freeze": False,
        "role": (
            "fresh paired task holdout after U-B4.4R development; "
            "simulation only"),
        "model_sha256": MODEL_SHA256,
        "source_sha256": {name: _sha(ROOT / name) for name in sources},
        "development_source_sha256": (
            "a39e4f9a40b43f089efd61bd6ed486c29cc1a117d5e559d8610d7b7f26ee8cc8"),
        "seeds": list(base.SEEDS),
        "seed_overlap_with_prior_task_sets": [],
        "modes": base.MODES,
        "common_configuration": {
            "random_layout": True,
            "auto_three_block_task": True,
            "planner": "ustable",
            "task_planner": "full",
            "tracking": "stopgo",
            "carry_mode": "assisted",
            "operation_hold": "brake",
            "retries": 1,
        },
        "formal_acceptance": {
            "all_48_runs_present": True,
            "zero_execution_failures": True,
            "u_b4_4_r_complete_layouts_not_worse_than_u_b4_1": True,
            "u_b4_4_r_block_successes_not_worse_than_u_b4_1": True,
            "u_b4_4_r_complete_layouts_not_worse_than_u_b4_4": True,
            "u_b4_4_r_block_successes_not_worse_than_u_b4_4": True,
            "zero_u_b4_4_r_payload_drops": True,
            "zero_u_b4_4_r_persistent_contact_loss": True,
            "u_b4_4_r_mean_task_planning_wall_s_le_180": True,
        },
        "reporting_rules": {
            "all_layouts_remain_in_denominator": True,
            "same_seed_is_paired_across_modes": True,
            "no_post_holdout_tuning": True,
            "feedback_state_source": "mujoco_truth",
            "descriptive_sample_not_powered_generalization_claim": True,
        },
    }
    base.PROTOCOL.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    digest = _sha(base.PROTOCOL)
    base.SIDECAR.write_text(digest + "\n", encoding="ascii")
    return payload, digest


base.freeze_protocol = freeze_protocol


def _report_metrics(mode):
    planning, contact = [], []
    for seed in base.SEEDS:
        path = base.REPORTS / f"{mode}_seed{seed}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        summary = payload["summary"]
        planning.append(float(summary.get("task_planning_wall_time_s") or 0.0))
        contact.append(float(summary.get("total_wheel_contact_loss_s") or 0.0))
    return {
        "mean_task_planning_wall_s": float(np.mean(planning)),
        "total_persistent_contact_loss_s": float(np.sum(contact)),
    }


def _postcheck():
    result = json.loads(base.OUTPUT.read_text(encoding="utf-8"))
    aggregates = result["aggregates"]
    baseline = aggregates["u_b4_1"]
    frozen = aggregates["u_b4_4"]
    candidate = aggregates["u_b4_4_r"]
    extra = {mode: _report_metrics(mode) for mode in base.MODES}
    checks = {
        "all_48_runs_present": len(result["rows"]) == 48,
        "zero_execution_failures": not result["execution_failures"],
        "u_b4_4_r_complete_layouts_not_worse_than_u_b4_1":
            candidate["complete_layouts"] >= baseline["complete_layouts"],
        "u_b4_4_r_block_successes_not_worse_than_u_b4_1":
            candidate["block_successes"] >= baseline["block_successes"],
        "u_b4_4_r_complete_layouts_not_worse_than_u_b4_4":
            candidate["complete_layouts"] >= frozen["complete_layouts"],
        "u_b4_4_r_block_successes_not_worse_than_u_b4_4":
            candidate["block_successes"] >= frozen["block_successes"],
        "zero_u_b4_4_r_payload_drops": candidate["payload_drops"] == 0,
        "zero_u_b4_4_r_persistent_contact_loss":
            extra["u_b4_4_r"]["total_persistent_contact_loss_s"] == 0.0,
        "u_b4_4_r_mean_task_planning_wall_s_le_180":
            extra["u_b4_4_r"]["mean_task_planning_wall_s"] <= 180.0,
    }
    result["additional_metrics"] = extra
    result["formal_checks"] = checks
    result["passed"] = bool(result["complete"] and all(checks.values()))
    base.OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    lines = [
        "# U-B4.4R 四方法新封存完整任务测试", "",
        "> 12个全新配对随机布局；协议、源码与力学模型均在结果产生前冻结。",
        "", "| 方法 | 完整布局 | 物块成功 | 完成布局平均时间(s) | 平均峰值侧滑(m/s) | 平均任务规划时间(s) | 掉落 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in aggregates.items():
        task_time = item["mean_simulated_task_s_complete"]
        slip = item["mean_max_lateral_slip_mps"]
        lines.append(
            f"| {name} | {item['complete_layouts']}/{item['layouts']} | "
            f"{item['block_successes']}/{item['block_trials']} | "
            f"{'—' if task_time is None else f'{task_time:.1f}'} | "
            f"{'—' if slip is None else f'{slip:.4f}'} | "
            f"{extra[name]['mean_task_planning_wall_s']:.1f} | "
            f"{item['payload_drops']} |")
    lines.extend([
        "", f"- 协议SHA256：`{result['protocol_sha256']}`。",
        f"- U-B4.4模型SHA256：`{result['model_sha256']}`。",
        f"- 总体验收：{'通过' if result['passed'] else '未通过'}。",
        "", "```json",
        json.dumps(checks, ensure_ascii=False, indent=2), "```", "",
    ])
    base.REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "passed": result["passed"], "checks": checks,
        "aggregates": aggregates, "additional_metrics": extra,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    base.main()
    if "--freeze-only" not in sys.argv:
        _postcheck()
