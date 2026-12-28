"""Structured failure taxonomy for the post-freeze closed-loop experiments.

The 2026-10-08 baseline reports remain immutable.  This module can annotate a
new report in memory, or audit the historical reports without rewriting them.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_REPORTS = ROOT / "output" / "research" / "reports_sci_final"
DEFAULT_JSON = ROOT / "output" / "research" / "data" / "failure_audit_v2.json"
DEFAULT_MD = ROOT / "output" / "research" / "failure_audit_v2.md"


# Rules are ordered from specific execution failures to broad fallbacks.
RULES = (
    ("无法规划到方块停靠点", "navigation.pick.no_reachable_parking",
     "pick_navigation", "reobserve_replan_alternate_pick_parking",
     "没有找到可执行的抓取停车位或到达路线"),
    ("未检测到障碍方块", "perception.scene.incomplete",
     "scene_perception", "reobserve_scene_before_replanning",
     "场景观测不完整，未安全执行导航"),
    ("目标位置变化过大", "perception.target.moved_after_navigation",
     "target_perception", "reobserve_target_and_replan_pick",
     "停车后目标移动，需要重新观测和规划"),
    ("次尝试未检测到", "perception.target.not_detected",
     "target_perception", "change_view_and_reobserve_target",
     "未检测到目标方块"),
    ("高位接近不可达", "manipulation.pick.high_approach_unreachable",
     "pick_manipulation", "switch_pick_parking_and_recompute_ik",
     "抓取高位接近姿态不可达"),
    ("接近点不可达", "manipulation.pick.approach_unreachable",
     "pick_manipulation", "switch_pick_parking_and_recompute_ik",
     "抓取接近姿态不可达"),
    ("抓取点不可达", "manipulation.pick.grasp_pose_unreachable",
     "pick_manipulation", "switch_pick_parking_and_recompute_ik",
     "抓取姿态不可达"),
    ("近距离观测到目标移动", "manipulation.pick.target_shift_excessive",
     "pick_manipulation", "release_reobserve_and_replan_pick",
     "近距离观测发现目标移动超限"),
    ("近距离重对准后仍偏移", "manipulation.pick.visual_servo_failed",
     "pick_manipulation", "release_change_approach_and_retry",
     "近距离重对准未收敛"),
    ("真实试抬未通过", "manipulation.pick.probe_lift_failed",
     "pick_manipulation", "release_reobserve_and_retry_grasp",
     "双指接触试抬未通过"),
    ("纯接触模式在完整抬升中失去稳定夹持",
     "manipulation.pick.physical_hold_lost", "pick_manipulation",
     "lower_release_and_try_safer_grasp", "完整抬升时物理夹持失稳"),
    ("抬升失败", "manipulation.pick.lift_failed", "pick_manipulation",
     "lower_release_and_retry_from_alternate_parking", "抓取后抬升失败"),
    ("转运姿态不可达", "manipulation.transport.pose_unreachable",
     "transport_posture", "select_alternate_transport_posture",
     "运输姿态不可达"),
    ("无法规划到放置区停靠点", "navigation.place.no_reachable_parking",
     "place_navigation", "replan_alternate_place_parking",
     "没有找到可执行的放置停车位或到达路线"),
    ("未检测到携带的方块", "manipulation.place.payload_missing",
     "place_manipulation", "locate_payload_then_recover_or_stop",
     "放置前未检测到携带物"),
    ("转运不可达", "manipulation.place.transfer_unreachable",
     "place_manipulation", "switch_place_parking_and_recompute_ik",
     "从运输姿态到放置上方不可达"),
    ("放置点不可达", "manipulation.place.pose_unreachable",
     "place_manipulation", "switch_place_parking_and_recompute_ik",
     "放置姿态不可达"),
    ("释放后抬升失败", "manipulation.place.retreat_failed",
     "place_manipulation", "verify_payload_then_safe_arm_retreat",
     "释放后机械臂未能安全抬升"),
    ("放置完成但机械臂未可靠收回", "manipulation.place.retract_failed",
     "place_manipulation", "verify_payload_then_safe_arm_retract",
     "放置后机械臂未可靠收回"),
    ("距指定落点", "manipulation.place.tolerance_failed",
     "place_verification", "reobserve_and_correct_place",
     "放置结果超出目标容差"),
    ("执行后视觉未检测到目标方块", "verification.target.not_detected",
     "postcondition_verification", "change_view_and_reobserve_result",
     "执行后视觉未检测到目标"),
    ("视觉后置条件未满足", "verification.place.tolerance_failed",
     "postcondition_verification", "reobserve_and_correct_place",
     "视觉后置条件未满足"),
    ("未检测到 green 放置区", "perception.zone.not_detected",
     "scene_perception", "change_view_and_reobserve_zone",
     "未检测到绿色放置区"),
)


NO_ACTION_RULES = (
    ("目标未识别或没有可达停车点", "task_planning.no_executable_action",
     "task_planning", "reobserve_then_replan_remaining_task",
     "没有可执行的下一目标；旧报告未区分未识别与不可达"),
    ("最终场景中方块离开区域或视觉无法确认",
     "verification.final_scene_failed", "final_scene_verification",
     "reobserve_and_recover_final_scene",
     "最终场景后置条件未通过"),
)


_last_failure = None


def _match(text: str, rules=RULES):
    for pattern, code, stage, recovery, label in rules:
        if pattern in text:
            return {
                "code": code,
                "stage": stage,
                "label": label,
                "recommended_recovery": recovery,
                "matched_pattern": pattern,
            }
    return None


def classify_attempt(attempt: dict) -> dict:
    if attempt.get("success"):
        return {
            "code": "success", "stage": "complete", "label": "执行成功",
            "recommended_recovery": "none", "matched_pattern": None,
        }
    logs = [str(item) for item in (attempt.get("control_log") or [])]
    reason = str(attempt.get("failure_reason") or "")
    text = "\n".join(logs + [reason])
    matched = _match(text)
    if matched:
        return matched
    if not attempt.get("controller_success", False):
        return {
            "code": "execution.unclassified", "stage": "execution",
            "label": "执行失败，但现有日志不足以进一步分类",
            "recommended_recovery": "safe_stop_reobserve_and_diagnose",
            "matched_pattern": None,
        }
    return {
        "code": "verification.unclassified", "stage": "postcondition_verification",
        "label": "执行后验证失败，但现有日志不足以进一步分类",
        "recommended_recovery": "reobserve_and_diagnose",
        "matched_pattern": None,
    }


def classify_trial(trial: dict) -> dict:
    if trial.get("success"):
        return {
            "code": "success", "stage": "complete", "label": "任务成功",
            "recommended_recovery": "none", "matched_pattern": None,
        }
    attempts = trial.get("attempts") or []
    if attempts:
        return classify_attempt(attempts[-1])
    reason = str(trial.get("failure_reason") or "")
    matched = _match(reason, NO_ACTION_RULES)
    if matched:
        return matched
    return {
        "code": "task.unclassified", "stage": "task",
        "label": "任务失败，但没有执行尝试或充分日志",
        "recommended_recovery": "reobserve_and_diagnose",
        "matched_pattern": None,
    }


def structured_failure_reason(log_lines) -> str:
    """Drop-in replacement for the legacy generic failure-reason helper."""
    global _last_failure
    attempt = {"success": False, "controller_success": False,
               "control_log": list(log_lines), "failure_reason": ""}
    _last_failure = classify_attempt(attempt)
    return f"{_last_failure['code']}：{_last_failure['label']}"


def last_failure() -> dict | None:
    return None if _last_failure is None else dict(_last_failure)


def reset_failure_context():
    global _last_failure
    _last_failure = None


def annotate_records(records: list[dict]) -> dict:
    codes = collections.Counter()
    stages = collections.Counter()
    recovery_attempts = 0
    recovery_successes = 0
    for trial in records:
        previous = None
        trace = []
        for attempt in trial.get("attempts") or []:
            classification = classify_attempt(attempt)
            attempt["failure_code"] = classification["code"]
            attempt["failure_stage"] = classification["stage"]
            attempt["failure_label"] = classification["label"]
            attempt["recommended_recovery"] = classification["recommended_recovery"]
            if previous is not None:
                recovery_attempts += 1
                attempt["recovery_trigger_code"] = previous["code"]
                attempt["recovery_action"] = previous["recommended_recovery"]
                attempt["recovery_succeeded"] = bool(attempt.get("success"))
                recovery_successes += int(bool(attempt.get("success")))
            if classification["code"] != "success":
                trace.append(classification["code"])
            previous = classification
        terminal = classify_trial(trial)
        trial["failure_code"] = terminal["code"]
        trial["failure_stage"] = terminal["stage"]
        trial["failure_label"] = terminal["label"]
        trial["recommended_recovery"] = terminal["recommended_recovery"]
        trial["failure_trace"] = trace
        if terminal["code"] != "success":
            codes[terminal["code"]] += 1
            stages[terminal["stage"]] += 1
    return {
        "terminal_failure_counts": dict(sorted(codes.items())),
        "terminal_failure_stage_counts": dict(sorted(stages.items())),
        "recovery_attempts": recovery_attempts,
        "recovery_successes": recovery_successes,
        "recovery_success_rate": (
            recovery_successes / recovery_attempts if recovery_attempts else None),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_reports(report_paths: list[Path]) -> dict:
    aggregate_codes = collections.Counter()
    aggregate_stages = collections.Counter()
    rows = []
    legacy_generic = 0
    attempt_count = 0
    for path in report_paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        records = report.get("trials") or []
        summary = annotate_records(records)
        aggregate_codes.update(summary["terminal_failure_counts"])
        aggregate_stages.update(summary["terminal_failure_stage_counts"])
        for trial in records:
            if trial.get("success"):
                continue
            legacy_generic += int(trial.get("failure_reason") == "控制器未满足目标")
            attempt_count += len(trial.get("attempts") or [])
            rows.append({
                "report": str(path.relative_to(ROOT)).replace("\\", "/"),
                "seed": report.get("seed"),
                "target_color": trial.get("target_color"),
                "legacy_reason": trial.get("failure_reason"),
                "failure_code": trial.get("failure_code"),
                "failure_stage": trial.get("failure_stage"),
                "failure_label": trial.get("failure_label"),
                "recommended_recovery": trial.get("recommended_recovery"),
                "attempt_count": len(trial.get("attempts") or []),
                "failure_trace": trial.get("failure_trace"),
            })
    return {
        "schema_version": 1,
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "read-only reclassification of frozen Full-method reports",
        "report_count": len(report_paths),
        "failed_trial_count": len(rows),
        "failed_attempt_count": attempt_count,
        "legacy_generic_failure_count": legacy_generic,
        "unclassified_terminal_count": sum(
            count for code, count in aggregate_codes.items()
            if code.endswith("unclassified")),
        "terminal_failure_counts": dict(sorted(aggregate_codes.items())),
        "terminal_failure_stage_counts": dict(sorted(aggregate_stages.items())),
        "rows": rows,
        "source_reports": [
            {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
             "sha256": _sha256(path)} for path in report_paths
        ],
    }


def _write_markdown(payload: dict, path: Path):
    lines = [
        "# Full方法失败归因审计（V2）", "",
        f"生成时间：{payload['generated_at']}", "",
        "> 本报告只重新解释冻结报告中的已有日志，不修改旧报告或实验结果。", "",
        "## 审计结论", "",
        f"- 输入报告：{payload['report_count']}个。",
        f"- 失败物块：{payload['failed_trial_count']}个；失败执行尝试："
        f"{payload['failed_attempt_count']}次。",
        f"- 旧版模糊类别“控制器未满足目标”："
        f"{payload['legacy_generic_failure_count']}个。",
        f"- V2终止原因仍无法分类：{payload['unclassified_terminal_count']}个。",
        "", "## 终止失败类别", "",
        "| 失败码 | 数量 |", "|---|---:|",
    ]
    lines += [f"| `{code}` | {count} |"
              for code, count in payload["terminal_failure_counts"].items()]
    lines += ["", "## 逐物块追踪", "",
              "| seed | 目标 | V2失败码 | 阶段 | 建议恢复 |",
              "|---:|---|---|---|---|"]
    for row in payload["rows"]:
        lines.append(
            f"| {row['seed']} | {row['target_color']} | `{row['failure_code']}` | "
            f"{row['failure_stage']} | `{row['recommended_recovery']}` |")
    lines += ["", "## 解释边界", "",
              "没有执行尝试的旧记录只保存了“目标未识别或没有可达停车点”这一合并原因，"
              "因此只能归入任务规划阶段，不能事后可靠拆成感知失败与可达性失败。"
              "V2新报告会分别记录这两类事件。", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_MD)
    args = parser.parse_args()
    reports_dir = args.reports if args.reports.is_absolute() else ROOT / args.reports
    report_paths = sorted(reports_dir.glob("full_joint_seed*.json"))
    if not report_paths:
        raise FileNotFoundError(f"no Full reports found in {reports_dir}")
    payload = audit_reports(report_paths)
    output_json = args.output_json if args.output_json.is_absolute() else ROOT / args.output_json
    output_md = args.output_md if args.output_md.is_absolute() else ROOT / args.output_md
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    _write_markdown(payload, output_md)
    print(json.dumps({
        "reports": payload["report_count"],
        "failed_trials": payload["failed_trial_count"],
        "legacy_generic": payload["legacy_generic_failure_count"],
        "unclassified": payload["unclassified_terminal_count"],
        "counts": payload["terminal_failure_counts"],
        "output": str(output_json),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
