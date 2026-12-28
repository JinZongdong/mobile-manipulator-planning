"""Read-only analysis of the observed RGB02 recovery component ablations.

No simulation, new layout, core patch, qualification or promotion is performed.
Reports and result sidecars are immutable inputs; both outputs are exclusive.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import validation_ub4_r4 as validation


ROOT = Path(__file__).resolve().parent
DEFAULT_REPORTS = {
    "R3": ROOT / "output/research/ub4_r3/paired_holdout/cases/rgb_physical_02_r3.json",
    "full_R4": ROOT / "output/research/ub4_r4/development/r4_rgb02_nominal_and_cleanup_v1.json",
    "nominal_only": ROOT / "output/research/ub4_r4/development/nominal_only_rgb02_v1.json",
    "cleanup_only": ROOT / "output/research/ub4_r4/development/cleanup_only_rgb02_v1.json",
}


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def canonical_sha(value):
    return sha_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def load(path, identities):
    raw = path.read_bytes()
    identities[relative(path)] = sha_bytes(raw)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def norm(vector):
    return math.sqrt(sum(float(value) ** 2 for value in vector))


def target_trial(report, color):
    values = [item for item in report["trials"] if item["target_color"] == color]
    if len(values) != 1:
        raise ValueError(f"Expected exactly one {color} trial")
    return values[0]


def selected_session(report, *, remaining, index):
    session = report["ub4_r3_task_search"]["sessions"][index]
    if session["remaining"] != remaining:
        raise ValueError("Unexpected session target identity")
    return session


def session_summary(session):
    state = session["initial_state"]
    tool, base = state["tool_xyz_m"], state["arm_base_xyz_m"]
    route_rows = [row for row in session["trace"] if row["stage"] == "transition.route_mechanics"]
    assessment_rows = [row["assessment"] for row in route_rows]
    return {"session_index": session["session_index"], "initial_state": state,
        "derived_planar_arm_reach_m": norm([tool[0] - base[0], tool[1] - base[1]]),
        "selected_color": session["selected_color"], "done": session["done"], "failed": session["failed"],
        "terminal_category": session.get("terminal_category"), "work": session["work"],
        "route_mechanics_count": len(route_rows),
        "feasible_route_assessment_count": sum(row["feasible"] is True for row in assessment_rows),
        "active_constraint_counts": dict(Counter(row["active_constraint"] for row in assessment_rows)),
        "speed_scales_evaluated": sorted(set(row["speed_scale"] for row in route_rows)),
        "first_route_assessment": route_rows[0] if route_rows else None,
        "primitive_rejection_active_constraints": dict(Counter(primitive["active_constraint"]
            for row in assessment_rows for primitive in row.get("r2_primitive_rejections", []))),
        "domain_support_note": "Only logged model acceptance/constraints are reported; no missing v6_supported value is inferred."}


def nominal_recoveries(report):
    events = report.get("ub4_r4_observation_recovery", {}).get("events", [])
    rows = []
    for accepted in events:
        if accepted["event"] != "nominal_reference_accepted":
            continue
        reference = accepted["reference"]
        matching = [event for event in events if event["event"] == "nominal_recovery_completed" and
            event["session_id"] == reference["session_id"] and event["request_id"] == reference["request_id"]]
        if len(matching) != 1:
            raise ValueError("Nominal recovery completion identity is missing or ambiguous")
        completed = matching[0]
        close = [event for event in events if event["event"] == "gripper_action_after" and
            event["session_id"] == reference["session_id"] and event["requested_ratio"] == 1.]
        if len(close) != 1:
            raise ValueError("Expected one close snapshot in this successful recovery session")
        rows.append({"color": reference["color"], "session_id": reference["session_id"],
            "request_id": reference["request_id"], "reference": reference,
            "before": accepted["before"], "completed": completed, "after_close": close[0],
            "derived_tracking_error_before_m": norm(reference["pre_recovery_nominal_minus_measured_m"]),
            "derived_tracking_error_after_m": norm(completed["return_nominal_minus_measured_m"])})
    return rows


def all_truth_paths(value, prefix=()):
    """Reference coordinates must not disappear from the paired comparison."""
    found = {}
    if isinstance(value, dict):
        for key, item in value.items():
            path = prefix + (key,)
            if "truth" in key.lower():
                found[path] = item
            found.update(all_truth_paths(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.update(all_truth_paths(item, prefix + (index,)))
    return found


def analyze():
    identities = {}
    reports = {name: load(path, identities) for name, path in DEFAULT_REPORTS.items()}
    results = {name: load(path.with_name(path.stem + ".result.json"), identities)
               for name, path in DEFAULT_REPORTS.items()}
    for source in (Path(__file__), ROOT / "validation_ub4_r4.py", ROOT / "validation_ub4_r3.py"):
        identities[relative(source)] = sha_bytes(source.read_bytes())
    common = {name: validation.decision_physics_payload(report) for name, report in reports.items()}
    summaries = {name: {"source": relative(DEFAULT_REPORTS[name]), "summary": report["summary"],
        "release": report.get("ub4_v9_release"), "component_configuration": report.get("ub4_r4_component_configuration"),
        "target_order": [trial["target_color"] for trial in report["trials"]],
        "trial_outcomes": [{key: trial.get(key) for key in
            ("target_color", "success", "attempt_count", "failure_code", "failure_reason")}
            for trial in report["trials"]],
        "result_error": results[name].get("error"),
        "source_unchanged_during_task": results[name]["source_unchanged"],
        "registered_qualification": results[name].get("registered_qualification"),
        "common_decision_physics_sha256": canonical_sha(common[name])}
        for name, report in reports.items()}
    full, nominal, cleanup, legacy = (reports[key] for key in ("full_R4", "nominal_only", "cleanup_only", "R3"))
    full_flags = full["ub4_r4_component_configuration"]
    nominal_flags = nominal["ub4_r4_component_configuration"]
    cleanup_flags = cleanup["ub4_r4_component_configuration"]
    cleanup_summary = cleanup["ub4_r4_final_failure_recovery"]
    requested = [event for event in cleanup_summary["events"] if event["requested"] is True]
    if len(requested) != 1 or requested[0]["target_color"] != "yellow":
        raise ValueError("Unexpected cleanup event identity")
    event = requested[0]
    legacy_yellow, cleanup_yellow = (target_trial(report, "yellow") for report in (legacy, cleanup))
    legacy_red = selected_session(legacy, remaining=["red"], index=2)
    cleanup_red = selected_session(cleanup, remaining=["red"], index=2)
    original_state, cleanup_state = legacy_red["initial_state"], cleanup_red["initial_state"]
    success_truth = {name: all_truth_paths(report["trials"]) for name, report in reports.items()}
    common_truth = {name: all_truth_paths(payload["trials"]) for name, payload in common.items()}
    prefix = {color: validation._semantic_clean(target_trial(legacy, color)["attempts"]) ==
        validation._semantic_clean(target_trial(cleanup, color)["attempts"]) for color in ("blue", "yellow")}
    checks = {
        "all_same_observed_seed": len({report["seed"] for report in reports.values()}) == 1,
        "all_physical_transport": all(report["transport"] == "contact_friction_only_after_probe_lift" for report in reports.values()),
        "initial_qpos_qvel_ctrl_exact_for_all_four_runs": all(
            report["ub4_r3_task_search"]["sessions"][0]["initial_state"][name] ==
            legacy["ub4_r3_task_search"]["sessions"][0]["initial_state"][name]
            for report in reports.values() for name in ("qpos", "qvel", "ctrl")),
        "raw_success_counts_not_relabelled": all(report["summary"]["successes"] ==
            sum(trial["success"] is True for trial in report["trials"]) for report in reports.values()),
        "expected_component_flags_exact_booleans": (
            full_flags["nominal_recovery_active"] is True and full_flags["final_failure_recovery_active"] is True and
            nominal_flags["nominal_recovery_active"] is True and nominal_flags["final_failure_recovery_active"] is False and
            cleanup_flags["nominal_recovery_active"] is False and cleanup_flags["final_failure_recovery_active"] is True),
        "full_and_nominal_only_common_records_exact_equal": common["full_R4"] == common["nominal_only"],
        "common_view_preserves_all_dynamics_except_declared_cache_loading_metadata": all(
            payload["dynamics"] == {key: value for key, value in reports[name]["dynamics"].items()
                if key != "layout_cache_status"} for name, payload in common.items()),
        "common_view_preserves_reference_truth_coordinates": success_truth == common_truth,
        "common_view_preserves_actual_cleanup_inside_trial": common["cleanup_only"]["trials"][1]["final_failure_recovery"] ==
            validation._semantic_clean(cleanup_yellow["final_failure_recovery"]),
        "nominal_only_has_no_cleanup_events_or_actions": nominal["ub4_r4_final_failure_recovery"]["events"] == [] and
            all(nominal["ub4_r4_final_failure_recovery"][key] == 0 for key in ("requested_count", "method_invoked_count", "verified_count")),
        "full_R4_cleanup_not_needed": all(full["ub4_r4_final_failure_recovery"][key] == 0
            for key in ("requested_count", "method_invoked_count", "verified_count")),
        "cleanup_only_keeps_R3_blue_yellow_attempt_records_except_wall_fields": all(prefix.values()),
        "cleanup_keeps_yellow_failure_code_and_failed_two_attempts": legacy_yellow["failure_code"] ==
            cleanup_yellow["failure_code"] == "manipulation.pick.probe_lift_failed" and
            legacy_yellow["attempt_count"] == cleanup_yellow["attempt_count"] == 2 and
            len(cleanup_yellow["attempts"]) == 2 and all(item["success"] is False for item in cleanup_yellow["attempts"]),
        "cleanup_does_not_add_grasp_attempts": event["additional_grasp_attempts"] == 0 and event["original_attempt_count"] == 2,
        "cleanup_starts_at_the_original_R3_terminal_search_time": event["start_time_s"] == original_state["time_s"],
        "cleanup_time_and_step_differences_match_raw_counters": event["physical_steps"] ==
            event["end_physics_step"] - event["start_physics_step"] and event["simulated_s"] ==
            event["end_time_s"] - event["start_time_s"],
        "cleanup_actual_postcondition_verified_not_just_requested": event["verified"] is True and
            event["postcondition"]["verified"] is True and event["postcondition"]["parent_safe_reset_postcondition_verified"] is True and
            event["postcondition"]["tool_z_m"] >= event["postcondition"]["minimum_tool_z_m"] and
            event["postcondition"]["planar_arm_reach_m"] <= event["postcondition"]["maximum_planar_arm_reach_m"],
        "next_task_search_starts_after_verified_physical_reset": cleanup_state["time_s"] == event["end_time_s"] and
            cleanup_state["tool_xyz_m"][2] == event["postcondition"]["tool_z_m"] and
            cleanup_red["selected_color"] == "red",
        "cleanup_SystemExit1_is_expected_incomplete_task_exit": results["cleanup_only"].get("error") ==
            {"type": "SystemExit", "message": "1"} and cleanup["summary"]["successes"] < cleanup["summary"]["trials"] and
            all(results["cleanup_only"]["normal_R4_checks"][key] is True for key in
                ("no_numerical_abort", "no_unhandled_payload_abort", "no_speed_contract_fault", "no_payload_drop", "no_persistent_contact_loss")),
        "ablations_are_not_registered_qualification": all(results[key]["registered_qualification"] is False
            for key in ("nominal_only", "cleanup_only")),
        "all_task_sources_unchanged": all(result["source_unchanged"] is True for result in results.values()),
    }
    stable = {name: sha_bytes((ROOT / name).read_bytes()) == digest for name, digest in identities.items()}
    checks["all_analysis_input_and_tool_sources_stable"] = all(stable.values())
    return {"analysis_scope": "Observed RGB02 four-component development comparison; not holdout qualification or external reproduction",
        "physics_or_new_layouts_run": False, "core_or_old_evidence_modified": False,
        "sources_sha256": identities, "sources_stable": stable, "inputs": summaries,
        "checks": checks, "passed": all(checks.values()),
        "comparison_scope": {
            "full_nominal_common_records_equal": checks["full_and_nominal_only_common_records_exact_equal"],
            "blue_yellow_R3_cleanup_attempt_records_equal_except_wall": prefix,
            "dynamics_metadata_omitted": {name: {key: value for key, value in report["dynamics"].items()
                if key not in common[name]["dynamics"]} for name, report in reports.items()},
            "wall_fields_omitted": ["keys containing wall case-insensitively", "created_at", "elapsed_s", "planning_time_s", "search_elapsed_s"],
            "optimization_telemetry_omitted": ["r3_performance", "r3_optimization", "layout_cache_status",
                "ub4_r3_task_search", "ub4_r3_observation", "ub4_r3_rgb_recovery",
                "top-level ub4_r4_observation_recovery", "top-level ub4_r4_final_failure_recovery", "top-level ub4_r4_component_configuration"],
            "physical_records_retained": ["summary physical outcomes", "all dynamics fields except declared nonphysical layout_cache_status metadata", "trials including ground-truth evaluation coordinates and actual final_failure_recovery", "planning", "task decisions and logical work", "initial search state snapshots"],
            "not_a_claim": "Equality of logged common records, not bitwise equality of every unrecorded per-step full-state trajectory."},
        "nominal_return_telemetry": {name: nominal_recoveries(reports[name]) for name in ("full_R4", "nominal_only")},
        "cleanup_event_raw": event, "next_red_search": {
            "R3_without_final_cleanup": session_summary(legacy_red),
            "cleanup_only_after_actual_reset": session_summary(cleanup_red)},
        "limits_and_falsification": [
            "Same already-observed RGB02 layout only; R3 failed sealed results remain failed and are not reclassified.",
            "No claim that actual tool height rose 3.3 mm or that servo tracking bias disappeared: R4 before/after measured Z stays near 30.6 mm for yellow despite a 34 mm nominal command.",
            "R3 lacks a return-after measured pose record, so an exact R3-to-R4 actual-height difference is unavailable.",
            "The full-vs-nominal comparison establishes equality of logged common records only, not all per-step unrecorded states.",
            "Cleanup changes physical arm state and may also affect residual motion and visibility; acceptance afterwards is not proof that one isolated geometric feature is the sole cause.",
            "One successful development layout does not establish universal robustness, unseen-layout generalization, real-hardware validity or external independent reproduction.",
            "If component flags, input identities or common-prefix equality fail, the isolated attribution must be withdrawn.",
            "If nominal-only does not reproduce the improvement or cleanup-only changes yellow's pre-cleanup attempts, these present component attributions would be falsified.",
            "The empty-hand cleanup is not a successful regrasp: yellow remains a failed two-attempt task and the overall cleanup-only run correctly exits 1.",
        ]}


def markdown(result):
    values = result["inputs"]
    event = result["cleanup_event_raw"]
    before = result["next_red_search"]["R3_without_final_cleanup"]
    after = result["next_red_search"]["cleanup_only_after_actual_reset"]
    lines = ["# RGB02恢复组件开发消融：逐字段核查", "",
        "本记录只读分析既有报告；没有新运行仿真、没有改冻结源码或旧证据，不属于新封存资格或外部独立复现。", "",
        f"核查结果：{sum(result['checks'].values())}/{len(result['checks'])}项成立。", "", "## 四种配置的真实结果", ""]
    for name, value in values.items():
        outcomes = "；".join(f"{row['target_color']}={'成功' if row['success'] else '失败'}({row['attempt_count']}次)"
            for row in value["trial_outcomes"])
        lines += [f"- {name}：{value['summary']['successes']}/{value['summary']['trials']}；{outcomes}。",
            f"  配置标志：`{json.dumps(value['component_configuration'], ensure_ascii=False, sort_keys=True)}`；原始文件：`{value['source']}`。"]
    lines += ["", "## 两项改动分别改善了什么", "",
        "1. 名义恢复：完整R4与nominal-only的共同决策／物理记录逐字段相等，重算SHA256均为",
        f"   `{values['full_R4']['common_decision_physics_sha256']}`。关闭cleanup后仍蓝→黄→红、各一次完成3/3；nominal-only的cleanup事件及动作数均为0。",
        "   因此，本开发布局的3/3改善由名义恢复组件及其后续闭环作用支持，不能归功于未触发的末次失败收臂。",
        "2. 末次失败收臂：cleanup-only保留R3蓝、黄两任务的尝试记录（仅去墙钟字段）、黄色原失败原因与两次失败，不增加抓取次数；随后真实复位，红色一次完成，使总结果从1/3变为2/3。",
        f"   动作从{event['start_time_s']!r}s运行到{event['end_time_s']!r}s，计{event['physical_steps']}物理步、{event['simulated_s']!r}s；真实后置条件verified={event['postcondition']['verified']}。",
        f"   复位后末端Z={event['postcondition']['tool_z_m']!r}m、平面伸出={event['postcondition']['planar_arm_reach_m']!r}m，满足原最小Z={event['postcondition']['minimum_tool_z_m']!r}m、最大伸出={event['postcondition']['maximum_planar_arm_reach_m']!r}m。",
        f"   下一搜索在{after['initial_state']['time_s']!r}s启动。原R3下一搜索臂伸出{before['derived_planar_arm_reach_m']!r}m，{before['route_mechanics_count']}条路线评估全部拒绝，活动约束计数{before['active_constraint_counts']}；cleanup后{after['route_mechanics_count']}条评估中{after['feasible_route_assessment_count']}条可行，活动约束计数{after['active_constraint_counts']}，选择red。",
        "", "## 名义回点与实际跟踪误差", "",
        "下列数值均来自完整R4原始事件，单位m；没有将名义命令冒充实际到位。"]
    for row in result["nominal_return_telemetry"]["full_R4"]:
        lines += [f"- {row['color']}：名义XYZ={row['reference']['request_xyz_m']}；实测前={row['before']['tool_xyz_measured_m']}，实测后={row['completed']['after']['tool_xyz_measured_m']}；三维误差前/后={row['derived_tracking_error_before_m']!r}/{row['derived_tracking_error_after_m']!r}。"]
    lines += ["", "这些结果没有消除PD跟踪偏差。黄色闭爪瞬间只有单侧目标指垫接触，不能据触觉非零宣称双侧夹持；最终成立仍由未修改的无辅助试抬判据决定。", "",
        "## 退出状态与比较边界", "",
        "cleanup-only记录的异常为SystemExit(1)：仍有黄色任务失败，入口在写完报告后按原规则退出1；现有数值、速度契约、掉落、持续离地检查通过，不能将其写成未知程序崩溃。",
        "共同记录比较保留全部物理dynamics（只排除非物理元数据layout_cache_status）、任务动作、独立真值评价坐标、物理时间、逻辑工作量和trial内真实cleanup；去除墙钟字段与明确列出的性能／观察顶层遥测。它不是每个物理步全状态轨迹的比特一致证明。", "",
        "## 限制和可证伪条件", ""]
    lines.extend(f"- {line}" for line in result["limits_and_falsification"])
    lines += ["", "## 原始来源SHA256", ""]
    lines.extend(f"- `{name}`：`{digest}`" for name, digest in result["sources_sha256"].items())
    lines += ["", "全部逐字段结果、未四舍五入数值、完整原始summary/配置、名义恢复快照与真实cleanup事件见同名JSON。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
        default=ROOT / "output/research/ub4_r4/development/recovery_ablation_analysis.json")
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(ROOT)
    prose = output.with_suffix(".md")
    if output == prose or output.exists() or prose.exists():
        raise FileExistsError("Never overwrite old analysis or evidence")
    result = analyze()
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    description = markdown(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(content)
    with prose.open("x", encoding="utf-8") as handle:
        handle.write(description)
    print(json.dumps({"passed": result["passed"], "checks": len(result["checks"]),
        "failed": [name for name, passed in result["checks"].items() if not passed],
        "json": str(output), "markdown": str(prose)}, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
