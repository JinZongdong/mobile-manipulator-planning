"""Read-only development comparison of an opened R4 navigation failure and R5.

This is post-opening attribution, not qualification, a new holdout, or external
reproduction. Only real raw reports are accepted; no simulator/main is imported.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent
DEVELOPMENT = ROOT / "output/research/ub4_r5/development"
BASELINE = ROOT / "output/research/ub4_r4/paired_holdout/cases/truth_assisted_04_r4.json"
R4_PROTOCOL = ROOT / "output/research/ub4_r4/paired_holdout/protocol.json"
R4_PROTOCOL_SHA = "d6996131a8179c7cb188096902c9a8709ddc9620060470bc626682e1b058a19d"
R4_GRAPH_SHA = "c01a1f942ebd0814f76426c23a16c154905c215a984caac80799945094312d32"
DEFAULT_LABEL = "r5_truth_nav1952525032_v1"
TIMING_KEYS = frozenset(("elapsed_s", "wall_s", "wall_time_s", "planning_wall_s",
    "task_planning_wall_s", "task_planning_wall_time_s", "motion_planning_wall_time_s",
    "planning_wall_time_s", "max_call_wall_time_s"))
METRICS = ("successes", "trials", "success_rate", "mean_attempts", "elapsed_s", "simulated_task_s",
    "chassis_path_m", "chassis_abs_turn_rad", "min_normalized_wheel_load", "total_wheel_contact_loss_s",
    "total_raw_zero_contact_s", "raw_contact_open_count", "raw_contact_close_count",
    "raw_contact_transition_count", "persistent_contact_loss_event_count", "max_persistent_contact_loss_s",
    "max_wheel_ground_gap_m", "max_wheel_clearance_m", "wheel_load_p01_n", "wheel_load_p05_n",
    "max_abs_roll_deg", "max_abs_pitch_deg", "max_abs_lateral_slip_proxy_mps",
    "motion_planning_wall_time_s", "task_planning_wall_time_s", "planning_wall_time_s", "planning_failures",
    "max_predicted_safety_utilization", "payload_drop_event_count", "payload_abort_count",
    "max_payload_relative_translation_drift_m", "max_payload_relative_rotation_drift_deg",
    "r2_terminal_execution_abort_count", "r2_skipped_after_terminal_count", "terminal_failure_counts")


def read_json(path):
    def invalid(value):
        raise ValueError(f"Non-standard JSON constant in {path}: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=invalid)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
        separators=(",", ":"), allow_nan=False).encode("ascii")).hexdigest()


def display_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def input_record(path):
    path = Path(path)
    return {"path": display_path(path), "present": path.is_file(),
        "sha256": sha(path) if path.is_file() else None,
        "size_bytes": path.stat().st_size if path.is_file() else None}


def without_timing(value):
    if isinstance(value, dict):
        return {key: without_timing(item) for key, item in value.items() if key not in TIMING_KEYS}
    if isinstance(value, list):
        return [without_timing(item) for item in value]
    return value


def differences(left, right, prefix="", cap=60):
    """Exact scalar/list/dict comparison; only explicitly named times omitted."""
    result = []
    def walk(a, b, path):
        if len(result) >= cap:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                target = f"{path}.{key}" if path else key
                if key not in a or key not in b:
                    result.append({"path":target,"baseline_present":key in a,"candidate_present":key in b})
                else:
                    walk(a[key],b[key],target)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                result.append({"path":path+".length","baseline":len(a),"candidate":len(b)})
            for index,(aa,bb) in enumerate(zip(a,b)):
                walk(aa,bb,f"{path}[{index}]")
        elif type(a) is not type(b) or a != b:
            result.append({"path":path,"baseline":a,"candidate":b})
    walk(left,right,prefix)
    return result


def exact_comparison(left, right):
    a,b=without_timing(left),without_timing(right)
    return {"exact_except_declared_timing_keys":a==b,"baseline_semantic_sha256":digest(a),
        "candidate_semantic_sha256":digest(b),"differences_first60":differences(a,b),
        "ignored_keys_only":sorted(TIMING_KEYS)}


def outcome(report):
    rows=[]
    for trial in report.get("trials",[]):
        rows.append({key:deepcopy(trial.get(key)) for key in (
            "trial","target_color","success","attempt_count","failure_stage","failure_code",
            "failure_reason","final_offset_m","final_scene_on_zone","final_position_xyz",
            "final_scene_position_xyz","mission_plan")} | {
            "attempts":[{key:deepcopy(attempt.get(key)) for key in (
                "attempt","success","controller_success","failure_stage","failure_code","failure_reason",
                "nav_pick_error_m","nav_place_error_m","final_state_xyz","visual_verification_success")}
                | {"probe_or_payload_control_log":[row for row in attempt.get("control_log",[])
                    if isinstance(row,str) and any(term in row.lower() for term in (
                        "probe","试抬","滑移","掉落","grasp","夹持","释放","放置"))]}
                for attempt in trial.get("attempts",[])]})
    return rows


def physics(report, result):
    summary=report.get("summary",{})
    dynamics=report.get("dynamics",{})
    return {"summary":{key:deepcopy(summary.get(key)) for key in METRICS},
        "per_wheel_physics_step_contact_raw":{key:deepcopy(dynamics.get(key)) for key in (
            "contact_physics_steps","contact_measurement_time_s","contact_loss_persistence_threshold_s",
            "raw_contact_open_count","raw_contact_close_count","raw_contact_transition_count",
            "raw_zero_contact_s","max_raw_zero_contact_s","contact_window_started_without_contact",
            "persistent_contact_loss_s","persistent_contact_loss_events","max_persistent_contact_loss_s",
            "max_wheel_ground_gap_m","max_wheel_clearance_m","wheel_load_p01_n","wheel_load_p05_n",
            "wheel_load_quantile_method","max_abs_lateral_slip_proxy_mps")},
        "payload_transport":deepcopy(dynamics.get("payload_transport")),
        "payload_feedback":deepcopy(report.get("payload_feedback")),
        "unavailable_numerical_statistics":deepcopy(report.get("ub4_r2_execution_boundary",{}).get("unavailable_statistics")),
        "execution_boundary_events":deepcopy(report.get("ub4_r2_execution_boundary",{}).get("events",[])),
        "worker_wall_s":result.get("wall_s") if result else None,
        "worker_result_checks":deepcopy(result.get("checks")) if result else None,
        "unknown_values_remain_null_not_zero":True}


def search_sessions(report):
    sessions=report.get("ub4_r2_task_search",{}).get("sessions",[])
    return [{key:deepcopy(session.get(key)) for key in (
        "session_index","selected_color","selection_reason","selected_action","remaining","done","failed",
        "planning_wall_s","work","budget_exits","budget_exit_paths")}
        for session in sessions]


def refined_mechanism(report):
    block=deepcopy(report.get("ub4_r5_navigation_recovery",{}))
    events=[]
    for event in block.get("events",[]):
        ray_summary=[{key:deepcopy(ray.get(key)) for key in ("tier","angle_deg","samples","result")}
            | {"bridge_attempt_count":len(ray.get("bridge_attempts",[])),
               "rejection_reasons":dict(Counter(reason for row in ray.get("bridge_attempts",[])
                    for reason in row.get("certificate",{}).get("rejection_reasons",[])))}
            for ray in event.get("rays",[])]
        events.append({key:deepcopy(event.get(key)) for key in (
            "event_id","start_xy_m","goal_xy_m","geometry_candidate_returned","rejection_reason",
            "selected_tier","selected_angle_deg","work","rejection_counts","certificate","parent_route_validation")}
            | {"rays":ray_summary})
    block["events"]=events
    return block


def execution_links(report):
    geometry={event.get("event_id"):event for event in report.get("ub4_r5_navigation_recovery",{}).get("events",[])}
    records=report.get("planning",{}).get("records",[])
    block=deepcopy(report.get("planning",{}).get("refined_exit_execution",{}))
    # Alternative nesting is retained explicitly for future schema changes.
    if not block:
        block=deepcopy(report.get("refined_exit_execution",{}))
    links=[]
    for event in block.get("events",[]):
        event_id=event.get("navigation_event_id",event.get("event_id"))
        contract=event.get("route_speed_contract") or {}
        matches=[index for index,row in enumerate(records)
            if contract.get("index") is not None and row.get("speed_contract",{}).get("index")==contract["index"]]
        source_index=matches[0] if len(matches)==1 else None
        next_index=source_index+1 if source_index is not None and source_index+1<len(records) else None
        next_query=records[next_index] if next_index is not None else None
        geo=geometry.get(event_id)
        links.append({"execution_event":event,"navigation_event_id":event_id,
            "matching_geometry_event_present":geo is not None,
            "geometry_start_and_goal_match":(event.get("start_xy_m")==geo.get("start_xy_m") and
                event.get("target_xy_m")==geo.get("certificate",{}).get("rest_first_xy_m")) if geo else None,
            "source_speed_contract":deepcopy(contract),"source_planning_record_indices":matches,
            "source_planning_record":deepcopy(records[source_index]) if source_index is not None else None,
            "source_contract_exactly_matches_record":(contract==records[source_index].get("speed_contract"))
                if source_index is not None else None,
            "next_planning_record_index":next_index,"next_planning_record":deepcopy(next_query),
            "fresh_query_start_exactly_equals_measured_stop":(next_query.get("start_xy")==event.get("final_xy_m"))
                if next_query else None,
            "fresh_query_same_original_goal":(next_query.get("goal_xy")==records[source_index].get("goal_xy"))
                if next_query and source_index is not None else None,
            "fresh_query_contract_changed":(next_query.get("speed_contract",{}).get("index")!=contract.get("index"))
                if next_query else None,
            "evidence_boundary":"Geometric certificate is not a continuous measured physical-trajectory guarantee"})
    return {"driver_summary":{key:value for key,value in block.items() if key!="events"},"links":links}


def load_optional(path):
    return read_json(path) if path.is_file() else None


def log_evidence(path):
    path=Path(path)
    if not path.is_file():
        return {"input":input_record(path),"relevant_ordered_lines":[]}
    rows=[]
    for number,line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(),1):
        if any(term in line for term in ("停止并重规划","跟踪未完成","第 2 次尝试","[recovery]","完成 3/3")):
            rows.append({"line":number,"text":line})
    return {"input":input_record(path),"relevant_ordered_lines":rows}


def earlier_history():
    path=DEVELOPMENT/"r5_truth_nav1952525032_v1.result.json"
    if not path.is_file():
        return []
    result=read_json(path)
    raw=path.with_name(path.name.removesuffix(".result.json")+".json")
    return [{"role":"Earlier real development run retained as qualification failure, not silently replaced",
        "result_input":input_record(path),"raw_input":input_record(raw),
        "passed":result.get("passed"),"source_unchanged":result.get("source_unchanged"),
        "task_complete":result.get("task_complete"),"returncode":result.get("returncode"),
        "report_processing_valid":result.get("report_processing_valid"),"worker_wall_s":result.get("wall_s"),
        "checks":deepcopy(result.get("checks")),"reported_summary":deepcopy(result.get("summary")),
        "interpretation":"Physical task completion does not repair the failed during-run source-identity condition; v1 remains not qualified."}]


def analyse(baseline_path, candidate_path, candidate_result_path):
    baseline_path,candidate_path=Path(baseline_path),Path(candidate_path)
    if not candidate_path.is_file():
        raise FileNotFoundError("Wait for the real candidate raw report; no placeholder report is generated")
    baseline=read_json(baseline_path);candidate=read_json(candidate_path)
    baseline_result_path=baseline_path.with_suffix(".result.json")
    baseline_result=load_optional(baseline_result_path)
    candidate_result=load_optional(candidate_result_path)
    protocol=read_json(R4_PROTOCOL)
    old_artifacts={path.relative_to(ROOT).as_posix():sha(path)
        for path in sorted(R4_PROTOCOL.parent.rglob("*")) if path.is_file()}
    old_graph_sha=hashlib.sha256(json.dumps(old_artifacts,sort_keys=True,separators=(",", ":")).encode()).hexdigest()
    old_identity={name:{"expected_sha256":expected,"actual_sha256":sha(ROOT/name) if (ROOT/name).is_file() else None}
        for name,expected in protocol["source_sha256"].items()}
    before_first=(baseline.get("ub4_r2_task_search",{}).get("sessions") or [{}])[0]
    after_first=(candidate.get("ub4_r2_task_search",{}).get("sessions") or [{}])[0]
    comparisons=[]
    for index in range(2):
        left=baseline.get("trials",[])[index] if index<len(baseline.get("trials",[])) else None
        right=candidate.get("trials",[])[index] if index<len(candidate.get("trials",[])) else None
        comparisons.append({"ordinal":index+1,"baseline_target":left.get("target_color") if left else None,
            "candidate_target":right.get("target_color") if right else None,"comparison":exact_comparison(left,right)})
    links=execution_links(candidate)
    geometry_events=candidate.get("ub4_r5_navigation_recovery",{}).get("events",[])
    executed_ids={row["navigation_event_id"] for row in links["links"]}
    result_present=candidate_result is not None
    required_requested=3
    available_count=len(candidate.get("trials",[]))
    statuses={"candidate_raw_exists":True,"candidate_worker_result_exists":result_present,
        "candidate_report_declares_R5":candidate.get("ub4_v9_release",{}).get("version")=="U-B4.9-R5",
        "requested_seed_matches_opened_failure":candidate.get("seed")==baseline.get("seed")==1952525032,
        "baseline_protocol_pinned":sha(R4_PROTOCOL)==R4_PROTOCOL_SHA,
        "baseline_completed_125_artifact_graph_pinned":len(old_artifacts)==125 and old_graph_sha==R4_GRAPH_SHA,
        "baseline_raw_matches_retained_worker_sha":baseline_result.get("report_sha256")==sha(baseline_path)
            if baseline_result else None,
        "all_frozen_R4_sources_unchanged":all(row["expected_sha256"]==row["actual_sha256"] for row in old_identity.values()),
        "candidate_result_report_sha_matches":candidate_result.get("report_sha256")==sha(candidate_path) if result_present else None,
        "candidate_result_source_unchanged":candidate_result.get("source_unchanged") if result_present else None,
        "candidate_result_processing_valid":candidate_result.get("report_processing_valid") if result_present else None,
        "candidate_raw_has_all_three_trial_records":available_count==required_requested,
        "candidate_worker_reports_task_complete":candidate_result.get("task_complete") if result_present else None,
        "candidate_worker_passed":candidate_result.get("passed") if result_present else None}
    state=("incomplete_no_worker_result" if not result_present else
           "invalid_or_incomplete_worker_evidence" if (candidate_result.get("report_processing_valid") is not True or
                candidate_result.get("source_unchanged") is not True or
                candidate_result.get("cleanup_unconfirmed") is True or
                candidate_result.get("report_sha256")!=sha(candidate_path) or candidate_result.get("timed_out") is True or
                statuses["requested_seed_matches_opened_failure"] is not True or
                statuses["candidate_report_declares_R5"] is not True or
                statuses["all_frozen_R4_sources_unchanged"] is not True or
                statuses["baseline_completed_125_artifact_graph_pinned"] is not True) else
           "completed_development_pass" if candidate_result.get("passed") is True else "completed_development_failure")
    source_paths=[ROOT/name for name in ("nav_ub4_9_r5.py","validate_ub4_r5_navigation.py",
        "execution_navigation_ub4_9_r5.py","main_ub4_9_r5.py","validation_ub4_r5.py")]
    return {"schema_version":1,"created_at_utc":datetime.now(timezone.utc).isoformat(),
        "scope":"Opened seed1952525032 development mechanism audit; not new holdout, external independent reproduction or hardware",
        "state":state,"qualification_or_promotion_claimed":False,
        "inputs":{"baseline_raw":input_record(baseline_path),"baseline_worker_result":input_record(baseline_result_path),
            "candidate_raw":input_record(candidate_path),"candidate_worker_result":input_record(candidate_result_path),
            "baseline_protocol":input_record(R4_PROTOCOL),"analyser":input_record(Path(__file__)),
            "current_candidate_source_files":[input_record(path) for path in source_paths]},
        "evidence_status":statuses,"frozen_R4_source_identity":old_identity,
        "preserved_R4_artifact_graph":{"count":len(old_artifacts),"sha256":old_graph_sha,
            "expected_count":125,"expected_sha256":R4_GRAPH_SHA},
        "candidate_runtime_identity":deepcopy(candidate.get("r3_validation_identity")),
        "earlier_development_history":earlier_history(),
        "candidate_worker_metadata":{key:deepcopy(candidate_result.get(key)) if candidate_result else None for key in (
            "spec","role","protocol_sha256","returncode","timed_out","wall_s","source_unchanged",
            "report_processing_valid","cleanup_unconfirmed","worker_pid","worker_handshake","checks")},
        "baseline_runtime_identity":deepcopy(baseline.get("r3_validation_identity")),
        "initial_physics_state_comparison":exact_comparison(before_first.get("initial_state"),after_first.get("initial_state")),
        "first_two_trial_semantics":comparisons,
        "outcomes":{"baseline":outcome(baseline),"candidate":outcome(candidate)},
        "target_order":{"baseline":[trial.get("target_color") for trial in baseline.get("trials",[])],
                        "candidate":[trial.get("target_color") for trial in candidate.get("trials",[])]},
        "task_selections":{"baseline":search_sessions(baseline),"candidate":search_sessions(candidate)},
        "failed_navigation_queries":{"baseline":[deepcopy(row) for row in baseline.get("planning",{}).get("records",[])
                if row.get("path_found") is False],
            "candidate":[deepcopy(row) for row in candidate.get("planning",{}).get("records",[])
                if row.get("path_found") is False]},
        "candidate_refined_geometry":refined_mechanism(candidate),"candidate_execution_and_fresh_plan":links,
        "candidate_mechanism_counts":{"geometry_events":len(geometry_events),
            "geometry_candidates_returned":sum(event.get("geometry_candidate_returned") is True for event in geometry_events),
            "physical_checkpoint_events":len(links["links"]),
            "verified_measured_exit_events":sum(row["execution_event"].get("actual_exit_verified") is True for row in links["links"]),
            "geometry_events_not_actual_checkpoints":sum(event.get("event_id") not in executed_ids for event in geometry_events),
            "not_a_19_trial_physical_success_rate":True},
        "ordered_log_evidence":{"baseline":log_evidence(baseline_path.with_suffix(".log")),
            "candidate":log_evidence(candidate_path.with_suffix(".log"))},
        "measurements":{"baseline":physics(baseline,baseline_result),"candidate":physics(candidate,candidate_result)},
        "limitations":["Already opened failure layout is development evidence; it cannot be called unseen generalization.",
            "Additional bounded local direction work is not an equal-compute-budget algorithm comparison.",
            "Worker wall time includes setup/cache restore/reporting; task planning wall time is listed separately.",
            "First-method layout generation versus restore can make process wall time asymmetric.",
            "Contact openings, persistent separation, gap, slip, drop and numerical status remain distinct measurements.",
            "Raw truth-assisted task does not establish pure physical grip or perception-only closed-loop performance.",
            "A certified planned bridge plus measured endpoint does not certify every continuous executed pose.",
            "Frozen early-failure queries may retain old accepted/mechanics fields; path_found is preserved and stale fields are not treated as fresh acceptance.",
            "Missing results or statistics remain incomplete/null rather than defaulting to success/zero."]}


def render(result):
    out=["# R4导航失败与R5开发修补对照", "", f"证据状态：`{result['state']}`。", "",
        "这是已观察失败布局的开发归因，不是新封存泛化测试、外部独立复现或台架验证；不据此自动晋级。", "",
        "## 完整任务与输入身份", ""]
    for role in ("baseline","candidate"):
        rows=result["outcomes"][role]
        successes=sum(row.get("success") is True for row in rows)
        out.append(f"- {role}：实际记录 {successes}/{len(rows)}，目标顺序 {result['target_order'][role]}。")
        for row in rows:
            out.append(f"  - {row['target_color']}：success={row['success']}，attempts={row['attempt_count']}，"
                f"failure_code={row['failure_code']}。")
    out += ["",f"原R4协议SHA：`{result['inputs']['baseline_protocol']['sha256']}`。",
        f"R5原始报告SHA：`{result['inputs']['candidate_raw']['sha256']}`。",
        f"全部原R4冻结来源未改变：{result['evidence_status']['all_frozen_R4_sources_unchanged']}。",
        f"初始物理状态精确一致：{result['initial_physics_state_comparison']['exact_except_declared_timing_keys']}。", "",
        "## 前两个任务与恢复机制", ""]
    for history in result["earlier_development_history"]:
        out.append(f"- 先前v1：task_complete={history['task_complete']}，source_unchanged={history['source_unchanged']}，"
            f"passed={history['passed']}；它仍是源码身份条件失败的资格记录，不因物理完成而追认为通过。")
    for row in result["first_two_trial_semantics"]:
        out.append(f"- 第{row['ordinal']}项（{row['baseline_target']}→{row['candidate_target']}）："
            f"除明确列出的计时字段外精确一致={row['comparison']['exact_except_declared_timing_keys']}；"
            f"已记录首60处以内实际差异，不将差异删除。")
    mechanism=result["candidate_refined_geometry"]
    out.append(f"- 新局部恢复调用 {mechanism.get('fallback_invoked_count')} 次，几何候选返回 "
               f"{mechanism.get('geometry_candidate_returned_count')} 次；几何返回不等于完整力学放行。")
    counts=result["candidate_mechanism_counts"]
    out.append(f"- 实际checkpoint执行{counts['physical_checkpoint_events']}次，实测出口验证通过"
        f"{counts['verified_measured_exit_events']}次；其余{counts['geometry_events_not_actual_checkpoints']}个几何event"
        "并非额外执行次数，不能把所有几何候选说成已实际执行。")
    for event in mechanism.get("events",[]):
        cert=event.get("certificate") or {}
        out.append(f"- 几何event {event['event_id']}：tier={event['selected_tier']}，角度={event.get('selected_angle_deg')}，"
            f"work={event['work']}，连续回撤上界={cert.get('drawdown_upper_bound_m')} m，"
            f"完整规划最小净空={cert.get('minimum_planning_clearance_m')} m，"
            f"父门={event['parent_route_validation']}。")
    for row in result["candidate_execution_and_fresh_plan"]["links"]:
        event=row["execution_event"]
        out.append(f"- 执行event {row['navigation_event_id']}：实测出口通过={event.get('actual_exit_verified')}，"
            f"最终free={event.get('final_grid_free')}，最终实体净空={event.get('final_physical_clearance_m')} m，"
            f"源速度契约index={row['source_speed_contract'].get('index')}，"
            f"下一规划起点精确等于刹停实测点={row['fresh_query_start_exactly_equals_measured_stop']}。")
    out += ["", "## 原始物理指标和耗时", ""]
    fields=("raw_contact_open_count","raw_contact_close_count","raw_contact_transition_count",
        "total_raw_zero_contact_s","persistent_contact_loss_event_count","total_wheel_contact_loss_s",
        "max_wheel_ground_gap_m","max_abs_lateral_slip_proxy_mps","payload_drop_event_count",
        "r2_terminal_execution_abort_count","task_planning_wall_time_s","motion_planning_wall_time_s")
    for role in ("baseline","candidate"):
        metrics=result["measurements"][role]
        out.append(f"- {role}："+"；".join(f"{key}={metrics['summary'].get(key)}" for key in fields)+
            f"；整worker wall={metrics['worker_wall_s']} s。")
    out += ["", "全部逐轮原始接触/间隙/轮载分位数、运输滑移与转角、试抬日志、数值失败记录和完整输入/源码SHA见配套JSON。", "",
        "## 证据边界", ""]
    out += ["- "+line for line in result["limitations"]]
    return "\n".join(out)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,default=BASELINE)
    parser.add_argument("--candidate",type=Path,default=DEVELOPMENT/(DEFAULT_LABEL+".json"))
    parser.add_argument("--candidate-result",type=Path)
    parser.add_argument("--output-json",type=Path,default=DEVELOPMENT/"navigation_repair_analysis_v1.json")
    parser.add_argument("--output-report",type=Path,default=DEVELOPMENT/"navigation_repair_analysis_v1.md")
    args=parser.parse_args()
    for path in (args.output_json,args.output_report):
        if path.exists():
            raise FileExistsError(f"Preserve earlier analysis evidence; choose a new output: {path}")
    if args.output_json.resolve()==args.output_report.resolve():
        raise ValueError("JSON and report paths must be distinct")
    result=analyse(args.baseline,args.candidate,args.candidate_result or args.candidate.with_suffix(".result.json"))
    # Check strict serialization and finish rendering before creating either output.
    payload=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    report=render(result)
    for path in (args.output_json,args.output_report):
        path.parent.mkdir(parents=True,exist_ok=True)
    with args.output_json.open("x",encoding="utf-8") as stream:
        stream.write(payload)
    with args.output_report.open("x",encoding="utf-8") as stream:
        stream.write(report)
    print(json.dumps({"state":result["state"],"qualification_or_promotion_claimed":False,
        "output_json":display_path(args.output_json),"output_report":display_path(args.output_report)},ensure_ascii=True))


if __name__=="__main__":
    main()
