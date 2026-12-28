"""Read-only evidence collection, followed by exclusive NEW summary outputs.

No simulator, source patch, test execution, seed sampling or result reuse occurs.
The final seven development runs and all preregistered cases keep fixed
denominators. Earlier failures remain separate history, never replacement wins.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE = "output/research/ub4_r3"
DEVELOPMENT = (
    ("v2_clean_r2_102337", "r2", 102337, "truth_assisted", 0, 0.),
    ("v2_clean_r3_102337", "r3", 102337, "truth_assisted", 0, 0.),
    ("v2_clean_r3_102679", "r3", 102679, "truth_assisted", 0, 0.),
    ("v2_clean_r2_102679", "r2", 102679, "truth_assisted", 0, 0.),
    ("v2_clean_r3_102679_delay2_hash123", "r3", 102679, "truth_assisted", 123, 2.),
    ("v2_clean_r3_rgb_physical_71011", "r3", 71011, "rgb_physical", 0, 0.),
    ("v2_clean_r3_truth_physical_81119", "r3", 81119, "truth_physical", 0, 0.),
)
DEFAULT_COMPONENTS = (
    f"{BASE}/components/rgb_qualification.json", f"{BASE}/components/search_qualification.json",
    f"{BASE}/components/integration_qualification.json", f"{BASE}/components/runner_final_v2.json",
    f"{BASE}/components/publication_final.json",
)
METRICS = (
    "successes", "trials", "task_planning_wall_time_s", "motion_planning_wall_time_s",
    "simulated_task_s", "min_normalized_wheel_load", "max_predicted_safety_utilization",
    "raw_contact_open_count", "raw_contact_close_count", "raw_contact_transition_count",
    "total_raw_zero_contact_s", "persistent_contact_loss_event_count",
    "total_wheel_contact_loss_s", "max_persistent_contact_loss_s", "max_wheel_ground_gap_m",
    "max_abs_lateral_slip_proxy_mps", "payload_drop_event_count",
    "max_payload_relative_translation_drift_m", "max_payload_relative_rotation_drift_deg",
    "invalid_control_observation_count", "payload_abort_count",
    "r2_terminal_execution_abort_count", "recovery_attempts", "recovery_successes",
)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            value.update(chunk)
    return value.hexdigest()


def path_in_project(value):
    path = Path(value)
    path = (ROOT/path).resolve() if not path.is_absolute() else path.resolve()
    if path == ROOT or not path.is_relative_to(ROOT):
        raise ValueError("Evidence and output paths must remain in the project")
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


class Reader:
    def __init__(self):
        self.inputs = {}
        self.errors = []

    def read(self, path, optional=False, failed_evidence_allowed=False):
        path = path_in_project(path)
        if not path.is_file():
            if not optional:
                self.errors.append({"path": relative(path), "error": "missing", "fatal":True})
            return None
        digest = sha(path)
        self.inputs[relative(path)] = digest
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"),
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"nonfinite JSON: {value}")))
            if not isinstance(value, dict):
                raise ValueError("JSON root is not an object")
            return value
        except (ValueError, UnicodeError) as exc:
            self.errors.append({"path": relative(path), "error": str(exc),
                                "fatal":not failed_evidence_allowed})
            return None

    def pin(self, path):
        path = path_in_project(path)
        if not path.is_file():
            return None
        digest = sha(path)
        self.inputs[relative(path)] = digest
        return digest


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def semantic_payload(report):
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key,item in value.items()
                if "wall" not in key.lower() and key not in {
                    "created_at", "elapsed_s", "planning_time_s", "search_elapsed_s"}}
        return [clean(item) for item in value] if isinstance(value,list) else value
    return clean({key:report.get(key) for key in (
        "summary", "dynamics", "trials", "planning", "ub4_r2_task_search",
        "ub4_r3_task_search", "ub4_r2_manipulation_safety", "terminal_task_planning_events",
        "ub4_r3_observation", "ub4_r3_rgb_recovery")})


def decision_physics_payload(report):
    omitted = {"r3_performance", "r3_optimization", "layout_cache_status",
               "ub4_r3_task_search", "ub4_r3_observation", "ub4_r3_rgb_recovery"}
    def clean(value):
        if isinstance(value,dict):
            return {key:clean(item) for key,item in value.items() if key not in omitted}
        return [clean(item) for item in value] if isinstance(value,list) else value
    return clean(semantic_payload(report))


def numeric(value):
    return isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value)


def probe_evidence(trial):
    attempts = []
    for attempt in trial.get("attempts", []):
        lines = [str(line) for line in attempt.get("control_log", [])]
        probe = [line for line in lines if "[probe]" in line]
        passed = any("→通过" in line.replace(" ","") for line in probe)
        attempts.append({"attempt":attempt.get("attempt"), "success":attempt.get("success"),
            "probe_pass_evidenced_by_control_log":passed, "probe_log":probe,
            "physical_carry_log":[line for line in lines if "[carry]" in line],
            "visual_verification_success":attempt.get("visual_verification_success"),
            "final_visual_estimate_xy":attempt.get("final_visual_estimate_xy"),
            "visual_offset_m":attempt.get("visual_offset_m"),
            "controller_success":attempt.get("controller_success")})
    return {"color":trial.get("target_color"), "success":trial.get("success"),
        "attempt_count":trial.get("attempt_count"), "attempts":attempts,
        "failure_code":trial.get("failure_code"), "failure_reason":trial.get("failure_reason"),
        "final_scene_position_xyz":trial.get("final_scene_position_xyz"),
        "final_scene_on_zone_truth_evaluation":trial.get("final_scene_on_zone"),
        "final_scene_zone_offset_m_truth_evaluation":trial.get("final_scene_zone_offset_m"),
        "final_scene_visual_on_zone":trial.get("final_scene_visual_on_zone"),
        "final_scene_visual_zone_offset_m":trial.get("final_scene_visual_zone_offset_m")}


def describe_case(reader, spec, directory, row=None):
    label = spec["label"]
    directory = path_in_project(directory)
    result_path, report_path = directory/f"{label}.result.json", directory/f"{label}.json"
    if row is None:
        row = reader.read(result_path,optional=True)
    else:
        persisted = reader.read(result_path,optional=True)
        if persisted != row:
            reader.errors.append({"path":relative(result_path),"error":"aggregate row differs from persisted case result"})
    report = reader.read(report_path,optional=True,failed_evidence_allowed=True)
    item = {"label":label,"spec":spec,"expected_targets":1 if spec.get("single") else 3,
        "result_path":relative(result_path),"report_path":relative(report_path),
        "status":"not_executed" if row is None else "failed",
        "qualification_passed":False,"task_complete":False,"observed_successes":None,
        "result":row,"raw_report_available":report is not None}
    if row is None:
        item["started_evidence_present"] = (directory/f"{label}.started.json").is_file()
        return item
    expected_spec = {key:spec.get(key,default) for key,default in (
        ("label",None),("implementation",None),("seed",None),("mode",None),
        ("single",False),("hash_seed",0),("query_delay_ms",0.))}
    actual_spec = {key:row.get("spec",{}).get(key,default) for key,default in (
        ("label",None),("implementation",None),("seed",None),("mode",None),
        ("single",False),("hash_seed",0),("query_delay_ms",0.))}
    evidence_checks = {"requested_spec_matches_result":actual_spec==expected_spec,
        "raw_report_hash_matches_result":report is not None and reader.pin(report_path)==row.get("report_sha256"),
        "log_hash_matches_result":reader.pin(directory/f"{label}.log")==row.get("log_sha256") and bool(row.get("log_sha256"))}
    evidence_checks["reported_pass_has_successful_process_and_checks"] = bool(
        row.get("returncode")==0 and not row.get("timed_out") and
        row.get("source_unchanged") is True and row.get("cleanup_unconfirmed") is False and
        row.get("checks") and all(value is True for value in row["checks"].values()))
    if row.get("handshake_sha256"):
        evidence_checks["handshake_hash_matches_result"] = reader.pin(directory/f"{label}.handshake.json")==row["handshake_sha256"]
    if report is not None:
        summary = report.get("summary",{})
        if not isinstance(summary,dict) or not isinstance(report.get("trials",[]),list):
            reader.errors.append({"path":relative(report_path),"error":"malformed report summary or trials","fatal":False})
            item["evidence_checks"]={**evidence_checks,"raw_report_structure_valid":False}
            return item
        evidence_checks.update({"row_summary_matches_raw":row.get("summary")==summary,
            "full_semantic_digest_matches_raw":row.get("semantic_sha256")==digest(semantic_payload(report)),
            "common_decision_physics_digest_matches_raw":row.get("decision_physics_sha256")==digest(decision_physics_payload(report))})
        complete = summary.get("successes")==summary.get("trials")==item["expected_targets"]
        item.update({"task_complete":complete,"observed_successes":summary.get("successes"),
            "metrics":{key:summary.get(key) for key in METRICS},
            "perception_mode":report.get("perception_mode"),"transport":report.get("transport"),
            "software_variant":report.get("software_variant"),"release":report.get("ub4_v9_release",{}),
            "raw_contact":{key:report.get("dynamics",{}).get(key) for key in (
                "raw_contact_open_count","raw_contact_close_count","raw_contact_transition_count",
                "raw_zero_contact_s","max_raw_zero_contact_s","max_wheel_ground_gap_m",
                "persistent_contact_loss_s","persistent_contact_loss_events","wheel_load_p01_n","wheel_load_p05_n")},
            "payload_transport":report.get("dynamics",{}).get("payload_transport",{}),
            "observation":report.get("ub4_r3_observation",report.get("control_observation",{})),
            "rgb_recovery":report.get("ub4_r3_rgb_recovery",{}),
            "trial_evidence":[probe_evidence(trial) for trial in report.get("trials",[])],
            "execution_feedback":report.get("planning",{}).get("execution_feedback",{}),
            "target_order":[trial.get("target_color") for trial in report.get("trials",[])],
            "semantic_sha256":digest(semantic_payload(report)),
            "decision_physics_sha256":digest(decision_physics_payload(report))})
    item["evidence_checks"] = evidence_checks
    item["qualification_passed"] = bool(row.get("passed") is True and all(evidence_checks.values()))
    item["status"] = "passed" if item["qualification_passed"] else "failed"
    return item


def counts(cases):
    return {"expected_cases":len(cases),"recorded_results":sum(c.get("result") is not None for c in cases),
        "unexecuted_or_missing_results":sum(c.get("result") is None for c in cases),
        "qualification_passed_cases":sum(c["qualification_passed"] for c in cases),
        "complete_cases":sum(c["task_complete"] for c in cases),
        "expected_target_denominator":sum(c["expected_targets"] for c in cases),
        "observed_successes":sum(c["observed_successes"] for c in cases if numeric(c.get("observed_successes"))),
        "reports_with_unknown_successes":sum(c.get("observed_successes") is None for c in cases),
        "registered_failures_timeouts_and_unexecuted_not_removed":True}


def comparison(first, second, full=False):
    a,b = first.get("metrics",{}), second.get("metrics",{})
    t2,t3 = a.get("task_planning_wall_time_s"),b.get("task_planning_wall_time_s")
    key = "semantic_sha256" if full else "decision_physics_sha256"
    return {"first":first["label"],"second":second["label"],
        "both_qualification_pass":first["qualification_passed"] and second["qualification_passed"],
        "comparison":"full_R3_semantics" if full else "common_R2_R3_decisions_work_and_physics",
        "equal":bool(first.get(key)) and first.get(key)==second.get(key),
        "first_digest":first.get(key),"second_digest":second.get(key),
        "R2_or_reference_task_planning_s":t2,"R3_or_delay_task_planning_s":t3,
        "descriptive_ratio":t3/t2 if numeric(t2) and t2>0 and numeric(t3) else None,
        "not_a_significance_or_realtime_guarantee":True}


def component(reader, path):
    data = reader.read(path)
    return {"path":relative(path_in_project(path)),"passed":data is not None and data.get("passed") is True,
        "scope":data.get("scope") if data else None,
        "kind":"synthetic_publication_integrity" if "publication" in str(path) else "component_contract",
        "not_counted_as_physical_task_or_new_layout":True,
        "check_count":len(data.get("checks",{})) if data else 0,
        "failed_checks":[key for key,value in data.get("checks",{}).items() if value is not True] if data else ["missing_or_invalid"]}


def histories(reader):
    result=[]
    declarations=(
        (f"{BASE}/development/r3_truth_102337_direct.json", "strict_JSON_R3_writer_failure",
         "父R2报告已保存，但R3重新附加原始summary的inf导致最终strict JSON写出失败；3/3物理结果不能替代R3完整报告验收。"),
        (f"{BASE}/clean_runtime/clean_pair_r2_102337.result.json", "Windows_launcher_worker_PID_identity_failure",
         "早期将Windows虚拟环境launcher PID当作实际worker PID；任务完成但身份验收失败，未视为通过。"),
        (f"{BASE}/clean_environment/clean_environment.json", "initial_clean_environment_audit_failure",
         "Windows非ASCII路径stdout解码错误导致prefix/包归属检查假失败；改为ASCII JSON后对同一已安装环境只读复审通过，未重装、未换依赖。首轮审计原样保留。"),
        (f"{BASE}/development/publication_contracts_v1.json", "publication_integrity_contract_failure",
         "发布证据一致性负例先导未通过；后续修复结果单列，不能把首轮改写为通过。"),
    )
    for path,kind,explanation in declarations:
        data=reader.read(path,optional=True,failed_evidence_allowed=True)
        result.append({"path":path,"kind":kind,"explanation":explanation,
            "available":data is not None,"kept_as_failure_history_not_formal_success":True,
            "recorded_passed":data.get("passed") if data else None,
            "recorded_dependency_installation_passed":data.get("dependency_installation_passed") if data else None,
            "recorded_task_complete":data.get("task_complete") if data else None,
            "partial_report_schema":data.get("report_schema_version") if data else None,
            "partial_report_successes":data.get("summary",{}).get("successes") if data else None,
            "failed_checks":[key for key,value in data.get("checks",{}).items() if value is False] if data else []})
    return result


def earlier_rgb_pilot(reader):
    path=f"{BASE}/development/r3_rgb_physical_three_71011.json"
    report=reader.read(path,optional=True,failed_evidence_allowed=True)
    return {"path":path,"available":report is not None,
        "role":"earlier_observed_development_pilot_not_added_to_final_batch_denominator",
        "observed_successes":(report or {}).get("summary",{}).get("successes"),
        "payload_transport":(report or {}).get("dynamics",{}).get("payload_transport",{}),
        "placement_acceptance_is_position_not_rigid_orientation":True}


def frozen_evaluation(reader, protocol_path):
    protocol_path=path_in_project(protocol_path)
    protocol=reader.read(protocol_path,optional=True)
    if protocol is None:
        return {"status":"not_preregistered_or_missing","passed":False,"cases":[],
                "protocol":relative(protocol_path),"registered_case_count":None}
    summary=reader.read(protocol_path.parent/"summary.json",optional=True)
    progress=reader.read(protocol_path.parent/"progress.json",optional=True)
    rows=(summary or progress or {}).get("cases", (progress or {}).get("rows",[]))
    by_label={row.get("spec",{}).get("label"):row for row in rows}
    specs=protocol.get("cases",[])
    if not isinstance(specs,list) or not specs:
        raise ValueError("Final protocol needs a nonempty preregistered case list")
    expected_labels=[spec["label"] for spec in specs]
    if len(set(expected_labels))!=len(expected_labels) or set(by_label)-set(expected_labels):
        raise ValueError("Duplicate protocol labels or extra unregistered aggregate results")
    cases=[describe_case(reader,spec,protocol_path.parent/"cases",by_label.get(spec["label"])) for spec in specs]
    protocol_digest=reader.pin(protocol_path)
    sidecar=protocol_path.with_suffix(".sha256")
    sidecar_digest=reader.pin(sidecar)
    source_mismatches=[name for name,expected in protocol.get("source_sha256",{}).items()
        if not path_in_project(name).is_file() or reader.pin(name)!=expected]
    checks={"summary_exists":summary is not None,"progress_complete":(progress or {}).get("complete") is True,
        "original_preregistered_role_not_replay":protocol.get("role")=="new_preregistered_paired_layout_evaluation_not_external_reproduction" and
            (summary or {}).get("role")==protocol.get("role") and (progress or {}).get("role")==protocol.get("role"),
        "source_freeze_before_sampling_declared":protocol.get("sources_frozen_before_seed_sampling") is True and
            protocol.get("physical_layouts_observed_at_freeze") is False,
        "source_identity_currently_matches":bool(protocol.get("source_sha256")) and not source_mismatches,
        "protocol_sidecar_matches":bool(sidecar_digest) and sidecar.read_text(encoding="ascii").strip()==protocol_digest,
        "source_bundle_matches":reader.pin(protocol.get("source_bundle","missing.bundle"))==protocol.get("source_bundle_sha256") and bool(protocol.get("source_bundle_sha256")),
        "summary_protocol_identity_matches":(summary or {}).get("reference_protocol_sha256")==protocol_digest,
        "aggregate_has_exactly_all_registered_labels":set(by_label)==set(expected_labels) and len(rows)==len(specs),
        "all_registered_results_present":all(c.get("result") is not None for c in cases),
        "all_result_protocol_bindings_match":all(c.get("result",{}).get("protocol_sha256")==protocol_digest for c in cases if c.get("result") is not None)}
    checks["all_case_roles_match_original_evaluation"] = all(
        c["result"].get("role")==protocol.get("role") for c in cases if c.get("result") is not None)
    candidate=[case for case in cases if case["spec"]["implementation"]=="r3"]
    baseline=[case for case in cases if case["spec"]["implementation"]=="r2"]
    pairs=[]
    for mode,seed in sorted({(c["spec"]["mode"],c["spec"]["seed"]) for c in cases}):
        members={c["spec"]["implementation"]:c for c in cases if c["spec"]["mode"]==mode and c["spec"]["seed"]==seed}
        if "r2" in members and "r3" in members:
            pairs.append({"mode":mode,"seed":seed,**comparison(members["r2"],members["r3"])})
    return {"status":"completed" if all(checks.values()) else "incomplete_or_identity_failed",
        "protocol":relative(protocol_path),"protocol_sha256":protocol_digest,
        "registered_case_count":len(specs),"role":protocol.get("role"),
        "source_mismatches":source_mismatches,"checks":checks,
        "recorded_aggregate_passed":(summary or {}).get("passed"),
        "passed":all(checks.values()) and (summary or {}).get("passed") is True and all(c["qualification_passed"] for c in candidate),
        "R2":counts(baseline),"R3":counts(candidate),"pairs":pairs,"cases":cases,
        "generator_distribution":"same_generator_new_layouts_not_out_of_domain",
        "all_registered_failures_retained":True,"external_independent_reproduction_completed":False}


def format_number(value, digits=3):
    return f"{value:.{digits}f}" if numeric(value) else "未测/缺失"


def render_report(data):
    dev=data["development"]
    holdout=data["paired_holdout"]
    lines=["# U-B4.9-R3 优化、完整搬运与复现验收汇总", "",
        f"生成时间：{data['created_at']}。本报告只汇总既有原始证据，不运行任务、不重新抽种子、不覆盖失败。", "",
        "## 总体结论", "",
        f"开发固定分母：{dev['counts']['qualification_passed_cases']}/{dev['counts']['expected_cases']}项资格通过；完整任务{dev['counts']['complete_cases']}/{dev['counts']['expected_cases']}项完成。缺失或未执行项为{dev['counts']['unexecuted_or_missing_results']}，没有从分母移除。",
        f"组件全部通过：{data['components_passed']}。本机独立新依赖环境安装审计通过：{data['clean_environment']['dependency_installation_passed']}。封存状态：{holdout['status']}；封存晋级门通过：{holdout['passed']}。", "",
        "科学方法仍为U-B4.9、力学核心仍为冻结U-B4.4；未放宽安全门。R1/R2原冻结源码、入口与结果保留。任务完成、进程/来源/报告资格通过是不同指标，不能相互替代。R3/R2对照检验工程修补，不替代论文中几何、名义力学与不确定性力学的公平消融；RGB收益应归于本轮主动观测恢复，不能误称新力学模型的贡献。", "",
        "### 组件验收（不计入物理任务分母）", ""]
    for component_row in data["components"]:
        lines.append(f"- {component_row['path']}：通过={component_row['passed']}；检查项{component_row['check_count']}；范围={component_row['scope']}。")
    lines += ["", "发布完整性组件仅为合成数据契约，不是物理搬运、泛化或外部复现结果。", "",
        "## 四项实际进展", "",
        "1. RGB近抓取遮挡：固定相机不动；有界撤臂、复观、返回后继续原抓取流程，缓存沿用真实测量时间并执行原年龄/置信门。缺测仍保留为缺测，不用物块真值补坐标。",
        "2. 规划耗时：保持原候选、预算、堆顺序、启发式与安全门，消除同一网格净空、IK、原语及经验模型数组准备的重复工作。AST与完整路径等价是正确性证据；cProfile耗时不是正式任务加速比。",
        "3. 多物块纯物理搬运：分别记录RGB/真值模式、无辅助试抬、真实接触运输、相对滑移、掉落和最终视觉/真值落点。无掉落不表示夹持无相对转动。",
        "4. 复现与封存：新venv离线安装锁定wheel，并检查包归属和环境变量；每次任务新worker，启动握手绑定launcher链与最终报告。封存另行预注册，不把开发案例改称新测试。", "",
        "## 固定七项开发回归", "",
        "七项开发各自保留运行前后源码身份一致的原始结果。随后仅在封存前收口验证器的报告后处理失败门和未确认清理的续跑门，没有改执行算法；最终56项验证器检查与新封存协议另行固定定型来源，不重写七项历史结果。", ""]
    for case in dev["cases"]:
        m=case.get("metrics",{})
        lines.append(f"- {case['label']}：{case['status']}；完成{case.get('observed_successes') if case.get('observed_successes') is not None else '未知'}/{case['expected_targets']}，任务规划{format_number(m.get('task_planning_wall_time_s'))} s；原始接触转变{m.get('raw_contact_transition_count','未测')}，最大间隙{format_number(m.get('max_wheel_ground_gap_m'),6)} m，侧滑代理峰值{format_number(m.get('max_abs_lateral_slip_proxy_mps'))} m/s，持续离地事件{m.get('persistent_contact_loss_event_count','未测')}，掉落{m.get('payload_drop_event_count','未测')}。")
    lines += ["", "### 102679独立进程、延迟与哈希种子", ""]
    repeat=dev["102679_delay_replay"]
    lines.append(f"完整R3记录语义相等：{repeat['equal']}；两次资格均通过：{repeat['both_qualification_pass']}。比较保留任务决策、逻辑工作计数、仿真时间和物理统计，仅排除墙钟遥测。它不是每个2 ms全状态轨迹的比特验证，也不是跨机器保证。")
    lines += ["", "### 真值R2/R3公平对照与描述性耗时", ""]
    for pair in dev["truth_pairs"]:
        lines.append(f"- {pair['seed']}：共同决策/工作量/物理记录相等={pair['equal']}，R2规划{format_number(pair['R2_or_reference_task_planning_s'])} s，R3规划{format_number(pair['R3_or_delay_task_planning_s'])} s，R3/R2={format_number(pair['descriptive_ratio'])}。")
    lines += ["", "这些是少量同机串行配对描述，不是统计显著性、全局最优或实时截止保证。不同模式或cProfile与普通执行的时间不能混为同一加速对照。首次生成布局和恢复既有布局的初始化开销不同，因此不把整进程墙钟当作任务搜索加速；以任务规划计时为主，原始加载状态继续保留。", "",
        "### RGB三物块的执行与独立评价证据", ""]
    for case in dev["cases"]:
        if case["spec"]["mode"]!="rgb_physical":
            continue
        recovery=case.get("rgb_recovery",{})
        observation=case.get("observation",{})
        payload=case.get("payload_transport",{})
        lines.append(f"- {case['label']}：模式={case.get('perception_mode','未测')}；运输={case.get('transport','未测')}；主动复观{recovery.get('active_recovery_count','未测')}次，恢复继续{recovery.get('recovery_resume_count','未测')}次，未解决观测{recovery.get('unresolved_observation_count','未测')}。RGB控制使用物块真值={observation.get('truth_xy_used_in_rgb_control','未测')}。")
        lines.append(f"  掉落记录{payload.get('drop_event_count','未测')}，相对平移漂移峰值{format_number(payload.get('max_relative_translation_drift_m'),6)} m，相对转动漂移峰值{format_number(payload.get('max_relative_rotation_drift_deg'))}°；两者均须保留，不能仅报完成率。")
        for trial in case.get("trial_evidence",[]):
            passed_probes=sum(a["probe_pass_evidenced_by_control_log"] for a in trial["attempts"])
            lines.append(f"  {trial['color']}：有通过日志的无辅助试抬{passed_probes}次；最终真值区域判定={trial['final_scene_on_zone_truth_evaluation']}，最终视觉区域判定={trial['final_scene_visual_on_zone']}；两套落点评价分别保留。")
    lines += ["", "物块控制坐标来自RGB，触觉/接触、试抬与最终真值落点属于独立仿真执行或评价信息；这不等于实物传感器已经实现，也不声称所有监测都不使用仿真真值。", "",
        "当前主要验收位置放置，不代表物块姿态刚性约束已通过；相对转动很大时，即使没有掉落也应如实报告。"]
    pilot=data["earlier_RGB_physical_pilot"]
    if pilot["available"]:
        lines += ["", f"早期71011 RGB纯物理三目标先导记录另存于{pilot['path']}，不重复计入本轮固定七项分母；其夹持相对转动峰值为{format_number(pilot['payload_transport'].get('max_relative_rotation_drift_deg'))}°，相对平移漂移峰值为{format_number(pilot['payload_transport'].get('max_relative_translation_drift_m'),6)} m。这项局限没有因位置任务成功而删除。"]
    lines += ["",
        "## 新预注册配对封存", "",
        f"协议：{holdout['protocol']}。状态：{holdout['status']}。"]
    if "R3" in holdout:
        lines.append(f"R3完整任务{holdout['R3']['complete_cases']}/{holdout['R3']['expected_cases']}，资格通过{holdout['R3']['qualification_passed_cases']}/{holdout['R3']['expected_cases']}；R2完整任务{holdout['R2']['complete_cases']}/{holdout['R2']['expected_cases']}。全部注册失败、超时与未执行项保留，不仅报告成功任务。")
        for case in holdout["cases"]:
            m=case.get("metrics",{})
            lines.append(f"- {case['label']}：{case['status']}，完成{case.get('observed_successes') if case.get('observed_successes') is not None else '未知'}/{case['expected_targets']}，原始开闭转变={m.get('raw_contact_transition_count','未测')}，间隙={format_number(m.get('max_wheel_ground_gap_m'),6)} m，侧滑代理峰值={format_number(m.get('max_abs_lateral_slip_proxy_mps'))} m/s，掉落={m.get('payload_drop_event_count','未测')}。")
    else:
        lines.append("尚无可核对的最终协议与全量汇总，不声称新封存验证完成。")
    lines += ["", "这些是同一场景生成器的新布局，不是域外泛化或实物安全认证；样本量较小，零观测事件不表示真实风险为零。", "",
        "## 早期失败历史与修复边界", ""]
    for history in data["failure_history"]:
        lines.append(f"- {history['kind']}：{history['explanation']} 证据：{history['path']}；可读取={history['available']}。")
    lines += ["", "它们与修复后的开发及封存分母分别列出，不能把早期失败删除，也不能把重复运行当新增独立布局。合成fixture中的预期失败属于验收测试内容，不冒充真实搬运失败或新的布局样本。", "",
        "## 尚未完成及下一步", "",
        "- 外部独立复现尚未完成：当前仍是同一作者、同一机器上的新依赖环境与新进程验证；需要另一参与者在独立环境按发布材料执行并返还原始证据。",
        "- 无实物硬件、未做实物试验。台架按静态轮载/驻车、固定载荷底盘响应/制动、真实夹持与反馈恢复三级推进；实车阈值不能照搬仿真。",
        "- 保留RGB缺测、拒绝、重试、相对夹持滑移及计算尾延迟；有限工作预算不是实时系统。当前小样本不能证明所有负载、遮挡或未知环境均可靠。",
        "- 封存发现的问题进入下一修订，不能更换种子或放宽门后继续沿用本轮测试身份。", "",
        f"机器可读明细：{data['output_summary']}。原始输入文件及哈希均在input_sha256中，缺失字段保留null，不补成零。", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-root",default=f"{BASE}/clean_runtime")
    parser.add_argument("--protocol",default=f"{BASE}/paired_holdout/protocol.json")
    parser.add_argument("--components",nargs="+",default=list(DEFAULT_COMPONENTS))
    parser.add_argument("--clean-environment",default=f"{BASE}/clean_environment/clean_environment_verified.json")
    parser.add_argument("--output-summary",default=f"{BASE}/clean_runtime_summary.json")
    parser.add_argument("--output-report",default="output/research/ub4_r3_completion_report.md")
    parser.add_argument("--allow-incomplete",action="store_true")
    args=parser.parse_args()
    summary_path,report_path=path_in_project(args.output_summary),path_in_project(args.output_report)
    if summary_path==report_path or summary_path.exists() or report_path.exists():
        raise FileExistsError("Only new distinct output paths are accepted; never overwrite a report")
    reader=Reader()
    cases=[]
    for label,implementation,seed,mode,hash_seed,delay in DEVELOPMENT:
        spec={"label":label,"implementation":implementation,"seed":seed,"mode":mode,
              "hash_seed":hash_seed,"query_delay_ms":delay,"single":False}
        cases.append(describe_case(reader,spec,args.development_root))
    by_label={case["label"]:case for case in cases}
    pairs=[{"seed":seed,**comparison(by_label[f"v2_clean_r2_{seed}"],by_label[f"v2_clean_r3_{seed}"])}
           for seed in (102337,102679)]
    replay=comparison(by_label["v2_clean_r3_102679"],by_label["v2_clean_r3_102679_delay2_hash123"],full=True)
    components=[component(reader,path) for path in args.components]
    environment=reader.read(args.clean_environment)
    env_summary={"path":args.clean_environment,"role":(environment or {}).get("role"),
        "dependency_installation_passed":(environment or {}).get("dependency_installation_passed") is True,
        "checks":(environment or {}).get("checks",{}),
        "all_dependency_checks_pass":bool((environment or {}).get("checks")) and all(
            value is True for value in (environment or {}).get("checks",{}).values()),
        "installed_dependency_count":(environment or {}).get("installed_dependency_count"),
        "network_installation":(environment or {}).get("network_installation"),
        "copied_installed_site_packages":(environment or {}).get("copied_installed_site_packages"),
        "external_independent_reproduction_completed":False}
    holdout=frozen_evaluation(reader,args.protocol)
    data={"schema_version":1,"created_at":datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "release":"U-B4.9-R3","output_summary":relative(summary_path),
        "role":"evidence_only_completion_report; development_and_preregistered_test_separated",
        "components":components,"components_passed":all(item["passed"] for item in components),
        "clean_environment":env_summary,
        "development":{"role":"observed_case_development_not_new_holdout","cases":cases,"counts":counts(cases),
                       "unique_seed_count":len({c["spec"]["seed"] for c in cases}),
                       "truth_pairs":pairs,"102679_delay_replay":replay},
        "paired_holdout":holdout,"failure_history":histories(reader),
        "earlier_RGB_physical_pilot":earlier_rgb_pilot(reader),
        "external_independent_reproduction_completed":False,"hardware_validation_executed":False,
        "out_of_domain_generalization_established":False,
        "interpretation_limits":["No claim of statistical superiority from a small sample",
            "Repeated layouts/processes are not new independent layouts",
            "Raw contact transitions, maximum gap, slip and payload rotation remain reported",
            "Unknown or unavailable measurements remain null, not fabricated zeros"]}
    data["read_errors"]=reader.errors
    data["input_sha256"]=dict(sorted(reader.inputs.items()))
    data["complete_evidence_available"]=(all(c.get("result") is not None for c in cases) and
        holdout["status"]=="completed" and not any(error.get("fatal",True) for error in reader.errors))
    data["passed"]=(data["complete_evidence_available"] and data["components_passed"] and
        env_summary["dependency_installation_passed"] and env_summary["all_dependency_checks_pass"] and
        all(c["qualification_passed"] for c in cases) and
        all(pair["equal"] and pair["both_qualification_pass"] for pair in pairs) and
        replay["equal"] and replay["both_qualification_pass"] and holdout["passed"])
    if not args.allow_incomplete and not data["complete_evidence_available"]:
        print(json.dumps({"written":False,"reason":"Evidence incomplete; retain results and finish or explicitly request a partial report",
            "development":data["development"]["counts"],"holdout_status":holdout["status"],"read_errors":reader.errors},ensure_ascii=False))
        raise SystemExit(2)
    rendered=render_report(data)
    # Validate in memory before either exclusive write. Never rewrite failures.
    serialized=json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    summary_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.parent.mkdir(parents=True,exist_ok=True)
    with summary_path.open("x",encoding="utf-8") as stream:
        stream.write(serialized)
    with report_path.open("x",encoding="utf-8") as stream:
        stream.write(rendered)
    print(json.dumps({"written":True,"passed":data["passed"],"summary":relative(summary_path),
                      "report":relative(report_path),"external_reproduction":False},ensure_ascii=False))


if __name__=="__main__":
    main()
