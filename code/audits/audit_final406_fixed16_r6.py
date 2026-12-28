"""Independent sealed-row monitor/audit; never reads the active case's raw.

Only progress.rows is an admission list. This file is not imported by runtime
or registered as a dynamic validation root. It launches no worker/physics and
writes only a separate diagnostic ledger. Original failures stay failures.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path,PurePosixPath
import time
import zipfile

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"output/research/ub4_r6/development/final406_fixed16_v1"
PROTOCOL_SHA="bb536ece0ac058dc5c417f9a639779a4f13bdd57334a761389680870b31f352e"
PLAN_SHA="ee94240802ce7257d380d5d3a8281ed2a047a6e8f0a09c1aab3feb2b17663bd4"
BUNDLE_SHA="da72cae4f812da87f31ef696fd594e92cc48dfbe42a2229f9667428e0f059a90"
OLD=ROOT/"output/research/ub4_r5/paired_holdout/protocol.json"
OLD_SHA="3937449561f62a46c6fd6e50011e3fc83b1b86713006bd6bbf05046447a4a17d"
MAIN_SHA="80548f316f2430f5c3b200776aecc82261fa7d17de11f0b45b71bbede25b8b33"
VALIDATOR_SHA="8aa7b3c958c981244dda510db780e16f817a8a748b20dd41c2aaeda6743b4d11"
METRICS=("successes","trials","simulated_task_s","chassis_path_m","chassis_abs_turn_rad",
    "task_planning_wall_time_s","motion_planning_wall_time_s","min_normalized_wheel_load",
    "total_wheel_contact_loss_s","total_raw_zero_contact_s","raw_contact_transition_count",
    "persistent_contact_loss_event_count","max_persistent_contact_loss_s","max_wheel_ground_gap_m",
    "max_abs_roll_deg","max_abs_pitch_deg","max_abs_lateral_slip_proxy_mps","payload_drop_event_count",
    "r2_terminal_execution_abort_count","payload_abort_count","invalid_control_observation_count","max_predicted_safety_utilization")


def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    result=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for value in iter(lambda:stream.read(1024*1024),b""):result.update(value)
    return result.hexdigest()
def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),parse_constant=lambda value:(_ for _ in ()).throw(ValueError("nonfiniteJSON:"+value)))
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def path(name):
    if (not isinstance(name,str) or not name or ":" in name or "\\" in name or PurePosixPath(name).is_absolute()
            or any(part in ("",".","..") for part in name.split("/"))):raise ValueError("unsafe source/evidence path")
    return ROOT/name
def save(target,value):
    target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_suffix(target.suffix+".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temporary.replace(target)


def source_identity(protocol):
    actual={name:sha(path(name)) for name in protocol["source_sha256"]}
    old=read(OLD)["source_sha256"]
    checks={"current406_bytes":actual==protocol["source_sha256"] and len(actual)==406,
        "current_original339_subset_bytes":len(old)==339 and all(actual.get(name)==value for name,value in old.items()),
        "original_protocol_bytes":sha(OLD)==OLD_SHA==OLD.with_suffix(".sha256").read_text(encoding="ascii").strip(),
        "declared_main_and_validator":actual.get("main_ub4_9_r6.py")==MAIN_SHA and actual.get("validation_ub4_r6.py")==VALIDATOR_SHA}
    return checks,digest(actual)


def initialize():
    protocol,plan=read(BASE/"protocol.json"),read(BASE/"plan.json")
    checks={"protocol_byte_pin":sha(BASE/"protocol.json")==PROTOCOL_SHA==(BASE/"protocol.sha256").read_text(encoding="ascii").strip(),
        "plan_byte_pin":sha(BASE/"plan.json")==PLAN_SHA,
        "fixed16_plan_protocol_binding":len(protocol["cases"])==16 and plan["cases"]==protocol["cases"]
            and plan["reference_protocol_sha256"]==PROTOCOL_SHA and plan["wall_budget_s_per_case"]==plan["native_timeout_s_per_case"]==1800.,
        "observed_development_not_new_holdout":protocol["dataset_role"]==plan["role"]=="observed_development_regression_not_new_test",
        "source_bundle_byte_pin":sha(BASE/"source_bundle.zip")==BUNDLE_SHA==protocol["source_bundle_sha256"]}
    with zipfile.ZipFile(BASE/"source_bundle.zip") as archive:
        names=archive.namelist()
        checks["source_archive_exact406_members_and_bytes"]=(len(names)==len(set(names))==406 and set(names)==set(protocol["source_sha256"])
            and all(hashlib.sha256(archive.read(name)).hexdigest()==expected for name,expected in protocol["source_sha256"].items()))
    current,source_digest=source_identity(protocol);checks.update(current)
    if not all(checks.values()):raise ValueError("initial audit identity failure:"+repr(checks))
    import validation_ub4_r6 as validator
    validator.configure_private_helpers(plan["role"])
    checks["supervisor_source_chain"]=(plan["guard_source_sha256"]==validator.supervisor_source_hashes())
    if not all(checks.values()):raise ValueError("validator/source identity mismatch")
    return protocol,plan,validator,checks,source_digest


def audit_row(index,recorded,protocol,plan,v):
    spec=recorded["spec"];label=spec["label"]
    if spec!=plan["cases"][index]:raise ValueError("sealed rows are not the registered prefix")
    suffixes={"raw":("cases", ".json"),"native":("cases",".result.json"),"log":("cases",".log"),
        "started":("cases",".started.json"),"handshake":("cases",".handshake.json"),
        "outer":("outer",".outer.result.json"),"request":("outer",".request.json"),
        "wrapper_handshake":("outer",".wrapper.handshake.json"),"completion":("outer",".wrapper.complete.json"),"wrapper_log":("outer",".wrapper.log")}
    paths={key:BASE/folder/(label+suffix) for key,(folder,suffix) in suffixes.items()}
    hashes={key:sha(value) if value.is_file() else None for key,value in paths.items()}
    native,outer,begun,request,handshake,wrapper_hs,completion=(read(paths[name]) for name in
        ("native","outer","started","request","handshake","wrapper_handshake","completion"))
    raw=read(paths["raw"]) if hashes["raw"] is not None else None
    augments={"native_summary","native_task_complete","R6_plan_byte_identity_before_and_after"}
    timing=outer["outer_supervision"]
    wrappers=v.helpers.wrapper_binding_checks(wrapper_hs,completion,request,timing["launcher_pid"])
    supervision=v.native_supervision_checks(native,completion)
    current,source_digest=source_identity(protocol)
    checks={"closed_row_outer_exact":{key:value for key,value in recorded.items() if key not in augments}==outer,
        "source406_and_original339_current":all(current.values()),
        "registered_protocol_start_request":native["spec"]==begun["spec"]==request["spec"]==spec
            and begun["source_sha256"]==protocol["source_sha256"] and begun["protocol_sha256"]==PROTOCOL_SHA
            and native["protocol_sha256"]==request["reference_protocol_sha256"]==PROTOCOL_SHA
            and request["plan_sha256"]==PLAN_SHA and request["guard_sha256"]==plan["guard_source_sha256"],
        "artifact_byte_chain":native.get("report_sha256")==hashes["raw"] and native["log_sha256"]==hashes["log"]
            and native["handshake_sha256"]==hashes["handshake"] and native["worker_handshake"]==handshake
            and outer["native_result_sha256"]==completion["native_result_sha256"]==hashes["native"]
            and outer["wrapper_handshake_sha256"]==hashes["wrapper_handshake"] and outer["wrapper_completion_sha256"]==hashes["completion"],
        "wrapper_owned_chain":bool(wrappers) and all(wrappers.values()),
        "native_supervision_chain":bool(supervision) and all(supervision.values()),
        "strict_outer_wall_and_cleanup":outer["supervision_passed"] is True and outer["strict_wall_passed"] is True
            and outer["cleanup_confirmed"] is True and outer["cleanup_unconfirmed"] is False
            and timing["startup_included"] is True and timing["outer_timed_out"] is False
            and math.isfinite(timing["elapsed_s"]) and 0.<=timing["elapsed_s"]<=1800.
            and completion["cleanup_confirmed"] is True,
        "native_wall_consistent_with_outer":isinstance(native.get("wall_s"),(int,float)) and math.isfinite(native["wall_s"])
            and 0.<=native["wall_s"]<=min(1800.,timing["elapsed_s"]+1e-6),
        "native_source_flag":native.get("source_unchanged") is True,
        "raw_presence_honest":bool(raw is not None)==bool(native.get("report_present"))}
    raw_checks,process,semantic,common=None,None,None,None
    if raw is not None:
        raw_checks=v.report_checks(raw,spec["mode"],1 if spec["single"] else 3,spec["implementation"])
        semantic,common=digest(v.semantic_payload(raw)),digest(v.decision_physics_payload(raw))
        expected={**spec,"role":plan["role"],"protocol_sha256":PROTOCOL_SHA}
        process=v.engine.worker_binding_checks(handshake,raw.get("r3_validation_identity"),expected=expected,
            run_token=native["run_token"],launcher_pid=native["launcher_pid"],handshake_digest=hashes["handshake"],
            runner_digest=protocol["source_sha256"]["validation_ub4_r6.py"])
        cache=native.get("initial_layout_cache") or {}
        checks.update({"raw_original_report_checks_recomputed":all(native["checks"].get(key) is value for key,value in raw_checks.items()),
            "semantic_and_common_recomputed":native.get("semantic_sha256")==semantic and native.get("decision_physics_sha256")==common,
            "raw_worker_binding":bool(process) and all(process.values()),
            "raw_task_summary_and_completion":native.get("summary")==raw.get("summary")==recorded.get("native_summary")
                and native.get("task_complete") is raw_checks["all_requested_targets_complete"]
                and recorded.get("native_task_complete") is raw_checks["all_requested_targets_complete"],
            "native_qualification_not_reclassified":native.get("passed") is recorded.get("native_passed")
                and native.get("passed") is (native.get("returncode")==0 and native.get("timed_out") is False
                    and native.get("source_unchanged") is True and bool(native.get("checks")) and all(native["checks"].values())),
            "native_safety_flag_recomputed":native.get("safety_checks_passed") is all(value for name,value in native["checks"].items() if name!="all_requested_targets_complete"),
            "actual_layout_cache_input_bytes":cache.get("cache_identity_valid") is True
                and cache==raw.get("r3_validation_identity",{}).get("initial_layout_cache")
                and cache.get("sha256")==sha(path(cache["relative_path"]))
                and (not begun.get("layout_cache_before",{}).get("present") or begun["layout_cache_before"]["sha256"]==cache["sha256"])})
    else:
        checks["raw_not_available_cannot_verify_physics_or_actual_worker_binding"]=None
    after={key:sha(value) if value.is_file() else None for key,value in paths.items()}
    checks["sealed_case_bytes_unchanged_during_audit"]=after==hashes
    after_sources,_=source_identity(protocol);checks["source406_and339_still_unchanged_after_case_audit"]=all(after_sources.values())
    failures=None if raw_checks is None else [key for key,value in raw_checks.items() if value is not True]
    native_summary=None if raw is None else raw.get("summary",{})
    sessions=[] if raw is None else (raw.get("ub4_r6_task_search") or {}).get("sessions",[])
    choose_walls=[row["planning_wall_s"] for row in sessions if isinstance(row.get("planning_wall_s"),(int,float)) and math.isfinite(row["planning_wall_s"])]
    category=("missing_raw_unknown_physics" if raw is None else "qualified" if native.get("passed") is True
        else "physical_or_execution_gate_failure" if any(name in (failures or []) for name in
            ("no_persistent_contact_loss","no_payload_drop","no_numerical_abort","no_speed_contract_fault","predicted_gate_not_exceeded",
             "R6_no_unhandled_manipulation_abort","R6_no_pending_task_replan","R6_no_unhandled_arm_tracking_abort"))
        else "ordinary_task_completion_or_evidence_gate_failure")
    return {"index":index+1,"spec":spec,"audited_at_UTC":now(),"evidence_binding_checks":checks,
        "evidence_integrity_passed":True if all(value is True for value in checks.values()) else None if all(value in (None,True) for value in checks.values()) else False,
        "artifact_sha256":hashes,"source406_digest":source_digest,"raw_report_present":raw is not None,
        "original_native_qualified":native.get("passed"),"original_task_complete":native.get("task_complete"),
        "original_native_returncode":native.get("returncode"),"failed_report_checks":failures,
        "recomputed_raw_check_values_sha256":None if raw_checks is None else digest(raw_checks),
        "semantic_sha256_recomputed":semantic,"decision_physics_sha256_recomputed":common,
        "native_worker_process_binding_checks":process,"wrapper_process_binding_checks":wrappers,
        "native_supervision_binding_checks":supervision,"outcome_category":category,
        "strict_outer_wall_s":timing["elapsed_s"],"native_wall_s":native.get("wall_s"),
        "original_metrics":None if native_summary is None else {key:native_summary.get(key) for key in METRICS},
        "single_task_choose_wall_s":choose_walls,"maximum_single_task_choose_wall_s":max(choose_walls) if choose_walls else None,
        "unreported_other_full_revalidation_wall_s":None,
        "trials":None if raw is None else [{key:item.get(key) for key in ("trial","target_color","success","attempt_count","failure_code","failure_reason","failure_stage")}
            for item in raw.get("trials",[])],"original_failure_reclassified":False}


def ledger(protocol,rows,checks,source_digest,complete,final_checks=None):
    repeat=[row for row in rows if row["spec"]["seed"]==102679]
    complete_repeat=len(repeat)==3
    repeat_result={"completed_count":len(repeat),"expected_count":3,"labels":[row["spec"]["label"] for row in repeat],
        "exact_semantic_equal":None if not complete_repeat else len({row["semantic_sha256_recomputed"] for row in repeat})==1 and repeat[0]["semantic_sha256_recomputed"] is not None,
        "exact_common_equal":None if not complete_repeat else len({row["decision_physics_sha256_recomputed"] for row in repeat})==1 and repeat[0]["decision_physics_sha256_recomputed"] is not None,
        "all3_full_task_and_original_gates_passed":None if not complete_repeat else all(row["original_native_qualified"] is True and row["original_task_complete"] is True for row in repeat)}
    planning=[value for row in rows for value in row["single_task_choose_wall_s"]]
    values=sorted(planning)
    return {"schema_version":1,"role":"independent_sealed_case_readonly_audit_not_new_test_or_promotion",
        "updated_at_UTC":now(),"protocol_sha256":PROTOCOL_SHA,"plan_sha256":PLAN_SHA,"bundle_sha256":BUNDLE_SHA,
        "source_file_count":406,"protected_original_source_count":339,"initial_identity_checks":checks,"initial_source406_digest":source_digest,
        "complete":complete,"completed_case_count":len(rows),"registered_case_count":len(protocol["cases"]),
        "audit_evidence_integrity_passed":all(row["evidence_integrity_passed"] is True for row in rows) and all(checks.values()) and (not complete or all((final_checks or {}).values())),
        "all_closed_cases_native_qualified":all(row["original_native_qualified"] is True for row in rows),
        "full16_native_qualification_observed":None if not complete else len(rows)==16 and all(row["original_native_qualified"] is True for row in rows),
        "counts":{"native_qualified":sum(row["original_native_qualified"] is True for row in rows),
            "known_object_successes":sum((row["original_metrics"] or {}).get("successes",0) for row in rows if row["original_metrics"] is not None),
            "unknown_physics_or_task_summary_cases":sum(row["original_metrics"] is None for row in rows)},
        "102679_independent_process_hash_and_delay_repeats":repeat_result,
        "single_task_choose_timing":{"recorded_call_count":len(planning),"maximum_s":max(planning) if planning else None,
            "median_s":None if not values else (values[(len(values)-1)//2]+values[len(values)//2])/2,
            "calls_over200s":sum(value>200. for value in planning),"all_recorded_seconds":planning,
            "other_unrecorded_full_revalidation_time_not_assumed_zero":True},
        "final_checks":final_checks,"rows":rows,"new_holdout_claimed":False,"external_reproduction_claimed":False,
        "historical_unknown_values_imputed_zero":False,"originals_modified":False,"physics_steps_or_Env_created":0}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--watch",action="store_true");parser.add_argument("--interval-s",type=float,default=30.)
    args=parser.parse_args();out=args.output.resolve();allowed=ROOT/"output/research/ub4_r6/diagnostics"
    if not out.is_relative_to(allowed) or out.exists() or not 10.<=args.interval_s<=60.:raise ValueError("fresh diagnostic path and10..60second poll required")
    protocol,plan,v,checks,source_digest=initialize();rows=[];recorded_digest=[]
    while True:
        try:progress=read(BASE/"progress.json")
        except (ValueError,OSError):
            if not args.watch:raise
            time.sleep(args.interval_s);continue
        if progress.get("plan_sha256")!=PLAN_SHA:raise ValueError("running progress plan changed")
        sealed=progress.get("rows",[])
        if len(sealed)<len(rows) or [digest(row) for row in sealed[:len(rows)]]!=recorded_digest:raise ValueError("previously sealed rows changed")
        for index in range(len(rows),len(sealed)):
            row=audit_row(index,sealed[index],protocol,plan,v);rows.append(row);recorded_digest.append(digest(sealed[index]))
            save(out,ledger(protocol,rows,checks,source_digest,False))
            print(json.dumps({"closed_case":index+1,"label":row["spec"]["label"],"binding":row["evidence_integrity_passed"],
                "native_qualified":row["original_native_qualified"],"metrics":row["original_metrics"],
                "failed_checks":row["failed_report_checks"],"single_choose_max_s":row["maximum_single_task_choose_wall_s"]},ensure_ascii=False),flush=True)
        if progress.get("complete") is True:
            summary_path=BASE/"summary.json"
            if not summary_path.exists():
                if args.watch:time.sleep(args.interval_s);continue
                raise ValueError("complete progress without final summary")
            summary=read(summary_path)
            original_aggregate=v.aggregate(protocol,summary["rows"],{"passed":all(checks.values())},summary["keep_awake"])
            final={"complete16_sealed_in_registered_order":len(rows)==16 and [row["spec"] for row in sealed]==plan["cases"],
                "summary_same_sealed_rows_and_plan":summary.get("complete") is True and summary.get("rows")==sealed and summary.get("plan_sha256")==PLAN_SHA,
                "original_final_aggregate_recomputed":all(summary.get(key)==value for key,value in original_aggregate.items()),
                "source406_and339_final_bytes":all(source_identity(protocol)[0].values()),
                "protocol_plan_archive_still_exact":sha(BASE/"protocol.json")==PROTOCOL_SHA and sha(BASE/"plan.json")==PLAN_SHA and sha(BASE/"source_bundle.zip")==BUNDLE_SHA}
            final_ledger=ledger(protocol,rows,checks,source_digest,True,final);save(out,final_ledger)
            print(json.dumps({"complete":True,"audit_integrity":final_ledger["audit_evidence_integrity_passed"],
                "native_qualified":final_ledger["counts"]["native_qualified"],"repeat102":final_ledger["102679_independent_process_hash_and_delay_repeats"],
                "maximum_single_choose_s":final_ledger["single_task_choose_timing"]["maximum_s"]}),flush=True)
            return 0 if final_ledger["audit_evidence_integrity_passed"] else 1
        if not args.watch:return 0
        time.sleep(args.interval_s)


if __name__=="__main__":raise SystemExit(main())
