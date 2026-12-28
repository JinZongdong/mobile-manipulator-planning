"""Independent read-only audit of closed D2-414 dual-sign pilots only."""
from __future__ import annotations
from collections import Counter
from datetime import datetime,timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import zipfile

import audit_final406_fixed16_r6 as s
import audit_departure_observation175_C_r6 as c_helpers

WORKSPACE=Path(__file__).resolve().parent
ROOT=WORKSPACE/"output/r6_departure_exit_next_v2/source"
BASE=ROOT/"output/research/ub4_r6/development/dual_sign_pair414_v1"
OUT=WORKSPACE/"output/research/ub4_r6/diagnostics/dual_sign_pair414_independent_audit_v1.json"
PROTOCOL_SHA="4ac9f5b0daab962fc99e85b856f099c25fdeb6c58cc3d8fb0659fd4082694423"
PLAN_SHA="b899fb8185efdfa0f8b2c02d16c9870a0a3efef5107807c0c59e4e0c64e8a28b"
BUNDLE_SHA="6f62325235877edaa8a2693e5c46b8d2060bc0ce39c0b6d4793525898494e4ea"
GRAPH_SHA="858fd6e0d978147a7dd945f5a0563ced69aa4196a1002f472d99867f60bb71af"
HELPER_SHA="95b8509cd2bed7778657b5ec6949839df46e7cc3850dc3e1c87ccb60018e2706"
VALIDATOR_SHA="0259cf01400628f9f23bffbb7c1465428d5bf7efda4dee6e84d12fff2a2393f5"
MAIN_SHA="0ecc7446ec02b7ef25ff930f3f58f7411fd05d970de69b69e0df9b312794fe08"
MANIFEST=WORKSPACE/"output/r6_departure_exit_next_v2/implementation_manifest_v1.json"
CBASE=WORKSPACE/"output/research/ub4_r6/development/finalC412_fixed16_v1"
CAUDIT=WORKSPACE/"output/research/ub4_r6/diagnostics/finalC412_fixed16_independent_audit_v1.json"
CAUDIT_SHA="45294f1ceab60dfab6247d119dfeae940b0e44e4bae22236ff4caec9bb93de9a"


def compact(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def source_identity(protocol):
    actual={k:s.sha(ROOT/k) for k in protocol["source_sha256"]}
    old=s.read(ROOT/"output/research/ub4_r5/paired_holdout/protocol.json")["source_sha256"]
    c=s.read(CBASE/"protocol.json")
    checks={"current_D414_bytes":len(actual)==414 and actual==protocol["source_sha256"],"current_D414_graph":compact(actual)==GRAPH_SHA,
        "original339_bytes":len(old)==339 and all(actual.get(k)==v for k,v in old.items()),
        "original339_protocol_bytes":s.sha(ROOT/"output/research/ub4_r5/paired_holdout/protocol.json")==s.OLD_SHA,
        "D_validator_main_helper_reviewed_identity":actual.get("validation_ub4_r6.py")==VALIDATOR_SHA and actual.get("main_ub4_9_r6.py")==MAIN_SHA
            and actual.get("legacy_body_axis_exit_r6.py")==HELPER_SHA,
        "Root_current_C412_preserved":len(c["source_sha256"])==412 and all(s.sha(WORKSPACE/k)==v for k,v in c["source_sha256"].items()),
        "Root_closed_C412_audit_preserved":s.sha(CAUDIT)==CAUDIT_SHA,
        "Root_C412_protocol_bundle_preserved":s.sha(CBASE/"protocol.json")=="a51b402a55085f7e13fa7ab413ab324a9e13cd3473ed0cfcd9aa4d9fc9497068"
            and s.sha(CBASE/"source_bundle.zip")=="38dfbcee693b74e5db16faca266f1425c8a84adcf7002327498ef506c127cb5f"}
    for tag,sub,run,pin in (("B","r6_departure_next","departure_three412_v1","a8f1fc74913e2d3b7267fd883a0f17bcee732804c5e8d9e15620ac1b3aa3a99e"),
        ("C","r6_departure_observation_next","departure_observation175_v1","8887111ea4dbb7641cc7bf56e015c3847e38649067f08e285e9d931f6c2fd838")):
        root=WORKSPACE/"output"/sub/"source"
        bp=root/"output/research/ub4_r6/development"/run/"protocol.json"
        p=s.read(bp)
        checks[f"preserved_{tag}412_source_and_protocol"] = s.sha(bp)==pin and all(s.sha(root/k)==v for k,v in p["source_sha256"].items())
    d1=WORKSPACE/"output/r6_departure_exit_next/source"
    d1base=d1/"output/research/ub4_r6/development/body_axis_pair414_v1"
    d1p=s.read(d1base/"protocol.json")
    d1audit=WORKSPACE/"output/research/ub4_r6/diagnostics/body_axis_pair414_independent_audit_v1.json"
    checks["D1_source414_and_failed_evidence_preserved"] = s.sha(d1base/"protocol.json")=="83eef551668dc76efd0ee08c369fc528527f865f701a00769efe769d5791c4ac" \
        and s.sha(d1base/"source_bundle.zip")=="2a1b4257993a29c53c2752aa5d1b2c9ca49a93438291035697d158c47017f7c2" \
        and len(d1p["source_sha256"])==414 and all(s.sha(d1/k)==v for k,v in d1p["source_sha256"].items()) \
        and s.sha(d1audit)=="11822b6ce54dab17254ceebc1262d5d7af883e753289bf958f28d50ed0f6d979"
    d1ledger=s.read(d1audit)
    checks["D1_closed_raws_and_native_results_preserved"] = all(s.sha(d1base/"cases"/(row["spec"]["label"]+suffix))==row["artifact_sha256"][key]
        for row in d1ledger["rows"] for key,suffix in (("raw",".json"),("native",".result.json")))
    return checks,s.digest(actual)


def origins():
    return {name:{"path":str(Path(module.__file__).resolve()),"expected_D_source":Path(module.__file__).resolve()==ROOT/(name+".py")}
        for name in ("validation_ub4_r6","validation_ub4_r5","validation_ub4_r4","main_ub4_9_r6","legacy_body_axis_exit_r6","postplacement_rgb_epoch_r6","departure_readiness_r6","nav","sim","control")
        if (module:=sys.modules.get(name)) is not None}


def body_evidence(raw,helper):
    section=raw.get("ub4_r6_legacy_empty_exit")
    if not isinstance(section,dict):return {"reported":False,"unknown_not_imputed_zero":True}
    query_checks=[]
    for query in section.get("planning_queries",[]):
        accepted=query.get("accepted_by_original_full_route_gate") is True
        query_checks.append({"query_serial":query.get("query_serial"),"time_s":query.get("time_s"),"start_xy_m":query.get("start_xy_m"),
            "goal_xy_m":query.get("goal_xy_m"),"start_physical_proxy_m":query.get("start_physical_proxy_m"),"work":query.get("work"),
            "accepted_by_original_full_route_gate":accepted,"original_full_route_result":query.get("original_full_route_result"),
            "independent_geometry_certificate_recomputed":None if not accepted else helper._reported_certificate_valid(query.get("selected_geometry_certificate"),query.get("query_snapshot"))})
    executions=[]
    for event in section.get("executions",[]):
        e={k:v for k,v in event.items() if k not in ("certificate","query_snapshot")}
        cert,snapshot=event.get("certificate"),event.get("query_snapshot")
        e["independent_geometry_contract_certificate_recomputed"]=helper._reported_certificate_valid(cert,snapshot,event.get("speed_contract"))
        e["query_id"]=None if not isinstance(snapshot,dict) else snapshot.get("query_id")
        e["query_target_color"]=None if not isinstance(snapshot,dict) else snapshot.get("target_color")
        e["query_trial_seq"]=None if not isinstance(snapshot,dict) else snapshot.get("trial_seq")
        e["native_dispatch_prediction"]=None if not isinstance(cert,dict) else cert.get("native_dispatch_prediction")
        e["original_refined40mm_bridge_valid"]=None if not isinstance(cert,dict) else cert.get("original_refined40mm_bridge_certificate",{}).get("valid")
        e["refined40mm_false_is_not_reclassified_as_pass"]=True
        e["source_path_sha256"]=None if not isinstance(cert,dict) else cert.get("source_path_sha256")
        executions.append(e)
    return {"reported":True,"original_helper_checks_recomputed":helper.legacy_exit_report_checks(raw),"planning_query_scope":section.get("planning_query_scope"),
        "reported_queries":query_checks,"executions":executions,"recorded_native_executions":len(executions),
        "unknown_total_work_not_assumed_zero":True,"actual_signed_translation_commands_are_not_measured_velocity_guarantees":True,
        "new_scene_request_not_assumed_one_RGB_render":True,"no_automatic_old_tail_permission":True}


def write(checks,rows,complete,final=None):
    data={"role":"independent_D2_414_closed_pair_evidence_not_promotion","updated_at_UTC":datetime.now(timezone.utc).isoformat(),
        "source_root":str(ROOT),"protocol_sha256":PROTOCOL_SHA,"plan_sha256":PLAN_SHA,"source_bundle_sha256":BUNDLE_SHA,"compact_source_graph_sha256":GRAPH_SHA,
        "source_count":414,"protected_original_source_count":339,"audit_source_sha256":s.sha(__file__),"initial_checks":checks,"final_checks":final,
        "complete":complete,"completed_case_count":len(rows),"registered_case_count":2,
        "audit_integrity_passed":all(checks.values()) and all(r["evidence_integrity_passed"] is True for r in rows) and (not complete or all((final or {}).values())),
        "all_pair_cases_originally_qualified":None if not complete else len(rows)==2 and all(r["original_native_qualified"] is True for r in rows),
        "rows":rows,"originals_modified":False,"Env_model_FK_physics_render_or_worker_started":0,
        "new_test_external_reproduction_or_promotion_claimed":False,"unknown_values_imputed_zero":False}
    s.save(OUT,data);return data


def main():
    if OUT.exists():raise ValueError("Preserve the existing independent audit")
    protocol,plan=s.read(BASE/"protocol.json"),s.read(BASE/"plan.json")
    s.ROOT,s.BASE,s.PROTOCOL_SHA,s.PLAN_SHA=ROOT,BASE,PROTOCOL_SHA,PLAN_SHA
    s.OLD=ROOT/"output/research/ub4_r5/paired_holdout/protocol.json";s.source_identity=source_identity
    s.METRICS=s.METRICS+("max_payload_relative_translation_drift_m","max_payload_relative_rotation_drift_deg")
    checks={"protocol_bytes":s.sha(BASE/"protocol.json")==PROTOCOL_SHA==(BASE/"protocol.sha256").read_text(encoding="ascii").strip(),
        "plan_bytes":s.sha(BASE/"plan.json")==PLAN_SHA,"bundle_bytes":s.sha(BASE/"source_bundle.zip")==BUNDLE_SHA==protocol["source_bundle_sha256"],
        "same_registered_pair_full_target_order":protocol["cases"]==plan["cases"] and [x["seed"] for x in plan["cases"]]==[1614255207,1759251300]
            and [x["mode"] for x in plan["cases"]]==["truth_assisted","rgb_physical"] and all(x["implementation"]=="r3" and x["single"] is False for x in plan["cases"]),
        "observed_development_original_budget":plan["role"]==protocol["dataset_role"]=="observed_development_regression_not_new_test"
            and plan["reference_protocol_sha256"]==PROTOCOL_SHA and plan["wall_budget_s_per_case"]==plan["native_timeout_s_per_case"]==1800.,
        "author_manifest_source_matches_exact_protocol":s.read(MANIFEST)["source_sha256"]==protocol["source_sha256"],
        "reviewed_D2_manifest_bytes":s.sha(MANIFEST)=="f529b946b9a6e91a9d037ee003ddfdda494305bc68b3b888eef38c5a9d7cbcf7"}
    manifest_sha=s.sha(MANIFEST)
    with zipfile.ZipFile(BASE/"source_bundle.zip") as archive:
        names=archive.namelist();checks["exact414_archive_members_and_bytes"]=len(names)==len(set(names))==414 and set(names)==set(protocol["source_sha256"]) and all(
            hashlib.sha256(archive.read(k)).hexdigest()==v for k,v in protocol["source_sha256"].items())
    checks.update(source_identity(protocol)[0])
    if not all(checks.values()):raise ValueError("Initial identity failure: "+repr(checks))
    sys.path=[str(ROOT)]+[p for p in sys.path if p and Path(p).resolve()!=WORKSPACE]
    v=importlib.import_module("validation_ub4_r6");v.configure_private_helpers(plan["role"])
    checks.update({"actual_D_validator_origin":Path(v.__file__).resolve()==ROOT/"validation_ub4_r6.py" and v.ROOT==ROOT,
        "D_full_source_snapshot":v.source_snapshot()==protocol["source_sha256"],"D_guard_snapshot":v.supervisor_source_hashes()==plan["guard_source_sha256"]})
    if not all(checks.values()):raise ValueError("D import/source identity failure")
    parent=s.read(CAUDIT);rows=[];seals=[];write(checks,rows,False)
    while True:
        try:progress=s.read(BASE/"progress.json")
        except (OSError,ValueError):time.sleep(30.);continue
        if progress.get("plan_sha256")!=PLAN_SHA:raise ValueError("Progress plan changed")
        closed=progress.get("rows",[])
        if len(closed)<len(rows) or [s.digest(x) for x in closed[:len(rows)]]!=seals:raise ValueError("Previously closed evidence changed")
        for index in range(len(rows),len(closed)):
            row=s.audit_row(index,closed[index],protocol,plan,v)
            row["D414_source_digest"]=row.pop("source406_digest")
            row["evidence_binding_checks"]={k.replace("406","D414"):value for k,value in row["evidence_binding_checks"].items()}
            raw=s.read(BASE/"cases"/(row["spec"]["label"]+".json")) if row["raw_report_present"] else None
            if raw is not None:
                helper=importlib.import_module("legacy_body_axis_exit_r6")
                row["body_axis_execution_evidence"]=body_evidence(raw,helper)
                row["departure_readiness"]=raw.get("ub4_r6_departure_readiness")
                row["original_probes"]=raw.get("ub4_r6_original_probes")
                row["actual_reported_strict_composition_flag"]=raw.get("ub4_r6_component_configuration",{}).get("failed_probe_stricter_precision_inputs_active")
                body=row["body_axis_execution_evidence"]
                row["evidence_binding_checks"]["D_reported_execution_certificates_recomputed"]=all(e["independent_geometry_contract_certificate_recomputed"] is True for e in body.get("executions",[]))
                if row["spec"]["mode"]=="rgb_physical":
                    row["RGB_projection_epochs"]=c_helpers.projection_evidence(raw,importlib.import_module("postplacement_rgb_epoch_r6"))
                    row["evidence_binding_checks"]["actual_RGB_producer_certificates_recompute"]=all(e["checks"]["pure_original_producer_recomputed_identically"] for e in row["RGB_projection_epochs"] if isinstance(e.get("checks"),dict))
            row["runtime_origins"]=origins()
            row["evidence_binding_checks"]["runtime_modules_all_D"]=all(x["expected_D_source"] for x in row["runtime_origins"].values())
            row["evidence_integrity_passed"]=row["evidence_integrity_passed"] is True and all(row["evidence_binding_checks"].values())
            old=next(x for x in parent["rows"] if x["spec"]["seed"]==row["spec"]["seed"])
            row["preserved_Root_C412_comparison"]={"original_qualified":old["original_native_qualified"],"original_metrics":old["original_metrics"],"trials":old["trials"],"raw_sha256":old["artifact_sha256"]["raw"],"old_failure_not_reclassified":True}
            row["evidence_binding_checks"]["preserved_Root_C412_raw_bytes"]=s.sha(CBASE/"cases"/(old["spec"]["label"]+".json"))==old["artifact_sha256"]["raw"]
            row["evidence_integrity_passed"]=row["evidence_integrity_passed"] and row["evidence_binding_checks"]["preserved_Root_C412_raw_bytes"]
            rows.append(row);seals.append(s.digest(closed[index]));write(checks,rows,False)
            print(json.dumps({"closed_case":index+1,"label":row["spec"]["label"],"integrity":row["evidence_integrity_passed"],"qualified":row["original_native_qualified"],"metrics":row["original_metrics"],
                "failed_checks":row["failed_report_checks"],"body_executions":None if raw is None else row["body_axis_execution_evidence"].get("executions")},ensure_ascii=False),flush=True)
        if progress.get("complete") is True and (BASE/"summary.json").is_file():
            summary=s.read(BASE/"summary.json");recomputed=v.aggregate(protocol,summary["rows"],{"passed":all(checks.values())},summary["keep_awake"])
            final={"complete_pair_exact_order":len(rows)==2 and [x["spec"] for x in closed]==plan["cases"],
                "summary_and_original_aggregate_recomputed":summary["complete"] is True and summary["rows"]==closed and summary["plan_sha256"]==PLAN_SHA and all(summary.get(k)==value for k,value in recomputed.items()),
                "D414_original339_RootC412_B_C_final_bytes":all(source_identity(protocol)[0].values()),
                "protocol_plan_archive_manifest_final_bytes":s.sha(BASE/"protocol.json")==PROTOCOL_SHA and s.sha(BASE/"plan.json")==PLAN_SHA and s.sha(BASE/"source_bundle.zip")==BUNDLE_SHA and s.sha(MANIFEST)==manifest_sha,
                "runtime_origins_remain_D":all(x["expected_D_source"] for x in origins().values())}
            audit=write(checks,rows,True,final)
            print(json.dumps({"complete":True,"integrity":audit["audit_integrity_passed"],"all_pair_qualified":audit["all_pair_cases_originally_qualified"],"audit_sha256":s.sha(OUT)},ensure_ascii=False),flush=True)
            return 0 if audit["audit_integrity_passed"] else 1
        time.sleep(30.)


if __name__=="__main__":raise SystemExit(main())

