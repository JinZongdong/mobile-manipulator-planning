"""Read-only closed-row observer for the adopted D4-414 fixed sixteen.

No runtime mutation, Env, FK, worker launch or physics. Historical current
Root410 source bytes are deliberately not compared after authorized adoption;
its archived bytes, protocol and closed evidence remain separately pinned.
"""
from __future__ import annotations
from collections import Counter
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import zipfile

import audit_final406_fixed16_r6 as s
import audit_departure_observation175_C_r6 as c_helpers
from audit_continuous_strict_three414_r6 import typed_evidence

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"output/research/ub4_r6/development/finalD4_414_fixed16_v1"
OUT=ROOT/"output/research/ub4_r6/diagnostics/finalD4_414_fixed16_independent_audit_v1.json"
PROTOCOL_SHA=None
PLAN_SHA=None
BUNDLE_SHA=None
GRAPH_SHA="5eb4a264a0b7da83a89e4772271126288d111e782a914a2542bdb535548c84c3"
MAIN_SHA="cad21564e42ab36a0c5f9273e75c0576b4306bd2248e9df168f88ca5a5cfde27"
VALIDATOR_SHA="0259cf01400628f9f23bffbb7c1465428d5bf7efda4dee6e84d12fff2a2393f5"
OLD410=ROOT/"output/research/ub4_r6/development/final410_fixed16_v1"
OLD410_AUDIT=ROOT/"output/research/ub4_r6/diagnostics/final410_fixed16_independent_audit_v1.json"
REQUIREMENTS=ROOT/"output/research/ub4_r6/development_acceptance_requirements_v2.json"
REQUIREMENTS_SHA="d70fadd6d488c60d04c9b5a798915487ad321e0e0aa482a707d9ce031929dbc3"
ADOPTION=None
ADOPTION_SHA=None
BROOT=ROOT/"output/r6_departure_next/source"
CROOT=ROOT/"output/r6_departure_observation_next/source"
D1ROOT=ROOT/"output/r6_departure_exit_next/source"
D2ROOT=ROOT/"output/r6_departure_exit_next_v2/source"
OLD_CBASE=ROOT/"output/research/ub4_r6/development/finalC412_fixed16_v1"
OLD_CA=ROOT/"output/research/ub4_r6/diagnostics/finalC412_fixed16_independent_audit_v1.json"
ARTIFACTS={"raw":("cases",".json"),"native":("cases",".result.json"),"log":("cases",".log"),"started":("cases",".started.json"),"handshake":("cases",".handshake.json"),"outer":("outer",".outer.result.json"),"request":("outer",".request.json"),"wrapper_handshake":("outer",".wrapper.handshake.json"),"completion":("outer",".wrapper.complete.json"),"wrapper_log":("outer",".wrapper.log")}



def compact(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def source_identity(protocol):
    actual={k:s.sha(ROOT/k) for k in protocol["source_sha256"]}
    old=s.read(ROOT/"output/research/ub4_r5/paired_holdout/protocol.json")["source_sha256"]
    return {"current_adopted_D4_414_bytes":len(actual)==414 and actual==protocol["source_sha256"],
        "current_adopted_D4_414_graph":compact(actual)==GRAPH_SHA,
        "current_original339_bytes":len(old)==339 and all(actual.get(k)==v for k,v in old.items()),
        "original339_protocol_bytes":s.sha(ROOT/"output/research/ub4_r5/paired_holdout/protocol.json")==s.OLD_SHA,
        "actual_adopted_main_validator_departure_projection":actual.get("main_ub4_9_r6.py")==MAIN_SHA
            and actual.get("validation_ub4_r6.py")==VALIDATOR_SHA
            and actual.get("departure_readiness_r6.py")=="1c7c87ed80de26b0355d6a707b3d1b0ff13a320c882bdc122d4d71f020a4dde8"
            and actual.get("postplacement_rgb_epoch_r6.py")=="77e3996f106d9214bd459ec4bbd2dd5f74320259f177f9e23c79ddc4c75ca1ef"
            and actual.get("legacy_body_axis_exit_r6.py")=="f1b9acab65572e9c9d9411b5ac88379ff17d155b2aa6d7f7785c2ee065e32296"},s.digest(actual)


def original_preserved_identity():
    old=s.read(OLD410/"protocol.json")
    ledger=s.read(OLD410_AUDIT)
    result={"historical410_protocol":s.sha(OLD410/"protocol.json")=="791a24c7e9d0bc52a7105560422bbd9f0d07d7c303124fa15a7b75a8bfca3d3c",
        "historical410_bundle":s.sha(OLD410/"source_bundle.zip")=="4a6b32e1616ea8c40959d08121e9e429dc7956d30bc2e48c3f70fe9466cbe811",
        "historical410_independent_ledger":s.sha(OLD410_AUDIT)=="355606b7f48565adf3f59e50a51de5f7f0c6afd844248adc4cdc54b105332c3b"}
    with zipfile.ZipFile(OLD410/"source_bundle.zip") as archive:
        result["historical410_exact_archived_source_bytes"] = set(archive.namelist())==set(old["source_sha256"]) and all(
            hashlib.sha256(archive.read(k)).hexdigest()==v for k,v in old["source_sha256"].items())
    suffixes={"raw":("cases",".json"),"native":("cases",".result.json"),"log":("cases",".log"),"started":("cases",".started.json"),
        "handshake":("cases",".handshake.json"),"outer":("outer",".outer.result.json"),"request":("outer",".request.json"),
        "wrapper_handshake":("outer",".wrapper.handshake.json"),"completion":("outer",".wrapper.complete.json"),"wrapper_log":("outer",".wrapper.log")}
    result["historical410_all_sealed_artifact_bytes"] = len(ledger["rows"])==16 and all(
        s.sha(OLD410/folder/(row["spec"]["label"]+suffix))==row["artifact_sha256"][key]
        for row in ledger["rows"] for key,(folder,suffix) in suffixes.items())
    for name,root,sub,protocol_sha,bundle_sha in (
        ("B",BROOT,"departure_three412_v1","a8f1fc74913e2d3b7267fd883a0f17bcee732804c5e8d9e15620ac1b3aa3a99e","7f88ee9d149bf694f3834b2b43d8b780185acd929c01fd87a39bc252d497a72c"),
        ("C",CROOT,"departure_observation175_v1","8887111ea4dbb7641cc7bf56e015c3847e38649067f08e285e9d931f6c2fd838","3c04c96a2c7d91119c6e6f793aee9c19708f7c9e89974cf8cc8abebd38b886fa")):
        base=root/"output/research/ub4_r6/development"/sub
        p=s.read(base/"protocol.json")
        result[f"preserved_{name}_protocol_bundle_and_current412"] = s.sha(base/"protocol.json")==protocol_sha and s.sha(base/"source_bundle.zip")==bundle_sha \
            and len(p["source_sha256"])==412 and all(s.sha(root/k)==v for k,v in p["source_sha256"].items())
    for name,root,sub,ppin,zpin,ledger_name,ledger_pin in (
        ("D1",D1ROOT,"body_axis_pair414_v1","83eef551668dc76efd0ee08c369fc528527f865f701a00769efe769d5791c4ac","2a1b4257993a29c53c2752aa5d1b2c9ca49a93438291035697d158c47017f7c2","body_axis_pair414_independent_audit_v1.json","11822b6ce54dab17254ceebc1262d5d7af883e753289bf958f28d50ed0f6d979"),
        ("D2",D2ROOT,"dual_sign_pair414_v1","4ac9f5b0daab962fc99e85b856f099c25fdeb6c58cc3d8fb0659fd4082694423","6f62325235877edaa8a2693e5c46b8d2060bc0ce39c0b6d4793525898494e4ea","dual_sign_pair414_independent_audit_v1.json","25d9e22ade0a74a8b5e5ba00813d5ba257abdabf88565fa05376555d1bebbe87")):
        base=root/"output/research/ub4_r6/development"/sub;p=s.read(base/"protocol.json")
        la=ROOT/"output/research/ub4_r6/diagnostics"/ledger_name
        result[f"preserved_{name}_source_archive_and_pilot_ledger"] = s.sha(base/"protocol.json")==ppin and s.sha(base/"source_bundle.zip")==zpin \
            and len(p["source_sha256"])==414 and all(s.sha(root/k)==v for k,v in p["source_sha256"].items()) and s.sha(la)==ledger_pin
        result[f"preserved_{name}_closed_raw_native_results"] = all(s.sha(base/"cases"/(row["spec"]["label"]+suffix))==row["artifact_sha256"][key]
            for row in s.read(la)["rows"] for key,suffix in (("raw",".json"),("native",".result.json")))
    result["historical_C412_protocol_source_archive_and_ledger"] = s.sha(OLD_CBASE/"protocol.json")=="a51b402a55085f7e13fa7ab413ab324a9e13cd3473ed0cfcd9aa4d9fc9497068" \
        and s.sha(OLD_CBASE/"source_bundle.zip")=="38dfbcee693b74e5db16faca266f1425c8a84adcf7002327498ef506c127cb5f" \
        and s.sha(OLD_CA)=="45294f1ceab60dfab6247d119dfeae940b0e44e4bae22236ff4caec9bb93de9a"
    result["historical_C412_all_closed_artifact_bytes"] = all(s.sha(OLD_CBASE/folder/(row["spec"]["label"]+suffix))==row["artifact_sha256"][key]
        for row in s.read(OLD_CA)["rows"] for key,(folder,suffix) in suffixes.items())
    return result


def archived_map_identity(manifest_path, expected_manifest_sha, expected_archive_sha):
    m=s.read(manifest_path); archive=ROOT/m["archive"]
    good=s.sha(manifest_path)==expected_manifest_sha and s.sha(archive)==m["archive_sha256"]==expected_archive_sha
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        good=good and len(names)==len(set(names))==m["member_count"] and all(hashlib.sha256(z.read(k)).hexdigest()==v["sha256"] and len(z.read(k))==v["bytes"] for k,v in m["original_member_map"].items())
    return good


def preserved_identity():
    result=original_preserved_identity()
    oldbase=ROOT/"output/research/ub4_r6/development/finalD2_414_fixed16_v1"
    ledgerpath=ROOT/"output/research/ub4_r6/diagnostics/finalD2_414_fixed16_independent_audit_v1.json"
    oldp=s.read(oldbase/"protocol.json"); ledger=s.read(ledgerpath)
    result["historical_Root_D2_protocol_ZIP_and_failed_ledgers"]=s.sha(oldbase/"protocol.json")=="97e37582a52b867336705af034451a73b9f343bd196e6142431450d56c05f7c3" and s.sha(oldbase/"source_bundle.zip")=="9480333b75386e035d0b801cd048e5d18df8d942f6323b6c3d8c327c292358f6" and s.sha(ledgerpath)=="bb4ac7d2f340d2f22c3b08a9860bc0af5889a836c883cbd7b5995afc180c93c4" and s.sha(ROOT/"output/research/ub4_r6/diagnostics/finalD2_414_fixed16_final_readback_v1.json")=="3bff5c3219e019aa1a577a44c65100b85b71781b9f602c95a2dccf50aa56aff9" and ledger["full16_original_qualification_observed"] is False
    with zipfile.ZipFile(oldbase/"source_bundle.zip") as z:
        result["historical_Root_D2_exact414_archived_source_not_current_ROOT"]=len(z.namelist())==len(set(z.namelist()))==414 and set(z.namelist())==set(oldp["source_sha256"]) and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in oldp["source_sha256"].items())
    result["historical_Root_D2_all160_original_artifacts"]=len(ledger["rows"])==16 and all(s.sha(oldbase/folder/(row["spec"]["label"]+suffix))==row["artifact_sha256"][key] for row in ledger["rows"] for key,(folder,suffix) in ARTIFACTS.items())
    result["historical_Root_D2_metadata_archive918"]=archived_map_identity(ROOT/"output/research/ub4_r6/development/closedD2_414_failure_support_history_v1/archive_manifest.json","823a458b53c0b47c7f0885531ea62e5ec33a08971ef2ad6d443713553fa49fbc","918f658aa400395e1758028e3a4fce35d51231d6e9c46bf5a3be99a047379642")
    for tag,sub,run,ppin,zpin,lname,lpin,expected in (
        ("D3","r6_strict_exit_next","typed_strict_three414_v1","861a5c205a6464246b4afd5827f7ba697cc55ce5269db7b96624a89b6f85dd4f","1f5deb093b3b616f964d5b2eadbdb1ac895b923ced2c1df1098fb752a9b6d9c2","typed_strict_three414_independent_audit_v1.json","bb77dcfc1b4554047c46fbe80da7cdd72e509fdcb0425e4d6ad22a9487dce61b",False),
        ("D4","r6_continuous_exit_next","continuous_strict_three414_v1","934ec6e3f666b47bbe652513846a606b41dda168613c7e5f115ddf1aa10f2eca","16798d8fd0cb45322325194fa1a2c7eaa45c9a470b2ac3e505191333ea9a99ca","continuous_strict_three414_independent_audit_v1.json","f632bc1f2b1ad9493cef518b1bc40858378711a02a973f75fac7e6f48f06b70e",True)):
        root=ROOT/"output"/sub/"source";base=root/"output/research/ub4_r6/development"/run
        p=s.read(base/"protocol.json"); la=ROOT/"output/research/ub4_r6/diagnostics"/lname; l=s.read(la)
        result[f"isolated_{tag}_source_pilot_and_original_verdict"]=s.sha(base/"protocol.json")==ppin and s.sha(base/"source_bundle.zip")==zpin and len(p["source_sha256"])==414 and all(s.sha(root/k)==v for k,v in p["source_sha256"].items()) and s.sha(la)==lpin and l["all_three_native_qualified"] is True and l["all_expected_typed_branches_observed"] is expected
        result[f"isolated_{tag}_all30_original_artifacts"]=len(l["rows"])==3 and all(s.sha(base/folder/(row["spec"]["label"]+suffix))==row["artifact_sha256"][key] for row in l["rows"] for key,(folder,suffix) in ARTIFACTS.items())
    result["D3_failed_typed_contract_archive2710"]=archived_map_identity(ROOT/"output/research/ub4_r6/development/isolated_D3_414_typed_checkpoint_history_v1/archive_manifest.json","cef2b55f8d8682306d97ad4e3d534df5e633b1407452babcfc326d6026e78354","2710c5a6dc96f7a930530f1b2f165647746b64d37aede2fb0727229457707291")
    result["reviewed_D4_manifest_bytes"]=s.sha(ROOT/"output/r6_continuous_exit_next/implementation_manifest_v1.json")=="07876d4e0b811b6c165ecafa996c421e0f6b6a2ce12efcd29a819b3198ad98d0"
    return result


def origins():
    names=("validation_ub4_r6","validation_ub4_r5","validation_ub4_r4","main_ub4_9_r6","nav","sim","control","mechanics_v6","departure_readiness_r6","postplacement_rgb_epoch_r6","legacy_body_axis_exit_r6")
    return {name:{"path":str(Path(sys.modules[name].__file__).resolve()),"correct_ROOT_origin":Path(sys.modules[name].__file__).resolve()==ROOT/(name+".py")}
        for name in names if name in sys.modules}


def write(protocol,checks,rows,complete,final=None):
    repeat=[r for r in rows if r["spec"]["seed"]==102679]
    repeat_complete=len(repeat)==3
    choose=[x for r in rows for x in r["single_task_choose_wall_s"]]
    unique={r["spec"]["seed"] for r in rows}
    rgb=[r for r in rows if r["spec"]["mode"]=="rgb_physical"]
    median=lambda xs:None if not xs else (sorted(xs)[(len(xs)-1)//2]+sorted(xs)[len(xs)//2])/2
    result={"role":"independent_ROOT_adopted_D4_414_sealed_fixed16_audit_not_holdout_or_promotion","updated_at_UTC":datetime.now(timezone.utc).isoformat(),
        "protocol_sha256":PROTOCOL_SHA,"plan_sha256":PLAN_SHA,"bundle_sha256":BUNDLE_SHA,"source_count":414,"compact_source_graph_sha256":GRAPH_SHA,
        "audit_source_sha256":s.sha(__file__),"initial_checks":checks,"final_checks":final,"complete":complete,"completed_case_count":len(rows),
        "registered_case_count":16,"distinct_completed_layout_count":len(unique),"registered_distinct_layout_count":14,
        "audit_evidence_integrity_passed":all(checks.values()) and all(r["evidence_integrity_passed"] is True for r in rows) and (not complete or all((final or {}).values())),
        "all_closed_cases_originally_qualified":all(r["original_native_qualified"] is True for r in rows),
        "full16_original_qualification_observed":None if not complete else len(rows)==16 and all(r["original_native_qualified"] is True for r in rows),
        "counts":{"qualified_cases":sum(r["original_native_qualified"] is True for r in rows),
            "known_successful_objects":sum(r["original_metrics"]["successes"] for r in rows if r["original_metrics"] is not None),
            "unknown_summary_cases":sum(r["original_metrics"] is None for r in rows),
            "RGB_cases_completed":len(rgb),"RGB_cases_qualified":sum(r["original_native_qualified"] is True for r in rgb)},
        "102679_independent_hash_and_delay_repeats":{"completed_count":len(repeat),"all_three_qualified":None if not repeat_complete else all(r["original_native_qualified"] is True for r in repeat),
            "exact_semantic_equal":None if not repeat_complete else len({r["semantic_sha256_recomputed"] for r in repeat})==1 and repeat[0]["semantic_sha256_recomputed"] is not None,
            "exact_common_equal":None if not repeat_complete else len({r["decision_physics_sha256_recomputed"] for r in repeat})==1 and repeat[0]["decision_physics_sha256_recomputed"] is not None,
            "labels":[r["spec"]["label"] for r in repeat],"semantic_sha256":[r["semantic_sha256_recomputed"] for r in repeat],"common_sha256":[r["decision_physics_sha256_recomputed"] for r in repeat]},
        "recorded_planning_timing":{"choose_call_count":len(choose),"maximum_single_choose_s":max(choose) if choose else None,"median_single_choose_s":median(choose),
            "calls_over200s":sum(x>200. for x in choose),"maximum_task_cumulative_planning_s":max((r["original_metrics"]["task_planning_wall_time_s"] for r in rows if r["original_metrics"] is not None),default=None),
            "unreported_full_revalidation_time_s":None},
        "expected_typed_branches_by_observed_layout":{str(seed):next((r.get("expected_typed_branch_observed") for r in rows if r["spec"]["seed"]==seed),None) for seed in (1734953015,1614255207,1759251300)},
        "all_expected_typed_branches_observed":None if not all(any(r["spec"]["seed"]==seed for r in rows) for seed in (1734953015,1614255207,1759251300)) else all(next(r.get("expected_typed_branch_observed") for r in rows if r["spec"]["seed"]==seed) is True for seed in (1734953015,1614255207,1759251300)),
        "historical_current_ROOT_D2_bytes_checked_after_adoption":False,
        "strict_outer_walls_s":[r["strict_outer_wall_s"] for r in rows],"rows":rows,
        "historical_current_ROOT410_bytes_checked_after_adoption":False,"historical_archive_and_data_checked":True,
        "unknown_measurements_imputed_zero":False,"Env_physics_render_or_worker_started":0,"originals_modified":False,
        "new_holdout_external_reproduction_or_promotion_claimed":False}
    result["full16_candidate_acceptance_observed"]=None if not complete else result["full16_original_qualification_observed"] is True and result["all_expected_typed_branches_observed"] is True and result["102679_independent_hash_and_delay_repeats"]["exact_semantic_equal"] is True and result["102679_independent_hash_and_delay_repeats"]["exact_common_equal"] is True and result["audit_evidence_integrity_passed"] is True
    s.save(OUT,result)
    return result


def main():
    global PROTOCOL_SHA,PLAN_SHA,BUNDLE_SHA,ADOPTION,ADOPTION_SHA
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-sha256",required=True)
    parser.add_argument("--protocol-sha256",required=True)
    parser.add_argument("--bundle-sha256",required=True)
    parser.add_argument("--adoption-manifest",type=Path,required=True)
    parser.add_argument("--adoption-sha256",required=True)
    args=parser.parse_args()
    for value in (args.plan_sha256,args.protocol_sha256,args.bundle_sha256,args.adoption_sha256):
        if len(value)!=64 or any(c not in "0123456789abcdef" for c in value):raise ValueError("Explicit Root-supplied lowercase SHA256 required")
    PLAN_SHA,PROTOCOL_SHA,BUNDLE_SHA=args.plan_sha256,args.protocol_sha256,args.bundle_sha256
    ADOPTION=args.adoption_manifest.resolve(strict=True);ADOPTION_SHA=args.adoption_sha256
    if not ADOPTION.is_relative_to(ROOT):raise ValueError("Adoption metadata must be inside actual ROOT")
    if s.sha(BASE/"plan.json")!=PLAN_SHA or s.sha(BASE/"protocol.json")!=PROTOCOL_SHA or s.sha(BASE/"source_bundle.zip")!=BUNDLE_SHA or s.sha(ADOPTION)!=ADOPTION_SHA:raise ValueError("Registered metadata differs from supplied external pins")
    if OUT.exists():raise ValueError("Existing independent ledger must be preserved")
    protocol,plan=s.read(BASE/"protocol.json"),s.read(BASE/"plan.json")
    if plan["reference_protocol_sha256"]!=PROTOCOL_SHA or protocol["source_bundle_sha256"]!=BUNDLE_SHA:raise ValueError("Registered protocol/bundle reference mismatch")
    s.ROOT,s.BASE,s.PROTOCOL_SHA,s.PLAN_SHA=ROOT,BASE,PROTOCOL_SHA,PLAN_SHA
    s.source_identity=source_identity
    s.METRICS=s.METRICS+("max_payload_relative_translation_drift_m","max_payload_relative_rotation_drift_deg")
    requirements_binding=s.read(BASE/"requirements_binding.json")
    metadata_pins={"requirements_binding":s.sha(BASE/"requirements_binding.json"),"adoption_manifest":s.sha(ADOPTION)}
    checks={"protocol_bytes":s.sha(BASE/"protocol.json")==PROTOCOL_SHA==(BASE/"protocol.sha256").read_text(encoding="ascii").strip(),
        "plan_bytes":s.sha(BASE/"plan.json")==PLAN_SHA,"bundle_bytes":s.sha(BASE/"source_bundle.zip")==BUNDLE_SHA==protocol["source_bundle_sha256"],
        "same_original410_all16_specs_order":protocol["cases"]==plan["cases"]==s.read(OLD410/"protocol.json")["cases"] and len(plan["cases"])==16 and len({x["seed"] for x in plan["cases"]})==14,
        "observed_development_original1800_budget":protocol["dataset_role"]==plan["role"]=="observed_development_regression_not_new_test"
            and plan["wall_budget_s_per_case"]==plan["native_timeout_s_per_case"]==1800. and plan["reference_protocol_sha256"]==PROTOCOL_SHA,
        "requirements_bytes_and_plan_binding":s.sha(REQUIREMENTS)==REQUIREMENTS_SHA==requirements_binding["requirements_sha256"]
            and requirements_binding["execution_plan_sha256"]==PLAN_SHA and requirements_binding["source_graph_sha256"]==GRAPH_SHA
            and requirements_binding["same_sixteen_specs_and_order"] is True and requirements_binding["case_count"]==16
            and requirements_binding["distinct_observed_layout_count"]==14 and requirements_binding["targets_per_case"]==3,
        "same_source_as_independently_qualified_D4_three_pilot":protocol["source_sha256"]==s.read(ROOT/"output/r6_continuous_exit_next/source/output/research/ub4_r6/development/continuous_strict_three414_v1/protocol.json")["source_sha256"],
        "reviewed_adoption_manifest_bytes":s.sha(ADOPTION)==ADOPTION_SHA}
    with zipfile.ZipFile(BASE/"source_bundle.zip") as archive:
        names=archive.namelist()
        checks["exact414_source_archive_members_and_bytes"]=len(names)==len(set(names))==414 and set(names)==set(protocol["source_sha256"]) and all(
            hashlib.sha256(archive.read(k)).hexdigest()==v for k,v in protocol["source_sha256"].items())
    checks.update(source_identity(protocol)[0]);checks.update(preserved_identity())
    if not all(checks.values()):raise ValueError("Independent initial identity failure:"+repr(checks))
    v=importlib.import_module("validation_ub4_r6")
    v.configure_private_helpers(plan["role"])
    checks.update({"actual_ROOT_validator_origin":Path(v.__file__).resolve()==ROOT/"validation_ub4_r6.py" and v.ROOT==ROOT,
        "actual_ROOT_source_closure":v.source_snapshot()==protocol["source_sha256"],"actual_ROOT_guard_closure":v.supervisor_source_hashes()==plan["guard_source_sha256"]})
    if not all(checks.values()):raise ValueError("Independent ROOT import isolation failure")
    rows=[];seals=[]
    write(protocol,checks,rows,False)
    while True:
        try:progress=s.read(BASE/"progress.json")
        except (OSError,ValueError):time.sleep(30.);continue
        if progress.get("plan_sha256")!=PLAN_SHA:raise ValueError("Live progress plan bytes identity failed")
        sealed=progress.get("rows",[])
        if len(sealed)<len(rows) or [s.digest(r) for r in sealed[:len(rows)]]!=seals:raise ValueError("Previously closed rows changed")
        for index in range(len(rows),len(sealed)):
            if index>=len(plan["cases"]) or sealed[index]["spec"]!=plan["cases"][index]:raise ValueError("Closed row is not its registered slot")
            row=s.audit_row(index,sealed[index],protocol,plan,v)
            row["ROOT_D4_414_source_digest"]=row.pop("source406_digest")
            row["evidence_binding_checks"]={k.replace("406","ROOT_D4_414"):value for k,value in row["evidence_binding_checks"].items()}
            raw=s.read(BASE/"cases"/(row["spec"]["label"]+".json")) if row["raw_report_present"] else None
            row["runtime_module_origins"]=origins()
            row["evidence_binding_checks"]["runtime_origins_all_actual_ROOT"]=all(x["correct_ROOT_origin"] for x in row["runtime_module_origins"].values())
            row["expected_typed_branch_observed"]=None
            if raw is not None:
                legacy=importlib.import_module("legacy_body_axis_exit_r6")
                body,typed=typed_evidence(raw,legacy)
                row["actual_D4_body_axis_execution_evidence"]=body
                row["typed_checkpoint_evidence"]=typed
                expected=legacy.STRICT20 if row["spec"]["seed"]==1734953015 else legacy.ORIGINAL67
                row["expected_typed_branch_observed"]=(any(e["checkpoint_verified"] is True and e["primitive"]==expected and (expected!=legacy.STRICT20 or all(e.get("continuous_geometry_and_dispatch_checks",{}).values())) for e in typed) and (expected==legacy.STRICT20 or all(e["primitive"]==legacy.ORIGINAL67 for e in typed))) if row["spec"]["seed"] in (1734953015,1614255207,1759251300) else None
                row["evidence_binding_checks"]["D4_successful_typed_checkpoint_original_controls_and_postconditions"]=all(all(e.get("successful_checkpoint_additional_recomputation",{}).values()) for e in typed if e["checkpoint_verified"] is True)
                row["actual_strict_composition_flag"]=raw.get("ub4_r6_component_configuration",{}).get("failed_probe_stricter_precision_inputs_active")
                row["evidence_binding_checks"]["D4_recorded_execution_certificates_recomputed"]=all(e["independent_geometry_contract_certificate_recomputed"] is True
                    for e in row["actual_D4_body_axis_execution_evidence"].get("executions",[]))
                departure=raw.get("ub4_r6_departure_readiness")
                row["release_and_RGB_feedback"]={"reported":isinstance(departure,dict),"pending":None if not isinstance(departure,dict) else departure.get("postrelease_navigation_pending","missing"),
                    "event_counts":None if not isinstance(departure,dict) else dict(Counter(e.get("event","unknown") for e in departure.get("events",[]))),
                    "total_additional_RGB_render_count":None if not isinstance(departure,dict) else departure.get("actual_additional_RGB_render_count"),
                    "unknown_not_imputed_zero":True}
                row["original_probes"]=raw.get("ub4_r6_original_probes")
                row["strict_failed_probe_precision"]=raw.get("ub4_r6_failed_probe_strict_precision")
                if row["spec"]["mode"]=="rgb_physical":
                    epoch=importlib.import_module("postplacement_rgb_epoch_r6")
                    projection=c_helpers.projection_evidence(raw,epoch)
                    row["RGB_projection_epoch_summaries"]=[{k:x.get(k) for k in ("target_color","time_s","measurement_id","area_px","frame_sha256","evidence_id","geometry_count","geometry_category_counts","checks","projection_recomputed_passed","extra_render_count")} for x in projection]
                    row["RGB_projection_evidence_is_complete_for_completed_targets"]=len(projection)==raw["summary"]["successes"] and all(x["projection_recomputed_passed"] is True for x in projection)
                    row["evidence_binding_checks"]["RGB_recorded_projection_certificates_recompute"] = all(x["checks"]["pure_original_producer_recomputed_identically"] is True for x in projection if isinstance(x.get("checks"),dict))
            row["evidence_integrity_passed"]=row["evidence_integrity_passed"] is True and all(row["evidence_binding_checks"].values())
            rows.append(row);seals.append(s.digest(sealed[index]));result=write(protocol,checks,rows,False)
            print(json.dumps({"closed_case":index+1,"label":row["spec"]["label"],"evidence_integrity":row["evidence_integrity_passed"],"original_qualified":row["original_native_qualified"],
                "metrics":row["original_metrics"],"failed_report_checks":row["failed_report_checks"],"repeat102":result["102679_independent_hash_and_delay_repeats"],
                "maximum_single_choose_s":row["maximum_single_task_choose_wall_s"],"expected_typed_branch_observed":row.get("expected_typed_branch_observed")},ensure_ascii=False),flush=True)
        if progress.get("complete") is True and (BASE/"summary.json").is_file():
            summary=s.read(BASE/"summary.json")
            recomputed=v.aggregate(protocol,summary["rows"],{"passed":all(checks.values())},summary["keep_awake"])
            final={"all16_closed_registered_order":len(rows)==16 and [r["spec"] for r in sealed]==plan["cases"],
                "summary_matches_sealed_rows_plan":summary["complete"] is True and summary["rows"]==sealed and summary["plan_sha256"]==PLAN_SHA,
                "original_aggregate_independently_recomputed":all(summary.get(k)==value for k,value in recomputed.items()),
                "current414_and_original339_final_bytes":all(source_identity(protocol)[0].values()),
                "historical410_archives_and_evidence_B_C_preserved":all(preserved_identity().values()),
                "protocol_plan_bundle_final_bytes":s.sha(BASE/"protocol.json")==PROTOCOL_SHA and s.sha(BASE/"plan.json")==PLAN_SHA and s.sha(BASE/"source_bundle.zip")==BUNDLE_SHA,
                "requirements_and_adoption_metadata_unchanged":s.sha(BASE/"requirements_binding.json")==metadata_pins["requirements_binding"] and s.sha(ADOPTION)==metadata_pins["adoption_manifest"] and s.sha(REQUIREMENTS)==REQUIREMENTS_SHA,
                "runtime_origins_still_ROOT":all(x["correct_ROOT_origin"] for x in origins().values()),
                "all160_original_case_artifacts_rehashed_after_all16_closed":all(s.sha(BASE/folder/(r["spec"]["label"]+suffix))==r["artifact_sha256"][key] for r in rows for key,(folder,suffix) in ARTIFACTS.items())}
            result=write(protocol,checks,rows,True,final)
            print(json.dumps({"complete":True,"integrity":result["audit_evidence_integrity_passed"],"qualified":result["full16_original_qualification_observed"],
                "counts":result["counts"],"repeat102":result["102679_independent_hash_and_delay_repeats"],"expected_typed_branches":result["all_expected_typed_branches_observed"],"candidate_acceptance":result["full16_candidate_acceptance_observed"],"planning":result["recorded_planning_timing"],"audit_sha256":s.sha(OUT)},ensure_ascii=False),flush=True)
            return 0 if result["audit_evidence_integrity_passed"] else 1
        time.sleep(30.)


if __name__=="__main__":raise SystemExit(main())

