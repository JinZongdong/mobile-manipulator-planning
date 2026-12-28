"""Independent sealed C175 audit; pure evidence/projection recomputation only."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys
import zipfile

import audit_departure_three412_r6 as prior
import audit_final406_fixed16_r6 as shared

WORKSPACE = Path(__file__).resolve().parent
ROOT = WORKSPACE / "output/r6_departure_observation_next/source"
BASE = ROOT / "output/research/ub4_r6/development/departure_observation175_v1"
OUT = WORKSPACE / "output/research/ub4_r6/diagnostics/departure_observation175_C_independent_v1.json"
PROTOCOL_SHA = "8887111ea4dbb7641cc7bf56e015c3847e38649067f08e285e9d931f6c2fd838"
PLAN_SHA = "d03fac28a618e7d798076fc25aef86a69c26b93725e03487d20fc2d3f220ba02"
BUNDLE_SHA = "3c04c96a2c7d91119c6e6f793aee9c19708f7c9e89974cf8cc8abebd38b886fa"
GRAPH_SHA = "a1fe38ea0411add67ff0a1f3b11110bf6a086033edcb7b1ba07126e4c5ec7360"
MANIFEST = WORKSPACE / "output/r6_departure_observation_next/implementation_manifest_v1.json"
MANIFEST_SHA = "fc4569"  # Full byte SHA is recorded, while the reviewed source graph is pinned above.
BROOT = WORKSPACE / "output/r6_departure_next/source"
BBASE = BROOT / "output/research/ub4_r6/development/departure_three412_v1"
BAUDIT = WORKSPACE / "output/research/ub4_r6/diagnostics/departure_three412_independent_audit_v1.json"
BAUDIT_SHA = "c6a6631650ad51a73f6d8fd2a77dcb3fa540347ea2b4782751ba5eec632f892d"


def source_identity(protocol):
    current, value = prior.source_identity(protocol)
    b = shared.read(BBASE / "protocol.json")
    current.update({
        "preserved_B_protocol": shared.sha(BBASE / "protocol.json") == "a8f1fc74913e2d3b7267fd883a0f17bcee732804c5e8d9e15620ac1b3aa3a99e",
        "preserved_B_bundle": shared.sha(BBASE / "source_bundle.zip") == "7f88ee9d149bf694f3834b2b43d8b780185acd929c01fd87a39bc252d497a72c",
        "preserved_B_all412_bytes": len(b["source_sha256"]) == 412 and all(shared.sha(BROOT / k) == v for k,v in b["source_sha256"].items()),
        "preserved_B_audit": shared.sha(BAUDIT) == BAUDIT_SHA,
        "reviewed_C_projection_and_test": protocol["source_sha256"].get("postplacement_rgb_epoch_r6.py") == "77e3996f106d9214bd459ec4bbd2dd5f74320259f177f9e23c79ddc4c75ca1ef"
            and protocol["source_sha256"].get("validate_postplacement_rgb_epoch_r6.py") == "9bd54836c23960674653041c949bafe3245dd8e58fceeeee5a9d146b6c66e548",
    })
    return {k.replace("B412", "C412").replace("current_B", "current_C"):v for k,v in current.items()}, value


def projection_evidence(raw, epoch):
    result = []
    for event in raw["ub4_r6_postplacement_rgb_reference"]["events"]:
        cert = event.get("clear_view_producer_certificate")
        if not isinstance(cert, dict) or not isinstance(cert.get("projection_inputs"), dict):
            result.append({"target_color":event.get("target_color"), "original_event":event,
                           "complete_producer_evidence_reported":False, "projection_recomputed_passed":None})
            continue
        recomputed = epoch.certify_modeled_projection_clear(**cert["projection_inputs"])
        proof = cert["projection_proof"]
        projections = proof["projections"]
        names = [x["name"] for x in projections]
        checks = {
            "original_epoch_passed_and_committed": event.get("passed") is True and event.get("reference_committed") is True,
            "pure_original_producer_recomputed_identically": recomputed == cert,
            "actual_producer_passed": cert.get("passed") is True,
            "all44_exact_coverage": len(names)==len(set(names))==44 and set(names)==set(proof["required_occluder_names"]),
            "all44_strictly_disjoint": all(p.get("object_ROI_disjoint") is True and p.get("all_vertices_positive_depth") is True for p in projections),
            "same_frame_color_time_and_evidence": proof["target_color"]==cert["target_color"]==event["target_color"]
                and proof["timestamp_s"]==cert["timestamp_s"]==event["time_s"]
                and cert["frame_sha256"]==proof["frame_sha256"]==proof["native_roi"]["frame_sha256"]
                and cert["evidence_id"]==event["clear_view_evidence_id"],
            "original_success_not_overridden": event.get("postcondition_task_success_overridden") is False,
            "no_future_motion_or_full_visibility_claim": event.get("future_motion_bound_claimed") is False
                and cert.get("full_visibility_proven") is False and cert.get("statistical_visibility_guarantee") is False,
        }
        refined = [p for p in projections if not p["AABB_fast_path_certified"]]
        result.append({"target_color":event["target_color"], "time_s":event["time_s"],
            "measurement_id":event["measurement_id"], "area_px":event["area_px"],
            "frame_sha256":cert["frame_sha256"], "evidence_id":cert["evidence_id"],
            "camera_id":cert["camera_id"], "renderer_camera_sha256":cert["renderer_camera_sha256"],
            "coverage_id":proof["coverage_id"], "geometry_count":len(projections),
            "geometry_category_counts":dict(Counter(p["category"] for p in projections)),
            "checks":checks, "projection_recomputed_passed":all(checks.values()),
            "chassis_g":next((p for p in projections if p["name"]=="chassis_g"),None),
            "AABB_overlap_or_unresolved_refined_geometry":refined,
            "extra_render_count":event.get("extra_render_count"),
            "scope":cert.get("visibility_scope")})
    return result


def main():
    if OUT.exists(): raise ValueError("Existing audit must be preserved")
    protocol, plan, progress, summary = [shared.read(BASE / x) for x in ("protocol.json","plan.json","progress.json","summary.json")]
    if progress.get("complete") is not True or summary.get("complete") is not True:
        raise ValueError("Only closed run may be audited")
    prior.ROOT, prior.BASE, prior.GRAPH_SHA = ROOT, BASE, GRAPH_SHA
    shared.ROOT, shared.BASE = ROOT, BASE
    shared.OLD = ROOT / "output/research/ub4_r5/paired_holdout/protocol.json"
    shared.PROTOCOL_SHA, shared.PLAN_SHA = PROTOCOL_SHA, PLAN_SHA
    shared.source_identity = source_identity
    checks = {
        "protocol_bytes":shared.sha(BASE/"protocol.json")==PROTOCOL_SHA==(BASE/"protocol.sha256").read_text(encoding="ascii").strip(),
        "plan_bytes":shared.sha(BASE/"plan.json")==PLAN_SHA,
        "bundle_bytes":shared.sha(BASE/"source_bundle.zip")==BUNDLE_SHA==protocol["source_bundle_sha256"],
        "one_registered_full_RGB175":len(plan["cases"])==1 and protocol["cases"]==plan["cases"] and plan["cases"][0]=={
            "implementation":"r3","seed":1759251300,"mode":"rgb_physical","single":False,
            "label":"observed_rgb_physical_1759251300_departure_hull","hash_seed":0,"query_delay_ms":0.},
        "original_observed_role_budget":plan["role"]==protocol["dataset_role"]=="observed_development_regression_not_new_test"
            and plan["reference_protocol_sha256"]==PROTOCOL_SHA
            and plan["wall_budget_s_per_case"]==plan["native_timeout_s_per_case"]==1800.,
        "manifest_matches_reviewed_graph":shared.read(MANIFEST)["C_source_sha256"]==protocol["source_sha256"]
            and shared.read(MANIFEST)["source_graph_sha256"]==GRAPH_SHA,
    }
    with zipfile.ZipFile(BASE/"source_bundle.zip") as archive:
        names=archive.namelist()
        checks["exact412_archive_members_and_bytes"] = len(names)==len(set(names))==412 and set(names)==set(protocol["source_sha256"]) and all(
            hashlib.sha256(archive.read(k)).hexdigest()==v for k,v in protocol["source_sha256"].items())
    checks.update(source_identity(protocol)[0])
    if not all(checks.values()): raise ValueError("Identity failure: "+repr(checks))
    # Module origin isolation is necessary: historical root validator is not interchangeable.
    sys.path=[str(ROOT)]+[p for p in sys.path if p and Path(p).resolve() not in (WORKSPACE,BROOT)]
    v=importlib.import_module("validation_ub4_r6")
    v.configure_private_helpers(plan["role"])
    checks.update({"actual_C_validator":Path(v.__file__).resolve()==ROOT/"validation_ub4_r6.py" and v.ROOT==ROOT,
        "C_complete_source_snapshot":v.source_snapshot()==protocol["source_sha256"],
        "C_guard_source_snapshot":v.supervisor_source_hashes()==plan["guard_source_sha256"]})
    if not all(checks.values()): raise ValueError("Runtime identity failure")
    row=shared.audit_row(0,progress["rows"][0],protocol,plan,v)
    row["C412_source_digest"]=row.pop("source406_digest")
    row["evidence_binding_checks"]={k.replace("406","C412"):x for k,x in row["evidence_binding_checks"].items()}
    raw_path=BASE/"cases"/(row["spec"]["label"]+".json")
    raw=shared.read(raw_path)
    epoch=importlib.import_module("postplacement_rgb_epoch_r6")
    projections=projection_evidence(raw,epoch)
    row["departure_readiness_evidence"]=prior.departure_evidence(raw)
    row["projection_epochs"]=projections
    row["original_probes"]=raw.get("ub4_r6_original_probes")
    row["held_drift_nonzero_not_hidden"]={k:raw["summary"].get(k) for k in ("max_payload_relative_translation_drift_m","max_payload_relative_rotation_drift_deg")}
    recomputed=v.aggregate(protocol,summary["rows"],{"passed":all(checks.values())},summary["keep_awake"])
    origins=prior.imported_runtime_origins()
    final={"sealed_one_case_exact_registered_order":len(progress["rows"])==1 and [x["spec"] for x in progress["rows"]]==plan["cases"],
        "summary_same_sealed_rows_plan":summary["rows"]==progress["rows"] and summary["plan_sha256"]==progress["plan_sha256"]==PLAN_SHA,
        "original_aggregate_recomputed":all(summary.get(k)==value for k,value in recomputed.items()),
        "C_B_ROOT410_original339_final_bytes":all(source_identity(protocol)[0].values()),
        "protocol_plan_archive_final_bytes":shared.sha(BASE/"protocol.json")==PROTOCOL_SHA and shared.sha(BASE/"plan.json")==PLAN_SHA and shared.sha(BASE/"source_bundle.zip")==BUNDLE_SHA,
        "runtime_imports_all_C":all(x["inside_B_source"] for x in origins.values()),
        "all_three_projection_epochs_recomputed":len(projections)==3 and all(x["projection_recomputed_passed"] is True for x in projections),
        "postrelease_pending_explicitly_clear":raw["ub4_r6_departure_readiness"].get("postrelease_navigation_pending","missing") is None,
        "raw_bytes_unchanged_after_pure_projection_recomputation":shared.sha(raw_path)==row["artifact_sha256"]["raw"]}
    audit={"role":"independent_C175_closed_evidence_and_projection_audit_not_promotion", "updated_at_UTC":datetime.now(timezone.utc).isoformat(),
        "source_root":str(ROOT),"protocol_sha256":PROTOCOL_SHA,"plan_sha256":PLAN_SHA,"bundle_sha256":BUNDLE_SHA,
        "source_count":412,"compact_source_graph_sha256":GRAPH_SHA,"implementation_manifest_sha256":shared.sha(MANIFEST),
        "audit_source_sha256":shared.sha(__file__),"initial_checks":checks,"final_checks":final,"runtime_origins":origins,
        "audit_evidence_integrity_passed":all(checks.values()) and row["evidence_integrity_passed"] is True and all(final.values()),
        "original_native_qualified":row["original_native_qualified"],"original_task_complete":row["original_task_complete"],"row":row,
        "Env_created":0,"physics_steps":0,"renders_or_senses":0,"model_instantiated":False,"originals_modified":False,
        "new_holdout_external_reproduction_or_promotion_claimed":False,
        "necessary_clearance_and_projection_not_complete_future_route_guarantees":True}
    shared.save(OUT,audit)
    print(json.dumps({"audit_integrity":audit["audit_evidence_integrity_passed"],"native_qualified":row["original_native_qualified"],
        "failed_initial":[k for k,x in checks.items() if x is not True],"failed_final":[k for k,x in final.items() if x is not True],
        "failed_bindings":[k for k,x in row["evidence_binding_checks"].items() if x is not True],
        "epochs":[{"color":x["target_color"],"time_s":x.get("time_s"),"geometry_count":x.get("geometry_count"),"passed":x["projection_recomputed_passed"]} for x in projections],
        "original_metrics":row["original_metrics"],"audit_sha256":shared.sha(OUT)},ensure_ascii=False),flush=True)
    return 0 if audit["audit_evidence_integrity_passed"] else 1


if __name__=="__main__":raise SystemExit(main())
