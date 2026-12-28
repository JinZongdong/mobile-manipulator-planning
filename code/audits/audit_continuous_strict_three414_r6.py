"""Independent sealed-row audit of D4 typed checkpoints; never runs physics."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import zipfile

import audit_final406_fixed16_r6 as s
import audit_departure_observation175_C_r6 as c_helpers
from audit_dual_sign_pair414_r6 import body_evidence

WORKSPACE = Path(__file__).resolve().parent
ROOT = WORKSPACE / "output/r6_continuous_exit_next/source"
BASE = ROOT / "output/research/ub4_r6/development/continuous_strict_three414_v1"
OUT = WORKSPACE / "output/research/ub4_r6/diagnostics/continuous_strict_three414_independent_audit_v1.json"
MANIFEST = WORKSPACE / "output/r6_continuous_exit_next/implementation_manifest_v1.json"
MANIFEST_SHA = "07876d4e0b811b6c165ecafa996c421e0f6b6a2ce12efcd29a819b3198ad98d0"
PROTOCOL_SHA = "934ec6e3f666b47bbe652513846a606b41dda168613c7e5f115ddf1aa10f2eca"
PLAN_SHA = "68275875c50bc21a7a3ba74412b511be2b0542ab46320b5e7f1c18419cc229c5"
BUNDLE_SHA = "16798d8fd0cb45322325194fa1a2c7eaa45c9a470b2ac3e505191333ea9a99ca"
GRAPH_SHA = "5eb4a264a0b7da83a89e4772271126288d111e782a914a2542bdb535548c84c3"
HELPER_SHA = "f1b9acab65572e9c9d9411b5ac88379ff17d155b2aa6d7f7785c2ee065e32296"
MAIN_SHA = "cad21564e42ab36a0c5f9273e75c0576b4306bd2248e9df168f88ca5a5cfde27"
VALIDATOR_SHA = "0259cf01400628f9f23bffbb7c1465428d5bf7efda4dee6e84d12fff2a2393f5"
OLD = WORKSPACE / "output/research/ub4_r6/development/finalD2_414_fixed16_v1"
OLD_AUDIT = WORKSPACE / "output/research/ub4_r6/diagnostics/finalD2_414_fixed16_independent_audit_v1.json"
OLD_READBACK = WORKSPACE / "output/research/ub4_r6/diagnostics/finalD2_414_fixed16_final_readback_v1.json"
SUFFIXES = {"raw": ("cases", ".json"), "native": ("cases", ".result.json"), "log": ("cases", ".log"),
    "started": ("cases", ".started.json"), "handshake": ("cases", ".handshake.json"),
    "outer": ("outer", ".outer.result.json"), "request": ("outer", ".request.json"),
    "wrapper_handshake": ("outer", ".wrapper.handshake.json"), "completion": ("outer", ".wrapper.complete.json"),
    "wrapper_log": ("outer", ".wrapper.log")}


def compact(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def historical_identity_without_D3():
    p = s.read(OLD / "protocol.json")
    checks = {"Root_current_D2_414_exact_original_source": len(p["source_sha256"]) == 414 and all(s.sha(WORKSPACE / k) == v for k, v in p["source_sha256"].items()),
        "Root_D2_protocol": s.sha(OLD / "protocol.json") == "97e37582a52b867336705af034451a73b9f343bd196e6142431450d56c05f7c3",
        "Root_D2_archive": s.sha(OLD / "source_bundle.zip") == "9480333b75386e035d0b801cd048e5d18df8d942f6323b6c3d8c327c292358f6",
        "Root_D2_failed_ledger": s.sha(OLD_AUDIT) == "bb4ac7d2f340d2f22c3b08a9860bc0af5889a836c883cbd7b5995afc180c93c4",
        "Root_D2_failed_readback": s.sha(OLD_READBACK) == "3bff5c3219e019aa1a577a44c65100b85b71781b9f602c95a2dccf50aa56aff9"}
    ledger = s.read(OLD_AUDIT)
    checks["Root_D2_all160_failed_batch_artifacts"] = len(ledger["rows"]) == 16 and all(
        s.sha(OLD / folder / (r["spec"]["label"] + suffix)) == r["artifact_sha256"][key]
        for r in ledger["rows"] for key, (folder, suffix) in SUFFIXES.items())
    for tag, sub, run, pin in (
        ("B", "r6_departure_next", "departure_three412_v1", "a8f1fc74913e2d3b7267fd883a0f17bcee732804c5e8d9e15620ac1b3aa3a99e"),
        ("C", "r6_departure_observation_next", "departure_observation175_v1", "8887111ea4dbb7641cc7bf56e015c3847e38649067f08e285e9d931f6c2fd838"),
        ("D1", "r6_departure_exit_next", "body_axis_pair414_v1", "83eef551668dc76efd0ee08c369fc528527f865f701a00769efe769d5791c4ac"),
        ("D2", "r6_departure_exit_next_v2", "dual_sign_pair414_v1", "4ac9f5b0daab962fc99e85b856f099c25fdeb6c58cc3d8fb0659fd4082694423")):
        root = WORKSPACE / "output" / sub / "source"
        base = root / "output/research/ub4_r6/development" / run
        old = s.read(base / "protocol.json")
        checks[f"isolated_{tag}_source_protocol_and_bundle"] = s.sha(base / "protocol.json") == pin and all(
            s.sha(root / k) == value for k, value in old["source_sha256"].items()) and s.sha(base / "source_bundle.zip") == old["source_bundle_sha256"]
    return checks


def historical_identity():
    checks = historical_identity_without_D3()
    root = WORKSPACE / "output/r6_strict_exit_next/source"
    base = root / "output/research/ub4_r6/development/typed_strict_three414_v1"
    ledger_path = WORKSPACE / "output/research/ub4_r6/diagnostics/typed_strict_three414_independent_audit_v1.json"
    ledger = s.read(ledger_path); protocol = s.read(base / "protocol.json")
    checks["D3_closed_failed_typed_contract_ledger"] = s.sha(ledger_path) == "bb77dcfc1b4554047c46fbe80da7cdd72e509fdcb0425e4d6ad22a9487dce61b" and ledger["all_three_native_qualified"] is True and ledger["all_expected_typed_branches_observed"] is False
    checks["D3_source_and_protocol_and_bundle"] = len(protocol["source_sha256"]) == 414 and all(s.sha(root / k) == v for k, v in protocol["source_sha256"].items()) and s.sha(base / "protocol.json") == "861a5c205a6464246b4afd5827f7ba697cc55ce5269db7b96624a89b6f85dd4f" and s.sha(base / "source_bundle.zip") == "1f5deb093b3b616f964d5b2eadbdb1ac895b923ced2c1df1098fb752a9b6d9c2"
    checks["D3_all30_closed_original_artifacts"] = len(ledger["rows"]) == 3 and all(s.sha(base / folder / (r["spec"]["label"] + suffix)) == r["artifact_sha256"][key] for r in ledger["rows"] for key, (folder, suffix) in SUFFIXES.items())
    mpath = WORKSPACE / "output/research/ub4_r6/development/isolated_D3_414_typed_checkpoint_history_v1/archive_manifest.json"
    m = s.read(mpath); archive = WORKSPACE / m["archive"]
    checks["D3_preserved_archive_and_manifest_bytes"] = s.sha(mpath) == "cef2b55f8d8682306d97ad4e3d534df5e633b1407452babcfc326d6026e78354" and s.sha(archive) == m["archive_sha256"] == "2710c5a6dc96f7a930530f1b2f165647746b64d37aede2fb0727229457707291"
    with zipfile.ZipFile(archive) as z:
        checks["D3_original_archived_members_readback_exact"] = len(z.namelist()) == len(set(z.namelist())) == m["member_count"] and all(hashlib.sha256(z.read(k)).hexdigest() == v["sha256"] and len(z.read(k)) == v["bytes"] for k, v in m["original_member_map"].items())
    return checks


def source_identity(protocol):
    actual = {k: s.sha(ROOT / k) for k in protocol["source_sha256"]}
    old = s.read(ROOT / "output/research/ub4_r5/paired_holdout/protocol.json")["source_sha256"]
    checks = {"actual_D4_414_source": len(actual) == 414 and actual == protocol["source_sha256"],
        "actual_D4_414_graph": compact(actual) == GRAPH_SHA,
        "original339_source": len(old) == 339 and all(actual.get(k) == v for k, v in old.items()),
        "original339_protocol": s.sha(ROOT / "output/research/ub4_r5/paired_holdout/protocol.json") == s.OLD_SHA,
        "reviewed_D4_actual_module_identity": actual.get("main_ub4_9_r6.py") == MAIN_SHA and actual.get("legacy_body_axis_exit_r6.py") == HELPER_SHA and actual.get("validation_ub4_r6.py") == VALIDATOR_SHA}
    return checks, s.digest(actual)


def origins():
    names = ("validation_ub4_r6", "validation_ub4_r5", "validation_ub4_r4", "main_ub4_9_r6", "legacy_body_axis_exit_r6", "postplacement_rgb_epoch_r6", "departure_readiness_r6", "nav", "sim", "control")
    return {name: {"path": str(Path(m.__file__).resolve()), "actual_D4_source": Path(m.__file__).resolve() == ROOT / (name + ".py")}
        for name in names if (m := sys.modules.get(name)) is not None}


def typed_evidence(raw, helper):
    body = body_evidence(raw, helper)
    typed = []
    for event in raw["ub4_r6_legacy_empty_exit"].get("executions", []):
        cert = event.get("certificate") or {}
        primitive = cert.get("checkpoint_primitive")
        drives = event.get("native_drive_calls")
        post = event.get("post_native_braking_checkpoint")
        row = {"primitive": primitive, "checkpoint_verified": event.get("checkpoint_verified"),
            "original67_ball": cert.get("endpoint_original67mm_arrival_ball"),
            "selected_typed_ball": cert.get("selected_endpoint_arrival_ball"),
            "original_refined40mm_bridge_valid": cert.get("original_refined40mm_bridge_certificate", {}).get("valid"),
            "native_drive_calls": drives, "post_native_braking_checkpoint": post,
            "parent_follow_returned_true": event.get("parent_follow_returned_true"),
            "fresh_complete_scene_verified": event.get("fresh_complete_scene_verified"),
            "parent_plan_and_drive_returned_true": event.get("parent_plan_and_drive_returned_true"),
            "replan_completion_verified": event.get("replan_completion_verified"),
            "geometry_and_original_contract_recomputed": helper._reported_certificate_valid(cert, event.get("query_snapshot"), event.get("speed_contract"))}
        if event.get("checkpoint_verified") is True:
            endpoint = cert["native_dispatch_prediction"]["first_xy_m"]
            measured = event["actual_checkpoint_xy_m"]
            drive = drives[0] if isinstance(drives, list) and len(drives) == 1 else {}
            typed_ok = primitive in (helper.ORIGINAL67, helper.STRICT20)
            checks = {"one_original_native_call": isinstance(drives, list) and len(drives) == 1,
                "typed_tol_actual_call_matches": typed_ok and drive.get("effective_tol_argument_m") == primitive["native_tol_m"],
                "actual_call_endpoint_matches": drive.get("goal_xy_m") == endpoint and drive.get("goal_yaw_rad") is None,
                "actual_timeout_original_formula": drive.get("timeout_argument_s") == max(45., math.dist(cert["start_xy_m"], endpoint) / .05 + 25.),
                "actual_native_result_true": drive.get("returned_true") is True and drive.get("returned_false") is False,
                "measured_distance_within_typed_ball": typed_ok and math.dist(measured, endpoint) <= primitive["acceptance_radius_m"],
                "post_matches_actual_endpoint_and_pose": isinstance(post, dict) and post.get("measured_xy_m") == measured and post.get("endpoint_xy_m") == endpoint,
                "after_all_parent_braking": isinstance(post, dict) and post.get("sample_is_after_all_parent_native_braking_steps") is True,
                "actual_free_physical12_and_commands_zero": isinstance(post, dict) and post.get("actual_grid_free") is True and type(post.get("physical_proxy_m")) in (int, float) and math.isfinite(post["physical_proxy_m"]) and post["physical_proxy_m"] >= .012 and post.get("wheel_commands_zero") is True,
                "fresh_scene_then_parent_new_complete_plan": event.get("fresh_complete_scene_verified") is True and event.get("parent_plan_and_drive_returned_true") is True and event.get("replan_completion_verified") is True,
                "original67_never_relabelled_for_strict20": primitive != helper.STRICT20 or (cert["endpoint_original67mm_arrival_ball"]["valid"] is False and cert["original_refined40mm_bridge_certificate"]["valid"] is False and cert["selected_endpoint_arrival_ball"]["valid"] is True)}
            row["successful_checkpoint_additional_recomputation"] = checks
        if primitive == helper.STRICT20:
            continuous = cert.get("continuous_checkpoint") or {}
            dispatch = cert.get("native_dispatch_prediction") or {}
            endpoint = dispatch.get("first_xy_m")
            row["continuous_checkpoint"] = continuous
            row["actual_native_turn_requests"] = event.get("native_turn_requests")
            row["ordinary_stop_reason"] = event.get("ordinary_stop_reason")
            row["first_nonzero_native_translation_request"] = event.get("first_nonzero_native_translation_request")
            row["continuous_geometry_and_dispatch_checks"] = {
                "declared_continuous_point_is_raw_first_and_dispatch_first": endpoint == continuous.get("continuous_endpoint_xy_m") and isinstance(cert.get("source_path_xy_m"), list) and cert["source_path_xy_m"][1] == endpoint,
                "same_continuous_endpoint_selected_ball_and_original_bridge": cert.get("selected_endpoint_arrival_ball", {}).get("center_xy_m") == endpoint and cert.get("original_refined40mm_bridge_certificate", {}).get("rest_first_xy_m") == endpoint,
                "original_full40mm_rest_connector_verified": continuous.get("original_full40mm_rest_connector", {}).get("valid") is True,
                "initial_dispatch_body_axis_yaw_numerically_zero": type(dispatch.get("initial_turn_rad")) in (int, float) and math.isfinite(dispatch["initial_turn_rad"]) and abs(dispatch["initial_turn_rad"]) <= 1e-12,
                "no_unexpected_pivot_stop": event.get("ordinary_stop_reason") is None,
                "geometry_recomputed_from_original_scene_and_native_resample": row["geometry_and_original_contract_recomputed"] is True}
        typed.append(row)
    return body, typed


def write(checks, rows, complete, final=None):
    counts = {"native_qualified_cases": sum(r["original_native_qualified"] is True for r in rows),
        "successful_objects": sum(r["original_metrics"]["successes"] for r in rows if r["original_metrics"] is not None),
        "unknown_summary_cases": sum(r["original_metrics"] is None for r in rows)}
    record = {"role": "read_only_D4_typed_checkpoint_closed_three_observed_pilots_not_promotion",
        "updated_at_UTC": datetime.now(timezone.utc).isoformat(), "source_root": str(ROOT),
        "source_count": 414, "source_graph_sha256": GRAPH_SHA, "protocol_sha256": PROTOCOL_SHA, "plan_sha256": PLAN_SHA,
        "source_bundle_sha256": BUNDLE_SHA, "implementation_manifest_sha256": MANIFEST_SHA, "audit_source_sha256": s.sha(__file__),
        "complete": complete, "completed_case_count": len(rows), "registered_case_count": 3,
        "initial_checks": checks, "final_checks": final, "rows": rows, "counts": counts,
        "audit_evidence_integrity_passed": all(checks.values()) and all(r["evidence_integrity_passed"] is True for r in rows) and (not complete or all((final or {}).values())),
        "all_three_native_qualified": None if not complete else len(rows) == 3 and all(r["original_native_qualified"] is True for r in rows),
        "all_expected_typed_branches_observed": None if not complete else all(r["expected_typed_branch_observed"] is True for r in rows),
        "originals_modified_or_unknown_values_imputed_zero": False,
        "Env_model_MjData_FK_physics_render_worker_or_new_seed_started_by_this_auditor": False,
        "root_component_proof_scope": "Root independent component test included private model/kinematics fixtures; this auditor imports definitions but creates no model.",
        "new_holdout_external_reproduction_or_promotion_claimed": False}
    s.save(OUT, record)
    return record


def main():
    if OUT.exists(): raise ValueError("Preserve existing independent audit")
    protocol, plan = s.read(BASE / "protocol.json"), s.read(BASE / "plan.json")
    s.ROOT, s.BASE, s.PROTOCOL_SHA, s.PLAN_SHA = ROOT, BASE, PROTOCOL_SHA, PLAN_SHA
    s.OLD = ROOT / "output/research/ub4_r5/paired_holdout/protocol.json"
    s.source_identity = source_identity
    s.METRICS += ("max_payload_relative_translation_drift_m", "max_payload_relative_rotation_drift_deg")
    checks = {"protocol_byte_pin": s.sha(BASE / "protocol.json") == PROTOCOL_SHA,
        "plan_byte_pin": s.sha(BASE / "plan.json") == PLAN_SHA,
        "source_bundle_byte_pin": s.sha(BASE / "source_bundle.zip") == BUNDLE_SHA == protocol["source_bundle_sha256"],
        "manifest_reviewed_byte_pin_and_complete_source": s.sha(MANIFEST) == MANIFEST_SHA and s.read(MANIFEST)["source_sha256"] == protocol["source_sha256"],
        "three_observed_full_target_cases_exact_order": protocol["cases"] == plan["cases"] and [x["seed"] for x in plan["cases"]] == [1734953015, 1614255207, 1759251300] and [x["mode"] for x in plan["cases"]] == ["truth_assisted", "truth_assisted", "rgb_physical"] and all(x["implementation"] == "r3" and x["single"] is False for x in plan["cases"]),
        "original_strict1800_and_development_role": plan["wall_budget_s_per_case"] == plan["native_timeout_s_per_case"] == 1800. and plan["role"] == protocol["dataset_role"] == "observed_development_regression_not_new_test"}
    with zipfile.ZipFile(BASE / "source_bundle.zip") as archive:
        names = archive.namelist()
        checks["exact414_archive_member_bytes"] = len(names) == len(set(names)) == 414 and set(names) == set(protocol["source_sha256"]) and all(hashlib.sha256(archive.read(k)).hexdigest() == v for k, v in protocol["source_sha256"].items())
    checks.update(source_identity(protocol)[0]); checks.update(historical_identity())
    if not all(checks.values()): raise ValueError({k: v for k, v in checks.items() if not v})
    sys.path = [str(ROOT)] + [p for p in sys.path if p and Path(p).resolve() != WORKSPACE]
    v = importlib.import_module("validation_ub4_r6"); v.configure_private_helpers(plan["role"])
    helper = importlib.import_module("legacy_body_axis_exit_r6")
    checks.update(actual_validator_D4_origin=Path(v.__file__).resolve() == ROOT / "validation_ub4_r6.py" and v.ROOT == ROOT,
        actual_D4_full_source_snapshot=v.source_snapshot() == protocol["source_sha256"], actual_D4_guard_snapshot=v.supervisor_source_hashes() == plan["guard_source_sha256"])
    if not all(checks.values()): raise ValueError("D4 imports/source identity failed")
    historical_checks = historical_identity(); rows = []; seals = []; write(checks, rows, False)
    while True:
        try: progress = s.read(BASE / "progress.json")
        except (OSError, ValueError): time.sleep(30.); continue
        if progress.get("plan_sha256") != PLAN_SHA: raise ValueError("Progress plan changed")
        closed = progress.get("rows", [])
        if len(closed) < len(rows) or [s.digest(x) for x in closed[:len(rows)]] != seals:
            raise ValueError("Sealed progress prefix changed")
        for index in range(len(rows), len(closed)):
            if closed[index]["spec"] != plan["cases"][index]: raise ValueError("Wrong registered slot")
            row = s.audit_row(index, closed[index], protocol, plan, v)
            row["D4_source_digest"] = row.pop("source406_digest")
            row["evidence_binding_checks"] = {k.replace("406", "D4_414"): value for k, value in row["evidence_binding_checks"].items()}
            raw = s.read(BASE / "cases" / (row["spec"]["label"] + ".json")) if row["raw_report_present"] else None
            row["expected_typed_branch_observed"] = False
            if raw is not None:
                body, typed = typed_evidence(raw, helper)
                row["body_axis_execution_evidence"], row["typed_checkpoint_evidence"] = body, typed
                row["evidence_binding_checks"]["actual_D4_geometry_contract_certificates"] = all(e["independent_geometry_contract_certificate_recomputed"] is True for e in body.get("executions", []))
                row["evidence_binding_checks"]["successful_typed_checkpoint_controls_and_postconditions"] = all(all(e.get("successful_checkpoint_additional_recomputation", {}).values()) for e in typed if e["checkpoint_verified"] is True)
                expected = helper.STRICT20 if row["spec"]["seed"] == 1734953015 else helper.ORIGINAL67
                row["expected_typed_branch_observed"] = any(e["checkpoint_verified"] is True and e["primitive"] == expected and (expected != helper.STRICT20 or all(e.get("continuous_geometry_and_dispatch_checks", {}).values())) for e in typed) and (expected == helper.STRICT20 or all(e["primitive"] == helper.ORIGINAL67 for e in typed))
                row["actual_reported_strict_composition_flag"] = raw.get("ub4_r6_component_configuration", {}).get("failed_probe_stricter_precision_inputs_active")
                row["original_probes"] = raw.get("ub4_r6_original_probes")
                if row["spec"]["mode"] == "rgb_physical":
                    row["RGB_projection_epochs"] = c_helpers.projection_evidence(raw, importlib.import_module("postplacement_rgb_epoch_r6"))
                    row["evidence_binding_checks"]["RGB_producer_certificates_recomputed"] = all(e["checks"]["pure_original_producer_recomputed_identically"] for e in row["RGB_projection_epochs"] if isinstance(e.get("checks"), dict))
            row["runtime_origins"] = origins()
            row["evidence_binding_checks"]["actual_runtime_modules_all_D4"] = all(x["actual_D4_source"] for x in row["runtime_origins"].values())
            row["evidence_integrity_passed"] = row["evidence_integrity_passed"] is True and all(row["evidence_binding_checks"].values())
            rows.append(row); seals.append(s.digest(closed[index])); write(checks, rows, False)
            print(json.dumps({"closed_case": index + 1, "label": row["spec"]["label"], "integrity": row["evidence_integrity_passed"], "qualified": row["original_native_qualified"], "expected_branch": row["expected_typed_branch_observed"], "metrics": row["original_metrics"], "failed_checks": row["failed_report_checks"], "typed_checkpoints": typed if raw is not None else None}, ensure_ascii=False), flush=True)
        if progress.get("complete") is True and (BASE / "summary.json").is_file():
            summary = s.read(BASE / "summary.json")
            recomputed = v.aggregate(protocol, summary["rows"], {"passed": all(checks.values())}, summary["keep_awake"])
            final = {"all3_exact_order_and_original_aggregate": len(rows) == 3 and summary["complete"] is True and summary["rows"] == closed and summary["plan_sha256"] == PLAN_SHA and all(summary.get(k) == value for k, value in recomputed.items()),
                "D4_414_and_original339_current_bytes": all(source_identity(protocol)[0].values()),
                "Root_D2_and_historical_sources_and_failed_artifacts_preserved": historical_identity() == historical_checks and all(historical_checks.values()),
                "all_pilot_artifacts_still_exact": all(s.sha(BASE / folder / (r["spec"]["label"] + suffix)) == r["artifact_sha256"][key] for r in rows for key, (folder, suffix) in SUFFIXES.items()),
                "protocol_plan_bundle_manifest_bytes_unchanged": s.sha(BASE / "protocol.json") == PROTOCOL_SHA and s.sha(BASE / "plan.json") == PLAN_SHA and s.sha(BASE / "source_bundle.zip") == BUNDLE_SHA and s.sha(MANIFEST) == MANIFEST_SHA,
                "runtime_origins_remain_D4": all(x["actual_D4_source"] for x in origins().values())}
            audit = write(checks, rows, True, final)
            print(json.dumps({"complete": True, "integrity": audit["audit_evidence_integrity_passed"], "all_three_qualified": audit["all_three_native_qualified"], "all_expected_branches": audit["all_expected_typed_branches_observed"], "audit_sha256": s.sha(OUT)}), flush=True)
            return 0 if audit["audit_evidence_integrity_passed"] else 1
        time.sleep(30.)


if __name__ == "__main__":
    raise SystemExit(main())
