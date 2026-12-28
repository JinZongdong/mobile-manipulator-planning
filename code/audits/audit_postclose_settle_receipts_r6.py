"""Pure receipt review; a settle receipt never substitutes for a grasp probe."""
import math

POLICY = "same_authorized_target_floor_partial_pad_once_before_original_probe_v1"


def num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError("Finite recorded number required")
    return float(x)


def xyz(x):
    if not isinstance(x, list) or len(x) != 3:
        raise ValueError("Recorded three-vector required")
    return [num(v) for v in x]


def numeric_checks(e):
    pre, target = e["pre_settle_feedback"], xyz(e["target_xyz_m"])
    error = math.dist(xyz(pre["tool_xyz_m"]), target)
    upward = pre["tool_xyz_m"][2] - target[2]
    admission = {"floor_contact": pre["floor_contact"] is True,
        "at_least_one_actual_target_pad": any(g in pre["contacts"] and num(pre["touch"][side]) > .02
            for g, side in (("finger_left_pad_g", "left"), ("finger_right_pad_g", "right"))),
        "close_center_z_outside_original_15mm": abs(xyz(pre["relative_pos"])[2]) >= .015,
        "upward_reaction_exceeds_tight_tolerance": upward > .0005,
        "within_preregistered_3mm_correction_domain": error <= .003}
    checks = {"typed_same_trial_pick_session": e.get("color") == e.get("target_color")
        and all(type(e.get(k)) is int and e[k] > 0 for k in ("trial_seq", "task_pick_call", "R4_session_id")),
        "policy_and_budgets": e.get("purpose") == POLICY and e.get("maximum_moves") == 1
            and e.get("maximum_control_queries") == 2 and e.get("tight_tracking_tolerance_m") == .0005
            and all(type(e.get(k)) is int and e[k] >= 0 for k in ("move_attempts", "control_query_attempts", "control_queries_observed", "existing_R4_diagnostic_queries", "other_existing_native_queries"))
            and e["move_attempts"] <= 1 and e["control_query_attempts"] == e["control_queries_observed"] <= 2,
        "pre_native_source_time": pre.get("source") == "simulation_existing_grasp_state_feedback"
            and pre.get("color") == e["color"] and pre.get("measurement_kind") == "extra_postclose_settle_pre"
            and pre.get("additional_object_queries") == 1 and pre.get("phase") == "postclose_settle"
            and num(pre["timestamp_s"]) == num(e["started_time_s"]),
        "pre_error_admission_recomputed": e.get("admission_checks") == admission
            and abs(num(e["pre_error_m"]) - error) <= 1e-12 and abs(num(e["pre_upward_error_m"]) - upward) <= 1e-12}
    if e.get("settle_applied") is True:
        post = e["post_settle_feedback"]
        post_error = math.dist(xyz(post["tool_xyz_m"]), target)
        checks.update(admission_passed=all(admission.values()),
            one_move_two_queries=e["move_attempts"] == 1 and e["control_query_attempts"] == 2
                and e.get("native_move_returned_true") is True and e.get("settle_passed") is True,
            actual_post_error_floor=post.get("floor_contact") is True and post_error < .0005
                and abs(num(e["post_error_m"]) - post_error) <= 1e-12,
            actual_post_source_time=post.get("source") == "simulation_existing_grasp_state_feedback"
                and post.get("color") == e["color"] and post.get("measurement_kind") == "extra_postclose_settle_post"
                and post.get("additional_object_queries") == 1 and post.get("phase") == "postclose_settle"
                and num(e["started_time_s"]) <= num(post["timestamp_s"]) == num(e["time_s"]))
    else:
        checks["known_nonintervention_original_path"] = e.get("settle_applied") is False and e.get("settle_passed") is None \
            and not all(admission.values()) and e["move_attempts"] == 0 and e["control_query_attempts"] == 1 \
            and e.get("reason") == "known_outside_postclose_settle_domain_original_probe_path_unchanged"
    return checks


def evaluate(raw, native_qualified):
    section = raw.get("ub4_r6_manipulation") if isinstance(raw, dict) else None
    events = section.get("events") if isinstance(section, dict) else None
    if not isinstance(events, list):
        return {"reported": False, "events": None, "unknown_not_imputed_zero": True}, native_qualified is not True
    records = [e for e in events if e.get("event") == "postclose_settle_checked"]
    r4 = (raw.get("ub4_r4_observation_recovery") or {}).get("events", [])
    probes, history, results, seen = raw.get("ub4_r6_original_probes") or [], section.get("precarry_feedback_history") or [], [], set()
    for e in records:
        checks, unknown = {}, []
        try:
            checks = numeric_checks(e)
            identity = (e["trial_seq"], e["task_pick_call"], e["color"], e["R4_session_id"])
            checks["receipt_not_reused"] = identity not in seen
            seen.add(identity)
            before, after = e["authorized_descent_reference"], e.get("post_settle_authorized_reference")
            refs = [before] + ([after] if e.get("settle_applied") is True else [])
            fields = ("session_id", "request_id", "color", "stage", "successful", "request_xyz_m", "completed_time_s", "target_authorization")
            checks["natural_R4_same_target_success_records"] = all(isinstance(ref, dict)
                and ref.get("session_id") == e["R4_session_id"] and ref.get("color") == e["color"]
                and ref.get("successful") is True and ref.get("stage") == "current_pick_grasp_descent"
                and ref.get("request_xyz_m") == e["target_xyz_m"]
                and any(row.get("event") == "Cartesian_request_completed" and all(row.get(k) == ref.get(k) for k in fields) for row in r4)
                for ref in refs)
            checks["original_descent_reference_age"] = 0. <= num(e["started_time_s"]) - num(before["completed_time_s"]) <= 20.
            if e.get("settle_applied") is True:
                checks["new_R4_move_record"] = type(after.get("request_id")) is int and type(before.get("request_id")) is int \
                    and after["request_id"] > before["request_id"] and num(after["completed_time_s"]) == num(e["time_s"])
            match = [p for p in probes if p.get("color") == e["color"] and p.get("trial_seq") == e["trial_seq"]
                and p.get("task_pick_call") == e["task_pick_call"] and num(p["pick_started_time_s"]) <= num(e["started_time_s"]) <= num(p["time_s"])]
            if len(match) == 1:
                p = match[0]["evidence"]
                checks["separate_original_probe_producer_150"] = p.get("source") == "same_parent_grasp_measurements_and_original_contact_flag_calls" \
                    and p.get("changes_probe_acceptance") is False and p.get("complete_original_probe") is True \
                    and type(p.get("sample_count")) is int and p["sample_count"] == p.get("expected_sample_count") == 150
            else:
                unknown.append("subsequent_same_pick_original_probe_not_uniquely_recorded")
            baseline = e.get("post_settle_feedback") if e.get("settle_applied") is True else e["pre_settle_feedback"]
            close = [h for h in history if h.get("color") == e["color"] and h.get("phase") == "closed_before_probe"
                and h.get("measurement_kind") == "reused_existing_grasp_state" and h.get("additional_object_queries") == 0 and h.get("timestamp_s") == e["time_s"]]
            if close:
                checks["native_close_baseline_matches"] = any(all(h.get(k) == baseline.get(k)
                    for k in ("relative_pos", "relative_quat", "grip_z_m", "block_z_m", "floor_contact", "contacts", "touch")) for h in close)
            else:
                unknown.append("native_close_not_retained_in_bounded_96_row_history")
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            checks["required_receipt_fields"] = False
            unknown.append(type(exc).__name__)
        results.append({"target_color": e.get("color"), "trial_seq": e.get("trial_seq"), "task_pick_call": e.get("task_pick_call"),
            "time_s": e.get("time_s"), "settle_applied": e.get("settle_applied"), "checks": checks, "unknown": unknown,
            "recorded_checks_passed": bool(checks) and all(checks.values())})
    valid = bool(records) and all(e["recorded_checks_passed"] for e in results)
    return {"reported": True, "events": results, "recorded_checks_passed": valid,
        "settle_is_not_original_probe_or_payload_support_proof": True,
        "missing_bounded_history_is_unknown_not_reconstructed": True,
        "native_None_transparency_is_a_code_contract_not_recorded_return_value": True}, native_qualified is not True or valid
