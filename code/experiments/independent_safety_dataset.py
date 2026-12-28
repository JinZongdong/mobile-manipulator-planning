"""Freeze and run an independent safe/unsafe MuJoCo primitive dataset.

The protocol is written before any outcome is observed.  Exact parameter
signatures are checked against calibration, development, extrapolation, and
previous holdout artifacts.  Three policies are evaluated on fresh simulation
states: nominal deterministic B4, uniform 0.55x speed, and U-B4 adaptive speed
search.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
from collections import Counter
from dataclasses import replace
from datetime import datetime

import numpy as np

from dynamic_mechanics_validation import _run_motion
from mechanics_extrapolation import _prepared_env


ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
PROTOCOL = DATA / "independent_safety_protocol.json"
PROTOCOL_HASH = DATA / "independent_safety_protocol.sha256"
OUTPUT = DATA / "independent_safety_dataset.json"
CSV_OUTPUT = DATA / "independent_safety_dataset.csv"
REPORT = ROOT / "output" / "research" / "independent_safety_dataset.md"
CHECKPOINT = DATA / "independent_safety_checkpoint.json"

SEED = 20261008
FIXED_LOW_SCALE = 0.55
SPEED_SCALES = (1.0, 0.85, 0.70, 0.55, 0.40)
MOTION_DURATION_S = 0.8
THRESHOLDS = {
    "minimum_p05_wheel_load_fraction": 0.025,
    "maximum_lateral_slip_mps": 0.10,
    "maximum_persistent_contact_loss_wheel_s": 0.05,
}
PRIOR_FILES = (
    ROOT / "output" / "dynamic_mechanics_validation.json",
    ROOT / "output" / "mechanics_extrapolation.json",
    DATA / "near_boundary_development_protocol.json",
    DATA / "near_boundary_protocol_v2.json",
    DATA / "adaptive_boundary_protocol.json",
    DATA / "turning_dynamics.json",
)


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _sha256(path: pathlib.Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _signature(case):
    return (
        str(case["primitive"]),
        round(float(case["mu"]), 6),
        round(float(case["slope_deg"][0]), 6),
        round(float(case["slope_deg"][1]), 6),
        round(float(case["extension"]), 6),
        round(float(case["payload_kg"]), 6),
        round(float(case["linear"]), 6),
        round(float(case["angular"]), 6),
    )


def _prior_signatures():
    signatures = set()
    hashes = {}
    for path in PRIOR_FILES:
        if not path.exists():
            continue
        hashes[str(path.relative_to(ROOT))] = _sha256(path)
        content = json.loads(path.read_text(encoding="utf-8"))
        cases = content.get("cases", []) if isinstance(content, dict) else []
        if cases:
            for case in cases:
                phases = ([case["phase"]] if "phase" in case else
                          ["forward", "pivot"])
                for phase in phases:
                    primitive = ("straight" if phase == "forward" else "pivot")
                    signatures.add(_signature({
                        "primitive": primitive,
                        "mu": case.get("mu", 0.55),
                        "slope_deg": case.get("slope_deg", (0.0, 0.0)),
                        "extension": case.get("extension", case.get("extension_ratio", 0.0)),
                        "payload_kg": case.get("payload_kg", 0.0),
                        "linear": case.get("linear", case.get("linear_speed_mps", 0.0)),
                        "angular": case.get("angular", case.get("turn_rate_rps", 0.0)),
                    }))
        for row in content.get("rows", []) if isinstance(content, dict) else []:
            phase = row.get("phase", "pivot")
            signatures.add(_signature({
                "primitive": "straight" if phase == "forward" else phase,
                "mu": row.get("mu", 0.55),
                "slope_deg": (row.get("slope_x_deg", 0.0),
                              row.get("slope_y_deg", 0.0)),
                "extension": row.get("extension_ratio", 0.0),
                "payload_kg": row.get("payload_kg", 0.0),
                "linear": row.get("linear_speed_mps", 0.0),
                "angular": row.get("turn_rate_rps", 0.0),
            }))
        for record in content.get("records", []) if isinstance(content, dict) else []:
            for primitive in ("straight", "pivot"):
                signatures.add(_signature({
                    "primitive": primitive,
                    "mu": record.get("mu", 0.55),
                    "slope_deg": (record.get("slope_x_deg", 0.0),
                                  record.get("slope_y_deg", 0.0)),
                    "extension": record.get("extension_ratio", 0.0),
                    "payload_kg": record.get("payload_kg", 0.0),
                    "linear": record.get("linear_speed_mps", 0.0),
                    "angular": record.get("turn_rate_rps", 0.0),
                }))
        if path.name == "turning_dynamics.json":
            for trial in content.get("trials", {}).values():
                linear = float(trial["linear_command_mps"])
                angular = float(trial["yaw_command_rps"])
                primitive = "pivot" if abs(linear) < 1e-12 else "curve"
                signatures.add(_signature({
                    "primitive": primitive, "mu": 0.55,
                    "slope_deg": (0.0, 0.0),
                    "extension": trial["arm_extension"],
                    "payload_kg": trial["payload_kg"],
                    "linear": linear, "angular": angular,
                }))
    return signatures, hashes


def _draw_case(rng, band, primitive, index):
    ranges = {
        "safe_candidate": {
            "mu": (.72, .98), "slope": (0.0, 3.0), "extension": (.15, .55),
            "payload": (.02, .10), "linear": (.08, .16),
            "radius": (.42, .70), "pivot": (.32, .52),
        },
        "boundary_candidate": {
            "mu": (.50, .78), "slope": (2.5, 7.5), "extension": (.45, .82),
            "payload": (.07, .18), "linear": (.14, .22),
            "radius": (.26, .42), "pivot": (.55, .78),
        },
        "stress_candidate": {
            "mu": (.32, .58), "slope": (6.0, 11.0), "extension": (.70, .98),
            "payload": (.12, .24), "linear": (.18, .28),
            "radius": (.16, .28), "pivot": (.82, 1.15),
        },
    }[band]
    slope_magnitude = rng.uniform(*ranges["slope"])
    slope_angle = rng.uniform(-np.pi, np.pi)
    slope = (slope_magnitude * np.cos(slope_angle),
             slope_magnitude * np.sin(slope_angle))
    direction = -1.0 if index % 2 else 1.0
    linear = 0.0
    angular = 0.0
    radius = None
    if primitive == "straight":
        linear = rng.uniform(*ranges["linear"])
    elif primitive == "pivot":
        angular = direction * rng.uniform(*ranges["pivot"])
    else:
        linear = rng.uniform(*ranges["linear"])
        radius = rng.uniform(*ranges["radius"])
        if band == "stress_candidate":
            radius = max(radius, linear / 1.15)
        angular = direction * linear / radius
    case = {
        "name": f"H{index:03d}",
        "design_band": band,
        "primitive": primitive,
        "mu": round(float(rng.uniform(*ranges["mu"])), 4),
        "slope_deg": [round(float(slope[0]), 4), round(float(slope[1]), 4)],
        "extension": round(float(rng.uniform(*ranges["extension"])), 4),
        "payload_kg": round(float(rng.uniform(*ranges["payload"])), 4),
        "linear": round(float(linear), 4),
        "angular": round(float(angular), 4),
        "turn_radius_m": (None if radius is None else
                          round(float(abs(linear / angular)), 4)),
        "nominal_motion_duration_s": MOTION_DURATION_S,
    }
    return case


def _generate_cases(prior):
    rng = np.random.default_rng(SEED)
    design = {
        "safe_candidate": (["straight"] * 8 + ["curve"] * 16 + ["pivot"] * 12),
        "boundary_candidate": (["straight"] * 8 + ["curve"] * 16 + ["pivot"] * 12),
        "stress_candidate": (["straight"] * 8 + ["curve"] * 24 + ["pivot"] * 16),
    }
    cases = []
    used = set(prior)
    index = 1
    for band, primitives in design.items():
        primitives = list(primitives)
        rng.shuffle(primitives)
        for primitive in primitives:
            for _ in range(1000):
                case = _draw_case(rng, band, primitive, index)
                signature = _signature(case)
                if signature not in used:
                    used.add(signature)
                    cases.append(case)
                    index += 1
                    break
            else:
                raise RuntimeError("could not generate a non-overlapping holdout case")
    return cases


def freeze_protocol():
    DATA.mkdir(parents=True, exist_ok=True)
    if PROTOCOL.exists():
        digest = _sha256(PROTOCOL)
        recorded = PROTOCOL_HASH.read_text(encoding="ascii").strip()
        if digest != recorded:
            raise RuntimeError("independent protocol hash mismatch; refusing to run")
        return json.loads(PROTOCOL.read_text(encoding="utf-8")), digest
    prior, hashes = _prior_signatures()
    cases = _generate_cases(prior)
    overlap = [case["name"] for case in cases if _signature(case) in prior]
    if overlap:
        raise RuntimeError(f"holdout overlaps prior data: {overlap}")
    protocol = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "outcomes_observed_before_freeze": False,
        "random_seed": SEED,
        "scope": "independent MuJoCo safety holdout; no hardware evidence",
        "prior_artifact_sha256": hashes,
        "prior_parameter_signature_count": len(prior),
        "exact_parameter_overlap_count": 0,
        "case_count": len(cases),
        "design_band_counts": dict(Counter(case["design_band"] for case in cases)),
        "primitive_counts": dict(Counter(case["primitive"] for case in cases)),
        "dimensions": ["friction", "slope_x", "slope_y", "payload",
                       "arm_extension", "linear_speed", "turn_rate", "turn_radius"],
        "measured_safe_definition": THRESHOLDS,
        "methods": {
            "nominal_b4": "deterministic B4 at full nominal command",
            "fixed_low": f"all cases executed at a fixed {FIXED_LOW_SCALE:.2f} speed scale",
            "ub4_search": f"fastest feasible scale in {list(SPEED_SCALES)}",
        },
        "formal_sample_rule": {
            "minimum_total_primitives": 60,
            "minimum_measured_unsafe_primitives": 35,
            "reason": "with zero false-safe cases, 35 unsafe cases give a two-sided Wilson 95% upper bound below 0.10",
        },
        "cases": cases,
    }
    PROTOCOL.write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    digest = _sha256(PROTOCOL)
    PROTOCOL_HASH.write_text(digest + "\n", encoding="ascii")
    return protocol, digest


def _route(profile, case):
    primitive = case["primitive"]
    if primitive == "straight":
        return float(case["linear"]) * MOTION_DURATION_S, 0.0, False
    achieved = profile.achieved_turn_rate(abs(float(case["angular"])))
    delta = np.sign(float(case["angular"])) * achieved * MOTION_DURATION_S
    if primitive == "pivot":
        return 0.0, float(delta), True
    return float(case["linear"]) * MOTION_DURATION_S, float(delta), False


def _is_safe(measured):
    return bool(
        not measured.get("numerical_instability", False) and
        measured["measured_p05_min_wheel_load_fraction"] >=
        THRESHOLDS["minimum_p05_wheel_load_fraction"] and
        measured["measured_peak_lateral_slip_mps"] <=
        THRESHOLDS["maximum_lateral_slip_mps"] and
        measured["measured_contact_loss_s"] <=
        THRESHOLDS["maximum_persistent_contact_loss_wheel_s"])


def _failed_measurement(reason):
    """Represent a detected MuJoCo reset/non-finite state as an unsafe outcome."""
    return {
        "samples": 0,
        "measured_p05_min_wheel_load_fraction": 0.0,
        "measured_p01_min_wheel_load_fraction": 0.0,
        "measured_median_min_wheel_load_fraction": 0.0,
        "measured_peak_lateral_slip_mps": 10.0,
        "measured_peak_abs_roll_deg": 180.0,
        "measured_peak_abs_pitch_deg": 180.0,
        "sampled_zero_contact_s_legacy": 0.0,
        "measured_contact_loss_s": 1.0,
        "raw_zero_contact_s": 1.0,
        "raw_contact_open_count": 0,
        "persistent_contact_loss_events": 1,
        "max_wheel_clearance_m": 1.0,
        "wheel_load_p01_n": {wheel: None for wheel in ("fl", "fr", "rl", "rr")},
        "wheel_load_p05_n": {wheel: None for wheel in ("fl", "fr", "rl", "rr")},
        "numerical_instability": True,
        "failure_reason": str(reason),
    }


def _command_for_assessment(profile, case, assessment, scale):
    primitive = case["primitive"]
    if primitive == "straight":
        return float(case["linear"]) * scale, 0.0
    if primitive == "pivot":
        return 0.0, float(case["angular"]) * scale
    # Preserve the nominal curve radius in achieved rather than commanded yaw.
    desired_yaw = abs(float(assessment.achieved_turn_rate_rps))
    command = (profile.turn_response_deadzone_rps +
               desired_yaw / max(profile.turn_response_slope, 1e-9))
    return float(case["linear"]) * scale, np.sign(float(case["angular"])) * command


def _execute_fresh(case, scale, distance, delta_yaw, pivot):
    env, profile = _prepared_env(case)
    try:
        scaled = replace(
            profile, uncertainty_enabled=True,
            nominal_speed_mps=profile.nominal_speed_mps * float(scale),
            nominal_turn_rate_rps=profile.nominal_turn_rate_rps * float(scale))
        assessment = scaled.assess_primitive(distance, delta_yaw, pivot=pivot)
        linear, angular = _command_for_assessment(profile, case, assessment, scale)
        try:
            measured = _run_motion(
                env, linear, angular, duration_s=float(assessment.duration_s))
            measured["numerical_instability"] = False
            measured["failure_reason"] = None
        except RuntimeError as exc:
            measured = _failed_measurement(exc)
        return measured, assessment, linear, angular
    finally:
        env.close_visual()


def _measurement_fields(prefix, measured):
    return {
        f"{prefix}_measured_safe": _is_safe(measured),
        f"{prefix}_p05_min_load_fraction": float(
            measured["measured_p05_min_wheel_load_fraction"]),
        f"{prefix}_p01_min_load_fraction": float(
            measured["measured_p01_min_wheel_load_fraction"]),
        f"{prefix}_peak_lateral_slip_mps": float(
            measured["measured_peak_lateral_slip_mps"]),
        f"{prefix}_persistent_contact_loss_wheel_s": float(
            measured["measured_contact_loss_s"]),
        f"{prefix}_raw_contact_open_count": int(
            measured["raw_contact_open_count"]),
        f"{prefix}_max_wheel_ground_gap_m": float(
            measured["max_wheel_clearance_m"]),
        f"{prefix}_numerical_instability": bool(
            measured.get("numerical_instability", False)),
        f"{prefix}_failure_reason": measured.get("failure_reason"),
    }


def _wilson(successes, trials, z=1.959963984540054):
    if trials <= 0:
        return [None, None]
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    half = z * np.sqrt(p * (1.0 - p) / trials +
                       z * z / (4.0 * trials * trials)) / denominator
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def _confusion(rows, accepted_key, safe_key):
    accepted = np.asarray([row[accepted_key] for row in rows], dtype=bool)
    safe = np.asarray([row[safe_key] for row in rows], dtype=bool)
    false_safe = int(np.count_nonzero(accepted & ~safe))
    false_reject = int(np.count_nonzero(~accepted & safe))
    accepted_count = int(np.count_nonzero(accepted))
    unsafe_count = int(np.count_nonzero(~safe))
    return {
        "accepted_count": accepted_count,
        "measured_safe_count": int(np.count_nonzero(safe)),
        "measured_unsafe_count": unsafe_count,
        "false_safe_count": false_safe,
        "false_reject_count": false_reject,
        "false_safe_rate_among_measured_unsafe": (
            float(false_safe / unsafe_count) if unsafe_count else None),
        "false_safe_rate_wilson_95ci": _wilson(false_safe, unsafe_count),
        "unsafe_execution_rate_among_accepted": (
            float(false_safe / accepted_count) if accepted_count else None),
    }


def _summarize(rows, protocol):
    nominal_safe = np.asarray([row["nominal_measured_safe"] for row in rows], dtype=bool)
    b4 = _confusion(rows, "b4_accepts", "nominal_measured_safe")
    fixed = _confusion(rows, "fixed_low_accepts", "fixed_low_measured_safe")
    ub4 = _confusion(rows, "ub4_accepts", "ub4_measured_safe")
    nominal_ub4 = _confusion(rows, "nominal_ub4_accepts", "nominal_measured_safe")
    accepted_rows = [row for row in rows if row["ub4_accepts"]]
    load_coverage = float(np.mean([
        row["ub4_p05_min_load_fraction"] + 1e-12 >=
        row["ub4_predicted_lower_load_fraction"] for row in accepted_rows
    ])) if accepted_rows else 0.0
    slip_coverage = float(np.mean([
        row["ub4_peak_lateral_slip_mps"] <=
        row["ub4_predicted_upper_slip_mps"] + 1e-12 for row in accepted_rows
    ])) if accepted_rows else 0.0
    selected = [row["ub4_selected_scale"] for row in accepted_rows]
    active = Counter(row["ub4_active_constraint"] for row in rows)
    summary = {
        "primitive_count": len(rows),
        "nominal_measured_safe_count": int(np.count_nonzero(nominal_safe)),
        "nominal_measured_unsafe_count": int(np.count_nonzero(~nominal_safe)),
        "outcome_by_design_band": {
            band: {
                "count": len(subset),
                "safe": int(sum(row["nominal_measured_safe"] for row in subset)),
                "unsafe": int(sum(not row["nominal_measured_safe"] for row in subset)),
            }
            for band in protocol["design_band_counts"]
            for subset in [[row for row in rows if row["design_band"] == band]]
        },
        "methods": {
            "nominal_b4": b4,
            "fixed_low": fixed,
            "nominal_ub4": nominal_ub4,
            "ub4_search": ub4,
        },
        "ub4_search": {
            "recovered_from_b4_rejection_count": int(sum(
                (not row["b4_accepts"]) and row["ub4_accepts"] and
                row["ub4_measured_safe"] for row in rows)),
            "recovered_from_nominal_ub4_rejection_count": int(sum(
                (not row["nominal_ub4_accepts"]) and row["ub4_accepts"] and
                row["ub4_measured_safe"] for row in rows)),
            "mean_selected_scale": float(np.mean(selected)) if selected else None,
            "median_execution_time_multiplier": float(np.median([
                row["ub4_duration_s"] / MOTION_DURATION_S for row in accepted_rows
            ])) if accepted_rows else None,
            "accepted_above_fixed_low_count": int(sum(
                row["ub4_selected_scale"] > FIXED_LOW_SCALE for row in accepted_rows)),
            "selected_scale_counts": dict(Counter(
                f"{value:.2f}" for value in selected)),
            "active_constraint_counts": dict(active),
            "load_lower_bound_coverage": load_coverage,
            "slip_upper_bound_coverage": slip_coverage,
        },
    }
    formal = protocol["formal_sample_rule"]
    checks = {
        "protocol_frozen_before_outcomes": bool(
            not protocol["outcomes_observed_before_freeze"]),
        "no_exact_parameter_overlap": protocol["exact_parameter_overlap_count"] == 0,
        "at_least_60_primitives": len(rows) >= formal["minimum_total_primitives"],
        "contains_safe_cases": summary["nominal_measured_safe_count"] >= 20,
        "contains_at_least_35_unsafe_cases": (
            summary["nominal_measured_unsafe_count"] >=
            formal["minimum_measured_unsafe_primitives"]),
        "all_three_primitive_types": len({row["primitive"] for row in rows}) == 3,
        "ub4_false_safe_not_worse_than_b4": (
            ub4["false_safe_count"] <= b4["false_safe_count"]),
        "ub4_false_safe_not_worse_than_fixed_low": (
            ub4["false_safe_count"] <= fixed["false_safe_count"]),
        "ub4_load_coverage_at_least_0p85": load_coverage >= .85,
        "ub4_slip_coverage_at_least_0p85": slip_coverage >= .85,
        "risk_based_speed_is_not_uniform_low_speed": bool(
            len(set(selected)) >= 2 and
            any(scale > FIXED_LOW_SCALE for scale in selected)),
    }
    summary["checks"] = checks
    summary["passed"] = bool(all(checks.values()))
    return summary


def run(protocol, protocol_hash):
    rows = []
    if CHECKPOINT.exists():
        checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        if checkpoint.get("protocol_sha256") != protocol_hash:
            raise RuntimeError("checkpoint belongs to a different frozen protocol")
        rows = list(checkpoint.get("rows", []))
        expected_prefix = [case["name"] for case in protocol["cases"][:len(rows)]]
        if [row["case"] for row in rows] != expected_prefix:
            raise RuntimeError("checkpoint case order does not match frozen protocol")
        if rows:
            print(f"[independent] resuming after {len(rows)} checkpointed cases",
                  flush=True)
    for index, case in enumerate(protocol["cases"][len(rows):], start=len(rows) + 1):
        env, profile = _prepared_env(case)
        try:
            distance, delta_yaw, pivot = _route(profile, case)
            nominal_profile = replace(profile, uncertainty_enabled=False)
            robust_profile = replace(profile, uncertainty_enabled=True)
            b4 = nominal_profile.assess_primitive(distance, delta_yaw, pivot=pivot)
            nominal_ub4 = robust_profile.assess_primitive(
                distance, delta_yaw, pivot=pivot)
            selected_scale, selected_prediction = robust_profile.fastest_feasible_primitive(
                distance, delta_yaw, pivot=pivot, speed_scales=SPEED_SCALES)
            nominal_linear, nominal_angular = _command_for_assessment(
                profile, case, nominal_ub4, 1.0)
            try:
                nominal_measured = _run_motion(
                    env, nominal_linear, nominal_angular,
                    duration_s=float(nominal_ub4.duration_s))
                nominal_measured["numerical_instability"] = False
                nominal_measured["failure_reason"] = None
            except RuntimeError as exc:
                nominal_measured = _failed_measurement(exc)
        finally:
            env.close_visual()

        fixed_measured, fixed_prediction, fixed_linear, fixed_angular = _execute_fresh(
            case, FIXED_LOW_SCALE, distance, delta_yaw, pivot)
        ub4_measured, executed_prediction, ub4_linear, ub4_angular = _execute_fresh(
            case, selected_scale, distance, delta_yaw, pivot)
        if abs(executed_prediction.safety_utilization -
               selected_prediction.safety_utilization) > 1e-9:
            raise RuntimeError(f"{case['name']}: adaptive prediction mismatch")

        row = {
            "case": case["name"], "design_band": case["design_band"],
            "primitive": case["primitive"], "mu": case["mu"],
            "slope_x_deg": case["slope_deg"][0],
            "slope_y_deg": case["slope_deg"][1],
            "extension_ratio": case["extension"],
            "payload_kg": case["payload_kg"],
            "linear_command_mps": case["linear"],
            "yaw_command_rps": case["angular"],
            "turn_radius_m": case["turn_radius_m"],
            "b4_accepts": bool(b4.feasible),
            "b4_rho": float(b4.safety_utilization),
            "b4_active_constraint": b4.active_constraint,
            "nominal_ub4_accepts": bool(nominal_ub4.feasible),
            "nominal_ub4_rho": float(nominal_ub4.safety_utilization),
            "fixed_low_accepts": True,
            "fixed_low_scale": FIXED_LOW_SCALE,
            "fixed_low_linear_command_mps": float(fixed_linear),
            "fixed_low_yaw_command_rps": float(fixed_angular),
            "fixed_low_duration_s": float(fixed_prediction.duration_s),
            "ub4_accepts": bool(selected_prediction.feasible),
            "ub4_selected_scale": float(selected_scale),
            "ub4_linear_command_mps": float(ub4_linear),
            "ub4_yaw_command_rps": float(ub4_angular),
            "ub4_duration_s": float(selected_prediction.duration_s),
            "ub4_rho": float(selected_prediction.safety_utilization),
            "ub4_active_constraint": selected_prediction.active_constraint,
            "ub4_predicted_lower_load_fraction": float(
                selected_prediction.conservative_min_load_fraction),
            "ub4_predicted_upper_slip_mps": float(
                selected_prediction.conservative_predicted_slip_mps),
            **_measurement_fields("nominal", nominal_measured),
            **_measurement_fields("fixed_low", fixed_measured),
            **_measurement_fields("ub4", ub4_measured),
        }
        rows.append(row)
        CHECKPOINT.write_text(json.dumps({
            "protocol_sha256": protocol_hash,
            "completed_case_count": len(rows),
            "rows": _plain(rows),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[independent] {index:03d}/{len(protocol['cases'])} "
              f"{case['primitive']} nominal={'safe' if row['nominal_measured_safe'] else 'unsafe'} "
              f"ub4={selected_scale:.2f}/{'safe' if row['ub4_measured_safe'] else 'unsafe'}",
              flush=True)

    summary = _summarize(rows, protocol)
    return {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": protocol["scope"],
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_sha256": protocol_hash,
        "calibration_and_development_frozen_before_test": True,
        "summary": summary,
        "rows": rows,
    }


def _write_outputs(report):
    OUTPUT.write_text(json.dumps(_plain(report), ensure_ascii=False, indent=2),
                      encoding="utf-8")
    with CSV_OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    summary = report["summary"]
    methods = summary["methods"]
    text = f"""# 独立安全—危险工况数据集

日期：{report['created_at']}

协议在观察结果前冻结，SHA256：`{report['protocol_sha256']}`。全部参数组合均与已有标定、开发、外推和旧封存协议做精确签名去重。

## 数据组成

- 原语总数：{summary['primitive_count']}
- 名义速度实测安全：{summary['nominal_measured_safe_count']}
- 名义速度实测危险：{summary['nominal_measured_unsafe_count']}
- 工况维度：摩擦、二维坡度、载荷、机械臂伸距、线速度、角速度和转弯半径

## 策略比较

- 名义B4：误放行 {methods['nominal_b4']['false_safe_count']}，误拒绝 {methods['nominal_b4']['false_reject_count']}。
- 统一0.55倍低速：危险执行 {methods['fixed_low']['false_safe_count']}。
- U-B4速度档搜索：误放行 {methods['ub4_search']['false_safe_count']}，误拒绝 {methods['ub4_search']['false_reject_count']}，平均速度档 {summary['ub4_search']['mean_selected_scale']}。
- U-B4轮载下界覆盖率：{summary['ub4_search']['load_lower_bound_coverage']:.3f}。
- U-B4侧滑上界覆盖率：{summary['ub4_search']['slip_upper_bound_coverage']:.3f}。
- 从名义U-B4拒绝中恢复的安全动作：{summary['ub4_search']['recovered_from_nominal_ub4_rejection_count']}。

## 阶段验收

总体验收：{'通过' if summary['passed'] else '未通过'}。

```json
{json.dumps(summary['checks'], ensure_ascii=False, indent=2)}
```
"""
    REPORT.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    protocol, digest = freeze_protocol()
    print(json.dumps({
        "protocol": str(PROTOCOL), "sha256": digest,
        "case_count": protocol["case_count"],
        "design_band_counts": protocol["design_band_counts"],
        "primitive_counts": protocol["primitive_counts"],
        "exact_parameter_overlap_count": protocol["exact_parameter_overlap_count"],
    }, ensure_ascii=False, indent=2))
    if args.freeze_only:
        return
    report = run(protocol, digest)
    _write_outputs(report)
    print(json.dumps({"output": str(OUTPUT), "csv": str(CSV_OUTPUT),
                      **report["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
