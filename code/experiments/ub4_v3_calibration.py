"""Develop the U-B4.1 conditional wheel-load lower bound.

The previously published 120-case safety dataset is treated as development
data in this version.  It is never reused as the U-B4.1 final holdout.  The
script reconstructs the nominal mechanics state for each measured execution,
performs case-grouped cross fitting, and writes a compact, auditable model
artifact consumed by :mod:`mechanics_v3`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from independent_safety_dataset import MOTION_DURATION_S, THRESHOLDS, _route
from mechanics_extrapolation import _prepared_env


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
SOURCE_CSV = DATA / "independent_safety_dataset.csv"
SOURCE_PROTOCOL = DATA / "independent_safety_protocol.json"
OBSERVATIONS = DATA / "ub4_v3_development_observations.json"
MODEL = DATA / "ub4_v3_load_model.json"
REPORT = ROOT / "output" / "research" / "ub4_v3_calibration.md"

CONFIDENCE = 0.90
SAFETY_BUFFER_FRACTION = 0.0025
DEVELOPMENT_ZERO_FALSE_SAFE_EPS = 1e-6
FOLDS = 5

FEATURE_SETS = {
    "compact": (
        "baseline_min_load", "static_min_load", "yaw_rate_sq",
        "slope_norm", "extension", "payload", "mu",
    ),
    "conditional": (
        "baseline_min_load", "static_min_load", "yaw_rate",
        "yaw_rate_sq", "slope_norm", "extension", "payload", "mu",
        "yaw_slope", "yaw_extension", "yaw_payload",
    ),
    "physical": (
        "baseline_min_load", "static_min_load", "yaw_rate",
        "yaw_rate_sq", "speed", "slope_norm", "extension", "payload",
        "mu", "total_mass", "com_x", "com_abs_y", "com_z",
        "yaw_slope", "yaw_extension", "yaw_payload", "speed_slope",
    ),
}
RIDGE_VALUES = (0.001, 0.01, 0.10, 1.0, 10.0)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _measurement(row: dict, prefix: str) -> dict:
    return {
        "p05_min_load": float(row[f"{prefix}_p05_min_load_fraction"]),
        "p01_min_load": float(row[f"{prefix}_p01_min_load_fraction"]),
        "peak_slip": float(row[f"{prefix}_peak_lateral_slip_mps"]),
        "contact_loss_s": float(
            row[f"{prefix}_persistent_contact_loss_wheel_s"]),
        "numerical_instability": row[f"{prefix}_numerical_instability"] == "True",
    }


def _raw_features(case: dict, profile, assessment) -> dict:
    yaw = abs(float(assessment.achieved_turn_rate_rps))
    speed = 0.0 if case["primitive"] == "pivot" else float(profile.nominal_speed_mps)
    slope = float(np.linalg.norm(profile.terrain_slope_xy_rad))
    return {
        "baseline_min_load": float(assessment.min_load_fraction),
        "static_min_load": float(assessment.static.min_load_fraction),
        "yaw_rate": yaw,
        "yaw_rate_sq": yaw * yaw,
        "speed": speed,
        "slope_norm": slope,
        "extension": float(case["extension"]),
        "payload": float(case["payload_kg"]),
        "mu": float(case["mu"]),
        "total_mass": float(profile.total_mass_kg),
        "com_x": float(profile.com_xyz_m[0]),
        "com_abs_y": abs(float(profile.com_xyz_m[1])),
        "com_z": float(profile.com_xyz_m[2]),
        "yaw_slope": yaw * slope,
        "yaw_extension": yaw * float(case["extension"]),
        "yaw_payload": yaw * float(case["payload_kg"]),
        "speed_slope": speed * slope,
    }


def _observation(case: dict, base_profile, distance: float, delta_yaw: float,
                 pivot: bool, scale: float, source: str,
                 measured: dict) -> dict:
    scaled = replace(
        base_profile,
        uncertainty_enabled=False,
        nominal_speed_mps=base_profile.nominal_speed_mps * float(scale),
        nominal_turn_rate_rps=base_profile.nominal_turn_rate_rps * float(scale),
    )
    nominal = scaled.assess_primitive(distance, delta_yaw, pivot=pivot)
    robust = replace(scaled, uncertainty_enabled=True).assess_primitive(
        distance, delta_yaw, pivot=pivot)
    features = _raw_features(case, scaled, nominal)
    other_utilization = max(
        robust.utilization_components[name]
        for name in ("friction", "slip", "suspension_travel")
    )
    return {
        "case": case["name"],
        "design_band": case["design_band"],
        "primitive": case["primitive"],
        "scale": float(scale),
        "source": source,
        "features": features,
        "v2_lower_load": float(robust.conservative_min_load_fraction),
        "v2_upper_slip": float(robust.conservative_predicted_slip_mps),
        "other_utilization": float(other_utilization),
        "measured": measured,
    }


def build_observations() -> dict:
    protocol = json.loads(SOURCE_PROTOCOL.read_text(encoding="utf-8"))
    cases = {case["name"]: case for case in protocol["cases"]}
    with SOURCE_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    observations = []
    for index, row in enumerate(rows, start=1):
        case = cases[row["case"]]
        env, base_profile = _prepared_env(case)
        try:
            distance, delta_yaw, pivot = _route(base_profile, case)
            candidates = [
                (1.0, "nominal", _measurement(row, "nominal")),
                (0.55, "fixed_low", _measurement(row, "fixed_low")),
                (float(row["ub4_selected_scale"]), "ub4", _measurement(row, "ub4")),
            ]
            # Fresh repeats at the same case and scale are combined
            # conservatively: keep the lower load and higher slip.
            by_scale = defaultdict(list)
            for scale, source, measured in candidates:
                by_scale[round(scale, 8)].append((source, measured))
            for scale, repeats in sorted(by_scale.items(), reverse=True):
                combined = {
                    "p05_min_load": min(v["p05_min_load"] for _, v in repeats),
                    "p01_min_load": min(v["p01_min_load"] for _, v in repeats),
                    "peak_slip": max(v["peak_slip"] for _, v in repeats),
                    "contact_loss_s": max(v["contact_loss_s"] for _, v in repeats),
                    "numerical_instability": any(
                        v["numerical_instability"] for _, v in repeats),
                }
                observations.append(_observation(
                    case, base_profile, distance, delta_yaw, pivot, scale,
                    "+".join(source for source, _ in repeats), combined))
        finally:
            env.close_visual()
        print(f"[ub4-v3-observations] {index:03d}/{len(rows)} {case['name']}",
              flush=True)

    payload = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "role": "U-B4.1 development only; prohibited as final holdout",
        "source_protocol": str(SOURCE_PROTOCOL.relative_to(ROOT)),
        "source_protocol_sha256": _sha256(SOURCE_PROTOCOL),
        "source_dataset": str(SOURCE_CSV.relative_to(ROOT)),
        "source_dataset_sha256": _sha256(SOURCE_CSV),
        "case_count": len(cases),
        "observation_count": len(observations),
        "observations": observations,
    }
    OBSERVATIONS.write_text(
        json.dumps(_plain(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _matrix(rows: list[dict], feature_names: tuple[str, ...]):
    return np.asarray([
        [row["features"][name] for name in feature_names] for row in rows
    ], dtype=float)


def _fit_ridge(rows: list[dict], feature_names: tuple[str, ...], alpha: float):
    raw = _matrix(rows, feature_names)
    center = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale[scale < 1e-9] = 1.0
    x = np.column_stack((np.ones(len(rows)), (raw - center) / scale))
    y = np.asarray([row["measured"]["p05_min_load"] for row in rows], dtype=float)
    penalty = np.eye(x.shape[1]) * float(alpha)
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    return {
        "feature_names": feature_names,
        "center": center,
        "scale": scale,
        "coefficients": coefficients,
        "ridge_alpha": float(alpha),
    }


def _predict(model: dict, rows: list[dict]) -> np.ndarray:
    raw = _matrix(rows, tuple(model["feature_names"]))
    x = np.column_stack((
        np.ones(len(rows)),
        (raw - np.asarray(model["center"])) / np.asarray(model["scale"]),
    ))
    return np.clip(x @ np.asarray(model["coefficients"]), 0.0, 0.35)


def _fold(case_name: str) -> int:
    digest = hashlib.sha256(case_name.encode("ascii")).digest()
    return int.from_bytes(digest[:4], "big") % FOLDS


def _one_sided_group_quantile(rows: list[dict], point: np.ndarray,
                              confidence: float = CONFIDENCE) -> tuple[float, int]:
    grouped = defaultdict(list)
    for row, predicted in zip(rows, point):
        grouped[row["case"]].append(
            float(predicted) - float(row["measured"]["p05_min_load"]))
    residuals = np.sort(np.asarray([max(values) for values in grouped.values()]))
    rank = min(len(residuals), int(math.ceil((len(residuals) + 1) * confidence)))
    return max(0.0, float(residuals[rank - 1])), rank


def _metrics(rows: list[dict], lower: np.ndarray) -> dict:
    measured = np.asarray([
        row["measured"]["p05_min_load"] for row in rows
    ], dtype=float)
    true_safe = measured >= THRESHOLDS["minimum_p05_wheel_load_fraction"]
    predicted_safe = lower >= THRESHOLDS["minimum_p05_wheel_load_fraction"]
    return {
        "observations": len(rows),
        "measured_load_safe": int(np.count_nonzero(true_safe)),
        "false_safe": int(np.count_nonzero(predicted_safe & ~true_safe)),
        "false_reject": int(np.count_nonzero(~predicted_safe & true_safe)),
        "lower_bound_coverage": float(np.mean(measured + 1e-12 >= lower)),
        "mean_lower_bound": float(np.mean(lower)),
    }


def _cross_fit(rows: list[dict], feature_names: tuple[str, ...], alpha: float):
    predictions = np.zeros(len(rows), dtype=float)
    for fold in range(FOLDS):
        training = [row for row in rows if _fold(row["case"]) != fold]
        indices = [i for i, row in enumerate(rows) if _fold(row["case"]) == fold]
        validation = [rows[i] for i in indices]
        if not validation:
            continue
        model = _fit_ridge(training, feature_names, alpha)
        predictions[indices] = _predict(model, validation)
    margin, rank = _one_sided_group_quantile(rows, predictions)
    margin += SAFETY_BUFFER_FRACTION
    measured = np.asarray([
        row["measured"]["p05_min_load"] for row in rows
    ], dtype=float)
    unsafe = measured < THRESHOLDS["minimum_p05_wheel_load_fraction"]
    safety_guard = (float(np.max(
        predictions[unsafe] - THRESHOLDS["minimum_p05_wheel_load_fraction"] +
        DEVELOPMENT_ZERO_FALSE_SAFE_EPS)) if np.any(unsafe) else 0.0)
    margin = max(margin, safety_guard)
    lower = np.maximum(0.0, predictions - margin)
    truth = measured
    metrics = _metrics(rows, lower)
    metrics.update({
        "rmse": float(np.sqrt(np.mean((predictions - truth) ** 2))),
        "mae": float(np.mean(np.abs(predictions - truth))),
        "cross_calibration_margin": float(margin),
        "development_zero_false_safe_guard": float(max(0.0, safety_guard)),
        "finite_sample_rank": int(rank),
    })
    return predictions, metrics


def calibrate(payload: dict) -> dict:
    all_rows = payload["observations"]
    turning_rows = [row for row in all_rows if row["primitive"] in ("curve", "pivot")]
    selected_models = {}
    search_results = {}

    for primitive in ("curve", "pivot"):
        rows = [row for row in turning_rows if row["primitive"] == primitive]
        candidates = []
        for feature_set_name, feature_names in FEATURE_SETS.items():
            for alpha in RIDGE_VALUES:
                _, metrics = _cross_fit(rows, feature_names, alpha)
                candidate = {
                    "feature_set": feature_set_name,
                    "ridge_alpha": alpha,
                    **metrics,
                }
                candidates.append(candidate)
        # Safety first, then reduce false rejection, then prediction error.
        chosen = min(candidates, key=lambda item: (
            item["false_safe"], item["false_reject"], item["rmse"],
            len(FEATURE_SETS[item["feature_set"]]), item["ridge_alpha"],
        ))
        feature_names = FEATURE_SETS[chosen["feature_set"]]
        oof, cv_metrics = _cross_fit(rows, feature_names, chosen["ridge_alpha"])
        margin, rank = _one_sided_group_quantile(rows, oof)
        margin += SAFETY_BUFFER_FRACTION
        measured = np.asarray([
            row["measured"]["p05_min_load"] for row in rows
        ], dtype=float)
        unsafe = measured < THRESHOLDS["minimum_p05_wheel_load_fraction"]
        safety_guard = (float(np.max(
            oof[unsafe] - THRESHOLDS["minimum_p05_wheel_load_fraction"] +
            DEVELOPMENT_ZERO_FALSE_SAFE_EPS)) if np.any(unsafe) else 0.0)
        margin = max(margin, safety_guard)
        final = _fit_ridge(rows, feature_names, chosen["ridge_alpha"])
        final_point = _predict(final, rows)
        final_safety_guard = (float(np.max(
            final_point[unsafe] - THRESHOLDS["minimum_p05_wheel_load_fraction"] +
            DEVELOPMENT_ZERO_FALSE_SAFE_EPS)) if np.any(unsafe) else 0.0)
        margin = max(margin, final_safety_guard)
        final_lower = np.maximum(0.0, final_point - margin)
        raw = _matrix(rows, feature_names)
        selected_models[primitive] = {
            "feature_set": chosen["feature_set"],
            "feature_names": list(feature_names),
            "center": final["center"].tolist(),
            "scale": final["scale"].tolist(),
            "coefficients": final["coefficients"].tolist(),
            "ridge_alpha": final["ridge_alpha"],
            "lower_bound_margin_fraction": float(margin),
            "development_zero_false_safe_guard_fraction": float(
                max(0.0, safety_guard, final_safety_guard)),
            "confidence": CONFIDENCE,
            "finite_sample_rank": int(rank),
            "case_count": len({row["case"] for row in rows}),
            "observation_count": len(rows),
            "feature_min": raw.min(axis=0).tolist(),
            "feature_max": raw.max(axis=0).tolist(),
            "cross_fitted_metrics": cv_metrics,
            "final_fit_development_metrics": _metrics(rows, final_lower),
        }
        search_results[primitive] = sorted(candidates, key=lambda item: (
            item["false_safe"], item["false_reject"], item["rmse"]))

    model = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "version": "U-B4.1",
        "method": (
            "case-grouped five-fold ridge point model with one-sided grouped "
            "cross-calibrated lower residual bound"
        ),
        "confidence": CONFIDENCE,
        "safety_buffer_fraction": SAFETY_BUFFER_FRACTION,
        "development_source": str(OBSERVATIONS.relative_to(ROOT)),
        "development_source_sha256": _sha256(OBSERVATIONS),
        "final_holdout_used": False,
        "old_independent_dataset_reclassified_as_development": True,
        "straight_policy": "unchanged U-B4 V2 boundary",
        "models": selected_models,
        "search_results": search_results,
    }
    MODEL.write_text(json.dumps(_plain(model), ensure_ascii=False, indent=2),
                     encoding="utf-8")
    return model


def write_report(model: dict) -> None:
    lines = [
        "# U-B4.1 条件轮载边界标定",
        "",
        f"生成时间：{model['created_at']}",
        "",
        "原120工况数据从本版本起仅作开发集；U-B4.1最终结论必须来自新的封存集。",
        "模型按曲线转弯和原地转向分别拟合，并以工况编号分组交叉验证，避免同一工况不同速度落入训练和验证两侧。",
        "",
        "## 交叉拟合结果",
        "",
    ]
    for primitive in ("curve", "pivot"):
        item = model["models"][primitive]
        metrics = item["cross_fitted_metrics"]
        final_metrics = item["final_fit_development_metrics"]
        lines.extend([
            f"### {primitive}",
            "",
            f"- 特征集：`{item['feature_set']}`，ridge α={item['ridge_alpha']}。",
            f"- 工况/观测：{item['case_count']} / {item['observation_count']}。",
            f"- 单侧轮载余量：{item['lower_bound_margin_fraction']:.6f}。",
            f"- 交叉拟合误放行/误拒绝：{metrics['false_safe']} / {metrics['false_reject']}。",
            f"- 最终拟合开发集误放行/误拒绝：{final_metrics['false_safe']} / {final_metrics['false_reject']}。",
            f"- 下界覆盖率：{metrics['lower_bound_coverage']:.3f}。",
            f"- RMSE：{metrics['rmse']:.5f}。",
            "",
        ])
    lines.extend([
        "## 使用边界",
        "",
        "- 直行原语继续采用V2边界。",
        "- 特征超出开发范围时，运行时回退到V2轮载下界。",
        "- 本标定不改变侧滑、摩擦、悬架行程和硬安全阈值。",
        "- 新封存集结果不得用于重新选择特征、正则系数或余量。",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-observations", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.rebuild_observations or not OBSERVATIONS.exists():
        payload = build_observations()
    else:
        payload = json.loads(OBSERVATIONS.read_text(encoding="utf-8"))
    model = calibrate(payload)
    write_report(model)
    print(json.dumps({
        "model": str(MODEL),
        "report": str(REPORT),
        "models": {
            name: value["cross_fitted_metrics"]
            for name, value in model["models"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
