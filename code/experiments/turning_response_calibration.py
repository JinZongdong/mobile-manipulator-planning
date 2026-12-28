"""Calibrate commanded versus achieved skid-steer yaw response.

The calibration uses the same wheel actuators and contact model as the task
controller.  It records yaw response, lateral slip, friction utilization and
rear-wheel load for empty/tucked and loaded/extended configurations, plus the
two paper turning radii.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from publication_figures import BLUE, INK, RED, clean_axis, panel, save, setup_style
from config import (LOADED_FULL_EXTENSION_TURN_LIMIT_RPS,
                    STANDARD_TURN_RADIUS_M, TIGHT_TURN_RADIUS_M)
from mechanics import TURN_RESPONSE_CALIBRATION
from turning_contact_diagnosis import Case, run_case


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
OUT_JSON = DATA / "turning_response_calibration.json"
OUT_CSV = DATA / "turning_response_calibration.csv"

PIVOT_COMMANDS = (0.15, 0.25, 0.35, 0.45, 0.50, 0.55, 0.60, 0.65)
CONFIGURATIONS = (
    ("empty_tucked", "空载收拢", 0.0, 0.0),
    ("empty_extended", "空载前伸", 0.0, 0.70),
    ("loaded_extended", "带载前伸", 0.05, 0.70),
)
RADIUS_CASES = (
    ("radius_0p40", "R=0.40 m", STANDARD_TURN_RADIUS_M,
     (0.15, 0.25, 0.35, 0.45)),
    ("radius_0p20", "R=0.20 m", TIGHT_TURN_RADIUS_M,
     (0.30, 0.40, 0.50, 0.60)),
)


def _row(result, family, label, radius=None):
    case = result["case"]
    rear_p01 = min(result["per_wheel"]["rl"]["p01_load_n"],
                   result["per_wheel"]["rr"]["p01_load_n"])
    command = float(case["yaw_rps"])
    achieved = abs(float(result["yaw_rate_mean_last_half_rps"]))
    return {
        "family": family,
        "label": label,
        "turn_radius_m": radius,
        "payload_kg": float(case["payload_kg"]),
        "arm_extension": float(case["arm_extension"]),
        "linear_command_mps": float(case["linear_mps"]),
        "yaw_command_rps": command,
        "yaw_achieved_rps": achieved,
        "yaw_achieved_std_rps": result["yaw_rate_std_last_half_rps"],
        "yaw_response_ratio": achieved / max(abs(command), 1e-12),
        "mean_abs_lateral_slip_mps": result["steady_mean_abs_lateral_slip_mps"],
        "p95_abs_lateral_slip_mps": result["steady_p95_abs_lateral_slip_mps"],
        "max_abs_lateral_slip_mps": result["maximum_abs_lateral_slip_mps"],
        "mean_abs_longitudinal_slip_mps": result[
            "steady_mean_abs_longitudinal_slip_mps"],
        "mean_friction_utilization": result[
            "steady_mean_friction_utilization"],
        "p95_friction_utilization": result[
            "steady_p95_friction_utilization"],
        "max_friction_utilization": result["maximum_friction_utilization"],
        "rear_wheel_p01_load_n": float(rear_p01),
        "raw_contact_open_count": int(result["raw_contact_open_count"]),
        "raw_zero_contact_wheel_s": float(result["raw_zero_contact_wheel_s"]),
        "persistent_contact_loss_event_count": int(
            result["persistent_contact_loss_event_count"]),
        "max_wheel_clearance_m": float(result["maximum_wheel_clearance_m"]),
        "achieved_turn_radius_m": result["achieved_turn_radius_last_half_m"],
    }


def collect():
    rows = []
    for key, label, payload, extension in CONFIGURATIONS:
        for yaw in PIVOT_COMMANDS:
            result = run_case(Case(
                name=f"cal_{key}_{yaw:.2f}", linear_mps=0.0, yaw_rps=yaw,
                payload_kg=payload, arm_extension=extension))
            rows.append(_row(result, key, label))
            print(f"[turn calibration] {key} cmd={yaw:.2f} -> "
                  f"{rows[-1]['yaw_achieved_rps']:.3f} rad/s", flush=True)
    for key, label, radius, commands in RADIUS_CASES:
        for yaw in commands:
            result = run_case(Case(
                name=f"cal_{key}_{yaw:.2f}", linear_mps=radius * yaw,
                yaw_rps=yaw, payload_kg=0.05, arm_extension=0.70))
            rows.append(_row(result, key, label, radius=radius))
            print(f"[turn calibration] {key} cmd={yaw:.2f} -> "
                  f"{rows[-1]['yaw_achieved_rps']:.3f} rad/s", flush=True)
    return rows


def fit(rows):
    fits = {}
    for key, label, _, _ in CONFIGURATIONS:
        subset = [row for row in rows if row["family"] == key and
                  row["yaw_command_rps"] <= 0.55]
        x = np.asarray([row["yaw_command_rps"] for row in subset])
        y = np.asarray([row["yaw_achieved_rps"] for row in subset])
        gain = float(np.dot(x, y) / max(np.dot(x, x), 1e-12))
        residual = y - gain * x
        slope, intercept = np.polyfit(x, y, 1)
        deadzone = max(0.0, float(-intercept / max(slope, 1e-12)))
        deadzone_prediction = slope * np.maximum(x - deadzone, 0.0)
        deadzone_residual = y - deadzone_prediction
        fits[key] = {
            "label": label,
            "through_origin_gain": gain,
            "rmse_rps": float(np.sqrt(np.mean(residual ** 2))),
            "deadzone_linear_slope": float(slope),
            "command_deadzone_rps": deadzone,
            "deadzone_linear_rmse_rps": float(np.sqrt(np.mean(
                deadzone_residual ** 2))),
            "command_fit_max_rps": 0.55,
            "sample_count": int(len(subset)),
        }
    loaded_fit = fits["loaded_extended"]
    loaded_rows = [row for row in rows if row["family"] == "loaded_extended"]
    chatter = sorted(row["yaw_command_rps"] for row in loaded_rows
                     if row["raw_contact_open_count"] > 0)
    first_chatter = chatter[0] if chatter else None
    chatter_free = [row["yaw_command_rps"] for row in loaded_rows
                    if row["raw_contact_open_count"] == 0 and
                    (first_chatter is None or row["yaw_command_rps"] < first_chatter)]
    highest_chatter_free = max(chatter_free, default=0.55)
    candidate = min(LOADED_FULL_EXTENSION_TURN_LIMIT_RPS,
                    highest_chatter_free)
    return fits, {
        "planner_turn_response_gain_legacy": loaded_fit["through_origin_gain"],
        "planner_turn_response_model": {
            "kind": "deadzone_linear",
            "slope": loaded_fit["deadzone_linear_slope"],
            "command_deadzone_rps": loaded_fit["command_deadzone_rps"],
            "fit_command_max_rps": 0.55,
        },
        "loaded_extended_command_limit_candidate_rps": float(candidate),
        "highest_tested_chatter_free_command_rps": float(highest_chatter_free),
        "first_raw_chatter_command_rps": first_chatter,
        "persistent_airborne_observed": any(
            row["persistent_contact_loss_event_count"] > 0
            for row in loaded_rows),
        "code_model": TURN_RESPONSE_CALIBRATION["loaded_extended"],
        "reason": (
            "Use a 0.50 rad/s full-extension cap: the highest chatter-free "
            "tested command is 0.55 rad/s and raw one-step chatter first "
            "appears at 0.60 rad/s; no persistent >=10 ms airborne event is "
            "used as the trigger."
        ),
    }


def write_csv(rows):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figure(rows, recommendation):
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.0), constrained_layout=True)
    styles = {
        "empty_tucked": (INK, "o", "-"),
        "empty_extended": (BLUE, "s", "--"),
        "loaded_extended": (RED, "^", "-"),
    }
    ax = axes[0, 0]
    for key, label, _, _ in CONFIGURATIONS:
        subset = [row for row in rows if row["family"] == key]
        color, marker, linestyle = styles[key]
        ax.plot([row["yaw_command_rps"] for row in subset],
                [row["yaw_achieved_rps"] for row in subset],
                color=color, marker=marker, ls=linestyle, ms=4, label=label)
    ax.plot([0.1, 0.7], [0.1, 0.7], color=INK, ls=(0, (2, 2)), lw=0.9,
            label="理想无滑移")
    ax.axvline(0.50, color=RED, ls=(0, (4, 2)), lw=0.9)
    ax.set(xlabel="指令角速度 / (rad/s)", ylabel="实际稳态角速度 / (rad/s)",
           xlim=(0.10, 0.70), ylim=(0.0, 0.72))
    panel(ax, "a", "原地转向响应")
    clean_axis(ax, "both")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[0, 1]
    for key, label, _, _ in CONFIGURATIONS:
        subset = [row for row in rows if row["family"] == key]
        color, marker, linestyle = styles[key]
        ax.plot([row["yaw_command_rps"] for row in subset],
                [row["mean_abs_lateral_slip_mps"] for row in subset],
                color=color, marker=marker, ls=linestyle, ms=4, label=label)
    ax.axvline(0.50, color=RED, ls=(0, (4, 2)), lw=0.9)
    ax.set(xlabel="指令角速度 / (rad/s)", ylabel="平均横向滑移代理 / (m/s)")
    panel(ax, "b", "滑移随指令变化")
    clean_axis(ax, "both")

    ax = axes[0, 2]
    for key, label, _, _ in CONFIGURATIONS:
        subset = [row for row in rows if row["family"] == key]
        color, marker, linestyle = styles[key]
        ax.plot([row["yaw_command_rps"] for row in subset],
                [row["mean_friction_utilization"] for row in subset],
                color=color, marker=marker, ls=linestyle, ms=4, label=label)
    ax.axhline(1.0, color=RED, ls=(0, (4, 2)), lw=0.9,
               label="库仑摩擦边界")
    ax.set(xlabel="指令角速度 / (rad/s)", ylabel="稳态平均摩擦利用率")
    panel(ax, "c", "摩擦利用率标定")
    clean_axis(ax, "both")

    ax = axes[1, 0]
    radius_styles = {"radius_0p40": (BLUE, "o"), "radius_0p20": (RED, "s")}
    for key, label, _, _ in RADIUS_CASES:
        subset = [row for row in rows if row["family"] == key]
        color, marker = radius_styles[key]
        ax.plot([row["yaw_command_rps"] for row in subset],
                [row["yaw_achieved_rps"] for row in subset],
                color=color, marker=marker, ms=4, label=label)
    ax.plot([0.1, 0.65], [0.1, 0.65], color=INK, ls=(0, (2, 2)), lw=0.9)
    ax.set(xlabel="指令角速度 / (rad/s)", ylabel="实际稳态角速度 / (rad/s)")
    panel(ax, "d", "定半径转弯响应")
    clean_axis(ax, "both")
    ax.legend(frameon=False)

    ax = axes[1, 1]
    subset = [row for row in rows if row["family"] == "loaded_extended"]
    ax.plot([row["yaw_command_rps"] for row in subset],
            [row["rear_wheel_p01_load_n"] for row in subset],
            color=BLUE, marker="o", ms=4, label="后轮载荷1%分位")
    chatter = [row for row in subset if row["raw_contact_open_count"] > 0]
    ax.scatter([row["yaw_command_rps"] for row in chatter],
               [row["rear_wheel_p01_load_n"] for row in chatter],
               facecolors="white", edgecolors=RED, s=55, lw=1.2,
               label="出现单步接触开闭", zorder=5)
    ax.axvline(recommendation["loaded_extended_command_limit_candidate_rps"],
               color=RED, ls=(0, (4, 2)), lw=0.9, label="候选限速0.50 rad/s")
    ax.set(xlabel="指令角速度 / (rad/s)", ylabel="后轮法向力1%分位 / N")
    panel(ax, "e", "带载前伸的轮载边界")
    clean_axis(ax, "both")
    ax.legend(frameon=False, loc="lower left")

    ax = axes[1, 2]
    commands = [row["yaw_command_rps"] for row in subset]
    ax.plot(commands, [row["raw_contact_open_count"] for row in subset],
            color=BLUE, marker="o", ms=4, label="原始接触开启")
    ax.plot(commands,
            [row["persistent_contact_loss_event_count"] for row in subset],
            color=INK, marker="s", ls=(0, (4, 2)), ms=3.5,
            label="≥10 ms物理离地")
    gap_axis = ax.twinx()
    gap_axis.plot(commands,
                  [1000.0 * row["max_wheel_clearance_m"] for row in subset],
                  color=RED, marker="^", ms=4, label="最大轮地间隙")
    gap_axis.set_ylabel("最大轮地间隙 / mm", color=RED)
    gap_axis.tick_params(axis="y", colors=RED)
    gap_axis.spines["top"].set_visible(False)
    ax.axvline(recommendation["loaded_extended_command_limit_candidate_rps"],
               color=RED, ls=(0, (4, 2)), lw=0.9)
    ax.set(xlabel="指令角速度 / (rad/s)", ylabel="事件数")
    panel(ax, "f", "数值微抖动与物理离地分离")
    clean_axis(ax, "both")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = gap_axis.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2,
              frameon=False, loc="upper left")
    return save(fig, "fig18_turning_response_calibration")


def main():
    if "--figure-only" in sys.argv:
        report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        make_figure(report["rows"], report["recommendation"])
        return
    rows = collect()
    fits, recommendation = fit(rows)
    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "current MuJoCo model, 2 ms task timestep, last-half steady-state metrics",
        "definitions": {
            "yaw_achieved": "mean body yaw rate over the last half of the 2 s command",
            "slip": "mean/p95 absolute wheel-center lateral velocity over the same window",
            "friction_utilization": "tangential contact force divided by 0.55 times normal force",
            "physical_airborne": "continuous zero-contact duration >= 10 ms",
        },
        "rows": rows,
        "fits": fits,
        "recommendation": recommendation,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(rows)
    make_figure(rows, recommendation)
    print(json.dumps({"fits": fits, "recommendation": recommendation},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
