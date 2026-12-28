"""Redraw Figure 03 without changing any frozen model or result data."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import publication_figures as pf
from publication_figures import BLUE, INK, RED, clean_axis, panel, save, setup_style


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "output" / "research" / "figures").exists() and (parent / "models" / "scene.xml").exists():
            return parent
    raise SystemExit("cannot locate project root")


PROJECT = _project_root()
ROOT = Path(__file__).resolve().parent
DATA = PROJECT / "output" / "research" / "data"
SOURCE = DATA / "turning_dynamics.json"
MANIFEST = DATA / "figure03_redraw_manifest.json"
WHEELS = ("fl", "fr", "rl", "rr")
pf.FIG = PROJECT / "output" / "research" / "figures"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    setup_style()
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    trials = data["trials"]
    fig, axes = plt.subplots(3, 2, figsize=(7.6, 8.05),
                             constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=.035, h_pad=.055,
                                    wspace=.055, hspace=.075)

    wheel_style = {
        "fl": (RED, "-"),
        "fr": (BLUE, "--"),
        "rl": (INK, (0, (4, 2))),
        "rr": (BLUE, (0, (1, 1))),
    }
    spans = {}
    load_axes = ((axes[0, 0], "standard_2ms"),
                 (axes[0, 1], "tight_2ms"))
    for ax, key in load_axes:
        trial = trials[key]
        samples = trial["samples"]
        t = np.asarray([row["time_s"] for row in samples], dtype=float)
        t -= t[0]
        phase = trial["phases_s"]
        span = (phase["turn_start"], phase["turn_end"])
        spans[key] = span
        for wheel in WHEELS:
            color, linestyle = wheel_style[wheel]
            ax.plot(t, [row["wheel_load_n"][wheel] for row in samples],
                    color=color, ls=linestyle, label=wheel.upper(), lw=.85)
        predicted = trial["analytical_prediction"]["minimum_wheel_load_n"]
        measured = trial["mujoco_measurement"]["minimum_wheel_load_p05_n"]
        ax.hlines(predicted, *span, color=INK, ls=(0, (3, 2)), lw=1.2,
                  label="解析最小轮载")
        ax.axvspan(*span, color=INK, alpha=.05, zorder=-2)

        # Reserve a data-free strip below zero/minimum-load events.  The note is
        # intentionally outside the curve envelope instead of covering it.
        current_bottom, current_top = ax.get_ylim()
        note_bottom = 7.5 if key == "standard_2ms" else -8.0
        ax.set_ylim(note_bottom, current_top)
        ax.text(.985, .025,
                f"解析预测：{predicted:.1f} N\nMuJoCo p05：{measured:.1f} N",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.35,
                linespacing=1.20,
                bbox=dict(fc="white", ec="0.75", lw=.35, alpha=.96, pad=2.0))
        ax.set_xlabel("时间（s）")

    # Measured slip curves and their analytical steady values.
    slip_specs = (
        ("standard_2ms", INK, (0, (4, 2)), "标准 R=0.40 m"),
        ("tight_2ms", BLUE, "-", "紧转弯 R=0.20 m"),
        ("pivot_2ms", RED, (0, (1, 1)), "原地旋转"),
    )
    direct_labels = []
    for key, color, linestyle, label in slip_specs:
        trial = trials[key]
        samples = trial["samples"]
        t = np.asarray([row["time_s"] for row in samples], dtype=float)
        t -= t[0]
        slip = np.asarray([
            max(abs(value) for value in row["lateral_slip_proxy_mps"].values())
            for row in samples
        ])
        axes[1, 0].plot(t, slip, color=color, ls=linestyle, lw=1.0)
        phase = trial["phases_s"]
        span = (phase["turn_start"], phase["turn_end"])
        predicted = trial["analytical_prediction"]["lateral_slip_mps"]
        axes[1, 0].hlines(predicted, *span, color=color,
                          ls=(0, (2, 2)), lw=.8)
        direct_labels.append((label, predicted, color))

    slip_phase = trials["standard_2ms"]["phases_s"]
    axes[1, 0].axvspan(slip_phase["turn_start"], slip_phase["turn_end"],
                       color=INK, alpha=.05, zorder=-2)
    # Add a blank right-side label lane so no legend hides a measured curve.
    axes[1, 0].set_xlim(-.13, 3.56)
    for label, predicted, color in direct_labels:
        axes[1, 0].plot([2.77, 2.94], [predicted, predicted], color=color,
                        lw=1.15, clip_on=False)
        axes[1, 0].text(2.99, predicted, label, color=color, fontsize=6.25,
                        va="center", ha="left")
    axes[1, 0].text(.985, .035, "实线/虚线：MuJoCo实测\n点线：解析稳态值",
                    transform=axes[1, 0].transAxes, ha="right", va="bottom",
                    fontsize=5.9, color=INK,
                    bbox=dict(fc="white", ec="none", alpha=.90, pad=1.4))
    axes[1, 0].set_xlabel("时间（s）")

    # Timestep convergence for the tight turn.
    convergence = []
    for key in ("tight_ref_0p5ms", "tight_ref_1ms", "tight_2ms"):
        trial = trials[key]
        summary = trial["summary"]
        convergence.append((
            1000 * trial["timestep_s"],
            sum(summary["raw_zero_contact_s"].values()),
            1000 * max(summary["max_wheel_clearance_m"].values()),
        ))
    convergence.sort()
    step_ms = np.asarray([row[0] for row in convergence])
    raw_loss = np.asarray([row[1] for row in convergence])
    clearance_mm = np.asarray([row[2] for row in convergence])
    axes[1, 1].plot(step_ms, raw_loss, color=BLUE, marker="o", ms=3.5,
                    label="原始零接触时长")
    clearance_axis = axes[1, 1].twinx()
    clearance_axis.plot(step_ms, clearance_mm, color=RED, marker="s", ms=3.5,
                        label="最大轮地间隙")
    clearance_axis.set_ylabel("最大间隙（mm）", color=RED, labelpad=7)
    clearance_axis.tick_params(axis="y", colors=RED)
    clearance_axis.spines["top"].set_visible(False)
    axes[1, 1].set_xlabel("物理步长（ms）")

    nominal_keys = ("standard_2ms", "tight_2ms", "pivot_2ms")
    names = ("标准", "紧转弯", "原地")
    x = np.arange(len(nominal_keys))
    width = .36
    load_pred = np.asarray([
        trials[key]["analytical_prediction"]["minimum_wheel_load_fraction"]
        for key in nominal_keys
    ]) * 100
    load_meas = np.asarray([
        trials[key]["mujoco_measurement"]["minimum_wheel_load_p05_fraction"]
        for key in nominal_keys
    ]) * 100
    axes[2, 0].bar(x - width / 2, load_pred, width, color=RED,
                   label="解析预测")
    axes[2, 0].bar(x + width / 2, load_meas, width, color=BLUE,
                   label="MuJoCo p05")

    slip_pred = np.asarray([
        trials[key]["analytical_prediction"]["lateral_slip_mps"]
        for key in nominal_keys
    ])
    slip_meas = np.asarray([
        trials[key]["mujoco_measurement"]["lateral_slip_p95_mps"]
        for key in nominal_keys
    ])
    axes[2, 1].bar(x - width / 2, slip_pred, width, color=RED,
                   label="解析预测")
    axes[2, 1].bar(x + width / 2, slip_meas, width, color=BLUE,
                   label="MuJoCo p95")
    # Reserve a dedicated strip above the tallest bars so the legend never
    # covers a data mark.  A single-row legend also uses that strip compactly.
    axes[2, 0].set_ylim(0, 23.0)
    axes[2, 1].set_ylim(0, .115)
    for ax in (axes[2, 0], axes[2, 1]):
        ax.set_xticks(x, names)
        ax.legend(frameon=False, fontsize=6.25, loc="upper center", ncol=2,
                  columnspacing=1.25, handletextpad=.55,
                  bbox_to_anchor=(.5, .995), borderaxespad=0)

    specs = (
        ("a", "标准转弯四轮载荷（R=0.40 m）", "法向力（N）"),
        ("b", "紧转弯四轮载荷（R=0.20 m）", "法向力（N）"),
        ("c", "横向滑移：实测与解析稳态值", "速度（m/s）"),
        ("d", "紧转弯接触指标步长收敛", "原始零接触（轮·s）"),
        ("e", "最小轮载预测—实测对照", "整机重量占比（%）"),
        ("f", "侧滑预测—实测对照", "速度（m/s）"),
    )
    for ax, (tag, title, ylabel) in zip(axes.ravel(), specs):
        panel(ax, tag, title)
        ax.set_ylabel(ylabel, labelpad=7)
        clean_axis(ax, "both")

    wheel_handles, wheel_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(wheel_handles, wheel_labels, loc="outside upper center",
               ncol=5, frameon=False, columnspacing=1.45,
               handlelength=2.2)
    handles1, labels1 = axes[1, 1].get_legend_handles_labels()
    handles2, labels2 = clearance_axis.get_legend_handles_labels()
    axes[1, 1].legend(handles1 + handles2, labels1 + labels2,
                      frameon=False, loc="upper left", fontsize=6.2)

    outputs = save(fig, "fig03_turning_dynamics")
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "layout-only redraw from frozen turning_dynamics.json",
        "data_unchanged": True,
        "source": {
            "path": str(SOURCE.relative_to(PROJECT)).replace("\\", "/"),
            "sha256": _sha256(SOURCE),
        },
        "outputs": [
            {
                "path": str(path.relative_to(PROJECT)).replace("\\", "/"),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in outputs
        ],
        "layout_changes": [
            "moved load annotations into reserved data-free lower bands",
            "replaced the slip legend with direct labels in a blank right lane",
            "increased figure height and constrained-layout padding",
            "unified line and bar colors to INK/BLUE/RED",
            "panels e/f: analytical bars RED, MuJoCo bars BLUE",
        ],
    }
    MANIFEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps({
        "outputs": [str(path) for path in outputs],
        "manifest": str(MANIFEST),
        "source_sha256": payload["source"]["sha256"],
    }, ensure_ascii=False, indent=2))
    return outputs


if __name__ == "__main__":
    main()
