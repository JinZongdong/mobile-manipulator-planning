"""Draw fig19 from the 2026-11-23 SP3 pack plus eight-layout completion counts.

Does not mix planning seconds across batches. Eight-layout bars are completion
counts only (11-16 + 11-18). Speed bars read only opt_20261123_sp3_ee_kernel.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve()
PROJECT = None
for parent in ROOT.parents:
    if (parent / "output" / "research" / "figures").is_dir() and (parent / "models" / "scene.xml").exists():
        PROJECT = parent
        break
if PROJECT is None:
    raise SystemExit("project root not found")
INK = "#111111"
BLUE = "#1976D2"
RED = "#D62728"


def setup_style():
    from matplotlib.font_manager import FontProperties, findfont
    for family in ("Times New Roman", "SimSun"):
        findfont(FontProperties(family=family), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"],
        "font.serif": ["Times New Roman", "SimSun"],
        "mathtext.fontset": "stix", "axes.unicode_minus": False,
        "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.linewidth": 0.8, "lines.linewidth": 1.35,
        "grid.color": INK, "grid.linewidth": 0.45, "grid.alpha": 0.12,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.dpi": 150, "savefig.dpi": 400, "hatch.linewidth": 0.45,
    })


def clean_axis(ax, grid="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, zorder=0)
    ax.set_axisbelow(True)


def panel(ax, tag, label):
    ax.text(0.0, 1.025, f"({tag}) {label}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=9.5, color=INK)

FIG = PROJECT / "output" / "research" / "figures"
PACK = PROJECT / "results" / "manual" / "opt_20261123_sp3_ee_kernel" / "runs"
SEEDS = [988807711, 483900983, 234145118, 36301117]
SHORT = {988807711: "988", 483900983: "483", 234145118: "234", 36301117: "363"}
ARMS = ("p1sp3", "p1", "g")
# Eight-layout completion counts only. Do not attach seconds from other packs.
COMPLETION_8 = {
    "D/P1": 8,
    "几何": 6,
    "名义": 7,
    "贪心": 1,
}
COMPLETION_N = 8


def first_round(rep):
    sessions = (rep.get("ub4_r6_task_search") or {}).get("sessions") or []
    if sessions and sessions[0].get("planning_wall_s") is not None:
        return float(sessions[0]["planning_wall_s"])
    return None


def successes(rep):
    return int((rep.get("summary") or {}).get("successes") or 0)


def ee_seconds(rep):
    sessions = (rep.get("ub4_r6_task_search") or {}).get("sessions") or []
    if not sessions:
        return None
    item = ((sessions[0].get("p1_exact_cache") or {}).get("profile") or {}).get("end_effector") or {}
    if "seconds" in item:
        return float(item["seconds"])
    return None


def load_pack():
    rows = []
    for seed in SEEDS:
        blob = {"seed": seed, "label": SHORT[seed]}
        for arm in ARMS:
            path = PACK / f"{seed}_{arm}.json"
            rep = json.loads(path.read_text(encoding="utf-8"))
            blob[arm] = {
                "successes": successes(rep),
                "first": first_round(rep),
                "ee": ee_seconds(rep),
            }
        rows.append(blob)
    return rows


def save(fig, stem):
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix in ("png", "pdf", "svg"):
        path = FIG / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        paths.append(path)
    plt.close(fig)
    print(f"[publication figure] {stem} -> {FIG}", flush=True)
    return paths


def figure19(rows):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15),
                             gridspec_kw={"wspace": 0.32})

    ax = axes[0]
    names = list(COMPLETION_8)
    vals = np.array([COMPLETION_8[name] for name in names], float)
    colors = (RED, BLUE, RED, BLUE)
    hatches = ("", "", "\\\\", "..")
    x = np.arange(len(names))
    for i, (name, val, color, hatch) in enumerate(zip(names, vals, colors, hatches)):
        ax.bar(i, val, width=0.72, color="white" if hatch else color,
               edgecolor=color, lw=0.9, hatch=hatch, zorder=3)
        ax.text(i, val + 0.12, f"{int(val)}/{COMPLETION_N}", ha="center",
                va="bottom", fontsize=7.2, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("完成布局数")
    ax.set_ylim(0, 9.2)
    ax.axhline(8, color=INK, lw=0.7, ls=(0, (3, 2)), alpha=0.45, zorder=1)
    clean_axis(ax, "y")
    panel(ax, "a", "八布局完成次数（只加次数）")

    ax = axes[1]
    labels = [row["label"] for row in rows]
    x = np.arange(len(labels))
    width = 0.26
    series = (
        ("p1sp3", "本文 SP3", RED, False),
        ("p1", "P1 缓存", BLUE, False),
        ("g", "几何", BLUE, True),
    )
    for i, (arm, name, color, hatch) in enumerate(series):
        vals = [row[arm]["first"] for row in rows]
        ax.bar(x + (i - 1) * width, vals, width=width,
               color="white" if hatch else color, edgecolor=color, lw=0.8,
               hatch="///" if hatch else "", label=name, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("布局种子（后三位）")
    ax.set_ylabel("首轮规划墙钟 / s")
    ax.legend(frameon=False, loc="upper right", fontsize=7.2)
    clean_axis(ax, "y")
    panel(ax, "b", "同包四种子首轮规划时间")

    fig.text(
        0.5, -0.04,
        "（a）11-16与11-18八布局完成次数，不可与秒数合并。"
        "（b）仅 opt_20261123_sp3_ee_kernel；988为该包第一臂冷启动。",
        ha="center", fontsize=7.0, color=INK,
    )
    return save(fig, "fig19_packaged_method_vs_geometry")


def main():
    rows = load_pack()
    paths = figure19(rows)
    summary = {
        "pack": str(PACK.relative_to(PROJECT)).replace("\\", "/"),
        "first_round_s": {
            row["label"]: {arm: round(row[arm]["first"], 1) for arm in ARMS}
            for row in rows
        },
        "completion_this_pack": {
            row["label"]: {arm: row[arm]["successes"] for arm in ARMS}
            for row in rows
        },
        "completion_eight_layouts": COMPLETION_8,
        "exports": [str(p.relative_to(PROJECT)).replace("\\", "/") for p in paths],
    }
    (FIG / "fig19_packaged_method_vs_geometry.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
