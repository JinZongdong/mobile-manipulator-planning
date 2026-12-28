"""Generate final post-freeze SCI figures and tables from audited results only."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from publication_figures import BLUE, INK, RED, clean_axis, panel, save, setup_style


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
FIGURES = ROOT / "output" / "research" / "figures"
SUMMARY = DATA / "formal_sci_summary.json"
ROWS = DATA / "formal_sci_rows.csv"
PLANNER = DATA / "planner_benchmark_final.json"
VALIDATION = DATA / "final_sci_validation.json"
MANIFEST = DATA / "final_sci_figure_manifest.json"
TABLE1_MD = ROOT / "output" / "research" / "table01_b4_method_comparison_final.md"
TABLE1_TEX = ROOT / "output" / "research" / "table01_b4_method_comparison_final.tex"
TABLE2_MD = ROOT / "output" / "research" / "table02_uncertainty_planner_comparison_final.md"
TABLE2_TEX = ROOT / "output" / "research" / "table02_uncertainty_planner_comparison_final.tex"

ORDER = (
    "b0_astar_greedy", "b1_lattice_greedy", "b2_lattice_rolling",
    "b3_astar_rolling", "b4_stable_rolling", "full_joint",
)
SHORT = ("B0", "B1", "B2", "B3", "B4", "Full\nU-B4")
LONG = {
    "b0_astar_greedy": "B0 二维A*+贪心",
    "b1_lattice_greedy": "B1 SE(2)+贪心",
    "b2_lattice_rolling": "B2 SE(2)+滚动",
    "b3_astar_rolling": "B3 二维A*+滚动",
    "b4_stable_rolling": "B4 力学A*+滚动",
    "full_joint": "Full 联合U-B4",
}
COLORS = (INK, BLUE, RED, INK, BLUE, RED)
HATCHES = ("//", "\\\\", "xx", "..", "++", "oo")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path: Path):
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def final_ablation_figure(summary):
    aggregates = summary["aggregates"]
    completion = np.asarray([
        aggregates[key]["layout_completion_rate"] for key in ORDER
    ], dtype=float)
    completion_ci = np.asarray([
        aggregates[key]["layout_completion_wilson_95ci"] for key in ORDER
    ], dtype=float)
    block_success = np.asarray([
        aggregates[key]["block_success_rate"] for key in ORDER
    ], dtype=float)
    x = np.arange(len(ORDER))

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.25))
    for i in range(len(ORDER)):
        axes[0].bar(x[i], 100 * completion[i], width=.68, facecolor="white",
                    edgecolor=COLORS[i], hatch=HATCHES[i], linewidth=1.1,
                    zorder=2)
        axes[0].plot(x[i], 100 * block_success[i], marker="D", ms=4.2,
                     mfc="white", mec=INK, color=INK, zorder=4)
    err = np.maximum(0.0, 100 * np.vstack((
        completion - completion_ci[:, 0],
        completion_ci[:, 1] - completion,
    )))
    axes[0].errorbar(x, 100 * completion, yerr=err, fmt="none",
                     ecolor=INK, capsize=2.5, lw=.8, zorder=3)
    axes[0].set(xticks=x, xticklabels=SHORT,
                ylabel="成功率 / %", ylim=(0, 108))
    clean_axis(axes[0], grid="y")
    panel(axes[0], "a", "30个封存新布局：端到端成功率")
    axes[0].legend(handles=[
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK,
                      hatch="//", label="完整三物块布局率"),
        plt.Line2D([], [], marker="D", color=INK, mfc="white", ls="none",
                   label="物块成功率"),
    ], frameon=False, loc="lower left", fontsize=7.2)

    point_labels = ("B0", "B1", "B2", "B3", "B4", "Full")
    point_offsets = ((4, 6), (5, 5), (5, 5), (-16, 6), (5, 5), (5, 5))
    for i, key in enumerate(ORDER):
        task_time = aggregates[key]["simulated_task_s"]["mean"]
        slip = aggregates[key]["max_abs_lateral_slip_proxy_mps"]["mean"]
        planning = aggregates[key]["planning_wall_time_s"]["mean"]
        axes[1].scatter(task_time, slip, s=35 + 1.5 * planning,
                        marker="o", facecolor="white", edgecolor=COLORS[i],
                        linewidth=1.2, zorder=3)
        axes[1].annotate(point_labels[i], (task_time, slip),
                         xytext=point_offsets[i],
                         textcoords="offset points", fontsize=7.7, color=INK)
    axes[1].set(xlabel="完整布局的平均仿真时间 / s",
                ylabel="峰值侧滑代理 / (m·s⁻¹)")
    clean_axis(axes[1], grid="both")
    panel(axes[1], "b", "仅完整布局：效率—侧滑权衡")
    axes[1].text(.03, .04,
                 "点面积∝累计规划时间\n连续指标不含中止轨迹",
                 transform=axes[1].transAxes, ha="left", va="bottom",
                 fontsize=7.0, color=INK)
    fig.subplots_adjust(wspace=.34, bottom=.17)
    return save(fig, "fig12_formal_ablation_final")


def final_method_comparison_figure(summary):
    aggregates = summary["aggregates"]
    specs = (
        ("max_abs_lateral_slip_proxy_mps", "峰值侧滑代理 / (m·s⁻¹)",
         "侧向滑移风险 ↓"),
        ("max_abs_pitch_deg", "峰值俯仰角 / °", "车身俯仰扰动 ↓"),
        ("simulated_task_s", "仿真任务时间 / s", "任务执行时间 ↓"),
        ("planning_wall_time_s", "累计规划墙钟 / s", "规划计算开销 ↓"),
    )
    x = np.arange(len(ORDER))
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.35))
    for index, (ax, (metric, ylabel, title)) in enumerate(zip(axes.flat, specs)):
        means = np.asarray([aggregates[key][metric]["mean"] for key in ORDER],
                           dtype=float)
        for i, key in enumerate(ORDER):
            interval = np.asarray(
                aggregates[key][metric]["bootstrap_mean_95ci"], dtype=float)
            error = np.maximum(0.0, [[means[i] - interval[0]],
                                     [interval[1] - means[i]]])
            marker = "s" if key == "b4_stable_rolling" else (
                "D" if key == "full_joint" else "o")
            ax.errorbar(x[i], means[i], yerr=error, fmt=marker,
                        ms=6.2 if key in ("b4_stable_rolling", "full_joint") else 4.8,
                        mfc="white", mec=COLORS[i], mew=1.2,
                        ecolor=COLORS[i], elinewidth=.9, capsize=2.5, zorder=3)
        ax.plot(x, means, color=INK, lw=.65, ls=(0, (2, 2)), alpha=.65)
        ax.set(xticks=x, xticklabels=SHORT, ylabel=ylabel)
        clean_axis(ax, grid="y")
        panel(ax, chr(ord("a") + index), title)
    b4 = summary["paired_comparisons"][
        "b4_stable_rolling_minus_b3_astar_rolling"]["metrics"]
    full = summary["paired_comparisons"][
        "full_joint_minus_b4_stable_rolling"]["metrics"]
    fig.text(.5, .070,
             f"B4−B3侧滑={b4['max_abs_lateral_slip_proxy_mps']['mean_difference']:+.4f} m/s"
             f"（Holm p={b4['max_abs_lateral_slip_proxy_mps']['sign_flip_p_holm']:.4f}）；"
             f"Full−B4侧滑={full['max_abs_lateral_slip_proxy_mps']['mean_difference']:+.4f} m/s"
             f"（Holm p={full['max_abs_lateral_slip_proxy_mps']['sign_flip_p_holm']:.4f}）。",
             ha="center", fontsize=7.7, color=INK)
    fig.text(.5, .035,
             "误差棒为完整布局指标的Bootstrap均值95%区间；接触持续离地均为0，故不重复绘制。",
             ha="center", fontsize=7.5, color=INK)
    fig.subplots_adjust(left=.11, right=.98, top=.94, bottom=.15,
                        wspace=.34, hspace=.45)
    return save(fig, "fig13_b4_method_comparison_final")


def final_planner_figure(planner):
    methods = ("astar", "hybrid", "zmp", "stable", "ustable")
    labels = ("A*", "Hybrid", "ZMP", "B4", "U-B4")
    colors = (INK, BLUE, BLUE, INK, RED)
    grouped = [[row["planning_wall_time_s"] for row in planner["rows"]
                if row["method"] == method] for method in methods]

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.20))
    boxes = axes[0].boxplot(grouped, patch_artist=True, widths=.58,
                            showfliers=False,
                            medianprops={"color": INK, "linewidth": 1.1})
    for box, color in zip(boxes["boxes"], colors):
        box.set(facecolor="white", edgecolor=color, linewidth=1.1)
    for key in ("whiskers", "caps"):
        for artist in boxes[key]:
            artist.set(color=INK, linewidth=.8)
    axes[0].set_yscale("log")
    axes[0].set(xticks=np.arange(1, 6), xticklabels=labels,
                ylabel="单次规划墙钟 / s")
    clean_axis(axes[0], grid="y")
    panel(axes[0], "a", "30张封存新地图：计算时间")

    summary = planner["summary"]
    x = np.arange(len(methods))
    width = .33
    success = [summary[m]["success_count"] for m in methods]
    robust = [summary[m]["robust_feasible_count"] for m in methods]
    axes[1].bar(x - width / 2, success, width=width, facecolor="white",
                edgecolor=INK, hatch="//", label="规划成功", zorder=2)
    axes[1].bar(x + width / 2, robust, width=width, facecolor="white",
                edgecolor=RED, hatch="xx", label="鲁棒可行", zorder=2)
    for i, (a, b) in enumerate(zip(success, robust)):
        axes[1].text(i - width / 2, a + .45, str(a), ha="center", fontsize=7)
        axes[1].text(i + width / 2, b + .45, str(b), ha="center", fontsize=7)
    axes[1].set(xticks=x, xticklabels=labels, ylabel="场景数", ylim=(0, 38))
    clean_axis(axes[1], grid="y")
    panel(axes[1], "b", "同地图同起终点：成功与鲁棒性")
    axes[1].legend(frameon=False, loc="lower left", fontsize=7.2)
    speedup = summary["paired_b4_to_ub4_speedup"]
    axes[1].text(.98, .965,
                 f"U-B4速度档均值={summary['ustable']['selected_speed_scale']['mean']:.3f}\n"
                 f"B4→U-B4中位加速={speedup['median']:.2f}倍（n={speedup['n']}）",
                 transform=axes[1].transAxes, ha="right", va="top",
                 fontsize=7.0, color=INK)
    fig.subplots_adjust(wspace=.35, bottom=.17)
    return save(fig, "fig15_planner_runtime_final")


def fmt_metric(item, metric, digits):
    value = item[metric]
    return f"{value['mean']:.{digits}f} ± {value['std']:.{digits}f}"


def write_markdown_and_tex_tables(summary, planner):
    table1_rows = []
    for key in ORDER:
        item = summary["aggregates"][key]
        table1_rows.append([
            LONG[key], f"{item['complete_layouts']}/{item['n_layouts']}",
            f"{100 * item['block_success_rate']:.1f}%",
            fmt_metric(item, "max_abs_lateral_slip_proxy_mps", 4),
            fmt_metric(item, "simulated_task_s", 1),
            fmt_metric(item, "planning_wall_time_s", 1),
        ])
    lines = [
        "# 表1 最终冻结协议下六种方法的MuJoCo结果", "",
        "连续指标为该方法完整搬运三个物块的布局均值 ± 样本标准差；失败布局仍计入完成率和物块成功率。", "",
        "| 方法 | 完整布局 | 物块成功率 | 峰值侧滑/(m/s) | 仿真时间/s | 规划墙钟/s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in table1_rows)
    b4 = summary["paired_comparisons"][
        "b4_stable_rolling_minus_b3_astar_rolling"]["metrics"]
    full = summary["paired_comparisons"][
        "full_joint_minus_b4_stable_rolling"]["metrics"]
    lines.extend([
        "",
        f"B4相对B3的配对侧滑差为{b4['max_abs_lateral_slip_proxy_mps']['mean_difference']:+.4f} m/s"
        f"（Holm p={b4['max_abs_lateral_slip_proxy_mps']['sign_flip_p_holm']:.4f}）；"
        f"Full相对B4为{full['max_abs_lateral_slip_proxy_mps']['mean_difference']:+.4f} m/s"
        f"（Holm p={full['max_abs_lateral_slip_proxy_mps']['sign_flip_p_holm']:.4f}）。",
        "Full物块成功率最高，但完整布局20/30，低于B3与B4的22/30，不能表述为端到端完成率全面优于基线。",
        "",
    ])
    TABLE1_MD.write_text("\n".join(lines), encoding="utf-8")

    tex_rows = [
        " & ".join(row).replace("%", r"\%") + r" \\" for row in table1_rows
    ]
    TABLE1_TEX.write_text("\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Final MuJoCo ablation on 30 held-out layouts. Continuous metrics use complete layouts only.}",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Method & Complete & Block success & Peak slip & Sim. time & Planning \\",
        r" &  &  & (m/s) & (s) & (s) \\", r"\midrule",
        *tex_rows, r"\bottomrule", r"\end{tabular}",
        r"\end{table}", "",
    ]), encoding="utf-8")

    methods = ("astar", "hybrid", "zmp", "stable", "ustable")
    labels = ("二维A*", "Hybrid A*", "ZMP轮载", "旧B4", "U-B4")
    table2_rows = []
    for key, label in zip(methods, labels):
        item = planner["summary"][key]
        table2_rows.append([
            label, f"{item['success_count']}/{item['query_count']}",
            f"{item['robust_feasible_count']}/{item['query_count']}",
            f"{1000 * item['planning_wall_time_s']['median']:.1f}",
            f"{1000 * item['planning_wall_time_s']['p95']:.1f}",
            f"{item['path_length_m']['mean']:.3f}",
            f"{item['total_turn_rad']['mean']:.2f}",
            f"{item['selected_speed_scale']['mean']:.3f}",
        ])
    speedup = planner["summary"]["paired_b4_to_ub4_speedup"]
    lines = [
        "# 表2 最终冻结地图上的U-B4与强基线", "",
        "| 方法 | 规划成功 | 鲁棒可行 | 中位数/ms | P95/ms | 平均路径/m | 平均转角/rad | 平均速度档 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in table2_rows)
    lines.extend([
        "",
        f"B4与U-B4共同成功的{speedup['n']}组中，U-B4规划中位加速为{speedup['median']:.2f}倍。",
        "速度档低于1的执行时间代价必须与安全收益同时报告。",
        "",
    ])
    TABLE2_MD.write_text("\n".join(lines), encoding="utf-8")
    tex_rows = [" & ".join(row) + r" \\" for row in table2_rows]
    TABLE2_TEX.write_text("\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Final planner benchmark on 30 held-out maps.}",
        r"\begin{tabular}{lrrrrrrr}", r"\toprule",
        r"Method & Success & Robust & Median & P95 & Path & Turn & Speed \\",
        r" &  &  & (ms) & (ms) & (m) & (rad) & scale \\", r"\midrule",
        *tex_rows, r"\bottomrule", r"\end{tabular}",
        r"\end{table}", "",
    ]), encoding="utf-8")
    return table1_rows, table2_rows


def table_figure(rows, title, headers, widths, stem, notes):
    fig, ax = plt.subplots(figsize=(11.4, 3.65))
    ax.axis("off")
    ax.text(.5, .965, title, transform=ax.transAxes, ha="center", va="top",
            fontsize=11, color=INK)
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="center",
                     colLoc="center", colWidths=widths,
                     bbox=(.01, .28, .98, .58))
    table.auto_set_font_size(False)
    table.set_fontsize(8.1)
    for (row, _), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor(INK)
        cell.set_linewidth(.75 if row in (0, len(rows)) else 0.0)
        cell.visible_edges = "BT" if row == 0 else (
            "B" if row == len(rows) else "")
        cell.PAD = .035
        cell.get_text().set_color(INK)
    for y, note in zip((.19, .11, .035), notes):
        ax.text(.02, y, note, transform=ax.transAxes, ha="left", va="center",
                fontsize=7.7, color=INK)
    return save(fig, stem)


def main():
    validation = load(VALIDATION)
    if not validation.get("passed"):
        raise RuntimeError("final SCI validation has not passed")
    summary = load(SUMMARY)
    planner = load(PLANNER)
    if not summary.get("complete") or summary.get("rows") != 180:
        raise RuntimeError("final formal ablation is incomplete")
    if len(planner.get("rows", [])) != 150:
        raise RuntimeError("final planner benchmark is incomplete")

    setup_style()
    outputs = []
    outputs += final_ablation_figure(summary)
    outputs += final_method_comparison_figure(summary)
    outputs += final_planner_figure(planner)
    table1_rows, table2_rows = write_markdown_and_tex_tables(summary, planner)

    b4 = summary["paired_comparisons"][
        "b4_stable_rolling_minus_b3_astar_rolling"]["metrics"]
    full = summary["paired_comparisons"][
        "full_joint_minus_b4_stable_rolling"]["metrics"]
    outputs += table_figure(
        table1_rows,
        "表1  最终冻结协议：六种方法在30个新布局上的MuJoCo结果",
        ("方法", "完整布局", "物块成功率", "峰值侧滑\n/(m·s⁻¹)",
         "仿真时间\n/s", "规划墙钟\n/s"),
        (.23, .12, .13, .18, .17, .17),
        "table01_b4_method_comparison_final",
        (
            "连续指标仅统计该方法完整搬运三个物块的布局；失败仍计入完成率和物块成功率。",
            f"B4−B3侧滑{b4['max_abs_lateral_slip_proxy_mps']['mean_difference']:+.4f} m/s；"
            f"Full−B4侧滑{full['max_abs_lateral_slip_proxy_mps']['mean_difference']:+.4f} m/s；二者Holm p均<0.01。",
            "Full物块成功率最高，但完整布局20/30，低于B3与B4的22/30；不包含实物实验。",
        ),
    )
    speedup = planner["summary"]["paired_b4_to_ub4_speedup"]
    outputs += table_figure(
        table2_rows,
        "表2  最终冻结地图：U-B4与强基线的计算效率和鲁棒可行性",
        ("方法", "规划成功", "鲁棒可行", "中位数\n/ms", "P95\n/ms",
         "平均路径\n/m", "平均转角\n/rad", "平均速度档"),
        (.16, .11, .11, .11, .10, .12, .13, .12),
        "table02_uncertainty_planner_comparison_final",
        (
            "30张新地图，每种方法30次无缓存查询；地图、起终点和力学快照完全配对。",
            f"U-B4规划/鲁棒可行为30/30；旧B4为28/30和17/30；"
            f"共同成功{speedup['n']}组的中位加速为{speedup['median']:.2f}倍。",
            "U-B4平均速度档0.935，必须连同相应执行时间代价报告；不包含实物实验。",
        ),
    )
    outputs += [TABLE1_MD, TABLE1_TEX, TABLE2_MD, TABLE2_TEX]

    source_paths = (SUMMARY, ROWS, PLANNER, VALIDATION)
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "final post-freeze MuJoCo paper artifacts; no hardware claim",
        "validation_passed": validation["passed"],
        "outputs": [fingerprint(path) for path in outputs],
        "sources": [fingerprint(path) for path in source_paths],
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps({
        "figures_and_tables": len(outputs),
        "missing_outputs": [str(path) for path in outputs if not path.exists()],
        "manifest": str(MANIFEST),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
