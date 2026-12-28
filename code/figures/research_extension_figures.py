"""方向一、二、四、五新增结果图；线条仅使用黑、蓝、红。"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from publication_figures import BLUE, INK, RED, clean_axis, panel, save, setup_style


ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
ASSET = ROOT / "output" / "research" / "figure_assets"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extrapolation_figure():
    report = _load(ROOT / "output" / "mechanics_extrapolation.json")
    rows = report["rows"]
    safe = np.asarray([row["measured_feasible"] for row in rows], dtype=bool)
    colors = np.where(safe, BLUE, RED)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.05))

    specifications = (
        ("predicted_min_load_fraction", "measured_min_load_fraction",
         "预测最小轮载分数", "MuJoCo最小轮载分数", "轮载外推", 0.025),
        ("predicted_lateral_slip_mps", "measured_lateral_slip_mps",
         "预测侧向滑移 / (m·s⁻¹)", "MuJoCo侧向滑移 / (m·s⁻¹)",
         "滑移外推", 0.10),
    )
    for index, (ax, spec) in enumerate(zip(axes, specifications)):
        xkey, ykey, xlabel, ylabel, title, limit = spec
        x = np.asarray([row[xkey] for row in rows], dtype=float)
        y = np.asarray([row[ykey] for row in rows], dtype=float)
        lo = min(0.0, float(min(x.min(), y.min())))
        hi = float(max(x.max(), y.max(), limit) * 1.10 + 1e-6)
        ax.plot([lo, hi], [lo, hi], color=INK, ls=(0, (4, 2)), lw=1.0,
                label="理想一致线")
        ax.axvline(limit, color=RED, ls=(0, (2, 2)), lw=.9)
        ax.axhline(limit, color=RED, ls=(0, (2, 2)), lw=.9)
        for xi, yi, ci, row in zip(x, y, colors, rows):
            marker = "o" if row["phase"] == "forward" else "s"
            ax.scatter(xi, yi, s=30, marker=marker, facecolor="white",
                       edgecolor=ci, linewidth=1.1, zorder=3)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=xlabel, ylabel=ylabel)
        ax.set_aspect("equal", adjustable="box")
        clean_axis(ax, grid="both")
        panel(ax, chr(ord("a") + index), title)
    metrics = report["metrics"]
    note_box = dict(facecolor="white", edgecolor="none", alpha=.90, pad=1.5)
    axes[0].text(.03, .97, f"RMSE = {metrics['wheel_load_fraction_rmse']:.3f}",
                 transform=axes[0].transAxes, va="top", zorder=6, bbox=note_box)
    axes[1].text(.97, .97,
                 f"RMSE={metrics['lateral_slip_rmse_mps']:.3f} m/s\n"
                 f"准确率={100*metrics['feasibility_classification_accuracy']:.1f}%",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=7.5,
                 zorder=6, bbox=note_box)
    fig.legend(handles=[
        plt.Line2D([], [], marker="o", color="none", mec=BLUE, mfc="white",
                   label="MuJoCo可行"),
        plt.Line2D([], [], marker="o", color="none", mec=RED, mfc="white",
                   label="MuJoCo不可行"),
        plt.Line2D([], [], marker="o", color=INK, ls="none", label="直行"),
        plt.Line2D([], [], marker="s", color=INK, ls="none", label="原地转向"),
    ], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.03))
    fig.subplots_adjust(bottom=.22, wspace=.32)
    return save(fig, "fig11_independent_extrapolation")


def formal_ablation_figure():
    path = DATA / "formal_ablation_summary.json"
    if not path.exists():
        return []
    report = _load(path)
    if not report.get("complete"):
        return []
    order = ("b0_astar_greedy", "b1_lattice_greedy", "b2_lattice_rolling",
             "b3_astar_rolling", "b4_stable_rolling", "full_joint")
    labels = ("B0", "B1", "B2", "B3", "B4", "Full\nU-B4")
    palette = (INK, BLUE, RED, INK, BLUE, RED)
    hatches = ("//", "\\\\", "xx", "..", "++", "oo")
    aggregates = report["aggregates"]
    completion = np.asarray([aggregates[key]["layout_completion_rate"]
                             for key in order], dtype=float)
    completion_ci = np.asarray([aggregates[key]["layout_completion_wilson_95ci"]
                                for key in order], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.15))
    x = np.arange(len(order))
    for i in range(len(order)):
        axes[0].bar(x[i], 100*completion[i], width=.68, facecolor="white",
                    edgecolor=palette[i], hatch=hatches[i], linewidth=1.1, zorder=2)
    err = np.maximum(0.0, 100*np.vstack((completion-completion_ci[:, 0],
                                         completion_ci[:, 1]-completion)))
    axes[0].errorbar(x, 100*completion, yerr=err, fmt="none", ecolor=INK,
                     capsize=2.5, lw=.8, zorder=3)
    axes[0].set(xticks=x, xticklabels=labels,
                ylabel="完整三物块布局率 / %", ylim=(0, 108))
    clean_axis(axes[0], grid="y")
    panel(axes[0], "a", "任务完成率（Wilson 95%区间）")

    plotted = 0
    for i, key in enumerate(order):
        task_time=aggregates[key]["simulated_task_s"]["mean"]
        slip=aggregates[key]["max_abs_lateral_slip_proxy_mps"]["mean"]
        planning=aggregates[key]["planning_wall_time_s"]["mean"]
        if task_time is None or slip is None:
            continue
        size=32+2.0*float(planning or 0.0)
        axes[1].scatter(task_time, slip, s=size, marker="o", facecolor="white",
                        edgecolor=palette[i], linewidth=1.2, zorder=3)
        offset=(5,9) if key=="full_joint" else (4,3)
        axes[1].annotate(labels[i], (task_time, slip), xytext=offset,
                         textcoords="offset points", color=INK, fontsize=8)
        plotted += 1
    axes[1].set(xlabel="完整任务仿真时间 / s", ylabel="峰值侧滑代理 / (m·s⁻¹)")
    clean_axis(axes[1], grid="both")
    panel(axes[1], "b", "完整任务的效率—滑移权衡")
    if aggregates["b4_stable_rolling"]["complete_layouts"] == 0:
        axes[1].text(.98,.54,"B4无完整布局，故不绘制截断轨迹指标",
                     transform=axes[1].transAxes,ha="right",va="center",fontsize=7.2,
                     bbox=dict(facecolor="white",edgecolor="none",alpha=.90,pad=1.5))
    fig.subplots_adjust(wspace=.33)
    return save(fig, "fig12_formal_ablation")


def b4_comparison_figure():
    """突出B4对车辆稳定性、任务效率和计算开销的影响。"""
    path = DATA / "formal_ablation_summary.json"
    if not path.exists():
        return []
    report = _load(path)
    if not report.get("complete"):
        return []

    order = ("b0_astar_greedy", "b1_lattice_greedy", "b2_lattice_rolling",
             "b3_astar_rolling", "b4_stable_rolling", "full_joint")
    labels = ("B0", "B1", "B2", "B3", "B4", "Full\nU-B4")
    aggregates = report["aggregates"]
    specifications = (
        ("total_wheel_contact_loss_s", "轮接触丢失 / (轮·s)", "轮地接触稳定性 ↓"),
        ("max_abs_lateral_slip_proxy_mps", "峰值侧滑代理 / (m·s⁻¹)", "侧向滑移风险 ↓"),
        ("simulated_task_s", "仿真任务时间 / s", "任务执行时间 ↓"),
        ("planning_wall_time_s", "累计规划墙钟 / s", "规划计算开销 ↓"),
    )
    colors = (INK, INK, INK, INK, BLUE, RED)
    markers = ("o", "o", "o", "o", "s", "D")
    sizes = (4.8, 4.8, 4.8, 4.8, 6.4, 5.8)
    x = np.arange(len(order))
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.35))
    for index, (ax, (metric, ylabel, title)) in enumerate(zip(axes.flat, specifications)):
        means = np.asarray([np.nan if aggregates[key][metric]["mean"] is None
                            else aggregates[key][metric]["mean"] for key in order], dtype=float)
        for i in range(len(order)):
            if np.isfinite(means[i]):
                interval=np.asarray(aggregates[order[i]][metric]["bootstrap_mean_95ci"],dtype=float)
                error=np.maximum(0.0, [[means[i]-interval[0]],[interval[1]-means[i]]])
                ax.errorbar(x[i], means[i], yerr=error, fmt=markers[i],
                            ms=sizes[i], mfc="white", mec=colors[i], mew=1.2,
                            ecolor=colors[i], elinewidth=.9, capsize=2.5, zorder=3)
            else:
                ax.text(x[i],.025,"无完整\n布局",transform=ax.get_xaxis_transform(),
                        ha="center",va="bottom",fontsize=6.3,color=INK)
        valid=np.isfinite(means)
        ax.plot(x[valid], means[valid], color=INK, lw=.65, ls=(0, (2, 2)),
                alpha=.65, zorder=1)
        ax.set(xticks=x, xticklabels=labels, ylabel=ylabel)
        clean_axis(ax, grid="y")
        panel(ax, chr(ord("a") + index), title)
        for tick, color in zip(ax.get_xticklabels(), colors):
            tick.set_color(INK)

    handles = [
        plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=INK,
                   color=INK, label="B0—B3对照方法"),
        plt.Line2D([], [], marker="s", ls="none", mfc="white", mec=BLUE,
                   color=BLUE, label="B4力学约束方法"),
        plt.Line2D([], [], marker="D", ls="none", mfc="white", mec=RED,
                   color=RED, label="Full联合U-B4方法"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, .015))
    completion_text="；".join(
        f"{label.replace(chr(10),' ')} {aggregates[key]['complete_layouts']}/{aggregates[key]['n_layouts']}"
        for key,label in zip(order,labels))
    fig.text(.5, .065, "误差棒：完整布局指标的Bootstrap均值95%区间；完整数："+completion_text,
             ha="center", va="bottom", fontsize=8)
    fig.subplots_adjust(left=.11, right=.98, top=.94, bottom=.16,
                        wspace=.32, hspace=.43)
    return save(fig, "fig13_b4_method_comparison")


def uncertainty_boundary_figure():
    holdout_path = DATA / "near_boundary_validation_v2.json"
    adaptive_path = DATA / "adaptive_boundary_validation.json"
    if not holdout_path.exists() or not adaptive_path.exists():
        return []
    holdout = _load(holdout_path)["summary"]
    adaptive = _load(adaptive_path)["summary"]
    methods = ("hybrid", "zmp", "b4", "ub4")
    labels = ("Hybrid", "ZMP", "B4", "U-B4")
    colors = (INK, BLUE, INK, RED)
    false_safe = np.asarray([holdout["methods"][m]["false_safe_count"] for m in methods])
    false_reject = np.asarray([holdout["methods"][m]["false_reject_count"] for m in methods])
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.15))
    for i, color in enumerate(colors):
        axes[0].bar(x[i] - .18, false_safe[i], width=.34, facecolor="white",
                    edgecolor=color, hatch="//", linewidth=1.1, zorder=2)
        axes[0].bar(x[i] + .18, false_reject[i], width=.34, facecolor="white",
                    edgecolor=color, hatch="xx", linewidth=1.1, zorder=2)
    axes[0].set(xticks=x, xticklabels=labels, ylabel="原语数", ylim=(0, 20))
    clean_axis(axes[0], grid="y")
    panel(axes[0], "a", "24个独立近边界原语：错误类型")
    axes[0].legend(handles=[
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="//", label="误放行"),
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="xx", label="误拒绝"),
    ], frameon=False, loc="upper left")

    conditions = ("名义速度\nU-B4", "自适应速度\nU-B4")
    accepted = (holdout["methods"]["ub4"]["accepted"],
                adaptive["adaptive_accepted_count"])
    measured_safe = (24 - holdout["measured_unsafe_count"],
                     adaptive["adaptive_measured_safe_count"])
    xx = np.arange(2)
    axes[1].bar(xx - .18, accepted, width=.34, facecolor="white", edgecolor=RED,
                hatch="//", linewidth=1.2, label="规划接受", zorder=2)
    axes[1].bar(xx + .18, measured_safe, width=.34, facecolor="white", edgecolor=BLUE,
                hatch="xx", linewidth=1.2, label="MuJoCo安全", zorder=2)
    for xpos, value in zip(xx - .18, accepted):
        axes[1].text(xpos, value + .6, str(value), ha="center", color=INK)
    for xpos, value in zip(xx + .18, measured_safe):
        axes[1].text(xpos, value + .6, str(value), ha="center", color=INK)
    axes[1].set(xticks=xx, xticklabels=conditions, ylabel="原语数", ylim=(0, 31))
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].text(.98, .96,
                 f"自适应速度均值={adaptive['mean_selected_speed_scale']:.2f}\n"
                 f"误放行={adaptive['false_safe_count']}",
                 transform=axes[1].transAxes, ha="right", va="top", color=INK,
                 fontsize=7.5, linespacing=1.25)
    clean_axis(axes[1], grid="y")
    panel(axes[1], "b", "不放宽约束的速度恢复")
    fig.subplots_adjust(wspace=.34)
    return save(fig, "fig14_uncertainty_boundary")


def planner_runtime_figure():
    path = DATA / "planner_benchmark_v2.json"
    if not path.exists():
        return []
    report = _load(path)
    methods = ("astar", "hybrid", "zmp", "stable", "ustable")
    labels = ("A*", "Hybrid", "ZMP", "B4", "U-B4")
    colors = (INK, BLUE, BLUE, INK, RED)
    grouped = [[row["planning_wall_time_s"] for row in report["rows"]
                if row["method"] == method] for method in methods]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.15))
    boxes = axes[0].boxplot(grouped, patch_artist=True, widths=.58, showfliers=False,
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
    panel(axes[0], "a", "20张冻结地图的计算时间")

    by_key = {(row["scene"], row["method"]): row for row in report["rows"]}
    pairs = [(by_key[(scene, "stable")], by_key[(scene, "ustable")])
             for scene in range(1, 21)
             if by_key[(scene, "stable")]["success"] and
             by_key[(scene, "ustable")]["success"]]
    for legacy, proposed in pairs:
        axes[1].plot([0, 1], [legacy["planning_wall_time_s"],
                              proposed["planning_wall_time_s"]],
                     color=INK, alpha=.28, lw=.65, zorder=1)
        axes[1].scatter(0, legacy["planning_wall_time_s"], s=18,
                        facecolor="white", edgecolor=BLUE, linewidth=.9, zorder=2)
        axes[1].scatter(1, proposed["planning_wall_time_s"], s=18,
                        facecolor="white", edgecolor=RED, linewidth=.9, zorder=2)
    speedup = report["summary"]["paired_b4_to_ub4_speedup"]
    axes[1].set_yscale("log")
    axes[1].set(xlim=(-.45, 1.45), xticks=(0, 1), xticklabels=("B4", "U-B4"),
                ylabel="成对规划墙钟 / s")
    axes[1].text(.97, .95,
                 f"n={speedup['n']}\n中位加速={speedup['median']:.2f}倍",
                 transform=axes[1].transAxes, ha="right", va="top", color=INK)
    clean_axis(axes[1], grid="y")
    panel(axes[1], "b", "旧B4与U-B4成对比较")
    fig.subplots_adjust(wspace=.34)
    return save(fig, "fig15_planner_runtime")


def uncertainty_coverage_figure():
    path = DATA / "adaptive_boundary_validation.json"
    if not path.exists():
        return []
    report = _load(path)
    rows = report["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.05))
    specs = (
        ("predicted_lower_load_fraction", "measured_min_load_fraction",
         "预测轮载下界", "MuJoCo最小轮载分数", "轮载下界覆盖", "≥"),
        ("predicted_upper_slip_mps", "measured_slip_mps",
         "预测滑移上界 / (m·s⁻¹)", "MuJoCo侧向滑移 / (m·s⁻¹)",
         "滑移上界覆盖", "≤"),
    )
    for index, (ax, spec) in enumerate(zip(axes, specs)):
        xkey, ykey, xlabel, ylabel, title, relation = spec
        x = np.asarray([row[xkey] for row in rows], dtype=float)
        y = np.asarray([row[ykey] for row in rows], dtype=float)
        data_lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()) * 1.10 + 1e-6)
        lo = min(data_lo, -0.025 * hi)
        ax.plot([lo, hi], [lo, hi], color=INK, ls=(0, (4, 2)), lw=1.0)
        for xi, yi, row in zip(x, y, rows):
            color = BLUE if row["phase"] == "forward" else RED
            marker = "o" if row["adaptive_ub4_feasible"] else "x"
            if marker == "o":
                ax.scatter(xi, yi, s=28, marker=marker, facecolor="white",
                           edgecolor=color, linewidth=1.0, zorder=3)
            else:
                ax.scatter(xi, yi, s=28, marker=marker, color=color,
                           linewidth=1.0, zorder=3)
        coverage = report["summary"][
            "load_lower_bound_coverage" if index == 0 else "slip_upper_bound_coverage"]
        ax.text(.96, .96, f"覆盖率={100*coverage:.1f}%\n实测应{relation}预测边界",
                transform=ax.transAxes, ha="right", va="top", color=INK,
                zorder=6, bbox=dict(facecolor="white", edgecolor="none", alpha=.90, pad=1.5))
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=xlabel, ylabel=ylabel)
        ax.set_aspect("equal", adjustable="box")
        clean_axis(ax, grid="both")
        panel(ax, chr(ord("a") + index), title)
    fig.legend(handles=[
        plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=BLUE,
                   label="直行且U-B4接受"),
        plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=RED,
                   label="转向且U-B4接受"),
        plt.Line2D([], [], marker="x", ls="none", color=INK,
                   label="最低速仍被U-B4拒绝"),
    ], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.03))
    fig.subplots_adjust(bottom=.22, wspace=.32)
    return save(fig, "fig16_uncertainty_coverage")


def task_progression_figure():
    """同一次 MuJoCo 运行中，完成一、二、三个物块后的真实场景。"""
    capture_path = DATA / "fig17_capture_seed42.json"
    if not capture_path.exists():
        return []
    capture = _load(capture_path)
    order = [row["target_color"] for row in capture.get("trials", [])
             if row.get("success")]
    if len(order) != 3:
        return []
    zh = {"yellow": "黄色", "red": "红色", "blue": "蓝色"}
    states = ["＋".join(zh[color] for color in order[:count]) + "已放置"
              for count in (1, 2, 3)]
    specifications = (
        ("fig17_one_block.png", "a", "完成1个物块", states[0], "1/3"),
        ("fig17_two_blocks.png", "b", "完成2个物块", states[1], "2/3"),
        ("fig17_three_blocks.png", "c", "完成3个物块", states[2], "3/3"),
    )
    paths = [ASSET / spec[0] for spec in specifications]
    if not all(path.exists() for path in paths):
        return []

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.45))
    fig.subplots_adjust(left=.018, right=.982, top=.82, bottom=.19, wspace=.045)
    for index, (ax, path, spec) in enumerate(zip(axes, paths, specifications)):
        _, tag, title, state, progress = spec
        ax.imshow(plt.imread(path), interpolation="antialiased")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(INK)
            spine.set_linewidth(.70)
        panel(ax, tag, title)
        edge = RED if index == 2 else BLUE
        ax.text(.955, .945, progress, transform=ax.transAxes,
                ha="right", va="top", fontsize=7.2, color=edge,
                bbox=dict(boxstyle="round,pad=.18", facecolor="white",
                          edgecolor=edge, linewidth=.75, alpha=.94))
        ax.text(.50, -.075, state, transform=ax.transAxes,
                ha="center", va="top", fontsize=7.3, color=INK)

    fig.suptitle("MuJoCo自主搬运任务的连续执行结果", y=.985,
                 fontsize=10.3, color=INK)
    fig.text(.5, .035,
             "同一随机场景（种子42）；U-B4＋完整任务规划；执行顺序："
             + "→".join(zh[color] for color in order),
             ha="center", va="bottom", fontsize=7.2, color=INK)
    return save(fig, "fig17_mujoco_task_progression")


def main():
    setup_style()
    outputs = extrapolation_figure()
    outputs += formal_ablation_figure()
    outputs += b4_comparison_figure()
    outputs += uncertainty_boundary_figure()
    outputs += planner_runtime_figure()
    outputs += uncertainty_coverage_figure()
    outputs += task_progression_figure()
    print(json.dumps([str(path) for path in outputs], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
