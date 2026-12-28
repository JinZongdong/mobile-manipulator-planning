"""从正式消融JSON生成可复现的论文表格，而非手工录入数值。"""
from __future__ import annotations

import json
import pathlib
import hashlib
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from publication_figures import INK, save, setup_style


ROOT = pathlib.Path(__file__).resolve().parent
SUMMARY = ROOT / "output" / "research" / "data" / "formal_ablation_summary.json"
MARKDOWN = ROOT / "output" / "research" / "table01_b4_method_comparison.md"
BENCHMARK = ROOT / "output" / "research" / "data" / "planner_benchmark_v2.json"
MARKDOWN2 = ROOT / "output" / "research" / "table02_uncertainty_planner_comparison.md"
FIGURES = ROOT / "output" / "research" / "figures"
DATA_DIR = ROOT / "output" / "research" / "data"

ORDER = (
    "b0_astar_greedy", "b1_lattice_greedy", "b2_lattice_rolling",
    "b3_astar_rolling", "b4_stable_rolling", "full_joint",
)
LABELS = {
    "b0_astar_greedy": "B0  二维A*+贪心",
    "b1_lattice_greedy": "B1  SE(2)+贪心",
    "b2_lattice_rolling": "B2  SE(2)+滚动",
    "b3_astar_rolling": "B3  二维A*+滚动",
    "b4_stable_rolling": "B4  力学A*+滚动",
    "full_joint": "Full  联合U-B4",
}
METRICS = (
    ("chassis_path_m", 3),
    ("chassis_abs_turn_rad", 2),
    ("total_wheel_contact_loss_s", 3),
    ("max_abs_lateral_slip_proxy_mps", 4),
    ("simulated_task_s", 1),
    ("planning_wall_time_s", 2),
)


def _value(item, metric, digits):
    result = item[metric]
    if result["mean"] is None:
        return "—"
    if result["std"] is None:
        return f"{result['mean']:.{digits}f}"
    return f"{result['mean']:.{digits}f} ± {result['std']:.{digits}f}"


def _rows(summary):
    rows = []
    for key in ORDER:
        item = summary["aggregates"][key]
        rows.append([
            LABELS[key], f"{item['complete_layouts']}/{item['n_layouts']}",
            *[_value(item, metric, digits) for metric, digits in METRICS],
        ])
    return rows


def _write_markdown(summary, rows):
    comparison = summary["paired_comparisons"][
        "b4_stable_rolling_minus_b3_astar_rolling"]["metrics"]
    lines = [
        "# 表1 六种规划方法在30个相同随机布局上的MuJoCo结果", "",
        "数值为30个布局的均值 ± 样本标准差；完成布局数单独报告，未完成运行仍作为方法结果保留。", "",
        "| 方法 | 完成布局 | 路程/m | 累计转角/rad | 接触丢失/(轮·s) | 峰值侧滑/(m/s) | 任务时间/s | 规划墙钟/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    contact = comparison["total_wheel_contact_loss_s"]
    slip = comparison["max_abs_lateral_slip_proxy_mps"]
    task = comparison["simulated_task_s"]
    planning = comparison["planning_wall_time_s"]
    def paired_note(label, result, unit):
        if result["mean_difference"] is None:
            return f"- {label}：无双方均完整的共同布局，故不作连续指标比较。"
        return (f"- {label}：B4相对B3差为{result['mean_difference']:+.4f}{unit}，"
                f"Holm校正`p={result['sign_flip_p_holm']:.5f}`。")
    lines += [
        "", "**配对统计说明**", "",
        paired_note("接触丢失", contact, "轮·秒"),
        paired_note("峰值侧滑", slip, " m/s"),
        paired_note("任务时间", task, " s"),
        paired_note("规划墙钟", planning, " s"),
        "- 若方法未完成全部布局，中止轨迹的时间与稳定性指标只用于失败诊断。",
        "", "数据源：`output/research/data/formal_ablation_summary.json`；"
        "逐布局原始数据：`output/research/data/formal_ablation_rows.csv`。", "",
    ]
    MARKDOWN.write_text("\n".join(lines), encoding="utf-8")


def _uncertainty_table():
    if not BENCHMARK.exists():
        return []
    report = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    keys = ("astar", "hybrid", "zmp", "stable", "ustable")
    labels = ("二维A*", "Hybrid A*", "ZMP轮载", "旧B4", "U-B4")
    rows = []
    for key, label in zip(keys, labels):
        item = report["summary"][key]
        rows.append([
            label, f"{item['success_count']}/{item['query_count']}",
            f"{item['robust_feasible_count']}/{item['success_count']}",
            f"{1000*item['planning_wall_time_s']['median']:.1f}",
            f"{1000*item['planning_wall_time_s']['p95']:.1f}",
            f"{item['path_length_m']['mean']:.3f}",
            f"{item['total_turn_rad']['mean']:.2f}",
            f"{item['selected_speed_scale']['median']:.2f}",
            f"{item['execution_time_multiplier']['median']:.2f}",
        ])
    headers = ("方法", "规划成功", "鲁棒可行", "规划中位数\n/ms", "规划P95\n/ms",
               "平均路径\n/m", "平均转角\n/rad", "速度档中位数", "时间倍率中位数")
    fig, ax = plt.subplots(figsize=(11.4, 3.55))
    ax.axis("off")
    ax.text(.5, .96, "表2  冻结地图上的U-B4计算效率、路线质量与强基线比较",
            transform=ax.transAxes, ha="center", va="top", fontsize=11, color=INK)
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="center", colLoc="center",
                     colWidths=(.13, .085, .09, .11, .105, .10, .105, .12, .13),
                     bbox=(.01, .27, .98, .57))
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor(INK)
        cell.set_linewidth(.75 if row in (0, len(rows)) else 0.0)
        cell.visible_edges = "BT" if row == 0 else ("B" if row == len(rows) else "")
        cell.PAD = .035
        cell.get_text().set_color(INK)
    speedup = report["summary"]["paired_b4_to_ub4_speedup"]
    ax.text(.02, .175,
            f"注：20张地图、每种方法20次无缓存查询。U-B4在{speedup['n']}组共同成功场景中，"
            f"相对旧B4的规划中位加速为{speedup['median']:.2f}倍。",
            transform=ax.transAxes, ha="left", va="center", fontsize=8, color=INK)
    ax.text(.02, .095,
            "U-B4保持全部返回路线满足不确定性约束，并用速度档反映安全约束带来的执行时间代价；"
            "ZMP仅约束轮载，Hybrid A*仅约束运动学与碰撞。",
            transform=ax.transAxes, ha="left", va="center", fontsize=8, color=INK)
    ax.text(.02, .025, "数据源：planner_benchmark_v2.json；表中不含实物实验。",
            transform=ax.transAxes, ha="left", va="center", fontsize=7.7, color=INK)
    outputs = save(fig, "table02_uncertainty_planner_comparison")
    lines = [
        "# 表2 冻结地图上的U-B4与强基线比较", "",
        "| 方法 | 规划成功 | 鲁棒可行 | 规划中位数/ms | 规划P95/ms | 平均路径/m | 平均转角/rad | 速度档中位数 | 时间倍率中位数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines += ["", f"U-B4相对旧B4的成对中位加速为{speedup['median']:.2f}倍（n={speedup['n']}）。", ""]
    MARKDOWN2.write_text("\n".join(lines), encoding="utf-8")
    return outputs + [MARKDOWN2]


def _fingerprint(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    stat = path.stat()
    return {"path": str(path.relative_to(ROOT)), "bytes": stat.st_size,
            "modified_at": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds"),
            "sha256": digest}


def _write_figure_manifest():
    outputs = sorted(path for path in FIGURES.iterdir()
                     if path.is_file() and path.suffix.lower() in {".png", ".pdf", ".svg"})
    expected_prefixes = [f"fig{index:02d}_" for index in range(1,19)]
    expected_prefixes += ["table01_", "table02_"]
    missing = []
    for prefix in expected_prefixes:
        for suffix in (".png", ".pdf", ".svg"):
            if not any(path.name.startswith(prefix) and path.suffix.lower()==suffix
                       for path in outputs):
                missing.append(prefix+"*"+suffix)
    if missing:
        raise RuntimeError("图表导出不完整: " + ", ".join(missing))
    source_names = (
        "benchmark_summary.json", "payload_stability_sweep.json",
        "turning_dynamics.json", "planner_routes_seed42.json", "random_layouts.json",
        "formal_ablation_summary.json", "planner_benchmark_v2.json",
        "near_boundary_validation_v2.json", "adaptive_boundary_validation.json",
        "fig17_capture_seed42.json", "turning_response_calibration.json",
    )
    sources = [DATA_DIR/name for name in source_names if (DATA_DIR/name).exists()]
    sources += [path for path in (
        ROOT/"output"/"mechanics_acceptance.json",
        ROOT/"output"/"dynamic_mechanics_validation.json",
        ROOT/"output"/"mechanics_extrapolation.json",
    ) if path.exists()]
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": "current MuJoCo model; simulation evidence only",
        "expected_prefixes": expected_prefixes,
        "missing": missing,
        "outputs": [_fingerprint(path) for path in outputs],
        "data_sources": [_fingerprint(path) for path in sources],
    }
    (DATA_DIR/"figure_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    setup_style()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if not summary.get("complete") or summary.get("rows") != 180:
        raise RuntimeError("正式消融数据未完成，拒绝生成论文表格")
    rows = _rows(summary)
    headers = ("方法", "完成\n布局", "路径\n/m", "累计转角\n/rad",
               "接触丢失\n/(轮·s)", "峰值侧滑\n/(m·s⁻¹)",
               "任务时间\n/s", "规划墙钟\n/s")

    fig, ax = plt.subplots(figsize=(10.8, 3.9))
    ax.axis("off")
    ax.text(.5, .96, "表1  六种规划方法在30个相同随机布局上的MuJoCo结果（均值 ± 标准差）",
            transform=ax.transAxes, ha="center", va="top", fontsize=11, color=INK)
    table = ax.table(
        cellText=rows, colLabels=headers, cellLoc="center", colLoc="center",
        colWidths=(.17, .08, .115, .12, .14, .14, .115, .12),
        bbox=(.01, .24, .98, .62),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.3)
    for (row, col), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor(INK)
        cell.set_linewidth(.75 if row in (0, len(rows)) else 0.0)
        cell.visible_edges = "BT" if row == 0 else ("B" if row == len(rows) else "")
        cell.PAD = .035
        cell.get_text().set_color(INK)

    comparison = summary["paired_comparisons"][
        "b4_stable_rolling_minus_b3_astar_rolling"]["metrics"]
    contact = comparison["total_wheel_contact_loss_s"]
    slip = comparison["max_abs_lateral_slip_proxy_mps"]
    task = comparison["simulated_task_s"]
    planning = comparison["planning_wall_time_s"]
    completion_note = "；".join(
        f"{LABELS[key].split()[0]} {summary['aggregates'][key]['complete_layouts']}/"
        f"{summary['aggregates'][key]['n_layouts']}"
        for key in ORDER)
    def compact_pair(result, digits, unit):
        if result["mean_difference"] is None:
            return "无共同完整布局"
        return (f"{result['mean_difference']:+.{digits}f}{unit}"
                f"（Holm p={result['sign_flip_p_holm']:.4g}）")
    ax.text(.02, .175,
            f"注：完整布局数为 {completion_note}。B4相对B3：接触丢失"
            f"{compact_pair(contact,3,'轮·s')}，侧滑{compact_pair(slip,4,' m/s')}。",
            transform=ax.transAxes, ha="left", va="center", fontsize=8, color=INK)
    ax.text(.02, .105,
            f"B4相对B3：任务时间{compact_pair(task,2,' s')}，"
            f"规划墙钟{compact_pair(planning,2,' s')}。"
            "若方法未完成全部布局，中止轨迹指标仅用于诊断，不能单独解释为性能提升。",
            transform=ax.transAxes, ha="left", va="center", fontsize=8, color=INK)
    ax.text(.02, .035,
            "数据源：formal_ablation_summary.json；共180次MuJoCo运行，连续指标仅统计完整布局，不含实物数据。",
            transform=ax.transAxes, ha="left", va="center", fontsize=7.7, color=INK)
    outputs = save(fig, "table01_b4_method_comparison")
    _write_markdown(summary, rows)
    outputs2 = _uncertainty_table()
    _write_figure_manifest()
    print(json.dumps([str(path) for path in outputs] + [str(MARKDOWN)] +
                     [str(path) for path in outputs2],
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
