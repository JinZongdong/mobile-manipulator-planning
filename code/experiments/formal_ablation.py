"""预注册的六方法配对消融：可中断续跑，并保留每个布局的原始报告。"""
from __future__ import annotations

import csv
import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "output" / "research"
REPORTS = OUT / "reports_formal"
DATA = OUT / "data"
PROTOCOL_PATH = DATA / "formal_ablation_protocol.json"
SUMMARY_PATH = DATA / "formal_ablation_summary.json"
RAW_PATH = DATA / "formal_ablation_rows.csv"
REPORT_PATH = OUT / "formal_ablation_report.md"

SEEDS = (42, 7, 111, 123, 2026, 17, 29, 64, 88, 135,
         256, 314, 512, 777, 1024, 1337, 2048, 3141, 4096, 5003,
         6007, 7001, 8009, 9001, 10007, 11003, 12007, 13001, 14009, 15013)
MODES = {
    "b0_astar_greedy": ("astar", "greedy", "B0 2D A* + greedy"),
    "b1_lattice_greedy": ("lattice", "greedy", "B1 SE(2) + greedy"),
    "b2_lattice_rolling": ("lattice", "rolling", "B2 SE(2) + rolling"),
    "b3_astar_rolling": ("astar", "rolling", "B3 2D A* + rolling"),
    "b4_stable_rolling": ("stable", "rolling", "B4 mechanics A* + rolling"),
    "full_joint": ("ustable", "full", "Full joint U-B4 method"),
}
CONTINUOUS_METRICS = (
    "simulated_task_s", "chassis_path_m", "chassis_abs_turn_rad",
    "total_wheel_contact_loss_s", "max_abs_roll_deg", "max_abs_pitch_deg",
    "max_abs_lateral_slip_proxy_mps", "elapsed_s", "planning_wall_time_s",
    "task_planning_wall_time_s", "motion_planning_wall_time_s",
)


def _protocol():
    # 先导配对SD=0.3547 wheel*s；最小有实际意义差异取0.20 wheel*s。
    # 双侧alpha=.05、power=.80的正态近似给出25，预留20%无效/失败布局后为30。
    pilot_sd = 0.35468765602052393
    meaningful_effect = 0.20
    raw_n = int(math.ceil(((1.9599639845 + 0.8416212336) * pilot_sd /
                           meaningful_effect) ** 2))
    planned_n = int(math.ceil(raw_n * 1.20))
    return {
        "created_before_formal_execution": True,
        "scope": "MuJoCo-only paired ablation; no physical-hardware evidence",
        "alpha_two_sided": 0.05, "target_power": 0.80,
        "pilot_paired_sd_contact_loss_wheel_s": pilot_sd,
        "smallest_practically_meaningful_difference_wheel_s": meaningful_effect,
        "normal_approximation_n": raw_n, "attrition_allowance": 0.20,
        "planned_layouts": planned_n, "actual_seed_count": len(SEEDS),
        "seeds_frozen": list(SEEDS),
        "methods_frozen": {key: list(value) for key, value in MODES.items()},
        "primary_endpoints": [
            "three_block_layout_completion", "total_wheel_contact_loss_s",
            "simulated_task_s"],
        "secondary_endpoints": list(CONTINUOUS_METRICS[1:]),
        "comparisons": ["Full vs each ablation", "B4 vs B3"],
        "continuous_inference": "paired bootstrap mean difference, 20000 resamples",
        "binary_inference": "Wilson 95% interval",
        "multiplicity": "Holm correction over the frozen continuous comparisons",
        "timeout_s_per_process": 1200,
    }


def _write_protocol_once():
    DATA.mkdir(parents=True, exist_ok=True)
    protocol = _protocol()
    if PROTOCOL_PATH.exists():
        existing = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        if existing.get("seeds_frozen") != protocol["seeds_frozen"] or \
                existing.get("methods_frozen") != protocol["methods_frozen"]:
            raise RuntimeError("正式实验协议已存在且与当前设计不同；拒绝静默改写")
        return existing
    protocol["registered_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    PROTOCOL_PATH.write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    return protocol


def _wilson(successes, trials, z=1.959963984540054):
    if trials == 0:
        return [None, None]
    p = successes / trials
    den = 1.0 + z * z / trials
    center = (p + z * z / (2 * trials)) / den
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def _rng_for(label):
    """为每个统计量分配稳定随机流，避免可选字段改变其他检验结果。"""
    digest = hashlib.sha256(f"20261004:{label}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _bootstrap(values, rng, repeats=20000):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return [None, None]
    indices = rng.integers(0, len(values), size=(repeats, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def _sign_flip_pvalue(differences, rng, repeats=50000):
    differences = np.asarray(differences, dtype=float)
    if len(differences) == 0:
        return None
    observed = abs(float(np.mean(differences)))
    chunk = 5000
    extreme = 0
    done = 0
    while done < repeats:
        count = min(chunk, repeats - done)
        signs = rng.choice((-1.0, 1.0), size=(count, len(differences)))
        extreme += int(np.count_nonzero(
            np.abs((signs * differences).mean(axis=1)) >= observed - 1e-15))
        done += count
    return float((extreme + 1) / (repeats + 1))


def _holm(pvalues):
    valid = sorted(((key, value) for key, value in pvalues.items() if value is not None),
                   key=lambda item: item[1])
    adjusted = {key: None for key in pvalues}
    running = 0.0
    total = len(valid)
    for rank, (key, value) in enumerate(valid):
        running = max(running, min(1.0, (total - rank) * value))
        adjusted[key] = running
    return adjusted


def _valid_report(path, planner, task_planner):
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if report.get("summary", {}).get("trials") != 3:
        return None
    if report.get("planner_mode") != planner or report.get("task_planner") != task_planner:
        return None
    # 正式实验需要本次新增的规划耗时和安全指标字段；旧报告自动重跑。
    if (report.get("report_schema_version", 0) < 4 or "planning" not in report or
            "planning_wall_time_s" not in report.get("summary", {})):
        return None
    return report


def _row(mode, label, seed, report, process_wall_s, returncode):
    summary = report["summary"]
    evaluates_mechanics = mode in {"b4_stable_rolling", "full_joint"}
    reasons = [trial.get("failure_reason") for trial in report.get("trials", [])
               if not trial.get("success") and trial.get("failure_reason")]
    full_search = [trial.get("mission_plan", {}).get("full_search")
                   for trial in report.get("trials", [])
                   if trial.get("mission_plan")]
    return {
        "mode": mode, "label": label, "seed": seed,
        "successes": int(summary["successes"]), "trials": int(summary["trials"]),
        "layout_complete": int(summary["successes"] == 3),
        "failure_reasons": " | ".join(reasons),
        "process_returncode": returncode,
        "process_wall_time_s": process_wall_s,
        "full_search_timeout_count": sum(bool(item and item.get("timed_out"))
                                         for item in full_search),
        **{metric: summary.get(metric) for metric in CONTINUOUS_METRICS},
        "max_predicted_safety_utilization": (
            summary.get("max_predicted_safety_utilization") if evaluates_mechanics else None),
        "predicted_safety_exposure_s": (
            summary.get("predicted_safety_exposure_s") if evaluates_mechanics else None),
        "report": str(pathlib.Path(report["_path"]).relative_to(ROOT)),
    }


def _save_rows(rows):
    if not rows:
        return
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RAW_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(rows, execution_failures, protocol):
    aggregates = {}
    for mode, (_, _, label) in MODES.items():
        subset = [row for row in rows if row["mode"] == mode]
        complete = sum(row["layout_complete"] for row in subset)
        block_success = sum(row["successes"] for row in subset)
        block_trials = sum(row["trials"] for row in subset)
        failure_counts = Counter(
            reason for row in subset for reason in row["failure_reasons"].split(" | ") if reason)
        aggregate = {
            "label": label, "n_layouts": len(subset),
            "complete_layouts": complete,
            "layout_completion_rate": complete / len(subset) if subset else None,
            "layout_completion_wilson_95ci": _wilson(complete, len(subset)),
            "block_success_rate": block_success / block_trials if block_trials else None,
            "block_success_wilson_95ci": _wilson(block_success, block_trials),
            "failure_reasons": dict(failure_counts),
            "full_search_timeouts": sum(row["full_search_timeout_count"] for row in subset),
            "continuous_metric_scope": "complete layouts only",
        }
        for metric in (*CONTINUOUS_METRICS, "process_wall_time_s",
                       "max_predicted_safety_utilization", "predicted_safety_exposure_s"):
            # 失败任务的仿真时间、路径和接触指标只描述“运行到安全终止”为止的
            # 截断轨迹，不能和完整三物块任务作性能比较。仅进程墙钟保留全部运行。
            metric_rows = (subset if metric == "process_wall_time_s" else
                           [row for row in subset if row["layout_complete"]])
            values = [float(row[metric]) for row in metric_rows
                      if row.get(metric) is not None]
            aggregate[metric] = {
                "mean": None if not values else float(np.mean(values)),
                "std": None if len(values) < 2 else float(np.std(values, ddof=1)),
                "bootstrap_mean_95ci": _bootstrap(
                    values, _rng_for(f"aggregate:{mode}:{metric}")),
            }
        aggregates[mode] = aggregate

    by_mode = {mode: {int(row["seed"]): row for row in rows if row["mode"] == mode}
               for mode in MODES}
    comparisons = {}
    raw_p = {}
    pairs = [("full_joint", mode) for mode in MODES if mode != "full_joint"]
    pairs.append(("b4_stable_rolling", "b3_astar_rolling"))
    for left, right in pairs:
        common = sorted(set(by_mode[left]) & set(by_mode[right]))
        pair_key = f"{left}_minus_{right}"
        comparisons[pair_key] = {"n_pairs": len(common), "metrics": {}}
        for metric in CONTINUOUS_METRICS:
            usable = [seed for seed in common
                      if by_mode[left][seed]["layout_complete"] and
                      by_mode[right][seed]["layout_complete"] and
                      by_mode[left][seed].get(metric) is not None and
                      by_mode[right][seed].get(metric) is not None]
            differences = [float(by_mode[left][seed][metric]) -
                           float(by_mode[right][seed][metric]) for seed in usable]
            sd = float(np.std(differences, ddof=1)) if len(differences) > 1 else None
            test_key = f"{pair_key}:{metric}"
            pvalue = _sign_flip_pvalue(differences, _rng_for(f"signflip:{test_key}"))
            raw_p[test_key] = pvalue
            comparisons[pair_key]["metrics"][metric] = {
                "n": len(differences),
                "mean_difference": None if not differences else float(np.mean(differences)),
                "differences": differences,
                "bootstrap_mean_difference_95ci": _bootstrap(
                    differences, _rng_for(f"paired:{test_key}")),
                "paired_standardized_effect_dz": (
                    None if not differences or sd is None or sd < 1e-12
                    else float(np.mean(differences) / sd)),
                "sign_flip_p_raw": pvalue,
            }
        layout_diff = [by_mode[left][seed]["layout_complete"] -
                       by_mode[right][seed]["layout_complete"] for seed in common]
        comparisons[pair_key]["layout_completion_difference"] = {
            "mean": None if not layout_diff else float(np.mean(layout_diff)),
            "differences": layout_diff,
        }
    adjusted = _holm(raw_p)
    for pair_key, comparison in comparisons.items():
        for metric, result in comparison["metrics"].items():
            result["sign_flip_p_holm"] = adjusted[f"{pair_key}:{metric}"]

    return {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": protocol["scope"], "protocol": str(PROTOCOL_PATH.relative_to(ROOT)),
        "rows": len(rows), "execution_failures": execution_failures,
        "aggregates": aggregates, "paired_comparisons": comparisons,
        "complete": (not execution_failures and all(
            aggregates[mode]["n_layouts"] == len(SEEDS) for mode in MODES)),
    }


def _write_markdown(summary):
    def _fmt(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"

    def _paired(pair_key, metric):
        result = summary["paired_comparisons"][pair_key]["metrics"][metric]
        ci = result["bootstrap_mean_difference_95ci"]
        return (
            f"Δ={_fmt(result['mean_difference'])}，95% CI "
            f"[{_fmt(ci[0])}, {_fmt(ci[1])}]，"
            f"d_z={_fmt(result['paired_standardized_effect_dz'], 2)}，"
            f"Holm p={_fmt(result['sign_flip_p_holm'], 4)}"
        )

    lines = [
        "# 正式规划消融报告（MuJoCo）", "",
        f"生成时间：{summary['created_at']}", "",
        "> 本报告只支持MuJoCo仿真结论，不包含实物证据。", "",
        "## 汇总", "",
        "| 方法 | 完整布局 | 物块成功率 | 仿真任务时间/s | 接触丢失/(轮·s) | 峰值侧滑/(m/s) | 规划墙钟/s | 内部超时 | 失败 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, (_, _, label) in MODES.items():
        item = summary["aggregates"][mode]
        def mean(metric):
            return _fmt(item[metric]["mean"])
        lines.append(
            f"| {label} | {item['complete_layouts']}/{item['n_layouts']} | "
            f"{(100 * item['block_success_rate'] if item['block_success_rate'] is not None else 0):.1f}% | "
            f"{mean('simulated_task_s')} | {mean('total_wheel_contact_loss_s')} | "
            f"{mean('max_abs_lateral_slip_proxy_mps')} | {mean('planning_wall_time_s')} | "
            f"{item['full_search_timeouts']} | {sum(item['failure_reasons'].values())} |")
    lines += [
        "", "## 预注册配对推断", "",
        "差值均按“前者减后者”计算；连续指标仅纳入双方均完整搬运三个物块的布局；"
        "接触丢失、侧滑、任务时间和规划时间越小越好。", "",
        "### 力学规划 B4 相对效率基线 B3", "",
        f"- 接触丢失：{_paired('b4_stable_rolling_minus_b3_astar_rolling', 'total_wheel_contact_loss_s')}。",
        f"- 峰值侧滑代理：{_paired('b4_stable_rolling_minus_b3_astar_rolling', 'max_abs_lateral_slip_proxy_mps')}。",
        f"- 仿真任务时间：{_paired('b4_stable_rolling_minus_b3_astar_rolling', 'simulated_task_s')}。",
        f"- 规划墙钟：{_paired('b4_stable_rolling_minus_b3_astar_rolling', 'planning_wall_time_s')}。", "",
        "若共同完整布局数为0，则不报告连续指标的优劣或显著性；完成率本身是主要结果。", "",
        "### 完整方法 Full 相对 B4", "",
        f"- 接触丢失：{_paired('full_joint_minus_b4_stable_rolling', 'total_wheel_contact_loss_s')}。",
        f"- 峰值侧滑代理：{_paired('full_joint_minus_b4_stable_rolling', 'max_abs_lateral_slip_proxy_mps')}。",
        f"- 仿真任务时间：{_paired('full_joint_minus_b4_stable_rolling', 'simulated_task_s')}。",
        f"- 规划墙钟：{_paired('full_joint_minus_b4_stable_rolling', 'planning_wall_time_s')}。", "",
        "Full与B4的连续指标只在双方均完整的相同布局上比较；若B4没有完整布局，"
        "当前实验只能支持Full的完成率和可行性结论，不能声称连续性能显著优于B4。", "",
        "## 失败与时间预算", "",
        f"- 子进程执行失败：{len(summary['execution_failures'])}。",
        f"- Full内部15 s单次搜索超时：{summary['aggregates']['full_joint']['full_search_timeouts']}。",
        "- 表中规划墙钟是一次三物块任务内多次规划调用的累计值，因此可以高于15 s单次搜索预算。", "",
        "## 可解释安全指标", "",
        f"- B4：平均最大安全利用率ρ={_fmt(summary['aggregates']['b4_stable_rolling']['max_predicted_safety_utilization']['mean'])}，平均安全暴露={_fmt(summary['aggregates']['b4_stable_rolling']['predicted_safety_exposure_s']['mean'])} s。",
        f"- Full：平均最大安全利用率ρ={_fmt(summary['aggregates']['full_joint']['max_predicted_safety_utilization']['mean'])}，平均安全暴露={_fmt(summary['aggregates']['full_joint']['predicted_safety_exposure_s']['mean'])} s。",
        "- B0—B3不调用力学原语评估，因此这些字段记为缺失值，不解释为零风险。ρ≤1表示轮载、摩擦、滑移与悬架行程四项硬约束同时满足。", "",
        "## 统计说明", "",
              "连续指标使用同一随机布局的配对Bootstrap 95%区间和配对符号翻转检验；",
              "协议内所有连续比较统一进行Holm校正。成功率报告Wilson 95%区间。",
              "原始逐布局数据、预注册协议和完整JSON结果均与本报告一并保存。", ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _execute(mode, planner, task_planner, label, seed, path, timeout_s):
    command = [sys.executable, str(ROOT / "main.py"), "--no-render", "--auto",
               "--random", "--seed", str(seed), "--planner", planner,
               "--task-planner", task_planner, "--carry-mode", "weld",
               "--operation-hold", "brake", "--report", str(path)]
    started = time.perf_counter()
    try:
        result = subprocess.run(
            command, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout_s)
        wall = float(time.perf_counter() - started)
        report = _valid_report(path, planner, task_planner) if path.exists() else None
        if report is None:
            return None, {"mode": mode, "seed": seed,
                          "reason": "missing_or_invalid_report",
                          "returncode": int(result.returncode),
                          "stdout_tail": result.stdout[-1600:],
                          "stderr_tail": result.stderr[-1600:]}
        report["_path"] = str(path)
        return _row(mode, label, seed, report, wall, int(result.returncode)), None
    except subprocess.TimeoutExpired as exc:
        return None, {"mode": mode, "seed": seed, "reason": "timeout",
                      "stdout_tail": (exc.stdout or "")[-1600:]}


def main():
    protocol = _write_protocol_once()
    if protocol["actual_seed_count"] != len(SEEDS):
        raise RuntimeError("预注册样本量与代码种子数不一致")
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows, execution_failures, pending = [], [], []
    mode_order = {mode: index for index, mode in enumerate(MODES)}
    for seed in SEEDS:
        for mode, (planner, task_planner, label) in MODES.items():
            path = REPORTS / f"{mode}_seed{seed}.json"
            report = _valid_report(path, planner, task_planner) if path.exists() else None
            if report is not None:
                report["_path"] = str(path)
                rows.append(_row(mode, label, seed, report, None, None))
            else:
                pending.append((mode, planner, task_planner, label, seed, path))

    def checkpoint():
        rows.sort(key=lambda row: (SEEDS.index(int(row["seed"])),
                                   mode_order[row["mode"]]))
        _save_rows(rows)
        progress = {
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scope": protocol["scope"], "complete": False,
            "completed_rows": len(rows), "planned_rows": len(SEEDS) * len(MODES),
            "execution_failures": execution_failures,
        }
        SUMMARY_PATH.write_text(json.dumps(progress, ensure_ascii=False, indent=2),
                                encoding="utf-8")

    checkpoint()
    total = len(SEEDS) * len(MODES)
    completed = len(rows)
    # 每个无界面MuJoCo子进程约占80 MB；当前工作站有20个逻辑处理器。
    # 十二路并行约占1 GB内存，并保留其余处理器供绘图和系统交互使用。
    workers = min(12, max(1, len(pending)))
    print(f"[formal] resume={completed}/{total}, pending={len(pending)}, workers={workers}",
          flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for task in pending:
            mode, planner, task_planner, label, seed, path = task
            print(f"[formal submit] {label}, seed={seed}", flush=True)
            future = executor.submit(
                _execute, mode, planner, task_planner, label, seed, path,
                protocol["timeout_s_per_process"])
            futures[future] = task
        for future in concurrent.futures.as_completed(futures):
            task = futures[future]
            mode, _, _, label, seed, _ = task
            row, failure = future.result()
            completed += 1
            if failure is not None:
                execution_failures.append(failure)
                print(f"[formal {completed}/{total}] {label}, seed={seed} -> failed",
                      flush=True)
            else:
                rows.append(row)
                print(f"[formal {completed}/{total}] {label}, seed={seed} -> "
                      f"{row['successes']}/3", flush=True)
            checkpoint()
    summary = _summarize(rows, execution_failures, protocol)
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(summary)
    print(json.dumps({"output": str(SUMMARY_PATH), "raw": str(RAW_PATH),
                      "report": str(REPORT_PATH), "complete": summary["complete"],
                      "execution_failures": len(execution_failures)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
