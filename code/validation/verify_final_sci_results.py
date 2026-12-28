"""Audit the frozen, post-development SCI experiment bundle.

This script is intentionally outside the U-B4 freeze manifest: it only reads the
frozen model/protocol files and the post-freeze results.  It never changes model
parameters or reruns a failed case.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "output" / "research" / "data"
OUTPUT = DATA / "final_sci_validation.json"
REPORT = ROOT / "output" / "research" / "final_sci_validation.md"

FORMAL_PROTOCOL = DATA / "formal_sci_protocol.json"
FORMAL_SUMMARY = DATA / "formal_sci_summary.json"
FORMAL_ROWS = DATA / "formal_sci_rows.csv"
OLD_PROTOCOL = DATA / "formal_ablation_protocol.json"
PLANNER_PROTOCOL = DATA / "planner_benchmark_final_protocol.json"
PLANNER_RESULT = DATA / "planner_benchmark_final.json"
PLANNER_CSV = DATA / "planner_benchmark_final.csv"
FULL_PROTOCOL = DATA / "full_method_final_protocol.json"
FULL_RESULT = ROOT / "output" / "full_method_final_acceptance.json"
FREEZE_MANIFEST = DATA / "ub4_freeze_manifest.json"
FREEZE_HASH = DATA / "ub4_freeze_manifest.sha256"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def close(a, b, tol=1e-12):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def main():
    required = (
        FORMAL_PROTOCOL, FORMAL_SUMMARY, FORMAL_ROWS, OLD_PROTOCOL,
        PLANNER_PROTOCOL, PLANNER_RESULT, PLANNER_CSV,
        FULL_PROTOCOL, FULL_RESULT, FREEZE_MANIFEST, FREEZE_HASH,
    )
    missing = [str(path.relative_to(ROOT)) for path in required
               if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing final evidence files: {missing}")

    manifest = load(FREEZE_MANIFEST)
    expected_manifest_hash = FREEZE_HASH.read_text(encoding="ascii").strip()
    actual_manifest_hash = sha256(FREEZE_MANIFEST)
    frozen_mismatches = []
    for relative, meta in manifest["frozen_files"].items():
        path = ROOT / relative
        actual = sha256(path) if path.exists() else None
        if actual != meta["sha256"]:
            frozen_mismatches.append({
                "file": relative,
                "expected": meta["sha256"],
                "actual": actual,
            })

    formal_protocol = load(FORMAL_PROTOCOL)
    formal = load(FORMAL_SUMMARY)
    old_protocol = load(OLD_PROTOCOL)
    with FORMAL_ROWS.open("r", encoding="utf-8-sig", newline="") as stream:
        formal_rows = list(csv.DictReader(stream))

    seeds = list(formal_protocol["seeds_frozen"])
    methods = list(formal_protocol["methods_frozen"])
    formal_keys = [(int(row["seed"]), row["mode"]) for row in formal_rows]
    expected_formal_keys = set(itertools.product(seeds, methods))
    actual_formal_keys = set(formal_keys)
    method_counts = Counter(row["mode"] for row in formal_rows)
    seed_counts = Counter(int(row["seed"]) for row in formal_rows)

    aggregate_consistency = {}
    for method in methods:
        rows = [row for row in formal_rows if row["mode"] == method]
        aggregate = formal["aggregates"][method]
        completed = sum(int(row["layout_complete"]) for row in rows)
        block_successes = sum(int(row["successes"]) for row in rows)
        aggregate_consistency[method] = {
            "row_count_matches": len(rows) == len(seeds) == aggregate["n_layouts"],
            "complete_count_matches": completed == aggregate["complete_layouts"],
            "layout_rate_matches": close(
                completed / len(seeds), aggregate["layout_completion_rate"]),
            "block_rate_matches": close(
                block_successes / (3 * len(seeds)),
                aggregate["block_success_rate"]),
        }

    pair_scope_consistency = {}
    for pair_name, pair in formal["paired_comparisons"].items():
        left, right = pair_name.split("_minus_", maxsplit=1)
        by_key = {(int(row["seed"]), row["mode"]): row
                  for row in formal_rows}
        shared = sum(
            int(by_key[(seed, left)]["layout_complete"]) == 1 and
            int(by_key[(seed, right)]["layout_complete"]) == 1
            for seed in seeds
        )
        metric_ns = {name: metric["n"]
                     for name, metric in pair["metrics"].items()}
        pair_scope_consistency[pair_name] = {
            "paired_layouts": pair["n_pairs"] == len(seeds),
            "shared_complete_layouts": shared,
            "all_continuous_metrics_use_only_shared_complete_layouts": all(
                int(n) == shared for n in metric_ns.values()),
        }

    planner_protocol = load(PLANNER_PROTOCOL)
    planner = load(PLANNER_RESULT)
    planner_methods = list(planner_protocol["methods"])
    planner_scenes = [int(scene["scene"])
                      for scene in planner_protocol["scenes"]]
    planner_keys = [(int(row["scene"]), row["method"])
                    for row in planner["rows"]]
    expected_planner_keys = set(itertools.product(
        planner_scenes, planner_methods))
    actual_planner_keys = set(planner_keys)
    planner_summary_consistency = {}
    for method in planner_methods:
        rows = [row for row in planner["rows"] if row["method"] == method]
        summary = planner["summary"][method]
        planner_summary_consistency[method] = {
            "query_count_matches": len(rows) == summary["query_count"],
            "success_count_matches": (
                sum(bool(row["success"]) for row in rows) ==
                summary["success_count"]),
            "robust_count_matches": (
                sum(bool(row["robust_feasible"]) for row in rows) ==
                summary["robust_feasible_count"]),
        }

    full_protocol = load(FULL_PROTOCOL)
    full = load(FULL_RESULT)
    full_record_seeds = [int(row["seed"]) for row in full["records"]]

    freeze_time = parse_time(manifest["frozen_at"])
    formal_time = parse_time(formal["created_at"])
    planner_time = parse_time(planner["created_at"])
    full_time = parse_time(full["created_at"])

    checks = {
        "freeze_manifest_hash_matches": (
            expected_manifest_hash == actual_manifest_hash),
        "all_frozen_files_unchanged": not frozen_mismatches,
        "all_freeze_prerequisites_passed": all(
            manifest["prerequisite_checks"].values()),
        "formal_protocol_was_frozen": (
            "output/research/data/formal_sci_protocol.json" in
            manifest["frozen_files"]),
        "planner_protocol_was_frozen": (
            "output/research/data/planner_benchmark_final_protocol.json" in
            manifest["frozen_files"]),
        "full_protocol_was_frozen": (
            "output/research/data/full_method_final_protocol.json" in
            manifest["frozen_files"]),
        "final_results_postdate_freeze": all(
            stamp > freeze_time for stamp in
            (formal_time, planner_time, full_time)),
        "formal_summary_complete": bool(formal["complete"]),
        "formal_execution_failures_zero": not formal["execution_failures"],
        "formal_row_count_180": len(formal_rows) == 180 == formal["rows"],
        "formal_no_duplicate_seed_method_rows": (
            len(formal_keys) == len(actual_formal_keys)),
        "formal_exact_seed_method_matrix": (
            actual_formal_keys == expected_formal_keys),
        "formal_each_method_has_30_rows": all(
            method_counts[method] == 30 for method in methods),
        "formal_each_seed_has_6_methods": all(
            seed_counts[seed] == 6 for seed in seeds),
        "formal_aggregates_match_raw_rows": all(
            all(item.values()) for item in aggregate_consistency.values()),
        "formal_continuous_metrics_use_shared_complete_layouts": all(
            item["paired_layouts"] and
            item["all_continuous_metrics_use_only_shared_complete_layouts"]
            for item in pair_scope_consistency.values()),
        "final_formal_seeds_disjoint_from_old_formal_seeds": not (
            set(seeds) & set(old_protocol["seeds_frozen"])),
        "planner_row_count_150": len(planner["rows"]) == 150,
        "planner_no_duplicate_scene_method_rows": (
            len(planner_keys) == len(actual_planner_keys)),
        "planner_exact_scene_method_matrix": (
            actual_planner_keys == expected_planner_keys),
        "planner_summaries_match_raw_rows": all(
            all(item.values())
            for item in planner_summary_consistency.values()),
        "planner_ustable_all_queries_robust_feasible": (
            planner["summary"]["ustable"]["success_count"] == 30 and
            planner["summary"]["ustable"]["robust_feasible_count"] == 30),
        "full_acceptance_exact_seed_set": (
            len(full_record_seeds) == len(seeds) and
            len(set(full_record_seeds)) == len(seeds) and
            set(full_record_seeds) == set(seeds) ==
            set(full_protocol["seeds"])),
        "full_plan_acceptance_passed": (
            bool(full["passed"]) and all(full["checks"].values())),
    }

    result_files = (
        FORMAL_SUMMARY, FORMAL_ROWS, PLANNER_RESULT, PLANNER_CSV, FULL_RESULT,
    )
    result_hashes = {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
        for path in result_files
    }
    validation = {
        "validated_at": datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "scope": "post-freeze MuJoCo SCI evidence; no hardware claim",
        "passed": all(checks.values()),
        "checks": checks,
        "freeze": {
            "manifest_sha256": actual_manifest_hash,
            "frozen_file_count": len(manifest["frozen_files"]),
            "mismatches": frozen_mismatches,
        },
        "formal": {
            "seeds": len(seeds),
            "methods": len(methods),
            "rows": len(formal_rows),
            "method_counts": dict(method_counts),
            "seed_overlap_with_old_protocol": sorted(
                set(seeds) & set(old_protocol["seeds_frozen"])),
            "aggregate_consistency": aggregate_consistency,
            "pair_scope_consistency": pair_scope_consistency,
            "aggregates": formal["aggregates"],
        },
        "planner": {
            "scenes": len(planner_scenes),
            "methods": len(planner_methods),
            "rows": len(planner["rows"]),
            "summary_consistency": planner_summary_consistency,
            "summary": planner["summary"],
        },
        "full_plan_acceptance": {
            "records": len(full["records"]),
            "passed": full["passed"],
            "checks": full["checks"],
        },
        "result_sha256": result_hashes,
    }
    OUTPUT.write_text(json.dumps(validation, ensure_ascii=False, indent=2),
                      encoding="utf-8")

    aggregates = formal["aggregates"]
    planner_summary = planner["summary"]
    report = [
        "# 最终SCI实验独立审计",
        "",
        f"审计时间：{validation['validated_at']}",
        "",
        "> 审计范围仅为MuJoCo仿真证据，不包含实物安全认证。",
        "",
        f"总结果：{'通过' if validation['passed'] else '未通过'}。",
        "",
        "## 完整性",
        "",
        f"- 冻结文件：{len(manifest['frozen_files'])}个，哈希不一致"
        f"{len(frozen_mismatches)}个。",
        f"- 正式消融：{len(seeds)}个新种子 × {len(methods)}种方法 = "
        f"{len(formal_rows)}行；执行故障{len(formal['execution_failures'])}个。",
        f"- 强基线规划：{len(planner_scenes)}张新场景 × "
        f"{len(planner_methods)}种方法 = {len(planner['rows'])}行。",
        f"- Full计划级验收：{len(full['records'])}/{len(seeds)}个布局已记录，"
        f"四项检查全部{'通过' if full['passed'] else '未通过'}。",
        f"- 新旧正式种子重合：{len(set(seeds) & set(old_protocol['seeds_frozen']))}。",
        "",
        "## 正式消融主要结果",
        "",
    ]
    for method in methods:
        item = aggregates[method]
        report.append(
            f"- {item['label']}：完整布局{item['complete_layouts']}/30，"
            f"物块成功率{100 * item['block_success_rate']:.1f}%，"
            f"峰值侧滑均值{item['max_abs_lateral_slip_proxy_mps']['mean']:.3f} m/s。")
    report.extend([
        "",
        "Full的物块成功率和侧滑指标最好，但完整布局20/30，低于B3与B4的22/30；"
        "因此不得表述为端到端完成率全面优于基线。",
        "",
        "## 强基线与速度代价",
        "",
        f"- U-B4规划成功{planner_summary['ustable']['success_count']}/30，"
        f"鲁棒可行{planner_summary['ustable']['robust_feasible_count']}/30；"
        f"旧B4规划成功{planner_summary['stable']['success_count']}/30，"
        f"鲁棒可行{planner_summary['stable']['robust_feasible_count']}/30。",
        f"- U-B4平均速度档"
        f"{planner_summary['ustable']['selected_speed_scale']['mean']:.3f}，"
        f"执行时间倍率中位数"
        f"{planner_summary['ustable']['execution_time_multiplier']['median']:.3f}。",
        f"- B4与U-B4共同成功的{planner_summary['paired_b4_to_ub4_speedup']['n']}组中，"
        f"U-B4规划中位加速"
        f"{planner_summary['paired_b4_to_ub4_speedup']['median']:.2f}倍。",
        "",
        "## 可追溯性",
        "",
        f"冻结清单SHA256：`{actual_manifest_hash}`。",
        "结果文件SHA256已保存在`output/research/data/final_sci_validation.json`。",
        "",
    ])
    REPORT.write_text("\n".join(report), encoding="utf-8")

    print(json.dumps({
        "passed": validation["passed"],
        "checks": len(checks),
        "formal_rows": len(formal_rows),
        "planner_rows": len(planner["rows"]),
        "full_records": len(full["records"]),
        "output": str(OUTPUT),
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))
    if not validation["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise SystemExit(f"final SCI validation failed: {failed}")


if __name__ == "__main__":
    main()
