"""Promoted U-B4.9-R1 release entry.

R1 is a release hardening patch, not a new mechanics or planning method.  It
loads the frozen U-B4.9 implementation, replaces only its GridMap subclass
with the API-compatible release subclass, and records the released identity.
"""
from __future__ import annotations

import json

import main_ub4_9
from nav_ub4_9_release import ReleaseAliasSafeGridMap


frozen_main = main_ub4_9.frozen_main
main_v2 = main_ub4_9.main_v2
_candidate_writer = frozen_main.write_report


def _write_ub4_9_release_report(*args, **kwargs):
    path = _candidate_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 16
    report["software_variant"] = "ub4_9_r1_final"
    candidate = dict(report.get("ub4_v9") or {})
    candidate["promotion_status"] = "promoted_by_preregistered_paired_holdout"
    report["ub4_v9"] = candidate
    report["ub4_v9_release"] = {
        "version": "U-B4.9-R1",
        "scientific_method": "U-B4.9",
        "parent_candidate": "U-B4.9-frozen",
        "mechanics_core": "U-B4.4-frozen",
        "mechanics_model_changed": False,
        "safety_thresholds_changed": False,
        "task_search_policy_changed": False,
        "alias_recovery_algorithm_changed": False,
        "release_hardening": [
            "restore parent astar_uncertainty argument order",
            "restore parent 80000-state default search budget",
            "validate mechanics and constraint mode before alias dispatch",
            "fail closed below the execution guard's 12 mm real clearance",
            "record alias trigger separately from successful recovery",
        ],
        "status": "final_release",
    }
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


frozen_main.GridMap = ReleaseAliasSafeGridMap
frozen_main.write_report = _write_ub4_9_release_report


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    frozen_main.main()

