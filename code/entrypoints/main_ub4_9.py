"""U-B4.9 candidate: U-B4.7 plus coarse-start alias recovery."""
from __future__ import annotations

import json

import main_ub4_7
from nav_ub4_9 import AliasSafeGridMap


frozen_main = main_ub4_7.frozen_main
main_v2 = main_ub4_7.main_v2
_parent_writer = frozen_main.write_report


def _write_ub4_9_report(*args, **kwargs):
    path = _parent_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 15
    report["software_variant"] = "ub4_9_coarse_start_alias_candidate"
    report["ub4_v9"] = {
        "version": "U-B4.9-development",
        "parent_system": "U-B4.7",
        "mechanics_core": "U-B4.4-frozen",
        "mechanics_model_changed": False,
        "safety_thresholds_changed": False,
        "task_search_policy_changed": False,
        "planner_correction": (
            "recover a continuously free start that rounds into an occupied "
            "40 mm uncertainty-planner cell via the existing monotone-"
            "clearance escape path, followed by the unchanged mechanics gate"
        ),
        "promotion_status": "development_candidate_pending_validation",
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


frozen_main.GridMap = AliasSafeGridMap
frozen_main.write_report = _write_ub4_9_report


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    frozen_main.main()

