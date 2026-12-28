"""R5 candidate: certified bounded refinement after parent recovery fails.

The R4/R3/R2/R1 files and all their registered results stay unchanged. The
scientific mechanics model, RGB recovery and original driver guard chain are
inherited. A failed eight-direction exit gets bounded 16/32/64 refinement and
a measured escape checkpoint followed by a fresh parent-budget route plan.
"""
from __future__ import annotations

import json

import main_ub4_9_r4 as parent
from execution_boundary_ub4_r2 import _json_finite
from nav_ub4_9_r5 import R5GridMap, navigation_recovery_summary
from execution_navigation_ub4_9_r5 import R5KinematicDriver


frozen_main = parent.frozen_main
main_v2 = parent.main_v2
R5Controller = parent.R4Controller
R5SimEnv = parent.R4SimEnv
R5Perception = parent.R4Perception
selector = parent.parent.selector
_parent_writer = frozen_main.write_report
# The task session and execution construct maps from this runtime binding.
# Do not configure task search again or wrap the exact caches a second time.
frozen_main.GridMap = R5GridMap
frozen_main.KinematicDriver = R5KinematicDriver


def _write_r5_report(*args, **kwargs):
    path = _parent_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 20
    report["software_variant"] = "ub4_9_r5_certified_refined_navigation_recovery"
    report["ub4_v9_release"] = {
        "version": "U-B4.9-R5", "scientific_method": "U-B4.9",
        "parent_release": "U-B4.9-R4", "mechanics_core": "U-B4.4-frozen",
        "mechanics_model_changed": False, "safety_thresholds_changed": False,
        "base_controller_and_RGB_recovery_changed": False,
        "task_candidate_order_and_work_budgets_changed": False,
        "additional_local_recovery_work": "bounded 16/32/64 direction refinement after original eight fail",
        "returned_bridge_requires_additional_continuous_certificate": True,
        "refined_exit_requires_measured_checkpoint_then_fresh_plan": True,
        "status": "candidate; qualification_is_recorded_separately",
    }
    report["ub4_v9"]["promotion_status"] = "R5_candidate_not_automatically_promoted"
    report["ub4_r5_navigation_recovery"] = navigation_recovery_summary()
    report["ub4_r5_component_configuration"] = {
        "certified_refined_navigation_active": frozen_main.GridMap is R5GridMap,
        "R4_controller_preserved": frozen_main.Controller is R5Controller,
        "R4_driver_guard_chain_preserved": issubclass(R5KinematicDriver, parent.R4KinematicDriver),
        "protected_refined_exit_execution_active": frozen_main.KinematicDriver is R5KinematicDriver,
    }
    report["ub4_r5"] = {
        "release": "U-B4.9-R5", "R1_R2_R3_R4_frozen_files_preserved": True,
        "mechanics_and_original_safety_thresholds_changed": False,
        "navigation_recovery_direction_search_changed": True,
        "additional_local_search_is_not_equal_compute_budget": True,
        "new_fallback_does_not_use_object_truth_outside_existing_observation_map": True,
        "evidence_boundary": "development until separate preregistration; no reinterpretation of failed R4 holdout",
    }
    path.write_text(json.dumps(_json_finite(report), ensure_ascii=False,
        indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


frozen_main.write_report = _write_r5_report


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    frozen_main.main()
