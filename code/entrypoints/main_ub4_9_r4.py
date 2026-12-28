"""R4 development candidate; frozen R1/R2/R3 remain unchanged on disk.

Keep the exact R3 planning caches and frozen mechanics. Restore the commanded
grasp pose after RGB reobservation, and safely retract after final empty-hand
failure before another task decision. Qualification is a separate protocol.
"""
from __future__ import annotations

import json

import main_ub4_9_r3 as parent
from execution_boundary_ub4_r2 import _json_finite
from observation_ub4_9_r4 import R4NominalRecoveryMixin
from recovery_ub4_9_r4 import install_final_failure_recovery


frozen_main = parent.frozen_main
main_v2 = parent.main_v2
_parent_writer = frozen_main.write_report


class R4Controller(R4NominalRecoveryMixin, parent.R3Controller):
    """Same per-step safety guards, explicit nominal recovery provenance."""


R4SimEnv = parent.R3SimEnv
R4Perception = parent.R3Perception
R4KinematicDriver = parent.R3KinematicDriver
frozen_main.Controller = R4Controller
# Kept for explicit, separately labelled development ablations; normal entry
# and all registered runs use both installed R4 components below.
parent_run_single = frozen_main._run_single
parent_choose_target = frozen_main.choose_target
final_failure_recovery = install_final_failure_recovery(frozen_main)
_guarded_run_single = frozen_main._run_single
_guarded_choose_target = frozen_main.choose_target


def _write_r4_report(*args, **kwargs):
    path = _parent_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 19
    report["software_variant"] = "ub4_9_r4_nominal_recovery_and_empty_hand_retraction"
    report["ub4_v9_release"] = {
        "version": "U-B4.9-R4", "scientific_method": "U-B4.9",
        "parent_release": "U-B4.9-R3", "mechanics_core": "U-B4.4-frozen",
        "mechanics_model_changed": False, "safety_thresholds_changed": False,
        "task_candidate_order_and_work_budgets_changed": False,
        "status": "development_candidate; qualification_is_recorded_separately",
    }
    report["ub4_v9"]["promotion_status"] = "R4_candidate_not_automatically_promoted"
    controller = getattr(R4SimEnv.latest_instance, "execution_safety_controller", None)
    if controller is not None:
        method = getattr(controller, "nominal_recovery_summary", None)
        report["ub4_r4_observation_recovery"] = (method() if method else {
            "policy": "disabled_in_explicit_development_ablation"})
    report["ub4_r4_final_failure_recovery"] = final_failure_recovery.summary()
    report["ub4_r4_component_configuration"] = {
        "nominal_recovery_active": isinstance(controller, R4Controller),
        "final_failure_recovery_active": (
            frozen_main._run_single is _guarded_run_single and
            frozen_main.choose_target is _guarded_choose_target),
    }
    report["ub4_r4"] = {
        "release": "U-B4.9-R4", "R1_R2_R3_frozen_files_preserved": True,
        "mechanics_and_safety_thresholds_changed": False,
        "optimization_scope": ["nominal_command_not_tracking_error_as_return_target",
            "guarded_actual_retraction_after_final_empty_hand_failure"],
        "R3_failed_holdout_retained": "output/research/ub4_r3/paired_holdout/protocol.json",
        "evidence_boundary": "development until separate preregistered protocol; no truth RGB correction",
    }
    path.write_text(json.dumps(_json_finite(report), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    return path


frozen_main.write_report = _write_r4_report


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    frozen_main.main()
