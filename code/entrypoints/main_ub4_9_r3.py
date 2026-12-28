"""R3 candidate: single-camera active reobservation and exact planning caches.

R1/R2 files, safety models and experiment evidence stay intact on disk.
This module explicitly assembles the new components in only this process.
"""
from __future__ import annotations

from copy import deepcopy
import json

import main_ub4_9_r2 as parent
import main_ub4_7
import main_v6_taskfix
from execution_boundary_ub4_r2 import _json_finite
from observation_ub4_9_r3 import R3ControllerMixin, R3PerceptionMixin
from task_search_ub4_9_r3 import configure_task_search


frozen_main = parent.frozen_main
main_v2 = parent.main_v2
_parent_writer = frozen_main.write_report
_parent_perception = frozen_main.Perception


class R3Perception(R3PerceptionMixin, _parent_perception):
    """Original fixed RGB camera with timestamp-preserving observation cache."""


class R3Controller(R3ControllerMixin, parent.R2Controller):
    """R2 step guards plus bounded, collision-checked active reobservation."""


class R3KinematicDriver(parent.R2KinematicDriver):
    def __init__(self, env, *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        # Reuse the perception-built execution obstacle map; do not fetch
        # hidden block coordinates to authorize an RGB recovery motion.
        env.r3_execution_map = self.gmap


R3SimEnv = parent.R2SimEnv
frozen_main.Perception = R3Perception
frozen_main.Controller = R3Controller
frozen_main.KinematicDriver = R3KinematicDriver
main_ub4_7.U_B4_7Perception = R3Perception
selector = configure_task_search(
    frozen_main, main_v2, main_v6_taskfix, main_ub4_7)
# The inherited R2 report writer reads its module's selector at report time.
parent.selector = selector


def _write_r3_report(*args, **kwargs):
    path = _parent_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 18
    report["software_variant"] = "ub4_9_r3_observation_and_exact_cache"
    report["ub4_v9_release"] = {
        "version": "U-B4.9-R3", "scientific_method": "U-B4.9",
        "parent_release": "U-B4.9-R2", "mechanics_core": "U-B4.4-frozen",
        "mechanics_model_changed": False, "safety_thresholds_changed": False,
        "task_candidate_order_and_work_budgets_changed": False,
        "fixed_single_camera_configuration_changed": False,
        "status": "candidate; evidence_role_is_defined_by_validation_protocol",
    }
    report["ub4_v9"]["promotion_status"] = (
        "R3_candidate; do_not_relabel_R1_or_R2_results")
    # The inherited R2 writer already collected this R3 selector and applied
    # its strict-JSON unknown/nonapplicable-value policy. Re-reading the raw
    # selector would reintroduce +inf suspension margins for geometric-only
    # assessments. Reuse the sanitized trace, without suppressing real
    # numerical-abort flags or changing any physical/safety statistics.
    report["ub4_r3_task_search"] = deepcopy(report["ub4_r2_task_search"])
    observer = R3Perception.latest_instance
    if observer is not None:
        method = getattr(observer, "r3_observation_summary", None)
        report["ub4_r3_observation"] = (method() if method else
                                         observer.control_observation_summary())
    controller = getattr(R3SimEnv.latest_instance, "execution_safety_controller", None)
    if controller is not None:
        method = getattr(controller, "rgb_recovery_summary", None)
        report["ub4_r3_rgb_recovery"] = method() if method else None
    report["ub4_r3"] = {
        "release": "U-B4.9-R3",
        "R1_and_R2_frozen_files_preserved": True,
        "mechanics_and_safety_thresholds_changed": False,
        "optimization_scope": [
            "single_camera_bounded_active_reobservation",
            "cached_RGB_estimates_keep_original_measurement_time",
            "exact_query_local_collision_and_choice_local_leaf_caches",
            "same_model_numeric_array_preparation_hoisted_out_of_leaf_queries",
        ],
        "evidence_boundary": (
            "simulation; truth telemetry is not RGB object-position control; "
            "record perception, transport and validation role per run"),
    }
    # New telemetry must obey the same parent report policy as inherited
    # fields, including on a numerical-terminal path. Unknown becomes null;
    # terminal flags/codes remain present and still fail qualification.
    report = _json_finite(report)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    return path


frozen_main.write_report = _write_r3_report


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    frozen_main.main()
