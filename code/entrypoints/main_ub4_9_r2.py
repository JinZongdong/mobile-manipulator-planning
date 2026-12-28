"""U-B4.9-R2 correctness patch, with every frozen R1 file left intact.

The scientific mechanics model and safety thresholds are unchanged. R2 fixes
state synchronization, interruptibility and task-search reproducibility.
"""
from __future__ import annotations

import json

import main_ub4_9_release as parent
import main_ub4_7
import main_v6_taskfix
from execution_safety_ub4_9_r2 import (
    ContactSnapshotSyncEnvMixin, InterruptibleControllerMixin)
from nav_ub4_9_r2 import R2KinematicDriver
from task_search_ub4_9_r2 import configure_task_search
from execution_boundary_ub4_r2 import install_execution_boundaries


frozen_main = parent.frozen_main
main_v2 = parent.main_v2
_parent_writer = frozen_main.write_report
_parent_env = frozen_main.SimEnv
_parent_controller = frozen_main.Controller


class R2SimEnv(ContactSnapshotSyncEnvMixin, _parent_env):
    """R1 physics with synchronized post-brake contact snapshots."""


class R2Controller(InterruptibleControllerMixin, _parent_controller):
    def __init__(self, env, *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        env.execution_safety_controller = self


frozen_main.SimEnv = R2SimEnv
frozen_main.Controller = R2Controller
frozen_main.KinematicDriver = R2KinematicDriver
# The inherited report writer reads this class attribute for payload telemetry.
# Rebinding it in this process does not edit the original module on disk.
main_ub4_7.U_B4_7SimEnv = R2SimEnv
selector = configure_task_search(
    frozen_main, main_v2, main_v6_taskfix, main_ub4_7)
frozen_main.choose_target = selector.choose_target
execution_boundary = install_execution_boundaries(frozen_main)


def _write_r2_report(*args, **kwargs):
    path = _parent_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 17
    report["software_variant"] = "ub4_9_r2_correctness_patch"
    report["ub4_v9_release"] = {
        "version": "U-B4.9-R2", "scientific_method": "U-B4.9",
        "parent_release": "U-B4.9-R1", "mechanics_core": "U-B4.4-frozen",
        "mechanics_model_changed": False, "safety_thresholds_changed": False,
        "task_search_policy_changed": True,
        "alias_recovery_algorithm_changed": False,
        "status": "correctness_patch_qualification_recorded_separately",
    }
    report["ub4_v9"]["promotion_status"] = (
        "scientific_parent_promoted; R2_patch_has_separate_qualification")
    report["ub4_r2_task_search"] = selector.summary()
    environment = R2SimEnv.latest_instance
    if environment is not None:
        report["ub4_r2_contact_sync"] = environment.contact_snapshot_sync_summary()
        controller = getattr(environment, "execution_safety_controller", None)
        if controller is not None:
            report["ub4_r2_manipulation_safety"] = controller.execution_safety_summary()
    report["ub4_r2"] = {
        "release": "U-B4.9-R2", "frozen_R1_preserved": True,
        "patch_scope": [
            "route-relative speed scale separated from persistent limits",
            "post-parking contact snapshot synchronized without time advance",
            "per-physics-step manipulation abort and explicit safe recovery",
            "fixed bounded task-search work with full candidate diagnostics",
        ],
        "evidence_boundary": (
            "simulation only; reports identify perception and transport mode; "
            "development reruns are not relabeled fresh holdouts"),
    }
    report = execution_boundary.annotate_report(report)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


frozen_main.write_report = _write_r2_report


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    frozen_main.main()
