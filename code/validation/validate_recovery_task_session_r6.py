"""Pure contracts for the uninstalled verified-empty-pick session extension.

Loads MJCF metadata/private planning data only. No physics step, route,
request acknowledgement, release or environment reset is executed.
"""
from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

import task_manipulation_r6 as task
_PARENT_CLASS_BEFORE_IMPORT = task.R6TaskSession
_ENTRY_LOADED_BEFORE_IMPORT = "main_ub4_9_r6" in sys.modules
import recovery_task_session_r6 as recovery
_ENTRY_IMPORTED_AS_SIDE_EFFECT = not _ENTRY_LOADED_BEFORE_IMPORT and "main_ub4_9_r6" in sys.modules


ROOT = Path(__file__).resolve().parent


class RecoverySessionContracts(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string((ROOT / "scene.xml").read_text(encoding="utf-8"))
        self.env = SimpleNamespace(model=self.model, data=mujoco.MjData(self.model),
            _carry=None, holding=False, r6_navigation_blocked=False,
            r6_manipulation_abort_request=None, arm_tracking_abort_request=None,
            r6_failed_probe_reset_scope=None, stops=0,
            payload_mass=lambda: 0., tool_pos=lambda: np.array([.2, 0., .24]),
            arm_base_world=lambda: np.array([0., 0., .2]))
        self.env.stop_wheels = lambda: setattr(self.env, "stops", self.env.stops + 1)
        self.env.execution_safety_controller = SimpleNamespace(
            _r6_provisional_context=None, _r6_provisional_retreat_pending=None)
        self.env.gripper_qpos_idx = [int(self.model.jnt_qposadr[self.model.joint(name).id])
            for name in ("gripper_l", "gripper_r")]
        self.env.ctrl_grip = self.model.actuator("a_grip").id
        self.request = {"target_color": "red", "interrupted_operation": "pick",
            "retraction_verified": True, "time_s": 0., "reason": "unsafe_manipulation_segment",
            "interrupted_request": {"provisional_unregistered_payload": False}}
        self.env.r6_replan_request = self.request
        self.engine = SimpleNamespace(base=SimpleNamespace(TRANSPORT_PROFILES={}),
            v2=SimpleNamespace(), taskfix=SimpleNamespace(), parent7=SimpleNamespace(),
            policy=task.r2.TaskSearchPolicy(), history=[])
        self.action = {"color": "red", "pick_spot": [0., .3], "drop_spot": [-.3, .4],
            "drop_xy": [-.5, .4], "cost": 2., "max_safety_utilization": .61,
            "transport": {"speed_scale": .8}}
        self.positions = {"red": (.2, .3), "blue": (.4, .3), "yellow": (-.5, .2)}

    def session(self, authorization=None):
        return recovery.VerifiedEmptyPickRecoverySession(self.engine, self.env, None,
            SimpleNamespace(planner="ustable"), set(), set(),
            recovery_authorization=self.request if authorization is None else authorization)

    def parent_result(self, *args):
        return {**deepcopy(args[-2]), "execution_route_check": {
            "passed": True, "pick_goal_yaw_rad": .1, "delivery_goal_yaw_rad": .2}}, None

    def validate(self, session, action=None):
        return session.validate(self.positions, (0., 0.), (0., 0.), 0., action or self.action,
            {"pick": .1, "delivery": .2})

    def test_module_does_not_install_itself_in_parent_or_entry_points(self):
        self.assertIs(task.R6TaskSession, recovery.R6TaskSession)
        self.assertIs(task.R6TaskSession, _PARENT_CLASS_BEFORE_IMPORT)
        self.assertIsNot(task.R6TaskSession, recovery.VerifiedEmptyPickRecoverySession)
        self.assertFalse(_ENTRY_IMPORTED_AS_SIDE_EFFECT)

    def test_valid_scope_preserves_full_parent_gate_ee_checks_and_pending_request(self):
        session = self.session()
        before = deepcopy(self.request)
        controls = self.env.data.ctrl.copy()
        with patch.object(task.r3.R3TaskSession, "_validate", side_effect=self.parent_result) as parent, \
             patch.object(task, "evaluate_manipulation", return_value={"passed": True, "sample_count": 17}) as ee:
            result, reason = self.validate(session)
        self.assertIsNone(reason)
        self.assertEqual(parent.call_count, 1)
        self.assertEqual([call.kwargs["stage"] for call in ee.call_args_list], ["pick", "place"])
        self.assertEqual(result["max_safety_utilization"], .61)
        self.assertEqual(result["transport"], self.action["transport"])
        self.assertIs(self.env.r6_replan_request, self.request)
        self.assertEqual(self.request, before)
        self.assertFalse(self.env.holding)
        self.assertIsNone(self.env._carry)
        np.testing.assert_array_equal(self.env.data.ctrl, controls)
        self.assertEqual(self.env.data.time, 0.)
        self.assertFalse(session.record["recovery_authorization"]["pending_request_cleared_by_session"])

    def test_copy_with_equal_contents_is_not_an_authorization(self):
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session(deepcopy(self.request))

    def test_replacement_request_after_construction_is_rejected(self):
        session = self.session()
        self.env.r6_replan_request = deepcopy(self.request)
        with self.assertRaises(task.r2.PlanningSafetyAbort): session.ensure_control_ready("replacement")

    def test_request_removal_is_not_permission_to_continue(self):
        session = self.session()
        self.env.r6_replan_request = None
        with self.assertRaises(task.r2.PlanningSafetyAbort): session.ensure_control_ready("removed")

    def test_same_object_content_mutation_is_rejected_even_if_still_verified_pick(self):
        session = self.session()
        self.request["reason"] = "a_different_event"
        with self.assertRaises(task.r2.PlanningSafetyAbort): session.ensure_control_ready("mutation")

    def test_different_color_cannot_use_public_or_internal_complete_validate(self):
        session = self.session(); action = {**self.action, "color": "blue"}
        with patch.object(task.r3.R3TaskSession, "_validate") as parent:
            with self.assertRaises(task.r2.PlanningSafetyAbort): self.validate(session, action)
            with self.assertRaises(task.r2.PlanningSafetyAbort):
                session._validate(self.positions, (0., 0.), (0., 0.), 0., action, {})
        parent.assert_not_called()

    def test_nonpick_unverified_or_unknown_color_requests_fail_closed(self):
        for field, value in (("interrupted_operation", "place"), ("interrupted_operation", "pick_replan"),
                             ("retraction_verified", False), ("retraction_verified", 1), ("target_color", "unknown")):
            original = deepcopy(self.request)
            self.request[field] = value
            with self.assertRaises(task.r2.PlanningSafetyAbort, msg=(field, value)): self.session()
            self.request.clear(); self.request.update(original)

    def test_unknown_request_or_missing_pending_identity_fails_closed(self):
        self.env.r6_replan_request = None
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()
        self.env.r6_replan_request = self.request
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session(authorization="not_a_request")

    def test_registered_or_claimed_payload_cannot_enter_empty_scope(self):
        self.env._carry = ("red",)
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()
        self.env._carry = None; self.env.holding = True
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()
        del self.env.holding
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()

    def test_closed_command_or_closed_actual_jaws_are_rejected(self):
        self.env.data.ctrl[self.env.ctrl_grip] = .05
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()
        self.env.data.ctrl[self.env.ctrl_grip] = 0.
        self.env.data.qpos[self.env.gripper_qpos_idx[0]] = .010
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()

    def test_original_empty_slide_tolerance_is_kept(self):
        self.env.data.qpos[self.env.gripper_qpos_idx] = [-1e-6, 1e-6]
        self.session().ensure_control_ready("original_soft_joint_residual")
        self.env.data.qpos[self.env.gripper_qpos_idx] = [.0020001, 0.]
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()

    def test_unknown_gripper_state_does_not_count_as_open(self):
        del self.env.gripper_qpos_idx
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()

    def test_provisional_load_scope_or_pending_retreat_cannot_be_waived(self):
        controller = self.env.execution_safety_controller
        for owner, name in ((controller, "_r6_provisional_context"),
                            (controller, "_r6_provisional_retreat_pending"), (self.env, "r6_failed_probe_reset_scope")):
            setattr(owner, name, {})
            with self.assertRaises(task.r2.PlanningSafetyAbort, msg=name): self.session()
            setattr(owner, name, None)
        self.request["interrupted_request"]["provisional_unregistered_payload"] = True
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()

    def test_unknown_execution_controller_is_not_proof_of_no_provisional_load(self):
        del self.env.execution_safety_controller
        with self.assertRaises(task.r2.PlanningSafetyAbort): self.session()

    def test_each_other_R6_latch_remains_authoritative(self):
        for field, value in (("r6_navigation_blocked", True),
                             ("r6_manipulation_abort_request", {"reason": "contact"}),
                             ("arm_tracking_abort_request", {"reason": "tracking"})):
            setattr(self.env, field, value)
            with self.assertRaises(task.r2.PlanningSafetyAbort, msg=field): self.session()
            setattr(self.env, field, False if field == "r6_navigation_blocked" else None)

    def test_original_numeric_observation_and_payload_priority_is_never_waived(self):
        for field, category in (("state_confidence_abort_request", "state_observation_abort"),
                                ("state_estimation_abort_request", "state_observation_abort"),
                                ("payload_abort_request", "payload_loss_abort"),
                                ("r2_numerical_abort_request", "numerical_state_abort")):
            setattr(self.env, field, {"reason": "original"})
            with self.assertRaises(task.r2.PlanningSafetyAbort) as captured: self.session()
            self.assertEqual(captured.exception.category, category)
            setattr(self.env, field, None)

    def test_new_nonfinite_state_retains_numeric_priority_over_authorization(self):
        session = self.session()
        self.env.data.qpos[0] = float("nan")
        self.request["retraction_verified"] = False
        with self.assertRaises(task.r2.PlanningSafetyAbort) as captured:
            session.ensure_control_ready("numeric_first")
        self.assertEqual(captured.exception.category, "numerical_state_abort")

    def test_unknown_parent_safety_exception_is_not_reinterpreted_as_pending_only(self):
        exception = task.r2.PlanningSafetyAbort("manipulation_recovery_required", "a_new_parent_reason")
        with patch.object(task.R6TaskSession, "ensure_control_ready", side_effect=exception):
            with self.assertRaises(task.r2.PlanningSafetyAbort) as captured: self.session()
        self.assertIs(captured.exception, exception)

    def test_ordinary_choose_is_always_refused_without_observation_or_action(self):
        session = self.session()
        self.env.render = lambda: self.fail("Recovery session cannot render/choose ordinary tasks")
        with self.assertRaises(task.r2.PlanningSafetyAbort) as captured: session.choose()
        self.assertEqual(captured.exception.category, "recovery_validation_only")
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_parent_route_or_mechanics_rejection_cannot_be_overridden(self):
        session = self.session()
        with patch.object(task.r3.R3TaskSession, "_validate", return_value=(None, "all_speed_scales_fail")), \
             patch.object(task, "evaluate_manipulation") as ee:
            self.assertEqual(self.validate(session), (None, "all_speed_scales_fail"))
        ee.assert_not_called()
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_complete_ee_rejection_still_rejects_and_keeps_pending(self):
        session = self.session()
        with patch.object(task.r3.R3TaskSession, "_validate", side_effect=self.parent_result), \
             patch.object(task, "evaluate_manipulation", return_value={"passed": False}):
            self.assertEqual(self.validate(session), (None, "pick_end_effector_sweep_rejected"))
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_authorization_mutation_during_compute_rejects_before_cache_commit(self):
        session = self.session()
        def mutate(*args, **kwargs):
            self.request["reason"] = "changed_during_query"
            return {"passed": True}
        with patch.object(task.r3.R3TaskSession, "_validate", side_effect=self.parent_result), \
             patch.object(task, "evaluate_manipulation", side_effect=mutate):
            with self.assertRaises(task.r2.PlanningSafetyAbort): self.validate(session)
        self.assertEqual(session.cache["validate"], {})
        self.assertEqual(session.cache["r6_end_effector"], {})

    def test_exact_parent_snapshot_and_source_model_checks_remain_active(self):
        session = self.session(); before = self.model.site_sameframe.copy()
        try:
            self.model.site_sameframe[0] ^= 1
            with patch.object(task.r3.R3TaskSession, "_validate", side_effect=self.parent_result):
                with self.assertRaises(task.r2.SnapshotChanged): self.validate(session)
        finally:
            self.model.site_sameframe[:] = before

    def test_parent_cache_remains_deepcopied_and_authorization_is_rechecked_on_hits(self):
        session = self.session()
        with patch.object(task.r3.R3TaskSession, "_validate", side_effect=self.parent_result) as parent, \
             patch.object(task, "evaluate_manipulation", return_value={"passed": True, "nested": [1]}) as ee:
            first, _ = self.validate(session)
            first["r6_manipulation_geometry"]["pick"]["nested"].append(2)
            second, _ = self.validate(session)
            self.assertEqual(second["r6_manipulation_geometry"]["pick"]["nested"], [1])
            self.assertEqual(parent.call_count, 1)
            self.assertEqual(ee.call_count, 2)
            self.env.holding = True
            with self.assertRaises(task.r2.PlanningSafetyAbort): self.validate(session)
        self.assertIs(self.env.r6_replan_request, self.request)

    def test_frozen_source_closure_is_unchanged(self):
        protocol = json.loads((ROOT / "output/research/ub4_r5/paired_holdout/protocol.json").read_text(encoding="utf-8"))
        self.assertEqual([name for name, expected in protocol["source_sha256"].items()
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected], [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if ROOT not in output.parents or output.exists():
        raise ValueError("Use a fresh output inside the project")
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(RecoverySessionContracts))
    source_names = ("recovery_task_session_r6.py", Path(__file__).name,
        "task_manipulation_r6.py", "task_search_ub4_9_r2.py", "task_search_ub4_9_r3.py", "scene.xml")
    report = {"schema_version": 1, "role": "uninstalled_verified_empty_pick_recovery_session_pure_contracts",
        "passed": result.wasSuccessful(), "tests": result.testsRun,
        "failures": len(result.failures), "errors": len(result.errors),
        "physics_steps": 0, "routes_executed": 0, "requests_acknowledged": 0,
        "existing_core_bindings_changed": False,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_names}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2); stream.write("\n")
    print(json.dumps({"passed": report["passed"], "tests": report["tests"], "source_sha256": report["source_sha256"]}))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
