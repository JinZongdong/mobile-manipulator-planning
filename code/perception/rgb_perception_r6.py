"""UNBOUND native-locate mixin for the isolated RGB visibility prototype.

Importing this module installs nothing and imports no robot implementation.
The future explicit subclass must supply RGB_AREA_POLICY. No production area
ratio is chosen here. Initial ground references require declared experiment
conditions and an explicitly closed calibration window after the first sense.
They are heuristic references, never proof that a segmentation is complete.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
import math

from rgb_visibility_r6 import (AreaQualityPolicy, COLORS, establish_ground_reference,
                               native_measurement, assess_candidate)

GROUND_PLANE_Z_M = .06
REQUIRED_INITIAL_ASSUMPTIONS = ("known_initial_unheld_cubes_on_floor", "known_fixed_camera",
    "robot_initially_compact", "no_base_motion_during_reference_window")
_PROTECTED_FIELDS = {"xy_m", "timestamp_s", "source", "support_z_m", "is_new_measurement"}


def preserve_same_native_measurement_metadata(records, native_records):
    """Pure future data-flow adapter; never repairs or refreshes a coordinate.

    The existing record_observations reconstructs present records and drops
    area. This unbound helper can restore ONLY extra metadata when the original
    producer's XY, timestamp, color and source still identify the same sample.
    Missing/cached or different measurements receive no fresh metadata.
    """
    if not isinstance(records, Mapping) or not isinstance(native_records, Mapping):
        raise ValueError("Explicit observation mappings are required")
    result = deepcopy(records)
    for color, native in native_records.items():
        row = result.get(color)
        if (color not in COLORS or not isinstance(row, dict) or not isinstance(native, Mapping)
                or row.get("is_new_measurement") is not True or row.get("source") != "fixed_rgb"
                or native.get("source") != "fixed_rgb" or native.get("color") != color
                or row.get("xy_m") != native.get("xy_m") or row.get("timestamp_s") != native.get("timestamp_s")
                or not native.get("measurement_id")):
            continue
        for key, value in native.items():
            if key not in _PROTECTED_FIELDS:
                row[key] = deepcopy(value)
    return result


class RGBVisibilityPerceptionMixin:
    RGB_AREA_POLICY = None  # Mandatory explicit subclass setting; no tuned default.
    RGB_INITIAL_GROUND_REFERENCE_ASSUMPTIONS = None
    RGB_CAMERA_ID = "fixed_rgb_camera"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.RGB_AREA_POLICY, AreaQualityPolicy):
            raise ValueError("The explicit candidate subclass must supply its area-quality policy")
        self._rgb_ground_reference_window_open = True
        self._rgb_clear_reference_scope = None
        self._rgb_visibility_states = {}
        self._rgb_visibility_native_records = {}
        self._rgb_visibility_events = []
        self._rgb_visibility_counts = {}
        self._rgb_native_locate_invocations = 0

    def _rgb_record_event(self, status, **details):
        self._rgb_visibility_counts[status] = self._rgb_visibility_counts.get(status, 0) + 1
        self._rgb_visibility_events.append({"status": status, **deepcopy(details)})
        del self._rgb_visibility_events[:-256]

    def end_calibration(self, reason="first_initial_ground_sense_completed"):
        self._rgb_ground_reference_window_open = False
        self._rgb_record_event("initial_ground_reference_window_closed", reason=str(reason),
            calibrated_colors=sorted(self._rgb_visibility_states))

    def _rgb_task_context(self, color):
        env = self.env
        controller = getattr(env, "execution_safety_controller", None)
        operation = str(getattr(controller, "_r6_operation", "") or "")
        active = getattr(controller, "_r6_target_color", None)
        place_color = getattr(env, "r6_active_manipulation_color", None)
        if active not in COLORS:
            active = place_color if place_color in COLORS else None
        carry = getattr(env, "_carry", None)
        held = carry[0] if isinstance(carry, (tuple, list)) and carry and carry[0] in COLORS else None
        if carry is not None and held is None:
            raise ValueError("Unknown payload registration is not a ground reference")
        claimed_holding = getattr(env, "holding", None)
        if type(claimed_holding) is not bool:
            raise ValueError("Unknown holding state is not a ground observation context")
        try:
            command = float(env.data.ctrl[env.ctrl_grip])
            joints = [float(env.data.qpos[index]) for index in env.gripper_qpos_idx]
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            raise ValueError("Gripper context is unavailable") from exc
        if len(joints) != 2 or not all(math.isfinite(value) for value in (command, *joints)):
            raise ValueError("Nonfinite or malformed gripper context")
        opened = command == 0. and max(abs(value) for value in joints) <= .002
        active_place = operation.startswith("place") or place_color in COLORS
        if claimed_holding and held is None and not (active_place and active in COLORS):
            raise ValueError("Claimed unregistered payload has no identified active release scope")
        phase = ("place" if active_place else "transport" if held is not None else
            "closed_pick" if active is not None and not opened else "open_pick" if operation.startswith("pick") else "unknown")
        return {"phase": phase, "known_ground_task_object": held != color,
            "gripper_open": opened, "active_place": active_place,
            "registered_held_color": held, "active_target_color": active}, controller

    def _rgb_initial_ground_context(self, context):
        declarations = self.RGB_INITIAL_GROUND_REFERENCE_ASSUMPTIONS
        if (not self._rgb_ground_reference_window_open or not isinstance(declarations, Mapping)
                or not all(declarations.get(key) is True for key in REQUIRED_INITIAL_ASSUMPTIONS)
                or context["phase"] != "unknown" or context["active_target_color"] is not None
                or context["registered_held_color"] is not None or not context["gripper_open"]
                or context["active_place"] or getattr(self.env, "holding", None) is not False):
            return None
        try:
            wheels = [float(self.env.data.ctrl[index]) for index in self.env.ctrl_wheels]
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
        if len(wheels) != 4 or not all(math.isfinite(value) and value == 0. for value in wheels):
            return None
        return {**context, "phase": "initial_ground_scene", "known_ground_task_object": True}

    @contextmanager
    def clear_view_ground_reference(self, color, *, session_id):
        """Future explicit R4 clear-view boundary; no automatic full-mask guess."""
        context, controller = self._rgb_task_context(color)
        pick = getattr(controller, "_r4_pick_context", None)
        if (color not in COLORS or type(session_id) is not int or session_id < 1
                or not isinstance(pick, dict) or pick.get("color") != color or pick.get("session_id") != session_id
                or context["active_target_color"] != color
                or int(getattr(controller, "_r4_reveal_depth", 0)) <= 0
                or context["registered_held_color"] is not None or not context["gripper_open"] or context["active_place"]):
            raise ValueError("Ground reference needs an explicit current R4 open-hand clear-view session")
        previous = self._rgb_clear_reference_scope
        self._rgb_clear_reference_scope = {"color": color, "session_id": session_id,
            "pick_context": pick, "controller": controller}
        try:
            yield
        finally:
            self._rgb_clear_reference_scope = previous

    def _rgb_clear_ground_context(self, color, context, controller):
        scope = self._rgb_clear_reference_scope
        pick = getattr(controller, "_r4_pick_context", None)
        if (not isinstance(scope, dict) or scope["color"] != color or scope["controller"] is not controller
                or pick is not scope["pick_context"] or pick.get("session_id") != scope["session_id"]
                or pick.get("color") != color or context["active_target_color"] != color
                or int(getattr(controller, "_r4_reveal_depth", 0)) <= 0
                or context["registered_held_color"] is not None or not context["gripper_open"] or context["active_place"]):
            return None
        return {**context, "phase": "clear_view_ground_target", "known_ground_task_object": True}

    def _rgb_publish(self, measurement, *, context, reference):
        color = measurement["color"]
        row = {"color": color, "xy_m": list(measurement["xy_m"]), "timestamp_s": measurement["timestamp_s"],
            "source": "fixed_rgb", "support_z_m": 0., "is_new_measurement": True,
            "area_px": measurement["area_px"], "camera_id": measurement["camera_id"],
            "projection_plane_z_m": measurement["plane_z_m"], "visibility_scope_id": measurement["scope_id"],
            "measurement_id": f"native_locate_{self._rgb_native_locate_invocations}",
            "native_locate_invocation": self._rgb_native_locate_invocations,
            "reference_area_px": reference["area_px"], "reference_timestamp_s": reference["timestamp_s"],
            "area_fraction_of_reference": measurement["area_px"] / reference["area_px"],
            "measurement_context": context["phase"], "reference_is_heuristic_not_full_visibility_proof": True,
            "no_extra_render_sense_or_object_pose_queries": True,
            "RGB_frame_semantics": "existing_native_locate_return_including_its_original_fallback_not_a_claim_about_first_input_frame"}
        self._rgb_visibility_native_records[color] = deepcopy(row)
        records = deepcopy(getattr(self.env, "r6_observation_records", {}))
        if not isinstance(records, dict):
            raise ValueError("Unknown existing observation map")
        records[color] = deepcopy(row)
        self.env.r6_observation_records = records
        self.env.r6_observed_positions = deepcopy(records)

    def _rgb_mark_unavailable(self, color, status):
        records = deepcopy(getattr(self.env, "r6_observation_records", {}))
        if isinstance(records, dict) and isinstance(records.get(color), dict):
            records[color]["is_new_measurement"] = False
            records[color]["visibility_update_status"] = status
            # All native coordinates, sources and timestamps remain original.
            self.env.r6_observation_records = records
            self.env.r6_observed_positions = deepcopy(records)

    def locate(self, rgb, color, *args, **kwargs):
        self._rgb_native_locate_invocations += 1
        invocation = self._rgb_native_locate_invocations
        timestamp = float(self.env.data.time)
        # The original implementation (and its existing fallback) runs once.
        # Its exception object, native XY and area are never recomputed.
        original = super().locate(rgb, color, *args, **kwargs)
        plane = kwargs.get("plane_z", args[0] if args else GROUND_PLANE_Z_M)
        if color not in COLORS or not isinstance(plane, (int, float)) or abs(float(plane) - GROUND_PLANE_Z_M) > 1e-12:
            self._rgb_record_event("non_ground_plane_or_non_block_passthrough", color=str(color), invocation=invocation)
            return original
        try:
            context, controller = self._rgb_task_context(color)
            moving = (context["registered_held_color"] == color or
                context["active_target_color"] == color and (not context["gripper_open"] or context["active_place"]))
            if moving:
                # Returning the tuple here would let the unchanged external
                # sense->record_observations path republish an airborne pose
                # as a new floor coordinate, even without our own publish.
                # Non-ground (.064 etc.) visual postconditions bypass above.
                self._rgb_mark_unavailable(color, "moving_payload_ground_detection_deferred")
                self._rgb_record_event("moving_payload_ground_detection_deferred", color=color,
                    invocation=invocation, timestamp_s=timestamp,
                    raw_xy_area=None if original is None else [float(value) for value in original])
                return None
            if original is None:
                self._rgb_mark_unavailable(color, "native_missing")
                self._rgb_record_event("native_missing", color=color, timestamp_s=timestamp, invocation=invocation)
                return None
            state = self._rgb_visibility_states.get(color)
            clear = self._rgb_clear_ground_context(color, context, controller)
            initial = self._rgb_initial_ground_context(context)
            scope_id = (f"R4_clear_view_session_{self._rgb_clear_reference_scope['session_id']}" if clear is not None else
                state["reference"]["scope_id"] if state is not None else "explicit_initial_ground_reference_window")
            measurement = native_measurement(color, [float(original[0]), float(original[1])], float(original[2]), timestamp,
                camera_id=self.RGB_CAMERA_ID, plane_z_m=float(plane), scope_id=scope_id)
            if clear is not None or state is None and initial is not None:
                state = establish_ground_reference(measurement, now=timestamp, context=clear or initial)
                self._rgb_visibility_states[color] = state
                accepted = True
                status = "explicit_heuristic_ground_reference_established"
            elif state is None:
                self._rgb_mark_unavailable(color, "ground_reference_uncalibrated_deferred")
                self._rgb_record_event("ground_reference_uncalibrated_deferred", color=color,
                    raw_xy_area=[float(value) for value in original], timestamp_s=timestamp, invocation=invocation)
                return None
            else:
                state, decision = assess_candidate(state, measurement, now=timestamp, context=context, policy=self.RGB_AREA_POLICY)
                self._rgb_visibility_states[color] = state
                accepted, status = decision["accepted_new_measurement"], decision["status"]
            self._rgb_record_event(status, color=color, raw_xy_area=[float(value) for value in original],
                timestamp_s=timestamp, reference_area_px=state["reference"]["area_px"], invocation=invocation)
            if not accepted:
                self._rgb_mark_unavailable(color, status)
                return None  # Never return an old tuple with a new timestamp.
            self._rgb_publish(measurement, context=clear or initial or context, reference=state["reference"])
            return original
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            self._rgb_mark_unavailable(color, "visibility_input_invalid_deferred")
            self._rgb_record_event("visibility_input_invalid_deferred", color=color, invocation=invocation, detail=str(exc))
            return None

    def rgb_visibility_summary(self):
        return {"policy": "unbound_native_area_quality_adapter_prototype", "core_binding_installed_by_module": False,
            "explicit_subclass_area_fraction": self.RGB_AREA_POLICY.minimum_visible_area_fraction,
            "parameter_is_heuristic_not_statistical_coverage": True,
            "initial_reference_window_open": self._rgb_ground_reference_window_open,
            "initial_experiment_assumptions": deepcopy(self.RGB_INITIAL_GROUND_REFERENCE_ASSUMPTIONS),
            "initial_no_base_motion_is_declared_condition_plus_zero_commands_not_sensor_proof": True,
            "reference_states": deepcopy(self._rgb_visibility_states),
            "last_accepted_native_records": deepcopy(self._rgb_visibility_native_records),
            "counts": deepcopy(self._rgb_visibility_counts), "events": deepcopy(self._rgb_visibility_events),
            "native_locate_calls": self._rgb_native_locate_invocations,
            "extra_render_calls": 0, "extra_sense_calls": 0, "extra_object_pose_queries": 0,
            "existing_core_record_observations_still_requires_same_identity_metadata_preservation": True,
            "motion_authorization_granted": False}
