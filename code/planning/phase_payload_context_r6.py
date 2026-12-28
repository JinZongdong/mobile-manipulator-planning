"""Narrow current-state producer for known loaded40mm origin proposals.

Nominal task payloads and actual registered payloads have distinct provenance.
This module observes no RGB/world target position, runs no physics and grants
no tracking/arrival/manipulation success. The original mechanics snapshot is
recomputed only to bind its exact inputs, never corrected or weakened.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math

import numpy as np
from control import MOVE_TOL,TOUCH_THRESHOLD_N
from mechanics_v6 import MechanicsProfileV6,MODEL_SHA256
from payload_geometry_state_r6 import latest_payload_geometry
from manipulation_observation_r6 import validated_observed_positions
from manipulation_geometry_r6 import snapshot_proprioception,observed_obstacles_from_positions

CONTEXT_VERSION="known50g_fixed20cm26cm_nominal_or_registered_payload_v1"
SPEC={"front_m":.20,"tool_z_m":.26,"payload_z_m":.26,"speed_scale":.646}
COLORS=("red","blue","yellow")


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False).encode("utf-8")).hexdigest()


def profile_digest(profile):return digest(asdict(profile))


def _finite(value):return not isinstance(value,(bool,np.bool_)) and isinstance(value,(int,float,np.integer,np.floating)) and math.isfinite(float(value))


def _base_profile(profile,profiles):
    if (not isinstance(profile,MechanicsProfileV6) or profile.uncertainty_enabled is not True
            or profile.v6_payload_mass_kg!=.05 or profile.v6_arm_extension_ratio!=0.
            or profile.friction_coefficient!=.55 or tuple(profile.terrain_slope_xy_rad)!=(0.,0.)
            or not isinstance(profiles,dict) or profiles!={"compact":SPEC}):
        raise ValueError("known calibrated50g compact26cm payload profile required")
    if (not _finite(profile.nominal_speed_mps) or not _finite(profile.nominal_turn_rate_rps)
            or not 0.<profile.nominal_speed_mps<=.16*SPEC["speed_scale"]
            or not 0.<profile.nominal_turn_rate_rps<=.65*SPEC["speed_scale"]):
        raise ValueError("loaded phase cannot exceed original fixed transport rates")


def _mass(env,color):
    value=float(env.model.body_mass[env.block_ids[color]])
    if value!=.05:raise ValueError("unrecognized payload mass")
    return value


def _require_quiet_operation(controller):
    for name in ("_r2_operation_depth","_r2_recovery_depth","_r4_reveal_depth"):
        if getattr(controller,name,0)!=0:raise ValueError("not a navigation/task-selection boundary")
    for name in ("_r6_provisional_context","_r6_provisional_retreat_pending","_r6_retraction_token"):
        if getattr(controller,name,None) is not None:raise ValueError("provisional or retraction load is not normal transport")
    if getattr(controller.env,"r6_failed_probe_reset_scope",None) is not None:
        raise ValueError("failed probe reset is not a registered transport")


def _nominal_color(session,grid):
    positions=session.record.get("observed_positions_xy_m")
    if not isinstance(positions,dict) or set(positions)!=set(COLORS):raise ValueError("no complete task-observed scene")
    actual=sorted(tuple(float(value) for value in row) for row in grid.dynamic_obstacles)
    matches=[]
    for excluded in COLORS:
        expected=sorted((float(positions[color][0]),float(positions[color][1]),.05) for color in COLORS if color!=excluded)
        if actual==expected:matches.append(excluded)
    if len(matches)!=1:raise ValueError("map does not uniquely bind one observed excluded task object")
    return matches[0]


def known_payload_phase_context(env,controller,profile,grid,*,profiles,session,scope,session_type,
        active_mission,empty_check,higher_check,numerical):
    _base_profile(profile,profiles)
    higher_check(controller,numerical);_require_quiet_operation(controller)
    if grid is None or grid.mechanics is not profile:raise ValueError("different query profile/map")
    payload=getattr(env,"_carry",None);holding=getattr(env,"holding",None)
    common={"schema_version":2,"producer":CONTEXT_VERSION,"model_sha256":MODEL_SHA256,
        "profile_exact_sha256":profile_digest(profile),"payload_mass_kg":.05,"fixed_transport":deepcopy(SPEC),
        "higher_priority_clear":True,"profile_and_runtime_safety_gates_unchanged":True,
        "no_extra_sense_render_or_physics":True,"full_state_sensor_estimated":False}
    if payload is None and holding is False:
        empty_check(controller,numerical)
        if (not isinstance(session,session_type) or session.env is not env or scope is None
                or getattr(scope,"r6_geometric_session",None) is not session
                or not any(item is grid for item in session.r3_maps)):
            raise ValueError("nominal payload needs its active original R6 task session and map")
        session.ensure_control_ready("loaded_phase_context.before");session.assert_snapshot("loaded_phase_context.before");scope.assert_immutable()
        color=_nominal_color(session,grid);_mass(env,color)
        if (profile.nominal_speed_mps!=.16*SPEC["speed_scale"] or
                profile.nominal_turn_rate_rps!=.65*SPEC["speed_scale"]):
            raise ValueError("nominal route requires unchanged task-model fixed posture rates")
        expected=env.mechanics_profile(payload_color=color,payload_offset=(.20,0.,.26),
            nominal_speed_mps=profile.nominal_speed_mps,nominal_turn_rate_rps=profile.nominal_turn_rate_rps,
            uncertainty_enabled=True)
        if profile_digest(expected)!=common["profile_exact_sha256"]:raise ValueError("nominal payload model snapshot differs")
        session.assert_snapshot("loaded_phase_context.after");scope.assert_immutable();higher_check(controller,numerical)
        return {**common,"regime":"nominal_task_payload","holding":False,"carry_registration":None,
            "payload_color":color,"live_payload_mass_kg":0.,"planning_session_bound":True,
            "task_observed_scene_sha256":digest(session.record["observed_positions_xy_m"]),
            "original_session_snapshot_sha256":digest(repr(session.snapshot_signature)),
            "nominal_profile_not_measured_actual_payload_pose":True}
    if (not isinstance(payload,(tuple,list)) or not payload or payload[0] not in COLORS or holding is not True):
        raise ValueError("unknown holding/registration state")
    color=payload[0];_mass(env,color)
    driver=getattr(env,"r6_driver",None)
    if (driver is None or driver.gmap is not grid or driver.planner_mode!="ustable"
            or not isinstance(active_mission,dict) or active_mission.get("color")!=color):
        raise ValueError("actual registered payload needs its current driver/action")
    transport=active_mission.get("transport")
    if (not isinstance(transport,dict) or any(transport.get(name)!=SPEC[name] for name in ("front_m","tool_z_m","payload_z_m"))
            or not _finite(transport.get("speed_scale")) or not 0.<transport["speed_scale"]<=SPEC["speed_scale"]):
        raise ValueError("actual payload transport policy differs")
    if (not _finite(getattr(driver,"transport_speed_scale",None))
            or driver.transport_speed_scale!=transport["speed_scale"]
            or profile.nominal_speed_mps>.10*transport["speed_scale"]
            or profile.nominal_turn_rate_rps>.65*transport["speed_scale"]):
        raise ValueError("actual query exceeds its original driver transport limits")
    limits=getattr(driver,"_speed_profile_limits",None)
    if limits is not None and tuple(limits)!=(profile.nominal_speed_mps,profile.nominal_turn_rate_rps):
        raise ValueError("actual model does not match the current speed profile")
    command=float(env.data.ctrl[env.ctrl_grip]);jaws=np.asarray(env.data.qpos[env.gripper_qpos_idx],float)
    if not 0.<command<=.05 or jaws.shape!=(2,) or not np.all(np.isfinite(jaws)) or np.any(jaws<0.) or np.any(jaws>.025):
        raise ValueError("registered payload is not under a valid closed-gripper command")
    relative=latest_payload_geometry(env)
    feedback=relative["contact_observation"]
    if (feedback["floor_contact"] is not False or
            not {"finger_left_pad_g","finger_right_pad_g"}<=set(feedback["contacts"]) or
            any(float(feedback["touch_N"][side])<=TOUCH_THRESHOLD_N for side in ("left","right"))):
        raise ValueError("registered payload lacks its current bilateral unsupported contact evidence")
    tool=np.asarray(env.tool_pos(),float);base=np.asarray(env.arm_base_world(),float);_,yaw=env.chassis_pose()
    target=np.array([base[0]+.20*math.cos(yaw),base[1]+.20*math.sin(yaw),.26])
    if tool.shape!=(3,) or not np.all(np.isfinite(tool)) or np.linalg.norm(tool-target)>MOVE_TOL:
        raise ValueError("actual arm is outside original fixed transport movement tolerance")
    # The existing model producer reads its existing cached COM/contact data;
    # no block_pos/render/sense/grasp_state/step call is introduced here.
    expected=env.mechanics_profile(nominal_speed_mps=profile.nominal_speed_mps,
        nominal_turn_rate_rps=profile.nominal_turn_rate_rps,uncertainty_enabled=True)
    if profile_digest(expected)!=common["profile_exact_sha256"]:raise ValueError("actual current COM model profile differs")
    positions=validated_observed_positions(env,refresh=False)
    if set(positions)!=set(COLORS)-{color}:
        raise ValueError("actual loaded route needs every observed neighboring identity")
    expected_obstacles=sorted((float(row["xy_m"][0]),float(row["xy_m"][1]),.05) for row in positions.values())
    actual_obstacles=sorted(tuple(float(value) for value in row) for row in grid.dynamic_obstacles)
    if actual_obstacles!=expected_obstacles:
        raise ValueError("actual loaded route grid differs from its current observed neighboring objects")
    geometry=controller._r6_geometry().inspect(proprioception=snapshot_proprioception(env),
        observed_obstacles=observed_obstacles_from_positions(positions),allowed_target=color,held_payload=relative,
        clearance_m=.012,floor_clearance_m=.002,commanded_target_pad_contact=False)
    if geometry.get("passed") is not True:raise ValueError("actual current6D held geometry is not certified")
    higher_check(controller,numerical);_require_quiet_operation(controller)
    if getattr(env,"_carry",None) is not payload or getattr(env,"holding",None) is not True:
        raise ValueError("actual carry registration changed during verification")
    return {**common,"regime":"registered_actual_payload","holding":True,"carry_registration":color,
        "payload_color":color,"live_payload_mass_kg":.05,"registered_current6D_verified":True,
        "carry_generation":relative["carry_generation"],"payload_measurement_timestamp_s":relative["measurement_timestamp_s"],
        "payload_measurement_age_s":relative["age_s"],"payload_relative_pose_sha256":digest(relative),
        "actual_tool_xyz_m":tool.tolist(),"current_held_geometry_12mm_floor2mm_passed":True,
        "observed_neighbor_scene_sha256":digest(positions),"route_grid_matches_current_observed_neighbors":True,
        "driver_limit_profile_bound":True,"nominal_profile_not_measured_actual_payload_pose":False}
