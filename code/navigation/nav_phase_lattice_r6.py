"""Opt-in verified-empty or known-payload40mm origins, after complete R5.

The occupancy map, primitives, model, speed scales and controller are unchanged.
Only six internal origin references in the native search AST are shifted.
Additional searches share the remaining conservative 80k expansion allowance.
The original query may itself exhaust two 80k rounds; that historic behavior is
preserved, and no phase is then permitted. No larger budget is claimed.

This is a search/route validation change. It creates no R5 bridge certificate,
does not certify a whole tracking corridor or arrival ball, and must undergo
real task verification with the unchanged tracker and runtime guards.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import replace
import hashlib
import inspect
import json
import math
from numbers import Integral
import textwrap

import numpy as np

import nav
from mechanics_v6 import MechanicsProfileV6, MODEL_SHA256
from nav_ub4_9_r5 import R5GridMap
from task_search_ub4_9_r2 import exact_key
from phase_payload_context_r6 import CONTEXT_VERSION,SPEC as LOADED_SPEC,profile_digest


PHASE_LATTICE_POLICY = {
    "version":"empty_or_known50g_fixed26cm_same_40mm_origin_phases_v2",
    "phase_order_xy_m":((0.,.02),(.02,0.),(.02,.02)),
    "coarse_resolution_m":.04,"occupancy_resolution_m":.02,
    "maximum_phases":3,"conservative_combined_expansion_ceiling":80000,
    "budget_rule":"known_parent_expanded_plus_all_phase_expanded_le_ceiling; phase_each_round_cap=floor(remaining/2)",
    "parent_R5_priority":True,"legacy_empty_payload_mass_kg":0.,
    "known_loaded_payload_mass_kg":.05,"known_loaded_fixed_transport":deepcopy(LOADED_SPEC),
    "loaded_context_version":CONTEXT_VERSION,
    "nominal_and_registered_actual_payload_contexts_distinct":True,
    "robot_radius_m":.30,"extra_inflate_m":.04,
    "original_models_scales_thresholds_and_tracker_changed":False,
    "new_actual_returned_endpoint_native_sampling_checks":True,
    "endpoint_sampling_spacing_max_m":.01,"endpoint_geometry_check_is_sampled_only":True,
    "full_route_mechanics_rechecked":True,
    "whole_corridor_or_arrival_ball_certificate_claimed":False,
    "real_task_validation_required":True,
}
_SCALES=(1.,.85,.70,.55,.40)
_MAX_ROLE_REJECTION_EVENTS=16
# Only these fixed software messages may be recorded. Arbitrary callback
# exceptions can contain coordinates or private data and are never copied.
_SAFE_CONTEXT_REASONS={
    "known calibrated50g compact26cm payload profile required",
    "loaded phase cannot exceed original fixed transport rates",
    "unrecognized payload mass","not a navigation/task-selection boundary",
    "provisional or retraction load is not normal transport",
    "failed probe reset is not a registered transport","no complete task-observed scene",
    "map does not uniquely bind one observed excluded task object","different query profile/map",
    "nominal payload needs its active original R6 task session and map",
    "nominal route requires unchanged task-model fixed posture rates","nominal payload model snapshot differs",
    "unknown holding/registration state","actual registered payload needs its current driver/action",
    "actual payload transport policy differs","actual query exceeds its original driver transport limits",
    "actual model does not match the current speed profile",
    "registered payload is not under a valid closed-gripper command",
    "registered payload lacks its current bilateral unsupported contact evidence",
    "actual arm is outside original fixed transport movement tolerance","actual current COM model profile differs",
    "actual loaded route needs every observed neighboring identity",
    "actual loaded route grid differs from its current observed neighboring objects",
    "actual current6D held geometry is not certified","actual carry registration changed during verification",
    "no matching registered payload","payload observation belongs to another carry registration",
    "current relative-payload observation is missing","payload relative-observation identity is invalid",
}


def _point(value):
    if isinstance(value,(str,bytes)) or len(value)!=2 or any(isinstance(v,(bool,np.bool_)) for v in value):
        raise ValueError("Finite endpoint required")
    result=tuple(float(v) for v in value)
    if not all(math.isfinite(v) for v in result):raise ValueError("Nonfinite endpoint")
    return result


def _sha(value):
    return hashlib.sha256(repr(exact_key(value)).encode("utf-8")).hexdigest()


def shifted_native_search(phase):
    """A private native function; inverse rewriting proves every other AST node."""
    phase=tuple(phase)
    if phase not in PHASE_LATTICE_POLICY["phase_order_xy_m"]:raise ValueError("Unregistered lattice phase")
    source=textwrap.dedent(inspect.getsource(nav.GridMap.astar_uncertainty))
    original=ast.parse(source);changed=deepcopy(original)
    class Origin(ast.NodeTransformer):
        def __init__(self):self.count=0
        def visit_Attribute(self,node):
            if isinstance(node.value,ast.Name) and node.value.id=="self" and node.attr in ("xmin","ymin"):
                self.count+=1
                replacement=ast.BinOp(left=node,op=ast.Add(),right=ast.Constant(phase[0 if node.attr=="xmin" else 1]))
                replacement._r6_origin_replacement=True
                return replacement
            return node
    replace_origin=Origin()
    for node in ast.walk(changed):
        if isinstance(node,ast.FunctionDef) and node.name in ("state_xy","state_from"):
            replace_origin.visit(node)
        elif (isinstance(node,ast.Assign) and len(node.targets)==1
                and isinstance(node.targets[0],ast.Name) and node.targets[0].id=="next_xy"):
            replace_origin.visit(node)
    if replace_origin.count!=6:raise ValueError("Unknown native lattice-origin implementation")
    class Undo(ast.NodeTransformer):
        def visit_BinOp(self,node):
            if getattr(node,"_r6_origin_replacement",False):return node.left
            return self.generic_visit(node)
    reverse=Undo().visit(deepcopy(changed))
    original_dump=ast.dump(original,include_attributes=False)
    if ast.dump(reverse,include_attributes=False)!=original_dump:
        raise ValueError("A non-origin native search gate changed")
    namespace=dict(vars(nav))
    exec(compile(ast.fix_missing_locations(changed),"<R6-private-lattice-origin-phase>","exec"),namespace)
    return namespace["astar_uncertainty"],{
        "phase_xy_m":list(phase),"origin_reference_replacements":replace_origin.count,
        "all_other_AST_nodes_identical":True,"coarse_resolution_m":.04,
        "native_source_sha256":hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "native_AST_sha256":hashlib.sha256(original_dump.encode("utf-8")).hexdigest(),
        "map_coordinates_grid_and_bounds_unchanged":True,
        "out_of_map_shifted_nodes_rejected_by_original_free_checks":True}


def returned_bridges_clear(grid,path,start,goal):
    """Recheck the actual returned segments, not rounded-start substitutes."""
    if not isinstance(path,(list,tuple)) or len(path)<2:return False
    points=[_point(v) for v in path]
    if points[0]!=start or points[-1]!=goal:return False
    for a,b in ((points[0],points[1]),(points[-2],points[-1])):
        count=max(2,int(np.ceil(np.hypot(b[0]-a[0],b[1]-a[1])/(grid.res/2.))))
        if not all(grid.free(a[0]+(b[0]-a[0])*i/count,a[1]+(b[1]-a[1])*i/count)
                   for i in range(count+1)):
            return False
    return True


class PhaseLatticeGridMap(R5GridMap):
    """Unbound subclass: the owning entry must supply a CURRENT empty verifier.

    ``phase_empty_context()`` returns a finite JSON dict containing holding=False,
    carry_registration=None,payload_mass_kg=0. It must refuse unresolved higher
    protections. It is called anew before each phase and on cache reads/returns;
    its readiness is never cached. Exceptions or malformed/unknown state simply
    disable the additional proposal. The original R5 result has priority.
    """
    def __init__(self,*args,phase_empty_context=None,phase_expansion_ceiling=80000,**kwargs):
        if type(phase_expansion_ceiling) is not int or not 0<phase_expansion_ceiling<=80000:
            raise ValueError("The phase budget cannot exceed the original 80k allowance")
        self.phase_empty_context=phase_empty_context
        self.phase_expansion_ceiling=phase_expansion_ceiling
        self._r6_phase_cache={}
        self.r6_phase_events=[]
        self._r6_role_rejection_count=0
        self._r6_role_rejection_events=0
        super().__init__(*args,**kwargs)

    def _reject_context(self,reason,*,exception=None,role=None):
        self._r6_role_rejection_count+=1
        if self._r6_role_rejection_events<_MAX_ROLE_REJECTION_EVENTS:
            self._r6_role_rejection_events+=1
            if exception is not None:
                try:message=str(exception)
                except Exception:message=""
                if message in _SAFE_CONTEXT_REASONS:reason=message
                elif message.startswith("stale or future relative-payload observation:"):
                    reason="registered payload relative pose stale or future"
                elif message.startswith("Missing neighboring object observations:"):
                    reason="registered payload neighboring observations missing"
                elif message.startswith("Stale or future neighboring-object observation:"):
                    reason="registered payload neighboring observation stale or future"
            if role not in ("empty","nominal_task_payload","registered_actual_payload"):
                if reason.startswith(("nominal ","no complete task-observed","map does not uniquely")):
                    role="nominal_task_payload"
                elif reason.startswith(("actual ","registered ","payload observation","current relative-payload","payload relative-observation","no matching registered")):
                    role="registered_actual_payload"
                else:role="loaded_context_undetermined"
            self.r6_phase_events.append({"event":"payload_context_role_rejected","reason":reason,
                "exception_class":None if exception is None else type(exception).__name__,
                "payload_context_role_hint":role,"phase_search_authorized":False,
                "new_motion_or_tracking_success_authorized":False,
                "arbitrary_exception_message_or_coordinates_saved":False,
                "maximum_role_rejection_events_per_map":_MAX_ROLE_REJECTION_EVENTS})
        return None

    def _current_empty(self):
        if not callable(self.phase_empty_context):return None
        try:
            value=self.phase_empty_context()
            if (not isinstance(value,dict) or value.get("holding") is not False
                    or "carry_registration" not in value or value["carry_registration"] is not None
                    or isinstance(value.get("payload_mass_kg"),(bool,np.bool_))
                    or value.get("payload_mass_kg")!=0.
                    or value.get("higher_priority_clear",True) is not True):return None
            # No live object identities or NaN values enter cache/provenance.
            json.dumps(value,sort_keys=True,allow_nan=False)
            return deepcopy(value)
        except Exception:
            return None  # Original query already ran; no new motion is granted.

    def _current_context(self):
        if not isinstance(self.mechanics,MechanicsProfileV6):return None
        if self.mechanics.v6_payload_mass_kg==0.:
            value=self._current_empty()
            return self._reject_context("current empty context unavailable",role="empty") if value is None else {**value,"regime":"empty"}
        if self.mechanics.v6_payload_mass_kg!=.05 or not callable(self.phase_empty_context):
            return self._reject_context("known loaded context producer or payload role unavailable")
        try:
            # The historical keyword is retained for existing empty callers;
            # a loaded producer MUST accept and bind the actual profile/map.
            value=self.phase_empty_context(self.mechanics,grid=self)
            if not isinstance(value,dict):return self._reject_context("loaded context producer did not return a record")
            role=value.get("regime")
            if (value.get("schema_version")!=2
                    or value.get("producer")!=CONTEXT_VERSION or value.get("model_sha256")!=MODEL_SHA256
                    or value.get("profile_exact_sha256")!=profile_digest(self.mechanics)
                    or value.get("payload_mass_kg")!=.05 or isinstance(value.get("payload_mass_kg"),(bool,np.bool_))
                    or value.get("fixed_transport")!=LOADED_SPEC or value.get("higher_priority_clear") is not True
                    or value.get("profile_and_runtime_safety_gates_unchanged") is not True):
                return self._reject_context("loaded context profile source or fixed-policy binding rejected",role=role)
            regime=value.get("regime")
            if regime=="nominal_task_payload":
                if (value.get("holding") is not False or value.get("carry_registration","missing") is not None
                        or value.get("live_payload_mass_kg")!=0. or value.get("planning_session_bound") is not True
                        or value.get("nominal_profile_not_measured_actual_payload_pose") is not True):
                    return self._reject_context("nominal payload role does not prove physical empty/session binding",role=role)
            elif regime=="registered_actual_payload":
                if (value.get("holding") is not True or value.get("carry_registration") not in ("red","blue","yellow")
                        or value.get("carry_registration")!=value.get("payload_color")
                        or value.get("live_payload_mass_kg")!=.05 or value.get("registered_current6D_verified") is not True
                        or value.get("current_held_geometry_12mm_floor2mm_passed") is not True
                        or value.get("route_grid_matches_current_observed_neighbors") is not True
                        or not isinstance(value.get("observed_neighbor_scene_sha256"),str)
                        or value.get("driver_limit_profile_bound") is not True
                        or value.get("nominal_profile_not_measured_actual_payload_pose") is not False):
                    return self._reject_context("registered payload role lacks current geometry grid or driver binding",role=role)
            else:return self._reject_context("loaded context role is unknown")
            json.dumps(value,sort_keys=True,allow_nan=False)
            return deepcopy(value)
        except Exception as exc:return self._reject_context("loaded context producer exception",exception=exc)

    def _identity(self):
        if self.res!=.02 or nav.ROBOT_RADIUS!=.30 or nav.OBS_INFLATE!=.04:
            raise ValueError("Unknown original occupancy/robot protection parameters")
        return exact_key((self._geometry_signature(),self.mechanics,MODEL_SHA256,
                          PHASE_LATTICE_POLICY,self.phase_expansion_ceiling))

    def plan(self,start_xy,goal_xy,start_yaw=0.,planner="astar",goal_yaw=None):
        parent_path=super().plan(start_xy,goal_xy,start_yaw,planner=planner,goal_yaw=goal_yaw)
        if parent_path is not None or planner!="ustable":return parent_path
        parent_info=deepcopy(self.last_plan_info)
        if (not isinstance(self.mechanics,MechanicsProfileV6)
                or self.mechanics.v6_payload_mass_kg not in (0.,.05) or self.mechanics.uncertainty_enabled is not True
                or parent_info.get("coarse_start_alias_triggered") is True
                or parent_info.get("r5_fallback_invoked") is True):return None
        context=self._current_context()
        if context is None:return None
        try:
            start,goal=_point(start_xy),_point(goal_xy);yaw=float(start_yaw)
            if not math.isfinite(yaw):return None
            rounded=lambda point,phase:(self.xmin+phase[0]+round((point[0]-self.xmin-phase[0])/.04)*.04,
                self.ymin+phase[1]+round((point[1]-self.ymin-phase[1])/.04)*.04)
            if not all(self.free(*p) for p in (start,goal,rounded(start,(0.,0.)))):
                return None
            identity=self._identity()
        except (TypeError,ValueError,KeyError,AttributeError):return None
        parent_expanded=parent_info.get("expanded")
        if (isinstance(parent_expanded,(bool,np.bool_)) or not isinstance(parent_expanded,Integral)
                or not 0<=parent_expanded<self.phase_expansion_ceiling):return None
        key=exact_key((identity,start,goal,yaw,goal_yaw,context,parent_info))
        if key in self._r6_phase_cache:
            cached_path,cached_info=deepcopy(self._r6_phase_cache[key])
            if self._current_context()!=context or self._identity()!=identity:return None
            if cached_path is not None and not returned_bridges_clear(self,cached_path,start,goal):return None
            if self._current_context()!=context or self._identity()!=identity:
                self.last_plan_info={**parent_info,"accepted":False,"path_found":False,
                    "failure_reason":"phase_cached_return_current_context_changed"}
                return None
            self.last_plan_info=cached_info
            self.r6_phase_events.append({"event":"phase_exact_cache_hit","cache_key_sha256":_sha(key),
                "accepted":cached_path is not None,"new_search_expansions":0,
                "current_empty_readiness_rechecked":context["regime"]=="empty",
                "current_payload_role_readiness_rechecked":True,"payload_context_regime":context["regime"]})
            return cached_path
        used=int(parent_expanded);attempts=[];selected=None;selected_info=None
        for phase in PHASE_LATTICE_POLICY["phase_order_xy_m"]:
            if self._current_context()!=context or self._identity()!=identity:break
            remaining=self.phase_expansion_ceiling-used
            if remaining<2:break
            if not self.free(*rounded(start,phase)) or not self.free(*rounded(goal,phase)):
                attempts.append({"phase_xy_m":list(phase),"skipped":"shifted_rounded_endpoint_not_free","expanded":0})
                continue
            # The untouched native function has at most corridor+global rounds.
            # Half the remaining allowance per round is a conservative shared
            # total bound, without changing a model/primitive acceptance gate.
            per_round=remaining//2
            search,proof=shifted_native_search(phase)
            path=search(self,start,goal,yaw,constraint_mode="full",max_expansions=per_round)
            info=deepcopy(self.last_plan_info);expanded=info.get("expanded")
            if (isinstance(expanded,(bool,np.bool_)) or not isinstance(expanded,Integral)
                    or not 0<=expanded<=2*per_round):
                self.last_plan_info={**parent_info,"accepted":False,"path_found":False,
                    "failure_reason":"phase_expansion_accounting_unknown_or_exceeded"}
                return None
            used+=int(expanded)
            row={"phase_xy_m":list(phase),"per_native_round_cap":per_round,"expanded":int(expanded),
                "combined_conservative_expanded_bound":used,"native_result":info,"AST_proof":proof,
                "actual_returned_bridges_clear":False,"full_route_revalidation_passed":False}
            attempts.append(row)
            if (self._current_context()!=context or self._identity()!=identity):
                row["rejection_reason"]="current_payload_role_or_immutable_inputs_changed";break
            if path is None or info.get("accepted") is not True:continue
            bridges=returned_bridges_clear(self,path,start,goal)
            row["actual_returned_bridges_clear"]=bridges
            if not bridges:continue
            scale=info.get("recommended_speed_scale")
            if isinstance(scale,(bool,np.bool_)) or scale not in _SCALES:continue
            profile=replace(self.mechanics,nominal_speed_mps=self.mechanics.nominal_speed_mps*float(scale),
                nominal_turn_rate_rps=self.mechanics.nominal_turn_rate_rps*float(scale))
            route=profile.assess_route(path,yaw)
            row["full_route_revalidation"]=deepcopy(route)
            row["full_route_revalidation_passed"]=route.get("feasible") is True
            if (route.get("feasible") is True and self._current_context()==context
                    and self._identity()==identity):
                selected=deepcopy(path);selected_info={**info,"route_mechanics":deepcopy(route)};break
        result_info=deepcopy(parent_info if selected_info is None else selected_info)
        result_info.update({"r6_phase_fallback_invoked":True,"accepted":selected is not None,
            "path_found":selected is not None,"parent_failure_info":parent_info,
            "phase_policy":deepcopy(PHASE_LATTICE_POLICY),"phase_attempts":attempts,
            "parent_reported_expanded_bound":int(parent_expanded),"phase_additional_actual_expanded":used-int(parent_expanded),
            "combined_conservative_expanded_bound":used,"combined_expansion_ceiling":self.phase_expansion_ceiling,
            "combined_expansion_bound_proved":used<=self.phase_expansion_ceiling,
            "expansion_accounting":"reported_parent_bound_may_overcount_cached_parent_work_plus_actual_new_phase_expansions",
            "current_empty_readiness_not_cached":context["regime"]=="empty",
            "current_payload_role_readiness_not_cached":True,"payload_context_regime":context["regime"],
            "payload_context":deepcopy(context),"phase_cache_key_sha256":_sha(key),
            "route_kind":("R6_"+context["regime"]+"_40mm_origin_phase") if selected is not None else None,
            "selected_phase_xy_m":None if selected is None else attempts[-1]["phase_xy_m"],
            "controller_or_tracker_thresholds_changed":False,
            "new_corridor_or_arrival_ball_certificate_issued":False,
            "requires_real_task_tracking_verification":True})
        if selected is None:result_info["failure_reason"]="no_phase_route_within_unchanged_gates_and_shared_budget"
        # This last fresh gate authorizes returning a proposal, not just its
        # cache insertion. A protection arriving at this boundary must not
        # leave an accepted route available to the caller.
        if self._current_context()!=context or self._identity()!=identity:
            selected=None
            result_info.update(accepted=False,path_found=False,selected_phase_xy_m=None,
                route_kind=None,failure_reason="phase_final_return_current_context_changed")
        else:
            self._r6_phase_cache[key]=deepcopy((selected,result_info))
        self.last_plan_info=result_info
        self.r6_phase_events.append({"event":"bounded_origin_phase_query","accepted":selected is not None,
            "combined_conservative_expanded_bound":used,"ceiling":self.phase_expansion_ceiling,
            "phase_attempt_count":len(attempts),"source_and_policy_sha256":_sha(identity),
            "no_new_tracking_certificate_claimed":True})
        return selected

    def phase_lattice_summary(self):
        return {"policy":deepcopy(PHASE_LATTICE_POLICY),"events":deepcopy(self.r6_phase_events),
                "separate_exact_cache_entries":len(self._r6_phase_cache),"runtime_entry_installed_by_module":False,
                "payload_role_rejection_count":self._r6_role_rejection_count,
                "payload_role_rejection_events_recorded":self._r6_role_rejection_events,
                "maximum_payload_role_rejection_events":_MAX_ROLE_REJECTION_EVENTS}
