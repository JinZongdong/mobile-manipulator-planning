"""P1-L: lazy end-effector on complete sequences. Independent of frozen R6/P1-v2.

Expansion still runs transition plus parent route/mechanics/yaw validation.
End-effector sweeps are deferred until a complete sequence exists. After an
EE-validated incumbent with cost C, strictly more expensive completes skip EE.
Returned actions still pass the original EE sweep. Search organization may
change which sequence is found; this is not a trajectory-equivalence claim.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import time

import task_search_ub4_9_r2 as r2
import task_search_ub4_9_r3 as r3
from p1_exact_cache import (P1_CACHE_POLICY, P1LeafCacheScope, P1TaskSearchEngine,
                            P1TaskSession, install_p1_caches)
from task_manipulation_r6 import GRASP_TOOL_Z_M, PLACE_TOOL_Z_M


P1L_POLICY = {
    "version": "p1l_lazy_end_effector_v1",
    "parent_cache": P1_CACHE_POLICY["version"],
    "defers": "end_effector_until_complete_sequence",
    "expansion_keeps": "transition_plus_parent_route_mechanics_yaw",
    "prune_rule": "skip_ee_if_complete_cost_strictly_greater_than_ee_validated_incumbent",
    "equal_cost_still_evaluates_ee": True,
    "returned_action_still_ee_verified": True,
    "safety_thresholds_changed": False,
    "work_budget_or_candidate_set_changed": False,
    "trajectory_equivalence_claimed": False,
    "search_organization_candidate": True,
}


def pick_lazy_end_effector(completes, apply_ee):
    """Choose the cheapest EE-validated complete plan; skip dominated EE.

    `completes` keeps original generation order. `apply_ee(state)` returns
    `(verified_state, None)` or `(None, reason)`. States with cost strictly
    above the current EE-validated incumbent are not passed to `apply_ee`.
    Tie-break among equal costs is the earlier original index.
    """
    log = {"applied": 0, "skipped_dominated": 0, "rejected": 0, "events": []}
    if not completes:
        return None, log
    order = sorted(range(len(completes)),
                   key=lambda i: (float(completes[i]["cost"]), i))
    incumbent = None
    incumbent_index = None
    for index in order:
        state = completes[index]
        cost = float(state["cost"])
        if incumbent is not None and cost > float(incumbent["cost"]):
            log["skipped_dominated"] += 1
            log["events"].append({"index": index, "cost": cost,
                                  "result": "skipped_dominated"})
            continue
        verified, reason = apply_ee(state)
        log["applied"] += 1
        if verified is None:
            log["rejected"] += 1
            log["events"].append({"index": index, "cost": cost,
                                  "result": "ee_rejected", "reason": reason})
            continue
        log["events"].append({"index": index, "cost": cost, "result": "ee_passed"})
        if (incumbent is None or cost < float(incumbent["cost"])
                or (cost == float(incumbent["cost"]) and index < incumbent_index)):
            incumbent = verified
            incumbent_index = index
    return incumbent, log


class P1LTaskSession(P1TaskSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._p1l_defer_ee = False
        self.p1l_lazy = {"ee_applied": 0, "ee_skipped_dominated": 0,
                         "ee_rejected": 0, "events": []}

    def _validate(self, positions, zone, start, yaw, action, overrides):
        if self._p1l_defer_ee:
            return r2._TaskSession._validate(
                self, positions, zone, start, yaw, action, overrides)
        return super()._validate(positions, zone, start, yaw, action, overrides)

    def apply_end_effector(self, positions, action):
        color = action["color"]
        route = action["execution_route_check"]
        stages = (("pick", action["pick_spot"], positions[color],
                   route["pick_goal_yaw_rad"], GRASP_TOOL_Z_M),
                  ("place", action["drop_spot"], action["drop_xy"],
                   route["delivery_goal_yaw_rad"], PLACE_TOOL_Z_M))
        accepted = {}
        for stage, spot, target, goal_yaw, low_z in stages:
            result, telemetry = self.end_effector_assessment(
                positions, color, stage, spot, target, goal_yaw, low_z)
            self.trace.append({"stage": "execution.complete_end_effector_" + stage,
                "color": color, "base_xy_m": list(spot),
                "base_yaw_rad": float(goal_yaw), "assessment": deepcopy(result),
                "r6_end_effector_cache": telemetry, "p1l_lazy": True})
            if result.get("passed") is not True:
                return None, ("pick" if stage == "pick" else "delivery") + "_end_effector_sweep_rejected"
            accepted[stage] = result
        checked = dict(action)
        checked["r6_manipulation_geometry"] = accepted
        checked["r6_grasp_tool_z_m"] = GRASP_TOOL_Z_M
        return checked, None

    def _apply_sequence_ee(self, state):
        positions = dict(state["_p1l_initial_positions"])
        verified_actions = []
        for action in state["actions"]:
            snapshot = dict(action)
            snapshot.pop("_p1l_positions", None)
            checked, reason = self.apply_end_effector(positions, snapshot)
            if checked is None:
                return None, reason
            verified_actions.append(checked)
            positions[checked["color"]] = tuple(checked["drop_xy"])
        verified = dict(state)
        verified["actions"] = verified_actions
        verified.pop("_p1l_initial_positions", None)
        return verified, None

    def full_search(self, positions, zone, colors, start, yaw):
        self._p1l_defer_ee = True
        try:
            initial = dict(positions)
            states = [{"remaining": tuple(sorted(colors)), "positions": dict(positions),
                "xy": tuple(start), "yaw": float(yaw), "cost": 0., "actions": [],
                "_p1l_initial_positions": initial}]
            expanded, rejected, exhausted = 0, Counter(), False
            while states and states[0]["remaining"]:
                next_states = []
                for state in states:
                    for color in state["remaining"]:
                        if expanded >= self.policy.full_transitions:
                            exhausted = True
                            break
                        expanded += 1
                        action = self.transition(state["positions"], zone, state["xy"],
                                                 state["yaw"], color)
                        if action is None:
                            rejected["task_transition_infeasible"] += 1
                            continue
                        checked, reason = self.validate(
                            state["positions"], zone, state["xy"], state["yaw"], action)
                        if checked is None:
                            rejected[reason] += 1
                            continue
                        attached = dict(checked)
                        attached["_p1l_positions"] = dict(state["positions"])
                        new_positions = dict(state["positions"])
                        new_positions[color] = tuple(checked["drop_xy"])
                        next_states.append({
                            "remaining": tuple(c for c in state["remaining"] if c != color),
                            "positions": new_positions, "xy": tuple(checked["end_xy"]),
                            "yaw": checked["end_yaw"],
                            "cost": state["cost"] + checked["cost"],
                            "actions": state["actions"] + [attached],
                            "_p1l_initial_positions": state["_p1l_initial_positions"]})
                    if exhausted:
                        break
                if exhausted or not next_states:
                    states = next_states
                    break
                grouped = {}
                for item in sorted(next_states, key=lambda item: item["cost"]):
                    bucket = grouped.setdefault(
                        (item["remaining"], item["actions"][-1]["color"]), [])
                    if len(bucket) < self.policy.full_bucket:
                        bucket.append(item)
                states = [item for bucket in grouped.values()
                          for item in bucket][:self.policy.full_states]
            complete = [s for s in states if not s["remaining"]]
            best, lazy = pick_lazy_end_effector(complete, self._apply_sequence_ee)
            self.p1l_lazy = {
                "ee_applied": lazy["applied"],
                "ee_skipped_dominated": lazy["skipped_dominated"],
                "ee_rejected": lazy["rejected"],
                "complete_before_ee": len(complete),
                "events": lazy["events"],
            }
            sequence = [a["color"] for a in best["actions"]] if best else []
            return best, {"complete": best is not None, "timed_out": False,
                "work_budget_exhausted": exhausted, "expanded_transitions": expanded,
                "transition_budget": self.policy.full_transitions,
                "execution_route_rejections": dict(sorted(rejected.items())),
                "predicted_sequence": sequence,
                "execution_planner_consistency_gate": True,
                "p1l_lazy_end_effector": deepcopy(self.p1l_lazy)}
        finally:
            self._p1l_defer_ee = False


class P1LTaskSearchEngine(P1TaskSearchEngine):
    def choose_target(self, env, per, args, done, failed):
        session = P1LTaskSession(self, env, per, args, done, failed)
        scope = P1LeafCacheScope()
        scope.r6_geometric_session = session
        token = r3._ACTIVE_SCOPE.set(scope)
        try:
            session.ensure_control_ready("choose_entry")
            target, info = (session.choose() if args.task_planner == "full" else
                            self._legacy_choose(env, per, args, done, failed))
            session.ensure_control_ready("choose_return")
            session.revalidate_live_snapshot("choose_return")
            scope.revalidate_immutable_identity()
        except r2.WorkBudgetExhausted:
            target, info = None, session.info
            session.record["terminal_category"] = "planning_work_budget_exhausted"
        except r2.SnapshotChanged:
            target, info = None, session.info
            session.record["terminal_category"] = "planning_snapshot_changed_reobserve_required"
        except r2.PlanningSafetyAbort as exc:
            target, info = None, session.info
            session.record["terminal_category"] = exc.category
            session.record["planning_safety_abort_reason"] = exc.reason
        finally:
            r3._ACTIVE_SCOPE.reset(token)
            session.record["planning_wall_s"] = float(time.perf_counter() - session.started)
            session.record["work"] = dict(session.work)
            session.record["cache"] = dict(session.cache_stats)
            session.record["r6_end_effector_cache"] = session.end_effector_cache_metrics()
            session.record["p1l_lazy_end_effector"] = deepcopy(session.p1l_lazy)
            session.record["r3_performance"] = {"leaf": dict(scope.metrics),
                "geometry": session.geometry_metrics(),
                "leaf_cache_scope": "one_choose_target; exact_inputs; deep_copy",
                "array_preparation": "same_calibrated_model_and_numpy_operations",
                "parent_work_budgets_and_mechanics_thresholds_changed": False}
            session.record["p1_exact_cache"] = {
                "policy": deepcopy(P1_CACHE_POLICY),
                "p1l": deepcopy(P1L_POLICY),
                "leaf": {kind: {
                    "entries": len(scope.cache.get(kind, {})),
                    "hits": int(scope.metrics.get(kind + "_hits", 0)),
                    "misses": int(scope.metrics.get(kind + "_misses", 0)),
                    "capacity_bypass": int(scope.metrics.get(kind + "_capacity_bypass", 0)),
                } for kind in (*r3.LeafCacheScope().cache, *P1_CACHE_POLICY["kinds"])},
                "profile": deepcopy(session.p1_profile),
                "r3_leaf": dict(scope.metrics),
            }
        info = info or {}
        selected = info.get("_selected_plan")
        if target is None:
            info.pop("_selected_plan", None)
            selected = None
        session.record["selected_color"] = target
        session.record["selected_action"] = deepcopy(selected)
        session.record["budget_exit_paths"] = r2.budget_paths(session.record)
        if target is None:
            self.parent7._terminal_task_events.append({
                "event": "task_planner_returned_no_action",
                "category": session.record.get("terminal_category", "no_verified_executable_action"),
                "r2_session_index": len(self.history),
                "budget_exit_paths": session.record["budget_exit_paths"],
                "p1l_lazy_end_effector": deepcopy(session.p1l_lazy),
            })
        info["_r2_search_session"] = {
            "index": len(self.history), "selected_color": target,
            "budget_basis": "logical work", "work": dict(session.work),
            "cache": dict(session.cache_stats),
            "p1l_lazy_end_effector": deepcopy(session.p1l_lazy),
        }
        self.history.append(deepcopy(session.record))
        print(f"[task-p1l] selected={target} work={dict(session.work)} "
              f"wall={session.record['planning_wall_s']:.2f}s "
              f"lazy={session.p1l_lazy}", flush=True)
        return target, info


def configure_p1l_search(frozen_main, main_v2_module, taskfix, parent7, *,
                         recovery, parent_selector, r2_entry, r3_entry):
    install_p1_caches()
    engine = P1LTaskSearchEngine(frozen_main, main_v2_module, taskfix, parent7,
                                 policy=parent_selector.policy)
    choose = recovery.wrap_choose_target(engine.choose_target)
    frozen_main.choose_target = choose
    r2_entry.selector = r3_entry.selector = engine
    return engine, choose
