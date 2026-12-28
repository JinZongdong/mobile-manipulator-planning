"""P1-v6 isolated jointwise-arrival candidate over current P1 and frozen R6.

Does not edit existing p1 / p1v3 / p1v5 modules, R6 sources, or U-B4.4 gates.
The P1 exact-cache behavior is reused unchanged. The only new mechanism is
the proved jointwise arrival bound installed from p1v6_manipulation_geometry.
"""
from __future__ import annotations

from copy import deepcopy

from p1_exact_cache import (
    P1_CACHE_POLICY, P1TaskSearchEngine, configure_p1_search, install_p1_caches,
)
from p1v6_manipulation_geometry import (
    P1V6_BOUND_POLICY, flush_shadow_checks, install_p1v6_jointwise_arrival,
    shadow_snapshot,
)


P1V6_POLICY = {
    "version": "p1v6_isolated_jointwise_arrival_v1",
    "parent_p1_cache_policy": deepcopy(P1_CACHE_POLICY),
    "jointwise_arrival_bound": deepcopy(P1V6_BOUND_POLICY),
    "p1_cache_behavior_changed": False,
    "map_key_memo_not_redone": True,
    "work_budget_or_candidate_order_changed": False,
    "safety_thresholds_changed": False,
    "role": "isolated_p1v6_candidate_not_promoted",
}


def configure_p1v6_search(frozen_main, main_v2_module, taskfix, parent7, *,
                          recovery, parent_selector, r2_entry, r3_entry):
    install_p1_caches()
    install_p1v6_jointwise_arrival()
    engine, choose = configure_p1_search(
        frozen_main, main_v2_module, taskfix, parent7,
        recovery=recovery, parent_selector=parent_selector,
        r2_entry=r2_entry, r3_entry=r3_entry)

    def choose_then_flush_shadow(*args, **kwargs):
        # planning_wall_s is recorded in configure_p1_search's choose_target
        # finally block before this wrapper resumes. Shadow therefore cannot
        # enter official first / per-round / cumulative planning times or the
        # end_effector profile timers inside that call.
        try:
            return choose(*args, **kwargs)
        finally:
            flush_shadow_checks()

    frozen_main.choose_target = choose_then_flush_shadow
    return engine, choose_then_flush_shadow
