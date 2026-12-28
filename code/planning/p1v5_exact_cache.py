"""P1-v5 isolated interval-bound candidate over current P1 and frozen R6.

Does not edit existing p1 / p1v3 modules, R6 sources, or U-B4.4 gates.
The P1 exact-cache behavior is reused unchanged. The only new mechanism is
the proved pairwise motion bound installed from p1v5_manipulation_geometry.
"""
from __future__ import annotations

from copy import deepcopy

from p1_exact_cache import (
    P1_CACHE_POLICY, P1TaskSearchEngine, configure_p1_search, install_p1_caches,
)
from p1v5_manipulation_geometry import (
    P1V5_BOUND_POLICY, install_p1v5_interval_bound, shadow_snapshot,
)


P1V5_POLICY = {
    "version": "p1v5_isolated_interval_bound_v1",
    "parent_p1_cache_policy": deepcopy(P1_CACHE_POLICY),
    "interval_bound": deepcopy(P1V5_BOUND_POLICY),
    "p1_cache_behavior_changed": False,
    "map_key_memo_not_redone": True,
    "work_budget_or_candidate_order_changed": False,
    "safety_thresholds_changed": False,
    "role": "isolated_p1v5_candidate_not_promoted",
}


def configure_p1v5_search(frozen_main, main_v2_module, taskfix, parent7, *,
                          recovery, parent_selector, r2_entry, r3_entry):
    install_p1_caches()
    install_p1v5_interval_bound()
    engine, choose = configure_p1_search(
        frozen_main, main_v2_module, taskfix, parent7,
        recovery=recovery, parent_selector=parent_selector,
        r2_entry=r2_entry, r3_entry=r3_entry)
    return engine, choose
