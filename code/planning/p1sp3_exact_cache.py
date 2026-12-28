"""P1-SP3 isolated unique-EE SAT kernel over current P1 and frozen R6.

Does not edit existing p1 / p1v3 / p1v5 / p1v6 modules, R6 sources, or U-B4.4
gates. P1 exact-cache behavior is reused unchanged.
"""
from __future__ import annotations

from copy import deepcopy

from p1_exact_cache import (
    P1_CACHE_POLICY, P1TaskSearchEngine, configure_p1_search, install_p1_caches,
)
from p1sp3_manipulation_geometry import (
    P1SP3_KERNEL_POLICY, install_p1sp3_sat_kernel,
)


P1SP3_POLICY = {
    "version": "p1sp3_isolated_unique_ee_sat_kernel_v1",
    "parent_p1_cache_policy": deepcopy(P1_CACHE_POLICY),
    "ee_kernel": deepcopy(P1SP3_KERNEL_POLICY),
    "p1_cache_behavior_changed": False,
    "work_budget_or_candidate_order_changed": False,
    "safety_thresholds_changed": False,
    "sample_budget_changed": False,
    "role": "isolated_p1sp3_candidate_not_promoted",
}


def configure_p1sp3_search(frozen_main, main_v2_module, taskfix, parent7, *,
                           recovery, parent_selector, r2_entry, r3_entry):
    install_p1_caches()
    install_p1sp3_sat_kernel()
    engine, choose = configure_p1_search(
        frozen_main, main_v2_module, taskfix, parent7,
        recovery=recovery, parent_selector=parent_selector,
        r2_entry=r2_entry, r3_entry=r3_entry)
    return engine, choose
