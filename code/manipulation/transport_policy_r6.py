"""Pure, opt-in fixed transport configuration; never selects or installs H.

The caller must explicitly supply a height and subsequently qualify it. This
module grants no route, grasp, geometry, mechanics or task authorization.
"""
from __future__ import annotations

from copy import deepcopy
import math


PROFILE_NAMES = ("compact", "balanced", "high_clearance")
PROFILE_FIELDS = ("front_m", "tool_z_m", "payload_z_m", "speed_scale")
CANONICAL_PROFILE = "compact"
FIXED_FRONT_M = .20
FIXED_SPEED_SCALE = .646
POLICY_VERSION = "explicit_fixed_transport_height_exact_alias_deduplication_v1"


def _number(value, name):
    # Configuration is an explicit Python numeric value, never an implicit
    # scalar conversion of a string/bool or a selected default height.
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0.:
        raise ValueError(name + " must be an explicit finite positive number")
    return value


def _exact_scalar(value):
    # Preserve type and binary64 identity (including signed zero). No rounded
    # JSON string or tolerance determines whether old profiles are aliases.
    return type(value).__name__, value.hex() if type(value) is float else value


def build_fixed_transport_policy(original_profiles, *, tool_z_m):
    """Return one canonical profile plus explicit historical-name aliases.

    Only exact aliases are collapsed. The original mapping is neither edited
    nor retained by reference; a divergent historical profile is an error.
    Front reach and speed stay .20 m / .646, and all existing safety criteria
    and logical budgets remain the responsibility of their original owners.
    """
    height = float(_number(tool_z_m, "tool_z_m"))
    if not isinstance(original_profiles, dict) or set(original_profiles) != set(PROFILE_NAMES):
        raise ValueError("Expected the three audited historical profile names")
    signatures = []
    for name in PROFILE_NAMES:
        spec = original_profiles[name]
        if not isinstance(spec, dict) or set(spec) != set(PROFILE_FIELDS):
            raise ValueError("Unexpected or missing profile field: " + name)
        for field in PROFILE_FIELDS:
            _number(spec[field], name + "." + field)
        signatures.append(tuple((field, _exact_scalar(spec[field])) for field in PROFILE_FIELDS))
    if any(value != signatures[0] for value in signatures[1:]):
        raise ValueError("Historical profile values are not exact aliases")
    source = original_profiles[CANONICAL_PROFILE]
    if source["front_m"] != FIXED_FRONT_M or source["speed_scale"] != FIXED_SPEED_SCALE:
        raise ValueError("The audited fixed front reach or speed scale changed")
    spec = deepcopy(source)
    spec["tool_z_m"] = spec["payload_z_m"] = height
    return {"policy": POLICY_VERSION, "profiles": {CANONICAL_PROFILE: spec},
        "aliases": {name: CANONICAL_PROFILE for name in PROFILE_NAMES},
        "explicit_height_m": height,
        "source_profiles": deepcopy(original_profiles),
        "source_alias_values_exactly_equal": True,
        "height_qualified_by_this_module": False,
        "policy_installed_by_this_module": False,
        "safety_thresholds_changed": False,
        "logical_work_budgets_changed": False,
        "existing_action_profile_names_rewritten": False,
        "scope": "configuration_only; explicit_height_requires_independent_geometry_and_task_validation"}


def transport_only_mission(policy, *, target_color):
    """Supply manual/no-mission execution with the explicit fixed posture.

    Pass the result to every inherited wrapper as KEYWORD ``mission_plan``:
    the unchanged V2 wrapper does not bind its active action from argument 9.
    No execution_route_check, parking, route or successful planning is invented.
    Existing full actions must be produced by the planner using the new fixed
    profiles; this helper does not rewrite an already validated action.
    """
    if target_color not in ("red", "blue", "yellow"):
        raise ValueError("A supported explicit target color is required")
    if not isinstance(policy, dict) or policy.get("policy") != POLICY_VERSION:
        raise ValueError("An explicit fixed transport policy is required")
    # Recompute from the original configuration, rather than trusting a
    # self-reported profile or alias table supplied by a caller.
    rebuilt = build_fixed_transport_policy(policy.get("source_profiles"),
        tool_z_m=policy.get("explicit_height_m"))
    if rebuilt != policy:
        raise ValueError("Fixed transport policy contents changed")
    return {"color": target_color, "transport_profile": CANONICAL_PROFILE,
        "transport": deepcopy(policy["profiles"][CANONICAL_PROFILE]),
        "fallback": "explicit_fixed_transport_only_no_complete_action_claim",
        "complete_action_validation_claimed": False,
        "fixed_transport_policy": POLICY_VERSION,
        "complete_action_validation_claimed": False}
