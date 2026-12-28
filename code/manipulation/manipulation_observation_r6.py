"""Per-object observation provenance for the R6 manipulation obstacle map.

Missing detections never erase known neighboring objects or become fresh
measurements. Cached XY retains its original timestamp and expires. The
optional RGB refresh runs only at action preflight, never in the step guard.
"""
from __future__ import annotations

from copy import deepcopy
import math
from collections.abc import Mapping

COLORS = ("red", "blue", "yellow")
MAXIMUM_AGE_S = 20.0


def _xy(value):
    value = value.get("xy_m") if isinstance(value, Mapping) else value
    if (not isinstance(value, (tuple, list)) or len(value) != 2 or
            any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value)):
        raise ValueError("Observation XY must have two finite real coordinates")
    return [float(x) for x in value]


def record_observations(env, positions, *, source, missing=(), excluded=()):
    if source not in {"fixed_rgb", "ground_truth", "recorded_fixture"}:
        raise ValueError("Unknown observation-map source")
    if source == "recorded_fixture" and not getattr(env, "r6_observation_fixture_authorized", False):
        raise ValueError("Recorded geometry is permitted only in an explicitly labelled fixture")
    now = float(env.data.time)
    if not math.isfinite(now) or now < 0. or not isinstance(positions, Mapping):
        raise ValueError("Invalid observation-map clock or shape")
    previous = deepcopy(getattr(env, "r6_observation_records", {}))
    if not isinstance(previous, dict):
        raise ValueError("Unknown prior observation map")
    for color, point in positions.items():
        if color not in COLORS or color in excluded:
            raise ValueError("Unknown or excluded observation identity")
        previous[color] = {"xy_m": _xy(point), "timestamp_s": now,
            "source": source, "support_z_m": 0., "is_new_measurement": True}
    for color in missing:
        if color not in COLORS:
            raise ValueError("Unknown missing object identity")
        if color in previous:
            previous[color]["is_new_measurement"] = False
    env.r6_observation_records = previous
    env.r6_observed_positions = deepcopy(previous)
    env.r6_observation_timestamp_s = now
    env.r6_observation_source = source
    env.r6_observation_missing = list(missing)
    return deepcopy(previous)


def validated_observed_positions(env, *, refresh=True):
    callback = getattr(env, "r6_observation_refresh_callback", None)
    if refresh and callable(callback):
        callback()
    now = float(env.data.time)
    records = deepcopy(getattr(env, "r6_observation_records", None))
    if not math.isfinite(now) or now < 0. or not isinstance(records, dict):
        raise ValueError("Manipulation requires a timestamped observation map")
    carry = getattr(env, "_carry", None)
    held = carry[0] if isinstance(carry, (tuple, list)) and carry else None
    forecast = getattr(env, "r6_release_forecast", None)
    if isinstance(forecast, dict):
        color = forecast.get("color")
        if (color in COLORS and color == getattr(env, "r6_active_manipulation_color", None)
                and forecast.get("source") == "registered_release_forecast"
                and forecast.get("held_pose_source") == "simulation_current_relative_pose_telemetry"
                and forecast.get("is_prediction") is True):
            # This is a short-lived forecast of this operation's just-released
            # payload, never a fresh RGB measurement or a neighboring-object
            # substitute. The outer operation clears it on every exit.
            measured = records.get(color, {})
            stamp = measured.get("timestamp_s")
            current_measurement = bool(measured.get("source") in {"fixed_rgb", "ground_truth", "recorded_fixture"}
                and measured.get("is_new_measurement") is True
                and isinstance(stamp, (int, float)) and not isinstance(stamp, bool) and math.isfinite(stamp)
                and isinstance(forecast.get("timestamp_s"), (int, float))
                and stamp >= forecast["timestamp_s"])
            if not current_measurement:
                records[color] = deepcopy(forecast)
    required = set(COLORS) - ({held} if held in COLORS else set())
    if not required <= set(records):
        raise ValueError("Missing neighboring object observations: " + ",".join(sorted(required - set(records))))
    result = {}
    for color in sorted(required):
        row = records[color]
        if not isinstance(row, dict) or row.get("source") not in {
                "fixed_rgb", "ground_truth", "recorded_fixture", "registered_release_forecast"}:
            raise ValueError("Unknown neighboring-object provenance")
        if row["source"] == "registered_release_forecast" and (row.get("color") != color or
                color != getattr(env, "r6_active_manipulation_color", None) or
                row.get("held_pose_source") != "simulation_current_relative_pose_telemetry" or
                row.get("is_prediction") is not True):
            raise ValueError("Release forecast is not authorized for this active operation")
        if row["source"] == "recorded_fixture" and not getattr(env, "r6_observation_fixture_authorized", False):
            raise ValueError("Fixture truth is not an RGB task observation")
        stamp = row.get("timestamp_s")
        if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            raise ValueError("Unknown neighboring-object measurement time")
        age = now - float(stamp)
        if not 0. <= age <= MAXIMUM_AGE_S:
            raise ValueError(f"Stale or future neighboring-object observation: {color}, age={age}")
        result[color] = {**deepcopy(row), "xy_m": _xy(row), "original_measurement_age_s": age,
                         "cached_estimate": not row.get("is_new_measurement", False)}
    return result
