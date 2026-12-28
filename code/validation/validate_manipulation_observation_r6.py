"""Observation-map regressions for missing RGB neighbors and release forecasts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import manipulation_observation_r6 as observation


class ObservationTests(unittest.TestCase):
    def env(self):
        env = SimpleNamespace(data=SimpleNamespace(time=0.), _carry=None)
        observation.record_observations(env, {"red": [.1, .2], "blue": [.3, .4], "yellow": [.5, .6]}, source="fixed_rgb")
        return env

    def test_missing_neighbor_retains_original_measurement_time(self):
        env = self.env(); env.data.time = 5.
        observation.record_observations(env, {"red": [.2, .2]}, source="fixed_rgb", missing=("blue", "yellow"))
        result = observation.validated_observed_positions(env)
        self.assertEqual(result["blue"]["timestamp_s"], 0.)
        self.assertEqual(result["blue"]["original_measurement_age_s"], 5.)
        self.assertTrue(result["blue"]["cached_estimate"])
        self.assertEqual(result["red"]["timestamp_s"], 5.)

    def test_empty_or_incomplete_map_is_not_an_empty_scene(self):
        env = SimpleNamespace(data=SimpleNamespace(time=0.), _carry=None)
        observation.record_observations(env, {}, source="fixed_rgb", missing=observation.COLORS)
        with self.assertRaises(ValueError): observation.validated_observed_positions(env)

    def test_stale_and_future_neighbor_observations_rejected(self):
        env = self.env(); env.data.time = 20.001
        with self.assertRaises(ValueError): observation.validated_observed_positions(env)
        env.data.time = 1.
        env.r6_observation_records["red"]["timestamp_s"] = 2.
        with self.assertRaises(ValueError): observation.validated_observed_positions(env)

    def test_registered_held_target_does_not_require_world_xy(self):
        env = self.env(); env._carry = ("red", None, None)
        del env.r6_observation_records["red"]
        self.assertEqual(set(observation.validated_observed_positions(env)), {"blue", "yellow"})

    def forecast(self, color="red"):
        return {"color": color, "xy_m": [.6, .6], "timestamp_s": 0.,
            "source": "registered_release_forecast", "center_z_m": .035,
            "held_pose_source": "simulation_current_relative_pose_telemetry", "is_prediction": True}

    def test_release_forecast_is_explicit_and_limited_to_active_target(self):
        env = self.env(); del env.r6_observation_records["red"]
        env.r6_release_forecast = self.forecast()
        with self.assertRaises(ValueError): observation.validated_observed_positions(env)
        env.r6_active_manipulation_color = "red"
        result = observation.validated_observed_positions(env)
        self.assertEqual(result["red"]["source"], "registered_release_forecast")
        self.assertTrue(result["red"]["is_prediction"])
        env.r6_active_manipulation_color = None
        with self.assertRaises(ValueError): observation.validated_observed_positions(env)

    def test_release_forecast_does_not_replace_missing_neighbor(self):
        env = self.env(); del env.r6_observation_records["blue"]
        env.r6_active_manipulation_color = "red"
        env.r6_release_forecast = self.forecast("blue")
        with self.assertRaises(ValueError): observation.validated_observed_positions(env)

    def test_new_visible_measurement_precedes_release_prediction(self):
        env = self.env()
        env.r6_active_manipulation_color = "red"
        env.r6_release_forecast = self.forecast()
        env.data.time = 1.
        observation.record_observations(env, {"red": [.7, .8]}, source="fixed_rgb")
        result = observation.validated_observed_positions(env)
        self.assertEqual(result["red"]["source"], "fixed_rgb")
        self.assertEqual(result["red"]["xy_m"], [.7, .8])

    def test_fixture_geometry_cannot_masquerade_as_task_observation(self):
        env = self.env()
        with self.assertRaises(ValueError):
            observation.record_observations(env, {"red": [.1, .2]}, source="recorded_fixture")
        env.r6_observation_fixture_authorized = True
        observation.record_observations(env, {"red": [.1, .2]}, source="recorded_fixture")
        self.assertEqual(observation.validated_observed_positions(env)["red"]["source"], "recorded_fixture")
        env.r6_observation_fixture_authorized = False
        with self.assertRaises(ValueError): observation.validated_observed_positions(env)

    def test_preflight_refresh_preserves_missing_neighbor_age(self):
        env = self.env(); env.data.time = 2.
        env.r6_observation_refresh_callback = lambda: observation.record_observations(
            env, {"red": [.1, .2]}, source="fixed_rgb", missing=("blue", "yellow"))
        result = observation.validated_observed_positions(env)
        self.assertEqual(result["red"]["timestamp_s"], 2.)
        self.assertEqual(result["blue"]["timestamp_s"], 0.)

    def test_nonfinite_coordinates_and_unknown_source_rejected(self):
        env = self.env()
        with self.assertRaises(ValueError):
            observation.record_observations(env, {"red": [float("nan"), .2]}, source="fixed_rgb")
        with self.assertRaises(ValueError):
            observation.record_observations(env, {"red": [.1, .2]}, source="oracle")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ObservationTests))
    root = Path(__file__).resolve().parent
    payload = {"passed": result.wasSuccessful(), "tests_run": result.testsRun,
        "robot_runs": 0, "physics_steps": 0,
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("manipulation_observation_r6.py", Path(__file__).name)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2); stream.write("\n")
    if not result.wasSuccessful(): raise SystemExit(1)


if __name__ == "__main__": main()
