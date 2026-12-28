"""Pure contracts for strict R5 clean-package smoke; no install or robot task."""
from __future__ import annotations

import argparse
from copy import deepcopy
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import reproduce_published_package as smoke


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="utf-8")


class Power:
    def __init__(self, *, setup=True, clear=True):
        self.setup, self.clear = setup, clear
        self.record = {"request_succeeded": setup, "clear_succeeded": False, "same_thread_clear": False}
    def __enter__(self):
        if not self.setup:
            self.record.update(clear_succeeded=True, same_thread_clear=True)
            raise RuntimeError("SYNTHETIC awake setup failure")
        return self
    def __exit__(self, *args):
        self.record.update(clear_succeeded=self.clear, same_thread_clear=True)
        return False


def fixture(base):
    specs = []
    for index in range(12):
        mode = "truth_assisted" if index < 8 else "rgb_physical"
        for method in ("r2", "r3"):
            specs.append({"label": "SYNTHETIC_" + str(index) + "_" + method,
                "seed": index + 100, "mode": mode, "implementation": method,
                "single": False, "hash_seed": 0, "query_delay_ms": 0.})
    protocol_path = base / "formal/protocol.json"
    put(protocol_path, {"cases": specs, "timeout_s_per_case": 1800.})
    progress = base / "formal/progress.json"; put(progress, {"complete": False, "rows": []})
    ledger = base / "ledger.json"; put(ledger, {"is_native_result": False})
    reference_rows = []
    for spec in specs:
        cache = base / "cache" / (str(spec["seed"]) + ".json")
        if not cache.exists(): put(cache, {"SYNTHETIC_seed": spec["seed"]})
        reference_rows.append({"spec": spec, "passed": True, "decision_physics_sha256": "SYNTHETIC_DIGEST_" + spec["label"],
            "initial_layout_cache": {"relative_path": cache.relative_to(base).as_posix(), "sha256": smoke.sha(cache)}})
    reference_plan = base / "controlled/replay_plan.json"
    put(reference_plan, {"reference_original_artifact_sha256": {"formal/progress.json": smoke.sha(progress)},
        "original_interruption_ledger": "ledger.json"})
    put(reference_plan.parent / "summary.json", {"schema_version": 2, "frozen_native_aggregate": {"cases": reference_rows}})
    manifest = base / smoke.INDEX
    put(manifest, {"controlled_fixed24_replay": {"plan": "controlled/replay_plan.json"}})
    return protocol_path, manifest


class FakeSubsetHelpers:
    def __init__(self, base, fault=None, *, power_setup=True, power_clear=True):
        self.base, self.fault, self.calls = base, fault, []
        self.source = {"SYNTHETIC_guard": "fixed"}
        self.power = Power(setup=power_setup, clear=power_clear)
        self.runner = SimpleNamespace(__name__="SYNTHETIC_NO_ROBOT_RUNNER", verify=lambda path: {"passed": True})
    def project_path(self, path):
        path = Path(path); path = (self.base / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_relative_to(self.base): raise ValueError("Fixture scope")
        return path
    def relative(self, path): return self.project_path(path).relative_to(self.base).as_posix()
    def load_runner(self): return self.runner
    def TemporarySystemRequired(self): return self.power
    def verify_plan(self, path, runner): return smoke.r5_smoke_verify_plan(path, runner)
    def run_outer_case(self, spec, out, plan_path, plan, runner):
        self.calls.append(spec)
        native = {"spec": spec, "passed": True, "decision_physics_sha256": "SYNTHETIC_DIGEST_" + spec["label"]}
        outer = {"spec": spec, "native_passed": True, "strict_wall_passed": True, "supervision_passed": True,
            "passed": True, "cleanup_confirmed": True, "cleanup_unconfirmed": False,
            "source_and_guard_unchanged": True, "outer_supervision": {"elapsed_s": 1., "launcher_returncode": 0},
            "wrapper_exception": None}
        if len(self.calls) == 1:
            if self.fault == "wall_overrun":
                outer.update(strict_wall_passed=False, passed=False)
                outer["outer_supervision"]["elapsed_s"] = 1800.0000001
            elif self.fault == "cleanup_unknown":
                outer.update(cleanup_confirmed=False, cleanup_unconfirmed=True, supervision_passed=False, passed=False)
            elif self.fault == "native_fail":
                native["passed"] = False; outer.update(native_passed=False, passed=False)
            elif self.fault == "source_drift": self.source["SYNTHETIC_guard"] = "changed"
            elif self.fault == "interrupt":
                outer.update(supervision_passed=False, passed=False)
                outer["outer_supervision"]["exception"] = {"type": "KeyboardInterrupt"}
            elif self.fault == "wrapper_metadata":
                outer.update(supervision_passed=False, passed=False, wrapper_exception={"type": "ValueError"})
        native_path = out / "cases" / (spec["label"] + ".result.json")
        put(native_path, native)
        outer.update(native_result_relative_path="cases/" + spec["label"] + ".result.json", native_result_sha256=smoke.sha(native_path))
        put(out / "outer" / (spec["label"] + ".outer.result.json"), outer)
        return outer, native


def run():
    checks = {}
    actual_hashes = smoke.r5_smoke_source_hashes()
    checks["reviewed_old_helpers_remain_exactly_pinned"] = all(actual_hashes[name] == digest for name, digest in smoke.R5_REVIEWED_HELPERS.items())
    helpers = smoke.r5_smoke_helpers()
    import controlled_replay_r5 as public_helper
    checks["private_helper_customization_does_not_mutate_public_or_reviewed_file"] = helpers is not public_helper and helpers.verify_plan is smoke.r5_smoke_verify_plan and public_helper.verify_plan is not smoke.r5_smoke_verify_plan and public_helper.__file__.endswith("controlled_replay_r5.py")
    checks["strict_command_uses_owned_short_poll_monitor_not_windows_wait"] = "watch_process" in inspect.getsource(smoke.strict_r5_command) and ".wait(" not in inspect.getsource(smoke.strict_r5_command) and "OwnedLauncher" in inspect.getsource(smoke.strict_r5_command)
    checks["subset_never_directly_calls_native_run_case"] = "run_outer_case" in inspect.getsource(smoke.r5_subset_smoke) and "run_case(" not in inspect.getsource(smoke.r5_subset_smoke)
    parent = smoke.ROOT / "output/research/ub4_r5/components"; parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="clean_smoke_contract_", dir=parent) as temporary:
        fixture_root = Path(temporary).resolve()
        if not fixture_root.is_relative_to(parent.resolve()) or not fixture_root.name.startswith("clean_smoke_contract_"):
            raise RuntimeError("Generated cleanup target escaped dedicated fixture parent")
        count = 0
        def subset(fault=None, *, setup=True, clear=True):
            nonlocal count
            count += 1; base = fixture_root / ("subset_" + str(count)); base.mkdir()
            protocol, manifest = fixture(base)
            helper = FakeSubsetHelpers(base, fault, power_setup=setup, power_clear=clear)
            with patch.object(smoke, "ROOT", base), patch.object(smoke, "r5_smoke_helpers", return_value=helper), \
                 patch.object(smoke, "r5_smoke_source_hashes", side_effect=lambda: deepcopy(helper.source)):
                state = smoke.r5_subset_smoke(protocol, base / "smoke", manifest, runner=helper.runner, helpers=helper)
            return state, helper, base
        state, helper, base = subset()
        checks["current_branch_fixed_two_complete_native_and_outer_positive"] = state["passed"] is True and state["complete"] is True and len(state["rows"]) == len(state["outer_rows"]) == 2 and all(state["strict_timing_checks"].values())
        checks["truth_then_RGB_are_original_first_candidate_full_tasks"] = [row["spec"]["mode"] for row in state["rows"]] == ["truth_assisted", "rgb_physical"] and all(row["spec"]["implementation"] == "r3" and row["spec"]["single"] is False for row in state["rows"])
        checks["subset_keeps_native_rows_and_separate_outer_file_identity"] = all(smoke.sha(base / "smoke" / row["native_result_relative_path"]) == row["native_result_sha256"] for row in state["outer_rows"])
        checks["reference_is_controlled24_not_missing_original_summary"] = all(row["reference_source"] == "controlled/summary.json" and row["equal"] for row in state["reference_recorded_decision_physics_comparison"]) and not (base / "formal/summary.json").exists()
        checks["scope_does_not_claim_external_newN_or_full24_replay"] = state["full_protocol_replayed"] is False and state["external_independent_reproduction_completed"] is False and state["new_test_seeds_sampled"] is False
        plan = smoke.read(base / "smoke/replay_plan.json")
        checks["smoke_plan_pins_actual_two_controlled_initial_layouts"] = len(plan["initial_layout_inputs"]) == 2 and all(plan["reference_input_sha256"][row["relative_path"]] == row["sha256"] for row in plan["initial_layout_inputs"])
        over, h, _ = subset("wall_overrun")
        checks["native_exit0_pass_but_outer_wall_overrun_stays_failed"] = over["complete"] is True and over["passed"] is False and len(h.calls) == 2 and all(row["passed"] for row in over["rows"]) and over["outer_rows"][0]["strict_wall_passed"] is False
        unknown, h, _ = subset("cleanup_unknown")
        checks["cleanup_unknown_stops_before_second_case"] = len(h.calls) == 1 and unknown["passed"] is False and unknown["complete"] is False
        failure, h, _ = subset("native_fail")
        checks["native_failure_preserved_without_retry_or_dropped_denominator"] = failure["complete"] is True and failure["passed"] is False and len(h.calls) == 2 and failure["rows"][0]["passed"] is False
        drift, h, _ = subset("source_drift")
        checks["source_drift_stops_next_launch_and_is_recorded_not_silent"] = len(h.calls) == 1 and drift["passed"] is False and drift["strict_timing_checks"]["final_reference_and_frozen_source_identity"] is False
        interrupted, h, _ = subset("interrupt")
        checks["interruption_stops_without_launching_another_case"] = len(h.calls) == 1 and interrupted["passed"] is False
        metadata, h, _ = subset("wrapper_metadata")
        checks["wrapper_metadata_error_never_reclassified_as_native_success"] = len(h.calls) == 1 and metadata["passed"] is False
        clear, h, _ = subset(clear=False)
        checks["awake_clear_failure_cannot_pass_even_if_both_tasks_pass"] = clear["complete"] is True and clear["passed"] is False and all(row["passed"] for row in clear["rows"])
        setup, h, _ = subset(setup=False)
        checks["awake_setup_failure_launches_zero_tasks"] = len(h.calls) == 0 and setup["passed"] is False and setup["complete"] is False

        def strict_command_case(monitor, *, power_clear=True, source_change=False):
            nonlocal count
            count += 1; directory = fixture_root / ("command_" + str(count))
            power = Power(clear=power_clear)
            fake = SimpleNamespace(TemporarySystemRequired=lambda: power, OwnedLauncher=lambda factory: SimpleNamespace(factory=factory),
                watch_process=lambda *args, **kwargs: (deepcopy(monitor), None))
            hashes = [{"SYNTHETIC": "a"}, {"SYNTHETIC": "b" if source_change else "a"}]
            with patch.object(smoke, "r5_smoke_helpers", return_value=fake), patch.object(smoke, "r5_smoke_source_hashes", side_effect=hashes):
                try: smoke.command(["SYNTHETIC_NOT_EXECUTED"], directory, "probe", cwd=fixture_root, timeout=1800, strict=True)
                except RuntimeError: pass
            return smoke.read(directory / "probe.command.json")
        normal = {"launcher_pid": 12345, "launcher_returncode": 0, "strict_wall_passed": True,
            "outer_timed_out": False, "elapsed_s": 1., "termination": None, "exception": None}
        checks["R5_command_positive_is_strict_and_power_cleared"] = strict_command_case(normal)["passed"] is True
        changed = deepcopy(normal); changed.update(strict_wall_passed=False, elapsed_s=1800.00001)
        checks["R5_command_native0_over_budget_cannot_pass"] = strict_command_case(changed)["passed"] is False
        changed = deepcopy(normal); changed["termination"] = {"tree_termination_confirmed": False}
        checks["R5_command_unconfirmed_tree_cleanup_cannot_pass"] = strict_command_case(changed)["passed"] is False
        checks["R5_command_awake_clear_failure_cannot_pass"] = strict_command_case(normal, power_clear=False)["passed"] is False
        checks["R5_command_changed_supervision_source_cannot_pass"] = strict_command_case(normal, source_change=True)["passed"] is False
        waited = []
        class LegacyPopen:
            pid = 456
            def __init__(self, *a, **kw): pass
            def wait(self, timeout): waited.append(timeout); return 0
        with patch.object(smoke.subprocess, "Popen", LegacyPopen), patch.object(smoke, "strict_r5_command", side_effect=AssertionError("Must not change legacy branch")):
            legacy, _ = smoke.command(["SYNTHETIC_NOT_EXECUTED"], fixture_root / "legacy", "probe", cwd=fixture_root, timeout=17)
        checks["legacy_R3_R4_default_command_behavior_remains_unchanged"] = waited == [17] and legacy["returncode"] == 0 and "strict_outer_supervision" not in legacy
    checks["mock_does_not_import_robot_main_or_simulator"] = not any(name in sys.modules for name in ("main_ub4_9_r5", "sim"))
    return {"schema_version": 1, "passed": all(checks.values()), "checks": checks,
        "scope": "Pure helper/fixture contracts; no package build, dependency installation, real power request or robot simulation",
        "source_sha256": {"reproduce_published_package.py": smoke.sha(smoke.__file__), "validate_clean_smoke_timing_r5.py": smoke.sha(__file__)},
        "reviewed_helper_sha256": {name: smoke.sha(smoke.ROOT / name) for name in smoke.R5_REVIEWED_HELPERS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); target = args.output.resolve()
    if target.exists() or not target.is_relative_to(smoke.ROOT): raise ValueError("Use a new workspace output")
    result = run(); smoke.save(target, result, new=True)
    print(json.dumps({"passed": result["passed"], "check_count": len(result["checks"]), "failed": [name for name, value in result["checks"].items() if not value]}))
    if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
