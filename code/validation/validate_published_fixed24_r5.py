"""Pure current-source contracts for the published fixed24 warm replay tool."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import replay_published_fixed24_r5 as warm


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding="utf-8")


class Power:
    def __init__(self, setup=True, clear=True):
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


class Fixture:
    def __init__(self, base, fault=None, setup=True, clear=True):
        self.base, self.fault, self.calls = base, fault, []
        self.source, self.env, self.payload_ok = {"SYNTHETIC_SOURCE": "fixed"}, {"prefix": "SYNTHETIC_NEW_ENV"}, True
        self.power = Power(setup, clear)
        self.specs, self.caches, native = [], {}, []
        for index in range(12):
            seed = 100 + index
            cache = base / "cache" / (str(seed) + ".json"); put(cache, {"seed": seed})
            info = {"relative_path": cache.relative_to(base).as_posix(), "sha256": warm.sha(cache)}
            self.caches[str(seed)] = info
            for method in ("r2", "r3"):
                spec = {"label": "SYNTHETIC_" + str(index) + "_" + method, "implementation": method,
                    "mode": "truth_assisted" if index < 8 else "rgb_physical", "seed": seed,
                    "single": False, "hash_seed": 0, "query_delay_ms": 0.}
                self.specs.append(spec)
                native.append(self.native(spec))
        self.protocol_name = "formal/protocol.json"
        put(base / self.protocol_name, {"cases": self.specs, "source_sha256": {}, "timeout_s_per_case": 1800.})
        if fault == "baseline_failure_reproduced":
            native[0].update(passed=False, task_complete=False, summary={"successes": 2})
        put(base / "reference/summary.json", {"frozen_native_aggregate": {"cases": native}})
        put(base / warm.INDEX, {"qualification_protocol": self.protocol_name})
        self.archive = base / "SYNTHETIC_ARCHIVE.bin"; self.archive.write_bytes(b"SYNTHETIC_NOT_A_PACKAGE")
        self.clean_path = base / "SYNTHETIC_CLEAN_AUDIT.json"; put(self.clean_path, {"SYNTHETIC": True})
        self.runner = SimpleNamespace(engine=SimpleNamespace(layout_input=self.layout), verify=lambda path: {"passed": True},
            aggregate=self.aggregate)
    def native(self, spec):
        return {"spec": spec, "passed": True, "task_complete": True, "summary": {"successes": 3},
            "decision_physics_sha256": "SYNTHETIC_DIGEST_" + spec["label"],
            "initial_layout_cache": {"present": True, **self.caches[str(spec["seed"])]}}
    def layout(self, seed):
        info = self.caches[str(seed)]
        return {"present": True, **info}
    def aggregate(self, protocol, rows, identity):
        return {"passed": identity["passed"] and all(row["passed"] for row in rows if row["spec"]["implementation"] == "r3"), "cases": rows}
    def project_path(self, path):
        path = Path(path); path = (self.base / path).resolve() if not path.is_absolute() else path.resolve()
        if path == self.base or not path.is_relative_to(self.base): raise ValueError("Specific fixture path required")
        return path
    def relative(self, path): return self.project_path(path).relative_to(self.base).as_posix()
    def save(self, path, value, exclusive=True):
        path = Path(path)
        if exclusive and path.exists(): raise FileExistsError("Fixture refuses overwrite")
        put(path, value)
    def now(self): return "2026-10-25T02:00:00+00:00"
    def load_runner(self): return self.runner
    def TemporarySystemRequired(self): return self.power
    def verify_payload(self, digest):
        if not self.payload_ok: raise ValueError("SYNTHETIC published payload drift")
        return {"passed": True, "manifest_sha256": digest, "only_manifest_declared_members_checked": True}
    def clean_identity(self, path, digest):
        return {"path": str(self.clean_path), "sha256": warm.sha(self.clean_path),
            "archive": {"path": str(self.archive), "sha256": warm.sha(self.archive)}}
    def reference_context(self, manifest):
        return {"protocol_name": self.protocol_name, "protocol": warm.read(self.base / self.protocol_name),
            "reference_plan": "reference/replay_plan.json", "reference_summary": "reference/summary.json",
            "reference_guard_source_sha256": {"SYNTHETIC_REFERENCE_GUARD": "fixed"}, "layout_cache_by_seed": self.caches}
    def run_outer_case(self, spec, out, plan_path, plan, runner):
        self.calls.append(spec)
        if self.fault == "interrupt" and len(self.calls) == 1: raise KeyboardInterrupt("SYNTHETIC")
        native = self.native(spec)
        outer = {"spec": spec, "native_passed": True, "strict_wall_passed": True, "supervision_passed": True,
            "source_and_guard_unchanged": True, "cleanup_confirmed": True, "cleanup_unconfirmed": False,
            "passed": True, "layout_before": self.layout(spec["seed"]), "outer_supervision": {"elapsed_s": 1., "launcher_returncode": 0}}
        if len(self.calls) == 1:
            if self.fault in {"baseline_task_failure", "baseline_failure_reproduced"}:
                native.update(passed=False, task_complete=False, summary={"successes": 2})
                outer.update(native_passed=False, passed=False)
            elif self.fault == "wall_overrun":
                outer.update(strict_wall_passed=False, passed=False); outer["outer_supervision"]["elapsed_s"] = 1800.00001
            elif self.fault == "cleanup_unknown": outer.update(cleanup_confirmed=False, cleanup_unconfirmed=True, supervision_passed=False, passed=False)
            elif self.fault == "source_drift": self.source["SYNTHETIC_SOURCE"] = "changed"
            elif self.fault == "environment_drift": self.env["prefix"] = "SYNTHETIC_OTHER_ENV"
            elif self.fault == "payload_drift": self.payload_ok = False
            elif self.fault == "metadata_only_plan_drift":
                changed = warm.read(plan_path); changed["harmless_note"] = "changed bytes"; put(plan_path, changed)
            elif self.fault == "input_mismatch": native["initial_layout_cache"]["sha256"] = "WRONG"
            elif self.fault == "physics_digest_only": native["decision_physics_sha256"] += "_DIFFERENT_NUMERIC_RECORD"
        native_path = out / "cases" / (spec["label"] + ".result.json"); put(native_path, native)
        outer.update(native_result_relative_path="cases/" + spec["label"] + ".result.json", native_result_sha256=warm.sha(native_path))
        put(out / "outer" / (spec["label"] + ".outer.result.json"), outer)
        return outer, native


def run_tests():
    checks = {}
    actual_source = warm.source_hashes()
    checks["old_helpers_and_stable058b_reproducer_bytes_unchanged"] = all(actual_source[name] == digest for name, digest in warm.REVIEWED_SOURCE.items())
    private = warm.helpers()
    import controlled_replay_r5 as public
    checks["private_full24_hooks_do_not_mutate_old_public_helper"] = private is not public and private.verify_plan is warm.verify_plan and public.verify_plan is not warm.verify_plan
    parent = warm.ROOT / "output/research/ub4_r5/components"; parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="published24_contract_", dir=parent) as temporary:
        root = Path(temporary).resolve()
        if not root.is_relative_to(parent.resolve()) or not root.name.startswith("published24_contract_"):
            raise RuntimeError("Generated fixture cleanup scope invalid")
        count = 0
        def execute(fault=None, setup=True, clear=True, bad_plan_sha=False):
            nonlocal count
            count += 1; base = root / ("case_" + str(count)); base.mkdir()
            fixture = Fixture(base, fault, setup, clear)
            with ExitStack() as stack:
                stack.enter_context(patch.object(warm, "ROOT", base))
                stack.enter_context(patch.object(warm, "helpers", return_value=fixture))
                stack.enter_context(patch.object(warm, "source_hashes", side_effect=lambda: deepcopy(fixture.source)))
                stack.enter_context(patch.object(warm, "verify_payload", side_effect=fixture.verify_payload))
                stack.enter_context(patch.object(warm, "clean_audit_identity", side_effect=fixture.clean_identity))
                stack.enter_context(patch.object(warm, "environment_identity", side_effect=lambda: deepcopy(fixture.env)))
                stack.enter_context(patch.object(warm, "reference_context", side_effect=fixture.reference_context))
                stack.enter_context(patch.object(warm, "EXPECTED_PROTOCOL_SHA256", warm.sha(base / fixture.protocol_name)))
                plan, digest = warm.prepare(base / "warm", clean_environment_audit=fixture.clean_path,
                    expected_manifest_sha256="SYNTHETIC_MANIFEST", runner=fixture.runner)
                checks.setdefault("prepare_only_metadata_no_robot_or_worker_launched", len(fixture.calls) == 0)
                if bad_plan_sha:
                    try: warm.run(base / "warm/replay_plan.json", "0" * 64, runner=fixture.runner)
                    except ValueError: return None, fixture, base
                    raise AssertionError("Wrong plan SHA accepted")
                with redirect_stdout(io.StringIO()):
                    state = warm.run(base / "warm/replay_plan.json", digest, runner=fixture.runner)
                if fault is None and setup and clear:
                    try: warm.run(base / "warm/replay_plan.json", digest, runner=fixture.runner)
                    except FileExistsError: checks["existing_progress_or_results_never_overwritten"] = True
                    else: checks["existing_progress_or_results_never_overwritten"] = False
                    try: warm.prepare(base / "warm", clean_environment_audit=fixture.clean_path, expected_manifest_sha256="SYNTHETIC_MANIFEST", runner=fixture.runner)
                    except FileExistsError: checks["existing_output_directory_refused_before_prepare"] = True
                    else: checks["existing_output_directory_refused_before_prepare"] = False
            return state, fixture, base
        state, fixture, base = execute()
        checks["full24_current_branch_positive_native_and_outer"] = state["complete"] is True and state["candidate_controlled_qualification_passed"] is True and state["passed"] is True
        checks["same24_original_specs_labels_order_no_resampling"] = fixture.calls == fixture.specs and len(fixture.calls) == 24
        checks["every_native_and_outer_retained_in_fixed_denominators"] = len(state["cases"]) == len(state["native_rows"]) == 24 and state["native_passed_count"] == 24
        checks["extra_warm_binding_annotation_persisted_with_outer_record"] = all(warm.read(base / "warm/outer" / (row["spec"]["label"] + ".outer.result.json")) == row for row in state["cases"])
        audit = warm.read(base / "warm/reproduction_audit.json")
        checks["audit_binds_plan_progress_summary_without_self_hash_recursion"] = all(warm.sha(base / audit[key]["path"]) == audit[key]["sha256"] for key in ("replay_plan", "progress", "summary"))
        checks["warm_scope_no_newN_external_or_requalification_of_original"] = state["new_independent_layout_count"] == 0 and state["new_test_seeds_sampled"] is False and state["external_independent_reproduction_completed"] is False and audit["original_run_not_requalified"] is True
        checks["reference_task_and_recorded_physics_comparison_explicit"] = state["reference_task_outcomes_all_match"] is True and state["recorded_decision_physics_all_match"] is True
        checks["positive_reproduction_acceptance_is_separate_and_audit_consistent"] = state["reproduction_acceptance_passed"] is True and audit["reproduction_acceptance_passed"] is True
        failed, fixture, _ = execute("baseline_task_failure")
        checks["baseline_normal_task_failure_not_false_candidate_failure"] = len(fixture.calls) == 24 and failed["candidate_controlled_qualification_passed"] is True and failed["all24_native_passed"] is False and failed["passed"] is False
        checks["changed_baseline_outcome_not_claimed_exact_reference_table"] = failed["reference_task_outcomes_all_match"] is False
        checks["candidate_success_with_changed_reference_outcome_is_not_reproduction_acceptance"] = failed["candidate_controlled_qualification_passed"] is True and failed["reproduction_acceptance_passed"] is False
        reproduced, _, _ = execute("baseline_failure_reproduced")
        checks["faithfully_reproduced_baseline_task_failure_is_valid_reproduction"] = reproduced["candidate_controlled_qualification_passed"] is True and reproduced["reference_task_outcomes_all_match"] is True and reproduced["all24_native_passed"] is False and reproduced["passed"] is False and reproduced["reproduction_acceptance_passed"] is True
        numeric, _, _ = execute("physics_digest_only")
        checks["physics_digest_difference_is_separate_not_an_unannounced_gate"] = numeric["reference_task_outcomes_all_match"] is True and numeric["recorded_decision_physics_all_match"] is False and numeric["reproduction_acceptance_passed"] is True
        over, fixture, _ = execute("wall_overrun")
        checks["native_success_over1800_remains_strict_failure_without_new_seed"] = len(fixture.calls) == 24 and over["candidate_controlled_qualification_passed"] is False and over["native_passed_count"] == 24
        for fault in ("cleanup_unknown", "source_drift", "environment_drift", "payload_drift", "metadata_only_plan_drift", "input_mismatch"):
            failed, fixture, _ = execute(fault)
            checks[fault + "_stops_before_second_launch"] = len(fixture.calls) == 1 and failed["candidate_controlled_qualification_passed"] is False
        wrong, fixture, bad_base = execute(bad_plan_sha=True)
        checks["caller_expected_planSHA_required_before_any_worker"] = wrong is None and not fixture.calls and not (bad_base / "warm/progress.json").exists()
        failed, fixture, _ = execute("interrupt")
        checks["interruption_clears_awake_and_does_not_launch_later_worker"] = len(fixture.calls) == 1 and failed["candidate_controlled_qualification_passed"] is False and fixture.power.record["clear_succeeded"] is True
        failed, fixture, _ = execute(clear=False)
        checks["awake_clear_failure_never_passes_even_with24_successes"] = len(fixture.calls) == 24 and failed["candidate_controlled_qualification_passed"] is False
        failed, fixture, _ = execute(setup=False)
        checks["awake_setup_failure_launches_zero_workers"] = not fixture.calls and failed["candidate_controlled_qualification_passed"] is False

        payload_base = root / "payload"; payload_base.mkdir()
        names = set(warm.GUARD_FILES) | {"formal/protocol.json", "fixture.py"}
        for name in names:
            path = payload_base / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text("SYNTHETIC " + name, encoding="utf-8")
        entries = {name: {"sha256": warm.sha(payload_base / name), "bytes": (payload_base / name).stat().st_size} for name in names}
        put(payload_base / warm.INDEX, {"release": "U-B4.9-R5", "candidate_engine_alias": "r3",
            "implementation_mapping": {"r2": "main_ub4_9_r4", "r3": "main_ub4_9_r5"}, "files": entries,
            "file_count": len(entries), "qualification_protocol": "formal/protocol.json", "qualification_protocol_sha256": entries["formal/protocol.json"]["sha256"]})
        with patch.object(warm, "ROOT", payload_base), patch.object(warm, "EXPECTED_PROTOCOL_SHA256", entries["formal/protocol.json"]["sha256"]):
            manifest_sha = warm.sha(payload_base / warm.INDEX)
            checks["declared_payload_verification_positive"] = warm.verify_payload(manifest_sha)["passed"] is True
            put(payload_base / "generated/new_result.json", {"not_payload": True})
            put(payload_base / ".venv/Lib/site-packages/generated.py", {"not_payload": True})
            checks["generated_output_or_venv_not_false_payload_drift"] = warm.verify_payload(manifest_sha)["passed"] is True
            (payload_base / "fixture.py").write_text("CHANGED", encoding="utf-8")
            try: warm.verify_payload(manifest_sha)
            except ValueError: checks["any_declared_payload_byte_drift_rejected"] = True
            else: checks["any_declared_payload_byte_drift_rejected"] = False
        for label, change in (("wrong_Python", patch.object(warm.sys, "version", "3.14.8 SYNTHETIC")),
                              ("wrong_architecture", patch.object(warm.platform, "machine", return_value="ARM64"))):
            with change, patch.object(warm, "lock_versions", side_effect=AssertionError("Must reject before dependency/core imports")):
                try: warm.environment_identity()
                except ValueError: checks[label + "_refused_before_any_import_or_worker"] = True
                else: checks[label + "_refused_before_any_import_or_worker"] = False
        pins = {"synthetic" + str(index): "1" for index in range(21)}
        site_root = Path(warm.sys.prefix) / "Lib/site-packages"
        def module(name):
            path = warm.ROOT / (name + ".py") if name in warm.CORE_MODULES else site_root / name / "__init__.py"
            return SimpleNamespace(__file__=str(path))
        with patch.object(warm, "lock_versions", return_value=pins), \
             patch.object(warm.importlib.metadata, "version", side_effect=lambda name: "2" if name == "synthetic0" else "1"), \
             patch.object(warm.importlib.metadata, "distribution", return_value=SimpleNamespace(locate_file=lambda value: site_root)), \
             patch.object(warm.importlib, "import_module", side_effect=module):
            try: warm.environment_identity()
            except ValueError: checks["wrong_actual_dependency_version_refuses_launch"] = True
            else: checks["wrong_actual_dependency_version_refuses_launch"] = False
        with patch.object(warm, "lock_versions", return_value=pins), \
             patch.object(warm.importlib.metadata, "version", return_value="1"), \
             patch.object(warm.importlib.metadata, "distribution", return_value=SimpleNamespace(locate_file=lambda value: site_root)), \
             patch.object(warm.importlib, "import_module", side_effect=module):
            checks["current_runtime_versions_and_actual_origins_positive_mock"] = all(warm.environment_identity()["checks"].values())
        def wrong_origin(name):
            value = module(name)
            if name == "control": value.__file__ = str(root / "OTHER_PROJECT/control.py")
            return value
        with patch.object(warm, "lock_versions", return_value=pins), \
             patch.object(warm.importlib.metadata, "version", return_value="1"), \
             patch.object(warm.importlib.metadata, "distribution", return_value=SimpleNamespace(locate_file=lambda value: site_root)), \
             patch.object(warm.importlib, "import_module", side_effect=wrong_origin):
            try: warm.environment_identity()
            except ValueError: checks["actual_core_import_from_other_project_refuses_launch"] = True
            else: checks["actual_core_import_from_other_project_refuses_launch"] = False

        provenance_parent = root / "outside_provenance"; provenance_source = provenance_parent / "source"
        provenance_source.mkdir(parents=True)
        provenance_fixture = Fixture(provenance_source)
        manifest_path = provenance_source / warm.INDEX
        manifest_sha = warm.sha(manifest_path)
        archive = provenance_parent / "SYNTHETIC_PACKAGE.zip"
        with zipfile.ZipFile(archive, "w") as bundle: bundle.write(manifest_path, warm.INDEX)
        chosen = [next(case for case in provenance_fixture.specs if case["implementation"] == "r3" and case["mode"] == mode) for mode in ("truth_assisted", "rgb_physical")]
        source_audit = provenance_parent / "reproduction_audit.json"
        proto_sha = warm.sha(provenance_source / provenance_fixture.protocol_name)
        audit = {"release": "U-B4.9-R5", "stage": "completed", "passed": True,
            "isolated_source": str(provenance_source), "new_python_executable": warm.sys.executable,
            "archive": str(archive), "archive_sha256": warm.sha(archive),
            "orchestrator_source_sha256": warm.REVIEWED_SOURCE["reproduce_published_package.py"],
            "full_protocol_replayed": False, "external_independent_reproduction_completed": False,
            "selected_cases": chosen, "subset_summary": {"passed": True, "selected_cases": chosen,
                "rows": [{"spec": case} for case in chosen], "reference_protocol_sha256": proto_sha,
                "strict_timing_checks": {"SYNTHETIC": True}}}
        put(source_audit, audit)
        with patch.object(warm, "ROOT", provenance_source), patch.object(warm, "EXPECTED_PROTOCOL_SHA256", proto_sha):
            observed = warm.clean_audit_identity(source_audit, manifest_sha)
            checks["explicit_readonly_clean_audit_and_ZIP_outside_source_root_allowed"] = observed["path"] == str(source_audit) and observed["archive"]["sha256"] == warm.sha(archive)
            audit["selected_cases"] = list(reversed(chosen)); put(source_audit, audit)
            try: warm.clean_audit_identity(source_audit, manifest_sha)
            except ValueError: checks["wrong_prior_two_case_identity_refused"] = True
            else: checks["wrong_prior_two_case_identity_refused"] = False
    with patch.object(warm.sys, "argv", ["warm-replay"]), patch.object(warm.sys, "path", warm.sys.path.copy()), redirect_stderr(io.StringIO()):
        try: warm.main()
        except SystemExit as exc: checks["no_explicit_command_does_not_start_simulation"] = exc.code == 2
        else: checks["no_explicit_command_does_not_start_simulation"] = False
    checks["CLI_reference_mismatch_nonzero_despite_candidate_pass"] = False
    checks["CLI_reproduced_baseline_failure_zero_despite_all24_native_false"] = False
    for accepted in (False, True):
        result = {"complete": True, "candidate_controlled_qualification_passed": True,
            "reproduction_acceptance_passed": accepted, "passed": False}
        with patch.object(warm.sys, "argv", ["warm-replay", "run", "--plan", "SYNTHETIC_PLAN", "--expected-plan-sha256", "0" * 64]), \
             patch.object(warm.sys, "path", warm.sys.path.copy()), patch.object(warm, "run", return_value=result), redirect_stdout(io.StringIO()):
            try: warm.main()
            except SystemExit as exc:
                if not accepted and exc.code == 1: checks["CLI_reference_mismatch_nonzero_despite_candidate_pass"] = True
            else:
                if accepted: checks["CLI_reproduced_baseline_failure_zero_despite_all24_native_false"] = True
    checks["pure_mock_did_not_import_robot_or_simulator"] = not any(name in warm.sys.modules for name in ("main_ub4_9_r5", "sim"))
    return {"schema_version": 1, "passed": all(checks.values()), "checks": checks,
        "scope": "Pure generated fixtures, fake process/power hooks and metadata mocks; no install, robot, actual awake request or new seeds",
        "guard_source_sha256": warm.source_hashes()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); target = args.output.resolve()
    if target.exists() or not target.is_relative_to(warm.ROOT): raise ValueError("Preserve earlier workspace test outputs")
    result = run_tests(); target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
    print(json.dumps({"passed": result["passed"], "check_count": len(result["checks"]), "failed": [name for name, ok in result["checks"].items() if not ok]}))
    if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
