"""Strict warm replay of the published R6 first-two or exact fixed24 cases.

No seed selection, no relaxed gates, no modification of frozen reference data.
Only a recorded clean-package environment may execute this support utility.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib
import importlib.metadata
import os
import math
from pathlib import Path
import platform
import site
import sys
import zipfile
import hashlib

import package_release_r6 as publication

ROOT = Path(__file__).resolve().parent
ROLE = "author_side_r6_fixed_published_replay_not_new_holdout_not_external"
CORE_MODULES = ("main_ub4_9_r6", "task_manipulation_r6", "manipulation_geometry_r6",
    "manipulation_guard_r6", "manipulation_observation_r6", "payload_geometry_state_r6",
    "arm_tracking_r6", "grasp_parking_recovery_r6", "recovery_task_session_r6", "release_pose_r6",
    "rgb_visibility_r6", "rgb_perception_r6", "pick_feedback_recovery_r6",
    "pick_navigation_recovery_r6", "pick_arrival_precision_r6", "probe_motion_r6",
    "nav_phase_lattice_r6", "geometric_astar_memo_r6", "exact_zero_turn_r6",
    "transport_policy_r6", "clearance_penalty_precompute_r6", "postplacement_rgb_epoch_r6",
    "phase_payload_context_r6", "release_center_r6", "strict_parking_precision_r6",
    "departure_readiness_r6", "legacy_body_axis_exit_r6",
    "main_ub4_9_r5", "execution_navigation_ub4_9_r5", "nav_ub4_9_r5",
    "control", "sim")


def runtime_checks(facts, root, venv, lock):
    root, venv = Path(root).resolve(), Path(venv).resolve()
    site_root = venv / "Lib/site-packages"
    return {
        "published_interpreter": facts.get("python") == "3.14.7" and facts.get("implementation") == "CPython"
            and facts.get("platform") == "Windows" and facts.get("machine", "").lower() in ("amd64", "x86_64"),
        "separate_venv": Path(facts["prefix"]).resolve() == venv and facts["prefix"] != facts["base_prefix"],
        "all21_exact_versions": facts.get("versions") == lock,
        "all21_distribution_origins_in_new_venv": set(facts.get("distribution_origins", {})) == set(lock)
            and all(Path(value).resolve() == site_root.resolve() for value in facts.get("distribution_origins", {}).values()),
        "actual_core_origins_from_extracted_source": set(facts.get("core_origins", {})) == set(CORE_MODULES)
            and all(Path(value).resolve() == root / (name + ".py") for name, value in facts.get("core_origins", {}).items()),
        "actual_dependency_origins_in_new_venv": set(facts.get("dependency_origins", {})) == {"mujoco", "numpy", "cv2", "matplotlib"}
            and all(Path(value).resolve().is_relative_to(site_root.resolve()) for value in facts.get("dependency_origins", {}).values()),
        "user_site_and_path_injection_disabled": facts.get("user_site") is False
            and facts.get("PYTHONPATH") is None and facts.get("PYTHONHOME") is None,
    }


def environment_identity():
    lock = publication.exact_lock(ROOT / publication.LOCK)
    facts = {"python": platform.python_version(), "implementation": platform.python_implementation(),
        "platform": platform.system(), "machine": platform.machine(), "executable": sys.executable,
        "prefix": sys.prefix, "base_prefix": sys.base_prefix, "user_site": site.ENABLE_USER_SITE,
        "PYTHONPATH": os.environ.get("PYTHONPATH"), "PYTHONHOME": os.environ.get("PYTHONHOME"),
        "versions": {name: importlib.metadata.version(name) for name in lock},
        "distribution_origins": {name: str(Path(importlib.metadata.distribution(name).locate_file("")).resolve()) for name in lock},
        "core_origins": {name: str(Path(importlib.import_module(name).__file__).resolve()) for name in CORE_MODULES},
        "dependency_origins": {name: str(Path(importlib.import_module(name).__file__).resolve()) for name in ("mujoco", "numpy", "cv2", "matplotlib")}}
    checks = runtime_checks(facts, ROOT, sys.prefix, lock)
    if not all(checks.values()):
        raise ValueError("New package runtime/origin identity failed: " + str(checks))
    return {"facts": facts, "checks": checks, "passed": True,
        "new_environment_creation_not_inferred_from_prefix_alone": True}


def bound_environment_checks(current, prepared, certificate, root):
    facts = current.get("facts") or {}
    return {
        "current_runtime_equals_prepared_runtime": current == prepared and current.get("passed") is True,
        "same_clean_source_root": Path(certificate.get("isolated_source", "")).resolve() == Path(root).resolve(),
        "same_clean_python_executable": bool(facts.get("executable"))
            and Path(facts["executable"]).resolve() == Path(certificate.get("new_python", "")).resolve(),
        "same_clean_venv_prefix": bool(facts.get("prefix"))
            and Path(facts["prefix"]).resolve() == Path(certificate.get("venv", "")).resolve(),
        "actual_clean_install_and_identity_verified": all(certificate.get(key) is True for key in
            ("fresh_venv_created", "environment_verified", "strict_environment_commands_passed")),
    }


def reproduction_gate(expected_specs, reference_outcomes, rows, native_outcomes, candidate_checks,
                      *, power, source_identity):
    reference = {row["label"]: row for row in reference_outcomes}
    comparisons = []
    for row in native_outcomes:
        old = reference.get(row.get("label"), {})
        comparisons.append({"label": row.get("label"), "same_task_complete": row.get("task_complete") is old.get("task_complete"),
            "same_successes": row.get("successes") == old.get("successes"),
            "same_native_qualification": row.get("passed") is old.get("passed"),
            "same_recorded_decision_physics": bool(row.get("decision_physics_sha256"))
                and row.get("decision_physics_sha256") == old.get("decision_physics_sha256")})
    checks = {
        "exact_fixed_spec_order_and_count": [row.get("spec") for row in rows] == expected_specs
            and [row.get("spec") for row in native_outcomes] == expected_specs and bool(expected_specs),
        "all_native_and_reference_outcomes_are_typed": len(reference) >= len(expected_specs) and all(
            row.get("spec") == reference.get(row.get("label"), {}).get("spec")
            and type(row.get("passed")) is bool and type(row.get("task_complete")) is bool
            and type(row.get("successes")) is int and 0 <= row["successes"] <= 3
            and type(reference.get(row.get("label"), {}).get("passed")) is bool
            and type(reference.get(row.get("label"), {}).get("task_complete")) is bool
            and type(reference.get(row.get("label"), {}).get("successes")) is int
            for row in native_outcomes),
        "all_original_candidate_checks": bool(candidate_checks) and all(value is True for value in candidate_checks.values()),
        "all_strict_walls_and_supervision": len(rows) == len(expected_specs) and all(
            row.get("supervision_passed") is True and row.get("strict_wall_passed") is True for row in rows),
        "reference_task_and_qualification_outcomes_match": len(comparisons) == len(expected_specs) and all(
            item["same_task_complete"] and item["same_successes"] and item["same_native_qualification"] for item in comparisons),
        "temporary_awake_request_and_clear": all(power.get(name) is True for name in
            ("request_succeeded", "clear_succeeded", "same_thread_clear")),
        "source_manifest_plan_and_warm_inputs_unchanged": source_identity is True,
    }
    return {"reproduction_acceptance_passed": all(checks.values()), "reproduction_checks": checks,
        "all_native_qualified_observation": len(native_outcomes) == len(expected_specs)
            and all(row.get("passed") is True for row in native_outcomes),
        "recorded_decision_physics_all_match": len(comparisons) == len(expected_specs)
            and all(row["same_recorded_decision_physics"] for row in comparisons),
        "reference_outcome_comparisons": comparisons,
        "bitwise_physics_equality_is_not_an_acceptance_requirement": True}


def clean_command_bindings(audit_path, audit, support_pins, *, smoke=False):
    expected_names = ["base_interpreter", "create_venv", "offline_install", "pip_check", "runtime_identity"]
    if not smoke:
        expected_names += ["prepare_two_fixed_cases", "two_complete_fixed_cases", "independent_two_case_artifact_binding"]
    commands = audit.get("commands")
    if not isinstance(commands, list) or [row.get("name") for row in commands] != expected_names:
        raise ValueError("The actual clean-creation/install/identity/replay command chain is incomplete")
    directory = Path(audit_path).resolve().parent / "logs"
    for row in commands:
        name = row["name"]
        record_path, sources_path = directory / (name + ".command.json"), directory / (name + ".r6_sources.json")
        if (row.get("passed") is not True or publication.sha(record_path) != row.get("command_record_sha256")
                or publication.sha(sources_path) != row.get("r6_sources_record_sha256")):
            raise ValueError("The clean command byte chain changed")
        record, sources = publication.read(record_path), publication.read(sources_path)
        monitor, power = record.get("strict_outer_supervision") or {}, record.get("keep_awake") or {}
        elapsed, budget = monitor.get("elapsed_s"), monitor.get("budget_s")
        if (not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or not math.isfinite(elapsed)
                or not isinstance(budget, (int, float)) or isinstance(budget, bool) or not math.isfinite(budget)
                or not 0 <= elapsed <= budget or monitor.get("strict_wall_passed") is not True
                or monitor.get("launcher_returncode") != 0 or monitor.get("exception") is not None
                or record.get("passed") is not True or record.get("cleanup_confirmed") is not True
                or record.get("supervisor_source_unchanged") is not True
                or not all(power.get(key) is True for key in ("request_succeeded", "clear_succeeded", "same_thread_clear"))
                or sources.get("source_sha256") != support_pins or sources.get("passed") is not True
                or sources.get("legacy_command_sha256") != publication.sha(record_path)
                or publication.sha(directory / (name + ".log")) != record.get("stdout_sha256")
                or publication.sha(directory / (name + ".stderr.log")) != record.get("stderr_sha256")):
            raise ValueError("A recorded clean-environment command failed wall/awake/cleanup/source/log identity")
    return True


def clean_audit_identity(path, manifest_sha256, *, smoke=False):
    path = Path(path).resolve(strict=True)  # Explicit external path is read-only.
    audit = publication.read(path)
    if (audit.get("release") != "U-B4.9-R6" or audit.get("environment_verified") is not True
            or audit.get("manifest_sha256") != manifest_sha256
            or Path(audit.get("isolated_source", "")).resolve() != ROOT
            or Path(audit.get("new_python", "")).resolve() != Path(sys.executable).resolve()
            or Path(audit.get("venv", "")).resolve() != Path(sys.prefix).resolve()
            or audit.get("fresh_venv_created") is not True
            or audit.get("strict_environment_commands_passed") is not True
            or (not smoke and (audit.get("passed") is not True or audit.get("smoke_complete") is not True
                or audit.get("smoke_reproduction_acceptance_passed") is not True))):
        raise ValueError("A matching actual clean-environment audit is required")
    archive = Path(audit.get("archive", "")).resolve(strict=True)
    if publication.sha(archive) != audit.get("archive_sha256"):
        raise ValueError("The clean audit's original publication ZIP changed")
    with zipfile.ZipFile(archive) as handle:
        if hashlib.sha256(handle.read(publication.INDEX)).hexdigest() != manifest_sha256:
            raise ValueError("The audited ZIP does not contain this extracted manifest")
    if publication.sha(ROOT / publication.INDEX) != manifest_sha256:
        raise ValueError("The clean audit is not bound to the current extracted manifest")
    manifest = publication.read(ROOT / publication.INDEX)
    clean_command_bindings(path, audit, manifest["publication_support_sha256"], smoke=smoke)
    if not smoke:
        recorded = audit.get("smoke_summary") or {}
        summary_path = Path(recorded.get("path", "")).resolve(strict=True)
        if not summary_path.is_relative_to(ROOT) or publication.sha(summary_path) != recorded.get("sha256"):
            raise ValueError("The prerequisite two-case replay evidence changed")
        summary = publication.read(summary_path)
        if summary.get("scope") != "smoke" or summary.get("reproduction_acceptance_passed") is not True:
            raise ValueError("A completed two-case replay is required before full24 warm reproduction")
        rebound = verify_completed_replay(summary_path.parent / "replay_plan.json", summary["plan_sha256"])
        if rebound.get("reproduction_acceptance_passed") is not True:
            raise ValueError("Prerequisite clean two-case native artifacts did not rebind")
    return {"path": str(path), "sha256": publication.sha(path), "archive": audit.get("archive"),
            "archive_sha256": audit.get("archive_sha256"), "source": str(ROOT), "venv": sys.prefix}


def verify_replay_plan(path, expected_plan_sha256, validator=None):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(ROOT) or publication.sha(path) != expected_plan_sha256:
        raise ValueError("Replay plan byte identity/root differs")
    plan = publication.read(path)
    if plan.get("scope") not in ("smoke", "fixed24"):
        raise ValueError("Unknown fixed replay scope")
    manifest = publication.verify_directory(ROOT, plan["manifest_sha256"])
    protocol = publication.read(publication.inside(ROOT, manifest["qualification_protocol"]))
    expected_specs = publication.fixed_cases(protocol, full=plan["scope"] == "fixed24")
    if (plan.get("role") != ROLE or plan.get("cases") != expected_specs
            or plan.get("output_root") != path.parent.relative_to(ROOT).as_posix()
            or plan.get("reference_protocol_sha256") != manifest["qualification_protocol_sha256"]
            or plan.get("support_source_sha256") != manifest["publication_support_sha256"]
            or plan.get("wall_budget_s_per_case") != 1800.):
        raise ValueError("Replay plan differs from the fixed published invocation")
    for row in manifest["recorded_formal_bindings"]["layout_cache_by_seed"].values():
        if publication.sha(publication.inside(ROOT, row["path"])) != row["sha256"]:
            raise ValueError("Warm layout input changed; regeneration is forbidden")
    evidence = plan["clean_environment_audit"]
    if publication.sha(Path(evidence["path"])) != evidence["sha256"]:
        raise ValueError("Clean-environment audit changed after replay preparation")
    if publication.sha(Path(evidence["archive"])) != evidence["archive_sha256"]:
        raise ValueError("The read-only publication ZIP changed after replay preparation")
    certificate = publication.read(Path(evidence["path"]))
    if not all(bound_environment_checks(environment_identity(), plan["environment_identity"], certificate, ROOT).values()):
        raise ValueError("This process is not the prepared and audited clean environment")
    if validator is not None:
        if validator.verify_plan(publication.inside(ROOT, plan["native_plan"])).get("passed") is not True:
            raise ValueError("The original R6 strict native plan did not verify")
    return manifest, plan


def prepare(output_root, manifest_sha256, clean_audit, *, scope="smoke"):
    if scope not in ("smoke", "fixed24"):
        raise ValueError("Unknown replay scope")
    manifest = publication.verify_directory(ROOT, manifest_sha256)
    if manifest.get("offline_wheels_included") is not True:
        raise ValueError("This reproduction package must contain the offline wheelhouse")
    environment = environment_identity()
    evidence = clean_audit_identity(clean_audit, manifest_sha256, smoke=scope == "smoke")
    reference_name = manifest["qualification_protocol"]
    validator = publication.validator_module()
    reference = publication.recorded_run_bindings(ROOT, reference_name, validator)
    if reference != manifest["recorded_formal_bindings"]:
        raise ValueError("Published reference evidence did not independently rebind")
    specs = publication.fixed_cases(publication.read(publication.inside(ROOT, reference_name)), full=scope == "fixed24")
    out = Path(output_root).resolve()
    if out == ROOT or not out.is_relative_to(ROOT) or out.exists():
        raise ValueError("A fresh replay directory inside this extracted source is required")
    # The unmodified core records these as observed repeat experiments. The
    # original formal protocol and its dataset identity remain read-only.
    native = validator._write_protocol(out / "native", specs, "observed_development_regression_not_new_test")
    plan = {"schema_version": 1, "role": ROLE, "scope": scope, "created_at": publication.now(),
        "output_root": out.relative_to(ROOT).as_posix(), "manifest_sha256": manifest_sha256,
        "reference_protocol_sha256": manifest["qualification_protocol_sha256"],
        "support_source_sha256": manifest["publication_support_sha256"], "cases": specs,
        "native_plan": native["plan"], "native_plan_sha256": native["plan_sha256"],
        "clean_environment_audit": evidence, "environment_identity": environment,
        "wall_budget_s_per_case": 1800., "new_independent_layout_count": 0,
        "external_reproduction_completed": False, "new_test_seeds_sampled": False,
        "bitwise_physics_equality_required": False}
    path = out / "replay_plan.json"
    publication.save(path, plan)
    return {"prepared": True, "executed": False, "plan": str(path), "plan_sha256": publication.sha(path)}


def run(path, expected_plan_sha256):
    validator = publication.validator_module()
    manifest, plan = verify_replay_plan(path, expected_plan_sha256, validator)
    environment_identity()
    out = Path(path).resolve().parent
    if (out / "progress.json").exists() or (out / "summary.json").exists():
        raise FileExistsError("Never resume or overwrite an opened replay")
    native_plan_path = publication.inside(ROOT, plan["native_plan"])
    native_plan = publication.read(native_plan_path)
    native_out = native_plan_path.parent
    validator.configure_private_helpers(native_plan["role"])
    helper = validator.helpers
    progress = {"role": ROLE, "plan_sha256": expected_plan_sha256, "rows": [], "complete": False}
    validator.save(native_out / "progress.json", {**progress, "role": native_plan["role"], "plan_sha256": plan["native_plan_sha256"]})
    publication.save(out / "progress.json", progress)
    native_outcomes, identity_ok, keep = [], True, helper.TemporarySystemRequired()
    error = None
    try:
        with keep:
            for spec in plan["cases"]:
                verify_replay_plan(path, expected_plan_sha256, validator)
                if publication.sha(native_plan_path) != plan["native_plan_sha256"]:
                    raise ValueError("Native plan bytes changed")
                expected_layout = manifest["recorded_formal_bindings"]["layout_cache_by_seed"][str(spec["seed"])]
                current = validator.engine.layout_input(spec["seed"])
                if current.get("present") is not True or current.get("sha256") != expected_layout["sha256"]:
                    raise ValueError("Warm input unavailable; no regeneration or launch")
                outer, native = helper.run_outer_case(spec, native_out, native_plan_path, native_plan, validator.native_runner())
                outer["R6_plan_byte_identity_before_and_after"] = publication.sha(native_plan_path) == plan["native_plan_sha256"]
                outer["native_summary"] = (native or {}).get("summary")
                outer["native_task_complete"] = (native or {}).get("task_complete")
                layout_ok = (outer.get("layout_before") or {}).get("sha256") == ((native or {}).get("initial_layout_cache") or {}).get("sha256") == expected_layout["sha256"]
                progress["rows"].append(outer)
                validator.save(native_out / "progress.json", {**progress, "role": native_plan["role"], "plan_sha256": plan["native_plan_sha256"]}, exclusive=False)
                validator.save(out / "progress.json", progress, exclusive=False)
                if native:
                    native_outcomes.append({"label": spec["label"], "spec": spec, "passed": native.get("passed"),
                        "task_complete": native.get("task_complete"), "successes": (native.get("summary") or {}).get("successes"),
                        "decision_physics_sha256": native.get("decision_physics_sha256")})
                if (not layout_ok or outer.get("supervision_passed") is not True or outer.get("strict_wall_passed") is not True
                        or outer["R6_plan_byte_identity_before_and_after"] is not True):
                    identity_ok = False
                    break
    except BaseException as exc:
        identity_ok, error = False, {"type": type(exc).__name__, "message": str(exc)}
    try:
        verify_replay_plan(path, expected_plan_sha256, validator)
    except Exception as exc:
        identity_ok, error = False, error or {"type": type(exc).__name__, "message": str(exc)}
    progress.update(complete=len(progress["rows"]) == len(plan["cases"]), keep_awake=deepcopy(keep.record), exception=error)
    validator.save(out / "progress.json", progress, exclusive=False)
    native_progress = {**progress, "role": native_plan["role"], "plan_sha256": plan["native_plan_sha256"]}
    validator.save(native_out / "progress.json", native_progress, exclusive=False)
    native_protocol = publication.read(publication.inside(ROOT, native_plan["reference_protocol"]))
    aggregate = validator.aggregate(native_protocol, progress["rows"], {"passed": identity_ok}, keep.record)
    aggregate.update(plan_sha256=plan["native_plan_sha256"], keep_awake=deepcopy(keep.record))
    validator.save(native_out / "summary.json", aggregate)
    gate = reproduction_gate(plan["cases"], manifest["recorded_formal_bindings"]["outcomes"],
        progress["rows"], native_outcomes, aggregate["checks"], power=keep.record, source_identity=identity_ok)
    result = {"schema_version": 1, "role": ROLE, "scope": plan["scope"], "complete": progress["complete"],
        "plan_sha256": expected_plan_sha256, "native_plan_sha256": plan["native_plan_sha256"],
        "manifest_sha256": plan["manifest_sha256"], "reference_protocol_sha256": plan["reference_protocol_sha256"],
        "clean_environment_audit": plan["clean_environment_audit"], "environment_identity": plan["environment_identity"],
        "source_root": str(ROOT), "native_outcomes": native_outcomes, "original_candidate_checks": aggregate["checks"],
        "new_independent_layout_count": 0, "new_test_seeds_sampled": False,
        "external_reproduction_completed": False, "full24_warm_replayed": plan["scope"] == "fixed24" and progress["complete"],
        "keep_awake": deepcopy(keep.record), "exception": error, **gate}
    result["passed"] = result["reproduction_acceptance_passed"]
    publication.save(out / "summary.json", result)
    return result


def verify_completed_replay(path, expected_plan_sha256):
    validator = publication.validator_module()
    manifest, plan = verify_replay_plan(path, expected_plan_sha256, validator)
    out = Path(path).resolve().parent
    summary = publication.read(out / "summary.json")
    progress = publication.read(out / "progress.json")
    native_plan = publication.read(publication.inside(ROOT, plan["native_plan"]))
    native_binding = publication.recorded_run_bindings(ROOT, native_plan["reference_protocol"], validator, formal=False, historical=False,
        expected_runtime={"source_root": str(ROOT), "python_executable": plan["environment_identity"]["facts"]["executable"],
                          "venv_prefix": plan["environment_identity"]["facts"]["prefix"]})
    native_summary = publication.read(publication.inside(ROOT, plan["native_plan"]).parent / "summary.json")
    recomputed = reproduction_gate(plan["cases"], manifest["recorded_formal_bindings"]["outcomes"], progress["rows"],
        native_binding["outcomes"], native_summary["checks"], power=progress["keep_awake"], source_identity=True)
    if (summary.get("plan_sha256") != expected_plan_sha256 or progress.get("plan_sha256") != expected_plan_sha256
            or summary.get("native_plan_sha256") != plan["native_plan_sha256"]
            or native_binding["plan_sha256"] != plan["native_plan_sha256"]
            or summary.get("native_outcomes") != native_binding["outcomes"]
            or summary.get("original_candidate_checks") != native_summary["checks"]
            or summary.get("complete") is not True or progress.get("complete") is not True
            or any(summary.get(key) != value for key, value in recomputed.items())
            or summary.get("passed") is not recomputed["reproduction_acceptance_passed"]
            or recomputed["reproduction_acceptance_passed"] is not True):
        raise ValueError("Completed replay did not independently bind/recompute from native artifacts")
    return {"passed": True, "reproduction_acceptance_passed": True, "scope": plan["scope"],
        "plan_sha256": expected_plan_sha256, "summary_sha256": publication.sha(out / "summary.json"),
        "native_binding": native_binding, "external_independent_reproduction_completed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inventory = sub.add_parser("environment")
    inventory.add_argument("--output", type=Path, required=True)
    prepared = sub.add_parser("prepare")
    prepared.add_argument("--output-root", type=Path, required=True)
    prepared.add_argument("--expected-manifest-sha256", required=True)
    prepared.add_argument("--clean-audit", type=Path, required=True)
    prepared.add_argument("--scope", choices=("smoke", "fixed24"), default="smoke")
    execute = sub.add_parser("run")
    execute.add_argument("--plan", type=Path, required=True)
    execute.add_argument("--expected-plan-sha256", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--plan", type=Path, required=True)
    verify.add_argument("--expected-plan-sha256", required=True)
    args = parser.parse_args()
    if args.command == "environment":
        result = environment_identity()
        publication.save(args.output, result)
    elif args.command == "prepare":
        result = prepare(args.output_root, args.expected_manifest_sha256, args.clean_audit, scope=args.scope)
    elif args.command == "run":
        result = run(args.plan, args.expected_plan_sha256)
    else:
        result = verify_completed_replay(args.plan, args.expected_plan_sha256)
    print(__import__("json").dumps({key: value for key, value in result.items() if key not in ("native_outcomes",)}, ensure_ascii=True))
    if result.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
