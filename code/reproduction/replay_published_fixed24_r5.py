"""Explicit full fixed24 warm replay of an already validated R5 source package.

prepare performs no robot trial. run repeats exactly the registered R4/R5
specifications in their original order, using all twelve packaged warm layout
inputs. It does not resample, change a safety gate, repair the original partial
batch, or add independent layouts. Runtime output is deliberately outside the
immutable published payload membership, even when it lives under source/.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import site
import sys
import zipfile


ROOT = Path(__file__).resolve().parent
ROLE = "author_side_published_fixed24_warm_replay_not_new_dataset_not_external"
INDEX = "PACKAGE_MANIFEST.json"
EXPECTED_PROTOCOL_SHA256 = "3937449561f62a46c6fd6e50011e3fc83b1b86713006bd6bbf05046447a4a17d"
REVIEWED_SOURCE = {
    "controlled_replay_r5.py": "48f8904f9123250c51428008573a248ad8cec86a66dd2208d4810374eef3c3c3",
    "validate_controlled_replay_r5.py": "90a2594e75f6c999ce91e4b02f64aa12edc58d61239764bf3b5d5937162f0817",
    "reproduce_published_package.py": "058b64b645a912c8e4da0d0b1a3ba783ff6dfa2eb5bf078547893686184ffa1e",
}
GUARD_FILES = tuple(REVIEWED_SOURCE) + ("replay_published_fixed24_r5.py", "validate_published_fixed24_r5.py")
CORE_MODULES = ("main_ub4_9_r5", "nav_ub4_9_r5", "execution_navigation_ub4_9_r5",
    "main_ub4_9_r4", "observation_ub4_9_r4", "recovery_ub4_9_r4", "main_ub4_9_r3",
    "task_search_ub4_9_r3", "observation_ub4_9_r3", "nav_ub4_9_r2", "control", "sim")
_HELPERS = None
_RUN_EXPECTED_PLAN_SHA256 = None


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON: " + value)))


def safe_name(name):
    if (not isinstance(name, str) or not name or "\x00" in name or "\\" in name or ":" in name
            or PurePosixPath(name).is_absolute() or PureWindowsPath(name).drive
            or any(part in {"", ".", ".."} for part in name.split("/"))):
        raise ValueError("Unsafe package-relative name")
    return name


def package_path(name):
    path = ROOT / safe_name(name)
    if path.resolve() != path.absolute() or not path.resolve().is_relative_to(ROOT):
        raise ValueError("Published payload cannot escape or use symlink aliases")
    return path


def source_hashes():
    values = {name: sha(package_path(name)) for name in GUARD_FILES}
    if any(values[name] != expected for name, expected in REVIEWED_SOURCE.items()):
        raise ValueError("Reviewed helper/reproducer bytes changed")
    return values


def helpers():
    global _HELPERS
    if _HELPERS is None:
        source_hashes()
        spec = importlib.util.spec_from_file_location("_published_fixed24_private_process_helpers", ROOT / "controlled_replay_r5.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module; spec.loader.exec_module(module)
        module.__file__ = str(Path(__file__).resolve())
        module.ROLE, module.source_hashes, module.verify_plan = ROLE, source_hashes, verify_plan
        _HELPERS = module
    return _HELPERS


def verify_payload(manifest_sha256):
    if sha(ROOT / INDEX) != manifest_sha256:
        raise ValueError("Published manifest bytes changed")
    manifest = read(ROOT / INDEX)
    if (manifest.get("release") != "U-B4.9-R5" or manifest.get("candidate_engine_alias") != "r3"
            or manifest.get("implementation_mapping") != {"r2": "main_ub4_9_r4", "r3": "main_ub4_9_r5"}
            or manifest.get("file_count") != len(manifest.get("files", {}))):
        raise ValueError("This replay needs the exact R5 publication manifest")
    files = manifest["files"]
    if not files or not set(GUARD_FILES).issubset(files):
        raise ValueError("Published replay source/test closure is missing")
    for name, info in files.items():
        path = package_path(name)
        if not path.is_file() or path.stat().st_size != info.get("bytes") or sha(path) != info.get("sha256"):
            raise ValueError("Published payload drift: " + name)
    if manifest.get("qualification_protocol_sha256") != EXPECTED_PROTOCOL_SHA256 or sha(
            package_path(manifest["qualification_protocol"])) != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("The original fixed24 protocol cannot be replaced")
    return {"passed": True, "manifest_sha256": manifest_sha256, "published_file_count": len(files),
        "payload_graph_sha256": helpers().object_sha({name: info["sha256"] for name, info in files.items()}),
        "only_manifest_declared_members_checked": True, "new_outputs_or_venv_files_are_not_payload_drift": True}


def lock_versions():
    pins = {}
    for line in (ROOT / "requirements-reproduction-v3.txt").read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"): continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)", line)
        if not match: raise ValueError("Only exact dependency versions are allowed")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in pins: raise ValueError("Duplicate locked dependency")
        pins[name] = match[2]
    if len(pins) != 21: raise ValueError("The complete21 dependency lock is required")
    return pins


def environment_identity():
    if (os.name != "nt" or platform.python_implementation() != "CPython" or sys.version.split()[0] != "3.14.7"
            or platform.machine().lower() not in {"amd64", "x86_64"} or sys.maxsize <= 2 ** 32):
        raise ValueError("The published runtime is CPython3.14.7 Windows AMD64")
    pins = lock_versions()
    versions = {name: importlib.metadata.version(name) for name in pins}
    origins = {name: str(Path(importlib.metadata.distribution(name).locate_file("")).resolve()) for name in pins}
    prefix = Path(sys.prefix).resolve()
    site_root = prefix / ("Lib/site-packages" if os.name == "nt" else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")
    core_origins = {name: str(Path(importlib.import_module(name).__file__).resolve()) for name in CORE_MODULES}
    dependency_origins = {name: str(Path(importlib.import_module(name).__file__).resolve())
        for name in ("mujoco", "numpy", "cv2", "matplotlib")}
    checks = {"separate_venv": sys.prefix != sys.base_prefix,
        "all21_exact_versions": versions == pins,
        "all21_origins_inside_current_venv": all(Path(origin) == site_root.resolve() for origin in origins.values()),
        "all_actual_core_imports_from_current_package": all(Path(origin) == ROOT / (name + ".py") for name, origin in core_origins.items()),
        "all_actual_dependency_imports_from_current_venv": all(Path(origin).is_relative_to(site_root.resolve()) for origin in dependency_origins.values()),
        "user_site_disabled": site.ENABLE_USER_SITE is False,
        "PYTHONPATH_and_HOME_absent": os.environ.get("PYTHONPATH") is None and os.environ.get("PYTHONHOME") is None}
    if not all(checks.values()): raise ValueError("Current environment differs from the clean package requirements")
    return {"python_executable": sys.executable, "prefix": sys.prefix, "base_prefix": sys.base_prefix,
        "python_version": sys.version.split()[0], "versions": versions, "distribution_origins": origins,
        "python_implementation": platform.python_implementation(), "machine": platform.machine(),
        "actual_core_module_origins": core_origins, "actual_dependency_module_origins": dependency_origins,
        "checks": checks, "new_environment_creation_is_not_inferred_from_prefix_alone": True}


def clean_audit_identity(audit_path, manifest_sha256):
    # This explicitly supplied read-only provenance may be a sibling of source/.
    audit_path = Path(audit_path).resolve(strict=True)
    audit = read(audit_path)
    archive = Path(audit["archive"]).resolve(strict=True)
    if (audit.get("release") != "U-B4.9-R5" or audit.get("stage") != "completed" or audit.get("passed") is not True
            or Path(audit.get("isolated_source", "")).resolve() != ROOT
            or Path(audit.get("new_python_executable", "")).resolve() != Path(sys.executable).resolve()
            or audit.get("orchestrator_source_sha256") != REVIEWED_SOURCE["reproduce_published_package.py"]
            or audit.get("full_protocol_replayed") is not False or audit.get("external_independent_reproduction_completed") is not False
            or sha(archive) != audit.get("archive_sha256")):
        raise ValueError("Full replay must use the actually verified two-case clean environment and archive")
    with zipfile.ZipFile(archive) as bundle:
        published_manifest = hashlib.sha256(bundle.read(INDEX)).hexdigest()
    if published_manifest != manifest_sha256:
        raise ValueError("Extracted manifest differs from its previously verified archive")
    subset = audit.get("subset_summary") or {}
    manifest = read(ROOT / INDEX)
    protocol = read(package_path(manifest["qualification_protocol"]))
    chosen = [next(case for case in protocol["cases"] if case.get("implementation") == "r3"
        and case.get("mode") == mode and case.get("single") is False) for mode in ("truth_assisted", "rgb_physical")]
    if (subset.get("passed") is not True or len(subset.get("rows", [])) != 2
            or audit.get("selected_cases") != chosen or subset.get("selected_cases") != chosen
            or [row.get("spec") for row in subset["rows"]] != chosen
            or subset.get("reference_protocol_sha256") != EXPECTED_PROTOCOL_SHA256
            or not subset.get("strict_timing_checks") or not all(subset["strict_timing_checks"].values())):
        raise ValueError("The prior two-case acceptance must include strict timing/power/source evidence")
    return {"path": str(audit_path), "sha256": sha(audit_path), "source_root": str(ROOT),
        "new_python_executable": sys.executable, "venv_prefix": sys.prefix,
        "archive": {"path": str(archive), "sha256": audit["archive_sha256"]},
        "author_side_only": True, "external_independent_reproduction_completed": False}


def reference_context(manifest):
    publisher = importlib.import_module("package_release_r5")
    plan_name = safe_name(manifest["controlled_fixed24_replay"]["plan"])
    names = set(manifest["files"]) | {INDEX}
    binding = publisher.controlled_validation_v2_bindings(plan_name,
        lambda name: read(package_path(name)), lambda name: sha(package_path(name)),
        lambda name: package_path(name).is_file(), all_names=names)
    plan, summary = read(package_path(plan_name)), read(package_path(str(PurePosixPath(plan_name).parent / "summary.json")))
    rows = (summary.get("frozen_native_aggregate") or {}).get("cases", [])
    protocol_name = safe_name(manifest["qualification_protocol"])
    protocol = read(package_path(protocol_name))
    if len(rows) != 24 or [row.get("spec") for row in rows] != protocol["cases"]:
        raise ValueError("The published full24 controlled reference must be complete")
    caches = {}
    for row in rows:
        layout = row.get("initial_layout_cache") or {}
        name, expected = layout.get("relative_path"), layout.get("sha256")
        if not name or not expected or sha(package_path(name)) != expected:
            raise ValueError("Every fixed initial layout must already exist with its controlled reference SHA")
        old = caches.setdefault(str(row["spec"]["seed"]), {"relative_path": name, "sha256": expected})
        if old != {"relative_path": name, "sha256": expected}: raise ValueError("Paired reference initial layouts differ")
    if len(caches) != 12: raise ValueError("Warm replay must bind exactly12 original layouts")
    return {"protocol_name": protocol_name, "protocol": protocol, "reference_plan": plan_name,
        "reference_summary": str(PurePosixPath(plan_name).parent / "summary.json"), "native_rows": rows,
        "layout_cache_by_seed": caches, "reference_guard_source_sha256": plan["guard_source_sha256"],
        "binding": binding}


def verify_plan(plan_path, runner):
    h = helpers(); plan_path = h.project_path(plan_path); plan = read(plan_path)
    progress_path = plan_path.parent / "progress.json"
    expected = _RUN_EXPECTED_PLAN_SHA256
    if expected is None and progress_path.is_file(): expected = read(progress_path).get("replay_plan_sha256")
    checks = {"exact_original_plan_bytes_each_launch": bool(expected) and sha(plan_path) == expected,
        "progress_plan_seal_preserved": not progress_path.is_file() or read(progress_path).get("replay_plan_sha256") == expected,
        "fixed_role_scope_and_budget": plan.get("role") == ROLE and plan.get("expected_case_count") == 24
            and plan.get("wall_budget_s_per_case") == 1800. and plan.get("native_timeout_s_per_case") == 1800.
            and plan.get("full_warm_replay") is True and plan.get("new_independent_layout_count") == 0,
        "guard_source_identity": plan.get("guard_source_sha256") == source_hashes(),
        "manifest_and_all_declared_payload_bytes": verify_payload(plan["package_manifest_sha256"])["passed"],
        "clean_environment_provenance_bytes": sha(Path(plan["clean_environment_audit"]["path"])) == plan["clean_environment_audit"]["sha256"],
        "published_archive_retained_bytes": sha(Path(plan["clean_environment_audit"]["archive"]["path"]))
            == plan["clean_environment_audit"]["archive"]["sha256"],
        "current_runtime_essential_identity": environment_identity() == plan["environment_identity"],
        "frozen_R1_to_R5_dependency_identity": runner.verify(h.project_path(plan["reference_protocol"])).get("passed") is True}
    protocol = read(h.project_path(plan["reference_protocol"]))
    checks["same_registered24_specs_in_original_order"] = plan.get("cases") == protocol.get("cases") and len(plan.get("cases", [])) == 24
    checks["original_fixed_protocol_SHA"] = sha(h.project_path(plan["reference_protocol"])) == plan.get("reference_protocol_sha256") == EXPECTED_PROTOCOL_SHA256
    caches = plan.get("layout_cache_by_seed", {})
    checks["all12_warm_inputs_preserved_without_regeneration"] = len(caches) == 12 and all(
        sha(package_path(info["relative_path"])) == info["sha256"] for info in caches.values())
    return {"passed": all(checks.values()), "checks": checks}


def prepare(output_root, *, clean_environment_audit, expected_manifest_sha256, runner=None):
    h = helpers(); out = h.project_path(output_root)
    if out.exists(): raise FileExistsError("Choose a wholly new replay directory; never overwrite or resume")
    payload = verify_payload(expected_manifest_sha256)
    manifest = read(ROOT / INDEX)
    clean = clean_audit_identity(clean_environment_audit, expected_manifest_sha256)
    environment = environment_identity()
    reference = reference_context(manifest)
    if (len(reference["protocol"].get("cases", [])) != 24 or len(reference.get("layout_cache_by_seed", {})) != 12
            or set(reference["layout_cache_by_seed"]) != {str(case["seed"]) for case in reference["protocol"]["cases"]}):
        raise ValueError("Full warm replay needs the exact24 slots and12 already-bound layouts")
    runner = runner or h.load_runner()
    if not runner.verify(package_path(reference["protocol_name"]))["passed"]:
        raise ValueError("Frozen source verification failed before preparing the replay")
    plan = {"schema_version": 1, "role": ROLE, "prepared_at": h.now(), "expected_case_count": 24,
        "cases": deepcopy(reference["protocol"]["cases"]), "reference_protocol": reference["protocol_name"],
        "reference_protocol_sha256": EXPECTED_PROTOCOL_SHA256, "original_source_sha256": reference["protocol"]["source_sha256"],
        "package_manifest_sha256": expected_manifest_sha256, "payload_identity_at_prepare": payload,
        "reference_controlled_plan": reference["reference_plan"], "reference_controlled_summary": reference["reference_summary"],
        "reference_controlled_summary_sha256": sha(package_path(reference["reference_summary"])),
        "reference_guard_source_sha256": reference["reference_guard_source_sha256"], "guard_source_sha256": source_hashes(),
        "layout_cache_by_seed": reference["layout_cache_by_seed"], "clean_environment_audit": clean,
        "environment_identity": environment, "source_root": str(ROOT), "wall_budget_s_per_case": 1800.,
        "native_timeout_s_per_case": reference["protocol"]["timeout_s_per_case"],
        "full_warm_replay": True, "new_independent_layout_count": 0, "new_test_seeds_sampled": False,
        "external_independent_reproduction_completed": False,
        "qualification_definition": "All fixed24 supervision and outer wall gates, unchanged published payload/inputs, acknowledged temporary wake+clear, original frozen candidate aggregate; baseline ordinary task failure is not a supervision failure",
        "reproduction_acceptance_definition": "Candidate controlled qualification AND all24 reference task_complete, target-success count and native qualification outcomes match; exact recorded physics hashes are reported separately, not required",
        "interpretation_limits": ["Same24 specifications and same12 layouts, not new independent samples or a fresh holdout",
            "All12 inputs are warm: no same-cold-start speed comparison to mixed-cache validation",
            "Original11 records, interrupted unknown result and wall failure remain untouched and unqualified",
            "Wrapper startup and validation overhead are included in1800-second outer elapsed",
            "Only manifest-declared payload members are immutable; generated replay output/venv files are not payload drift"]}
    if plan["native_timeout_s_per_case"] != 1800.: raise ValueError("Do not change the original budget")
    out.mkdir(parents=True, exist_ok=False)
    h.save(out / "replay_plan.json", plan)
    return plan, sha(out / "replay_plan.json")


def summary_counts(rows, native_rows):
    candidates = [row for row in rows if row.get("spec", {}).get("implementation") == "r3"]
    return {"expected_case_count": 24, "completed_case_count": len(rows), "native_result_count": len(native_rows),
        "native_passed_count": sum(row.get("passed") is True for row in native_rows),
        "strict_wall_passed_count": sum(row.get("strict_wall_passed") is True for row in rows),
        "supervision_passed_count": sum(row.get("supervision_passed") is True for row in rows),
        "warm_input_passed_count": sum(row.get("full_warm_input_binding_passed") is True for row in rows),
        "strict_case_passed_count": sum(row.get("passed") is True for row in rows),
        "R5_strict_wall_expected_case_count": 12,
        "R5_strict_wall_passed_count": sum(row.get("strict_wall_passed") is True for row in candidates)}


def qualification_checks(plan, rows, aggregate, awake, identity_ok):
    candidate = [row for row in rows if row.get("spec", {}).get("implementation") == "r3"]
    return {"all_original24_completed_in_exact_order": len(rows) == 24 and [row.get("spec") for row in rows] == plan["cases"],
        "all24_strict_outer_wall_passed": len(rows) == 24 and all(row.get("strict_wall_passed") is True for row in rows),
        "all24_source_process_and_cleanup_passed": len(rows) == 24 and all(row.get("supervision_passed") is True for row in rows),
        "all24_warm_reference_inputs_passed": len(rows) == 24 and all(row.get("full_warm_input_binding_passed") is True for row in rows),
        "all12_candidate_outer_wall_passed": len(candidate) == 12 and all(row.get("strict_wall_passed") is True for row in candidate),
        "frozen_original_candidate_aggregate_passed": bool(aggregate and aggregate.get("passed") is True),
        "temporary_awake_request_and_same_thread_clear": awake.get("request_succeeded") is True and awake.get("clear_succeeded") is True and awake.get("same_thread_clear") is True,
        "published_payload_sources_manifest_runtime_and_inputs_unchanged": identity_ok is True}


def run(plan_path, expected_plan_sha256, *, runner=None):
    global _RUN_EXPECTED_PLAN_SHA256
    h = helpers(); plan_path = h.project_path(plan_path); out = plan_path.parent; plan = read(plan_path)
    if (out / "progress.json").exists() or (out / "summary.json").exists() or (out / "reproduction_audit.json").exists():
        raise FileExistsError("No automatic overwrite/resume; preserve every prior execution")
    _RUN_EXPECTED_PLAN_SHA256 = expected_plan_sha256
    runner = runner or h.load_runner()
    if not verify_plan(plan_path, runner)["passed"]: raise ValueError("Prepared replay source/manifest/plan identity failed")
    progress = {"schema_version": 1, "role": ROLE, "replay_plan_sha256": expected_plan_sha256,
        "reference_protocol_sha256": plan["reference_protocol_sha256"], "expected_case_count": 24,
        "rows": [], "complete": False, "started_at": h.now()}
    h.save(out / "progress.json", progress)
    native_rows = []; keep = h.TemporarySystemRequired()
    try:
        with keep:
            for spec in plan["cases"]:
                if not verify_plan(plan_path, runner)["passed"]:
                    raise RuntimeError("Plan byte/source/payload/input drift; no following launch")
                current = runner.engine.layout_input(spec["seed"])
                expected = plan["layout_cache_by_seed"][str(spec["seed"])]
                if current.get("present") is not True or current.get("sha256") != expected["sha256"]:
                    raise RuntimeError("Warm input unavailable: do not regenerate or continue")
                print(json.dumps({"starting": spec["label"], "role": ROLE}), flush=True)
                outer, native = h.run_outer_case(spec, out, plan_path, plan, runner)
                before = outer.get("layout_before") or {}
                after = (native or {}).get("initial_layout_cache") or {}
                outer["full_warm_input_binding_passed"] = bool(before.get("present") is True
                    and before.get("sha256") == after.get("sha256") == expected["sha256"])
                h.save(out / "outer" / (spec["label"] + ".outer.result.json"), outer, exclusive=False)
                progress["rows"].append(outer)
                if native is not None: native_rows.append(native)
                h.save(out / "progress.json", progress, exclusive=False)
                print(json.dumps({"case": spec["label"], "native_passed": outer.get("native_passed"),
                    "strict_wall_passed": outer.get("strict_wall_passed")}), flush=True)
                if (outer.get("cleanup_unconfirmed") or outer.get("supervision_passed") is not True
                        or outer.get("full_warm_input_binding_passed") is not True
                        or outer.get("wrapper_exception") or outer.get("outer_supervision", {}).get("exception")):
                    progress["stop_reason"] = "cleanup_identity_metadata_exception_or_interruption"
                    break
    except BaseException as exc:
        progress["exception"] = {"type": type(exc).__name__, "message": str(exc)}
    progress.update(keep_awake=deepcopy(keep.record), complete=len(progress["rows"]) == 24, finished_at=h.now())
    h.save(out / "progress.json", progress, exclusive=False)
    try: identity = verify_plan(plan_path, runner)
    except Exception as exc: identity = {"passed": False, "error": {"type": type(exc).__name__, "message": str(exc)}}
    aggregate = None
    if len(native_rows) == 24:
        aggregate = runner.aggregate({**read(package_path(plan["reference_protocol"])), "role": ROLE}, native_rows, {"passed": identity["passed"]})
    checks = qualification_checks(plan, progress["rows"], aggregate, keep.record, identity["passed"])
    all_native = len(native_rows) == 24 and all(row.get("passed") is True for row in native_rows)
    reference_rows = read(package_path(plan["reference_controlled_summary"]))["frozen_native_aggregate"]["cases"]
    reference_by_label = {row["spec"]["label"]: row for row in reference_rows}
    comparisons = []
    for row in native_rows:
        label = row.get("spec", {}).get("label")
        reference_row = reference_by_label.get(label, {})
        comparisons.append({"label": label, "same_task_complete": row.get("task_complete") is reference_row.get("task_complete"),
            "same_target_successes": (row.get("summary") or {}).get("successes") == (reference_row.get("summary") or {}).get("successes"),
            "same_native_qualification": row.get("passed") is reference_row.get("passed"),
            "same_recorded_decision_physics": bool(row.get("decision_physics_sha256")) and row.get("decision_physics_sha256") == reference_row.get("decision_physics_sha256")})
    counts = summary_counts(progress["rows"], native_rows)
    outcomes_match = len(comparisons) == 24 and all(row["same_task_complete"] and row["same_target_successes"] and row["same_native_qualification"] for row in comparisons)
    digests_match = len(comparisons) == 24 and all(row["same_recorded_decision_physics"] for row in comparisons)
    reproduction_passed = all(checks.values()) and outcomes_match
    summary = {"schema_version": 1, "role": ROLE, "created_at": h.now(), "replay_plan_sha256": expected_plan_sha256,
        "reference_protocol_sha256": plan["reference_protocol_sha256"], "expected_case_count": 24,
        "completed_case_count": len(progress["rows"]), "native_result_count": len(native_rows),
        "cases": progress["rows"], "native_rows": native_rows, "frozen_native_aggregate": aggregate,
        "keep_awake": deepcopy(keep.record), "strict_checks": checks,
        "candidate_controlled_qualification_passed": all(checks.values()), "all24_native_passed": all_native,
        **counts, "reference_outcome_comparison": comparisons, "reference_task_outcomes_all_match": outcomes_match,
        "reproduction_acceptance_passed": reproduction_passed,
        "recorded_decision_physics_all_match": digests_match,
        "passed": all(checks.values()) and all_native, "complete": progress["complete"],
        "full_warm_replay": True, "new_independent_layout_count": 0, "new_test_seeds_sampled": False,
        "external_independent_reproduction_completed": False, "interpretation_limits": plan["interpretation_limits"]}
    h.save(out / "summary.json", summary)
    audit = {"schema_version": 1, "role": ROLE, "created_at": h.now(), "source_root": str(ROOT),
        "new_python_executable": sys.executable, "venv_prefix": sys.prefix,
        "archive": plan["clean_environment_audit"]["archive"], "package_manifest": {"path": INDEX, "sha256": plan["package_manifest_sha256"]},
        "reference_protocol": {"path": plan["reference_protocol"], "sha256": plan["reference_protocol_sha256"]},
        "replay_plan": {"path": h.relative(plan_path), "sha256": expected_plan_sha256},
        "progress": {"path": h.relative(out / "progress.json"), "sha256": sha(out / "progress.json")},
        "summary": {"path": h.relative(out / "summary.json"), "sha256": sha(out / "summary.json")},
        "guard_source_sha256": plan["guard_source_sha256"], "reference_guard_source_sha256": plan["reference_guard_source_sha256"],
        "clean_environment_audit": plan["clean_environment_audit"], "environment_identity": plan["environment_identity"],
        "complete": progress["complete"], "completed_case_count": len(progress["rows"]), "strict_checks": checks,
        "keep_awake": deepcopy(keep.record), "candidate_controlled_qualification_passed": all(checks.values()),
        "all24_native_passed": all_native, "passed": summary["passed"], "new_independent_layout_count": 0,
        **counts, "reference_task_outcomes_all_match": outcomes_match, "recorded_decision_physics_all_match": digests_match,
        "reproduction_acceptance_passed": reproduction_passed,
        "external_independent_reproduction_completed": False, "new_test_seeds_sampled": False,
        "full_warm_replay": True, "original_run_not_requalified": True}
    h.save(out / "reproduction_audit.json", audit)
    return summary


def main():
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="verify and save plan only; no robot")
    prep.add_argument("--output-root", type=Path, required=True)
    prep.add_argument("--clean-environment-audit", type=Path, required=True)
    prep.add_argument("--expected-manifest-sha256", required=True)
    execute = sub.add_parser("run", help="explicitly execute the planned24 warm cases")
    execute.add_argument("--plan", type=Path, required=True)
    execute.add_argument("--expected-plan-sha256", required=True)
    worker = sub.add_parser("_case"); worker.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        _, digest = prepare(args.output_root, clean_environment_audit=args.clean_environment_audit,
            expected_manifest_sha256=args.expected_manifest_sha256)
        print(json.dumps({"prepared": True, "executed": False, "expected_case_count": 24, "plan_sha256": digest}))
    elif args.command == "_case":
        result = helpers().wrapper_case(helpers().project_path(args.request))
        if result.get("exception") or result.get("cleanup_confirmed") is not True: raise SystemExit(2)
    else:
        if not re.fullmatch(r"[0-9a-f]{64}", args.expected_plan_sha256): raise ValueError("Explicit lowercase plan SHA256 required")
        result = run(args.plan, args.expected_plan_sha256)
        print(json.dumps({"complete": result["complete"], "candidate_controlled_qualification_passed": result["candidate_controlled_qualification_passed"], "reproduction_acceptance_passed": result["reproduction_acceptance_passed"], "passed": result["passed"]}))
        if not result["reproduction_acceptance_passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
