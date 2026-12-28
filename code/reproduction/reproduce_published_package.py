"""Author-side isolated-source, clean-venv package smoke replay.

This post-publication utility is not part of the frozen robot algorithm. It
replays exactly two complete R3, R4 or R5 cases from an existing protocol, never samples
new seeds, never claims the whole protocol was rerun and never claims external
independent reproduction. Existing output directories are refused.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parent
INDEX = "PACKAGE_MANIFEST.json"
ROLE = "author_side_subset_package_smoke_replay_not_full_protocol_not_external"
R5_REVIEWED_HELPERS = {
    "controlled_replay_r5.py": "48f8904f9123250c51428008573a248ad8cec86a66dd2208d4810374eef3c3c3",
    "validate_controlled_replay_r5.py": "90a2594e75f6c999ce91e4b02f64aa12edc58d61239764bf3b5d5937162f0817",
}
R5_SMOKE_FILES = tuple(R5_REVIEWED_HELPERS) + ("reproduce_published_package.py", "validate_clean_smoke_timing_r5.py")
_R5_HELPERS = None
MAX_FILES = 8193
MAX_SINGLE_BYTES = 512 * 1024 * 1024
MAX_TOTAL_BYTES = 4 * 1024 * 1024 * 1024
RELEASE_CONFIG = {
    "r3": {"version": "U-B4.9-R3", "publisher": "package_ub4_r3",
        "runner_source": "validation_ub4_r3.py", "role": ROLE,
        "core_modules": ("main_ub4_9_r3", "task_search_ub4_9_r3", "observation_ub4_9_r3",
                         "nav_ub4_9_r2", "control", "sim")},
    "r4": {"version": "U-B4.9-R4", "publisher": "package_release_r4",
        "runner_source": "validation_ub4_r4.py",
        "role": "author_side_r4_subset_package_smoke_replay_not_full_protocol_not_external",
        "core_modules": ("main_ub4_9_r4", "observation_ub4_9_r4", "recovery_ub4_9_r4",
                         "main_ub4_9_r3", "task_search_ub4_9_r3", "observation_ub4_9_r3",
                         "nav_ub4_9_r2", "control", "sim")},
    "r5": {"version": "U-B4.9-R5", "publisher": "package_release_r5",
        "runner_source": "validation_ub4_r5.py",
        "role": "author_side_r5_subset_package_smoke_replay_not_full_protocol_not_external",
        "core_modules": ("main_ub4_9_r5", "nav_ub4_9_r5", "execution_navigation_ub4_9_r5",
                         "main_ub4_9_r4", "observation_ub4_9_r4", "recovery_ub4_9_r4",
                         "main_ub4_9_r3", "task_search_ub4_9_r3", "observation_ub4_9_r3",
                         "nav_ub4_9_r2", "control", "sim")},
}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def save(path, value, *, new=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if new else "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def read(path):
    def reject(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject)


def relative_name(name):
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError("Invalid archive-relative path")
    name = name.replace("\\", "/")
    if (PurePosixPath(name).is_absolute() or PureWindowsPath(name).drive or ":" in name or
            any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError(f"Unsafe archive-relative path: {name!r}")
    return name


def fresh_output(path):
    target = Path(path).resolve()
    if not target.is_absolute():
        raise ValueError("Output path must resolve absolutely")
    if target == ROOT or not target.is_relative_to(ROOT):
        raise ValueError("Use a new output directory inside this workspace")
    target.mkdir(parents=True, exist_ok=False)
    return target


def clean_environment():
    env = {key: value for key, value in os.environ.items()
           if key.upper() not in {"PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"}
           and not key.upper().startswith("PIP_")}
    env.update({"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
        "PIP_CONFIG_FILE": os.devnull, "PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
    return env


def stop_owned_child(process):
    if process.poll() is not None:
        return {"confirmed": os.name != "nt", "method": "launcher_already_exited_no_pid_kill"}
    if os.name == "nt":
        executable = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/taskkill.exe"
        stopped = subprocess.run([str(executable), "/PID", str(process.pid), "/T", "/F"],
            capture_output=True, text=True, encoding="mbcs", errors="replace", timeout=15)
        if stopped.returncode:
            process.kill()
        process.wait(timeout=15)
        return {"confirmed": stopped.returncode == 0, "method": "owned_launcher_tree_taskkill",
                "returncode": stopped.returncode, "output": stopped.stdout + stopped.stderr}
    process.kill()
    process.wait(timeout=15)
    return {"confirmed": True, "method": "direct_child_kill"}


def command(args, directory, name, *, cwd, timeout=600, strict=False):
    if strict:
        return strict_r5_command(args, directory, name, cwd=cwd, timeout=timeout)
    directory.mkdir(parents=True, exist_ok=True)
    stdout, stderr = directory / f"{name}.log", directory / f"{name}.stderr.log"
    started = time.perf_counter()
    timed_out, stopped = False, None
    with stdout.open("x", encoding="utf-8") as out, stderr.open("x", encoding="utf-8") as err:
        process = subprocess.Popen([str(arg) for arg in args], cwd=cwd, env=clean_environment(),
                                   stdout=out, stderr=err)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stopped = stop_owned_child(process)
            code = -999
    record = {"arguments": [str(arg) for arg in args], "cwd": str(cwd), "launcher_pid": process.pid,
              "returncode": code, "timed_out": timed_out, "termination": stopped,
              "wall_s": time.perf_counter() - started, "stdout_sha256": sha(stdout),
              "stderr_sha256": sha(stderr), "PYTHONPATH_and_HOME_cleared": True,
              "user_site_disabled": True, "network_index_disabled": True}
    save(directory / f"{name}.command.json", record, new=True)
    if code:
        raise RuntimeError(f"{name} failed ({code}); logs and command record retained")
    return record, stdout


def release_config(release):
    if release not in RELEASE_CONFIG:
        raise ValueError("Release must be r3, r4 or r5")
    return RELEASE_CONFIG[release]


def selected_runner(manifest, release):
    config = release_config(release)
    if manifest.get("release") != config["version"]:
        raise ValueError("Archive release differs from the explicit --release choice")
    # R3 archives predate this explicit manifest key. Only their fixed legacy
    # filename may be defaulted; R4 must declare the R4 validator unambiguously.
    filename = manifest.get("validation_runner_source",
        config["runner_source"] if release == "r3" else None)
    if filename != config["runner_source"] or filename not in manifest["files"]:
        raise ValueError("Package does not pin the selected release's validation runner")
    mapping = {"r4": {"r2": "main_ub4_9_r2", "r3": "main_ub4_9_r4"},
               "r5": {"r2": "main_ub4_9_r4", "r3": "main_ub4_9_r5"}}
    if release in mapping and (manifest.get("candidate_engine_alias") != "r3" or
            manifest.get("implementation_mapping") != mapping[release]):
        raise ValueError("Package lacks the selected release's explicit actual-implementation mapping")
    return filename


def preserved_r3_identity(candidate_identity, source):
    parent = candidate_identity.get("parent_R3_identity", {})
    original = read(source / "output/research/ub4_r3/paired_holdout/protocol.json")
    if (parent.get("passed") is not True or parent.get("artifact_count") != 125 or
            len(original["source_sha256"]) != 69):
        raise ValueError("R4 must preserve all 125 R3 formal artifacts and all 69 frozen sources")
    return {**parent, "frozen_source_count": len(original["source_sha256"])}


def preserved_r4_identity(candidate_identity, source):
    parent = candidate_identity.get("parent_R4_identity", {})
    original_path = source / "output/research/ub4_r4/paired_holdout/protocol.json"
    original = read(original_path)
    if (parent.get("passed") is not True or parent.get("artifact_count") != 125 or
            parent.get("artifact_graph_sha256") != "c01a1f942ebd0814f76426c23a16c154905c215a984caac80799945094312d32" or
            sha(original_path) != "d6996131a8179c7cb188096902c9a8709ddc9620060470bc626682e1b058a19d"):
        raise ValueError("R5 must preserve the complete original frozen R4 evidence graph, including failures")
    return {**parent, "frozen_source_count": len(original["source_sha256"])}


def verify_package(archive, expected_digest, release="r3"):
    if sha(archive) != expected_digest:
        raise ValueError("Archive differs from the explicitly pinned SHA256")
    # This orchestrator uses the trusted local verifier only before extraction.
    # Runtime checks later execute the package's own frozen source in a new venv.
    inserted = str(ROOT) not in sys.path
    if inserted:
        sys.path.insert(0, str(ROOT))
    try:
        publisher = importlib.import_module(release_config(release)["publisher"])
        result = publisher.verify_archive(archive)
    finally:
        if inserted:
            sys.path.remove(str(ROOT))
    if result.get("passed") is not True:
        raise ValueError("Complete package verification failed")
    return result


def extract_verified(archive, destination):
    destination.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(members) > MAX_FILES:
            raise ValueError("Too many archive members")
        index_info = bundle.getinfo(INDEX)
        if index_info.file_size > 128 * 1024 * 1024:
            raise ValueError("Oversized package manifest")
        manifest = json.loads(bundle.read(index_info).decode("utf-8-sig"))
        files = manifest["files"]
        if (manifest.get("installed_venv_included") is not False or
                manifest.get("offline_windows_cp314_wheels_included") is not True):
            raise ValueError("A source package with offline wheels, not an installed venv, is required")
        seen, total = set(), 0
        for info in members:
            name = relative_name(info.filename)
            if name.casefold() in seen or info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Duplicate, directory or symlink archive member")
            seen.add(name.casefold())
            total += info.file_size
            if info.file_size > MAX_SINGLE_BYTES or total > MAX_TOTAL_BYTES:
                raise ValueError("Archive exceeds extraction size limits")
            if any(part.casefold() in {"venv", ".venv", "site-packages"} for part in name.split("/")):
                raise ValueError("An installed environment must not be reused from the archive")
            if name != INDEX and name not in files:
                raise ValueError("Unsigned extra archive member")
            target = (destination / name).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Extraction target escaped its new source directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with bundle.open(info) as source, target.open("xb") as output:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    output.write(chunk)
            if name != INDEX and (digest.hexdigest() != files[name]["sha256"] or
                                  target.stat().st_size != files[name]["bytes"]):
                raise ValueError(f"Extraction identity mismatch: {name}")
        if seen != {name.casefold() for name in files} | {INDEX.casefold()}:
            raise ValueError("Extracted membership differs from the package index")
    return manifest


def requirements(path):
    result = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)", line)
        if not match:
            raise ValueError("Only exact dependency pins are accepted")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in result:
            raise ValueError("Duplicate locked dependency")
        result[name] = match[2]
    if len(result) != 21:
        raise ValueError("Expected this publication's complete 21-package lock")
    return result


def r5_smoke_helpers():
    """A private helper instance; neither its reviewed file nor other users mutate."""
    global _R5_HELPERS
    if _R5_HELPERS is None:
        for name, expected in R5_REVIEWED_HELPERS.items():
            if sha(ROOT / name) != expected:
                raise ValueError("Reviewed Windows supervision helper identity changed")
        spec = importlib.util.spec_from_file_location("_isolated_r5_package_smoke_helpers", ROOT / "controlled_replay_r5.py")
        helpers = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = helpers
        spec.loader.exec_module(helpers)
        helpers.__file__ = str(Path(__file__).resolve())
        helpers.ROLE = release_config("r5")["role"]
        helpers.source_hashes = r5_smoke_source_hashes
        helpers.verify_plan = r5_smoke_verify_plan
        _R5_HELPERS = helpers
    return _R5_HELPERS


def r5_smoke_source_hashes():
    values = {name: sha(ROOT / name) for name in R5_SMOKE_FILES}
    if any(values[name] != expected for name, expected in R5_REVIEWED_HELPERS.items()):
        raise ValueError("Reviewed supervision sources must remain byte-identical")
    return values


def strict_r5_command(args, directory, name, *, cwd, timeout=600):
    """R5-only command watchdog; no wait(timeout) can waive elapsed wall time."""
    helpers = r5_smoke_helpers()
    source_before = r5_smoke_source_hashes()
    directory.mkdir(parents=True, exist_ok=True)
    stdout, stderr = directory / f"{name}.log", directory / f"{name}.stderr.log"
    keep = helpers.TemporarySystemRequired()
    monitor, error = None, None
    def terminate(process):
        record = stop_owned_child(process)
        return {**record, "tree_termination_confirmed": record.get("confirmed") is True}
    with stdout.open("x", encoding="utf-8") as out, stderr.open("x", encoding="utf-8") as err:
        try:
            with keep:
                launcher = helpers.OwnedLauncher(lambda: subprocess.Popen([str(arg) for arg in args],
                    cwd=cwd, env=clean_environment(), stdout=out, stderr=err))
                monitor, _ = helpers.watch_process(launcher, terminate, budget_s=float(timeout))
        except BaseException as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
    monitor = monitor or {}
    power_ok = (keep.record.get("request_succeeded") is True and keep.record.get("clear_succeeded") is True
        and keep.record.get("same_thread_clear") is True)
    termination = monitor.get("termination")
    cleanup_ok = (type(monitor.get("launcher_pid")) is int and monitor.get("launcher_pid") > 0
        and monitor.get("launcher_returncode") is not None and
        (termination is None or termination.get("tree_termination_confirmed") is True))
    try:
        source_ok = r5_smoke_source_hashes() == source_before
    except Exception as exc:
        source_ok = False
        error = error or {"type": type(exc).__name__, "message": str(exc)}
    passed = (error is None and monitor.get("strict_wall_passed") is True
        and monitor.get("launcher_returncode") == 0 and power_ok and cleanup_ok and source_ok)
    record = {"arguments": [str(arg) for arg in args], "cwd": str(cwd),
        "launcher_pid": monitor.get("launcher_pid"), "returncode": monitor.get("launcher_returncode"),
        "timed_out": monitor.get("outer_timed_out"), "termination": monitor.get("termination"),
        "wall_s": monitor.get("elapsed_s"), "stdout_sha256": sha(stdout), "stderr_sha256": sha(stderr),
        "PYTHONPATH_and_HOME_cleared": True, "user_site_disabled": True, "network_index_disabled": True,
        "strict_outer_supervision": monitor, "keep_awake": deepcopy(keep.record), "passed": passed,
        "cleanup_confirmed": cleanup_ok, "supervisor_source_unchanged": source_ok,
        "exception": error, "scope": "R5-only external command wall; startup and observed exit included; no sleep subtraction"}
    save(directory / f"{name}.command.json", record, new=True)
    if not passed:
        raise RuntimeError(f"{name} failed its strict R5 wall/process/power gate; preserved logs and command record")
    return record, stdout


def fixed_r5_smoke_cases(protocol):
    chosen = []
    for mode in ("truth_assisted", "rgb_physical"):
        case = next((case for case in protocol["cases"] if case.get("implementation") == "r3"
            and case.get("mode") == mode and case.get("single") is False), None)
        if case is None:
            raise ValueError("Original protocol lacks the fixed full-three-target R5 smoke mode")
        chosen.append(case)
    return chosen


def r5_smoke_verify_plan(plan_path, runner):
    helpers = r5_smoke_helpers()
    plan = read(plan_path)
    protocol_path = helpers.project_path(plan["reference_protocol"])
    protocol = read(protocol_path)
    checks = {"fixed_two_case_role_and_budget": plan.get("role") == release_config("r5")["role"]
            and plan.get("expected_case_count") == 2 and plan.get("wall_budget_s_per_case") == 1800.
            and plan.get("native_timeout_s_per_case") == 1800.,
        "first_original_candidate_truth_and_RGB_cases": plan.get("cases") == fixed_r5_smoke_cases(protocol),
        "original_protocol_identity": sha(protocol_path) == plan.get("reference_protocol_sha256"),
        "guard_and_smoke_source_identity": plan.get("guard_source_sha256") == r5_smoke_source_hashes(),
        "all_packaged_reference_inputs_unchanged": bool(plan.get("reference_input_sha256")) and all(
            sha(helpers.project_path(name)) == digest for name, digest in plan["reference_input_sha256"].items()),
        "frozen_robot_and_historical_sources_unchanged": runner.verify(protocol_path).get("passed") is True,
        "scope_not_new_holdout_or_external": plan.get("full_protocol_replayed") is False
            and plan.get("external_independent_reproduction_completed") is False}
    return {"passed": all(checks.values()), "checks": checks}


def r5_subset_qualification(chosen, native_rows, outer_rows, power, identity_ok):
    return {"exact_fixed_two_native_cases_recorded": len(chosen) == len(native_rows) == 2
            and [row.get("spec") for row in native_rows] == chosen,
        "exact_fixed_two_outer_cases_recorded": len(outer_rows) == 2 and [row.get("spec") for row in outer_rows] == chosen,
        "all_original_native_task_and_safety_gates_passed": len(native_rows) == 2 and all(row.get("passed") is True for row in native_rows),
        "all_external_strict_wall_gates_passed": len(outer_rows) == 2 and all(row.get("strict_wall_passed") is True for row in outer_rows),
        "all_external_process_source_and_cleanup_gates_passed": len(outer_rows) == 2 and all(
            row.get("supervision_passed") is True and row.get("passed") is True and row.get("cleanup_confirmed") is True
            and row.get("source_and_guard_unchanged") is True for row in outer_rows),
        "temporary_awake_request_and_same_thread_clear_acknowledged": power.get("request_succeeded") is True
            and power.get("clear_succeeded") is True and power.get("same_thread_clear") is True,
        "final_reference_and_frozen_source_identity": identity_ok is True}


def r5_subset_smoke(protocol_path, output_root, manifest_path, *, runner=None, helpers=None):
    helpers = helpers or r5_smoke_helpers()
    protocol_path, out = helpers.project_path(protocol_path), helpers.project_path(output_root)
    manifest_path = helpers.project_path(manifest_path)
    if out.exists():
        raise FileExistsError("Use a new package smoke directory; do not overwrite or resume opened cases")
    runner = runner or helpers.load_runner()
    protocol, manifest = read(protocol_path), read(manifest_path)
    chosen = fixed_r5_smoke_cases(protocol)
    reference_plan_path = helpers.project_path(relative_name(manifest["controlled_fixed24_replay"]["plan"]))
    reference_plan, reference_summary = read(reference_plan_path), read(reference_plan_path.parent / "summary.json")
    reference_cases = (reference_summary.get("frozen_native_aggregate") or {}).get("cases", [])
    if (reference_summary.get("schema_version") != 2 or len(reference_cases) != 24
            or [row.get("spec") for row in reference_cases] != protocol["cases"]):
        raise ValueError("R5 smoke reference must preserve all controlled fixed24 native records")
    inputs = {**reference_plan["reference_original_artifact_sha256"],
        helpers.relative(protocol_path): sha(protocol_path), helpers.relative(manifest_path): sha(manifest_path),
        helpers.relative(reference_plan_path): sha(reference_plan_path),
        helpers.relative(reference_plan_path.parent / "summary.json"): sha(reference_plan_path.parent / "summary.json")}
    ledger_path = helpers.project_path(reference_plan["original_interruption_ledger"])
    inputs[helpers.relative(ledger_path)] = sha(ledger_path)
    by_label = {row["spec"]["label"]: row for row in reference_cases}
    layouts = []
    for case in chosen:
        layout = by_label[case["label"]].get("initial_layout_cache") or {}
        name, expected = layout.get("relative_path"), layout.get("sha256")
        if not name or not expected or sha(helpers.project_path(name)) != expected:
            raise ValueError("Packaged smoke layout differs from its controlled fixed24 reference")
        inputs[name] = expected
        layouts.append({"spec": case, "relative_path": name, "sha256": expected})
    reference = sha(protocol_path)
    plan = {"schema_version": 1, "role": release_config("r5")["role"], "prepared_at": now(),
        "reference_protocol": helpers.relative(protocol_path), "reference_protocol_sha256": reference,
        "cases": chosen, "expected_case_count": 2, "wall_budget_s_per_case": 1800.,
        "native_timeout_s_per_case": protocol["timeout_s_per_case"], "guard_source_sha256": r5_smoke_source_hashes(),
        "reference_input_sha256": inputs, "reference_controlled_plan": helpers.relative(reference_plan_path),
        "initial_layout_inputs": layouts,
        "full_protocol_replayed": False, "new_test_seeds_sampled": False, "external_independent_reproduction_completed": False,
        "cache_condition": "packaged fixed initial layouts; not a cold-layout generation speed comparison"}
    out.mkdir(parents=True, exist_ok=False)
    plan_path = out / "replay_plan.json"
    save(plan_path, plan, new=True)
    if not helpers.verify_plan(plan_path, runner)["passed"]:
        raise RuntimeError("Package smoke preflight source/reference identity failed")
    state = {"schema_version": 2, "role": plan["role"], "release": "r5", "candidate_engine_alias": "r3",
        "reference_protocol_sha256": reference, "validation_runner_module": runner.__name__,
        "selected_cases": chosen, "expected_case_count": 2, "rows": [], "outer_rows": [], "complete": False,
        "smoke_plan": helpers.relative(plan_path), "smoke_plan_sha256": sha(plan_path),
        "full_protocol_replayed": False, "new_test_seeds_sampled": False, "external_independent_reproduction_completed": False}
    save(out / "progress.json", state, new=True)
    keep = helpers.TemporarySystemRequired()
    try:
        with keep:
            for case in chosen:
                if not helpers.verify_plan(plan_path, runner)["passed"]:
                    raise RuntimeError("Package smoke source/reference changed before next launch")
                outer, native = helpers.run_outer_case(case, out, plan_path, plan, runner)
                state["outer_rows"].append(outer)
                if native is not None:
                    state["rows"].append(native)
                save(out / "progress.json", state)
                print(json.dumps({"case": case["label"], "native_passed": outer.get("native_passed"),
                    "strict_wall_passed": outer.get("strict_wall_passed")}, ensure_ascii=True), flush=True)
                if (outer.get("cleanup_unconfirmed") or outer.get("supervision_passed") is not True
                        or outer.get("wrapper_exception") or outer.get("outer_supervision", {}).get("exception")):
                    state["stop_reason"] = "unconfirmed_cleanup_identity_exception_or_interruption"
                    break
    except BaseException as exc:
        state["exception"] = {"type": type(exc).__name__, "message": str(exc)}
    state["keep_awake"] = deepcopy(keep.record)
    state["complete"] = len(state["rows"]) == len(state["outer_rows"]) == 2
    try:
        identity_ok = helpers.verify_plan(plan_path, runner)["passed"]
    except Exception as exc:
        identity_ok = False
        state["final_identity_error"] = {"type": type(exc).__name__, "message": str(exc)}
    checks = r5_subset_qualification(chosen, state["rows"], state["outer_rows"], keep.record, identity_ok)
    state["strict_timing_checks"] = checks
    state["passed"] = all(checks.values()) and "exception" not in state
    state["reference_recorded_decision_physics_comparison"] = [{"label": (row.get("spec") or {}).get("label"),
        "reference_source": helpers.relative(reference_plan_path.parent / "summary.json"),
        "equal": bool(row.get("decision_physics_sha256")) and row.get("decision_physics_sha256") == by_label.get((row.get("spec") or {}).get("label"), {}).get("decision_physics_sha256")}
        for row in state["rows"]]
    state["bitwise_equality_is_not_the_only_acceptance_criterion"] = True
    save(out / "progress.json", state); save(out / "summary.json", state, new=True)
    return state


def perform(args):
    release = getattr(args, "release", "r3")
    config = release_config(release)
    def execute(*arguments, **kwargs):
        return command(*arguments, strict=release == "r5", **kwargs)
    role = config["role"]
    archive, base = args.archive.resolve(strict=True), args.python_base.resolve(strict=True)
    destination = fresh_output(args.output_root)
    logs, source, venv = destination / "logs", destination / "source", destination / "venv"
    audit_path = destination / "reproduction_audit.json"
    audit = {"schema_version": 1, "started_at": now(), "role": role, "stage": "created",
             "release": config["version"], "candidate_engine_alias": "r3",
             "archive_sha256": args.expected_sha256.lower(), "archive": str(archive),
             "orchestrator_source_sha256": sha(Path(__file__)), "passed": False,
             "new_test_seeds_sampled": False, "full_protocol_replayed": False,
             "external_independent_reproduction_completed": False,
             "network_dependency_installation": False, "copied_installed_site_packages": False}
    def stage(name, **data):
        audit.update({"stage": name, **data})
        save(audit_path, audit)
        print(json.dumps({"stage": name}, ensure_ascii=True), flush=True)
    stage("created")
    try:
        checked = verify_package(archive, args.expected_sha256.lower(), release)
        stage("archive_verified", archive_verification=checked)
        manifest = extract_verified(archive, source)
        runner_source = selected_runner(manifest, release)
        runner_module = Path(runner_source).stem
        if sha(archive) != args.expected_sha256.lower():
            raise ValueError("Archive changed during extraction; no package code will run")
        stage("extracted", isolated_source=str(source), package_file_count=manifest["file_count"],
              validation_runner_source=runner_source,
              published_full_qualification_passed=manifest.get("qualification_passed"))
        lock = requirements(source / "requirements-reproduction-v3.txt")
        clean = source / "output/research/ub4_r3/clean_environment"
        wheel_manifest = read(clean / "wheelhouse_manifest.json")
        if {name: row["version"] for name, row in wheel_manifest["packages"].items()} != lock:
            raise ValueError("Packaged wheel versions differ from the package lock")
        for row in wheel_manifest["packages"].values():
            filename = relative_name(row["filename"])
            if "/" in filename or not filename.endswith(".whl"):
                raise ValueError("Wheel must be a plain .whl basename")
            if sha(clean / "wheelhouse" / filename) != row["sha256"]:
                raise ValueError("Packaged wheel bytes do not match provenance")
        probe_code = "import json,sys; print(json.dumps({'prefix':sys.prefix,'base_prefix':sys.base_prefix,'executable':sys.executable,'version':sys.version},ensure_ascii=True))"
        _, log = execute([base, "-I", "-c", probe_code], logs, "base_python", cwd=destination)
        inventory = read(log)
        published_python = read(clean / "clean_environment_verified.json")["inventory"]["python"].split()[0]
        if (Path(inventory["prefix"]).resolve() != Path(inventory["base_prefix"]).resolve() or
                inventory["version"].split()[0] != published_python):
            raise ValueError("Use an independent base interpreter matching the published Python version, not an old venv")
        execute([base, "-I", "-m", "venv", venv], logs, "create_venv", cwd=destination)
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        stage("venv_created", base_python=inventory, new_python_executable=str(python))
        execute([python, "-I", "-m", "pip", "install", "--no-index", "--no-cache-dir", "--only-binary=:all:",
                 "--find-links", clean / "wheelhouse", "--requirement", source / "requirements-reproduction-v3.txt",
                 "--report", destination / "pip_install_report.json"], logs, "pip_install", cwd=source)
        execute([python, "-I", "-m", "pip", "check"], logs, "pip_check", cwd=source)
        inventory_code = """import importlib,importlib.metadata,json,os,site,sys
lock=json.loads(sys.argv[1]); modules=('mujoco','numpy','cv2','matplotlib')
print(json.dumps({'prefix':sys.prefix,'base_prefix':sys.base_prefix,'sys_path':sys.path,
'user_site':site.ENABLE_USER_SITE,'PYTHONPATH':os.environ.get('PYTHONPATH'),'PYTHONHOME':os.environ.get('PYTHONHOME'),
'versions':{name:importlib.metadata.version(name) for name in lock},
'distribution_origins':{name:str(importlib.metadata.distribution(name).locate_file('')) for name in lock},
'module_origins':{name:importlib.import_module(name).__file__ for name in modules}},ensure_ascii=True))"""
        _, log = execute([python, "-I", "-c", inventory_code, json.dumps(lock)], logs, "dependency_inventory", cwd=source)
        deps = read(log)
        site_root = (venv / ("Lib/site-packages" if os.name == "nt" else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")).resolve()
        checks = {"new_venv_prefix": Path(deps["prefix"]).resolve() == venv.resolve(),
            "separate_base_prefix": deps["prefix"] != deps["base_prefix"],
            "user_site_disabled": deps["user_site"] is False,
            "PYTHONPATH_and_HOME_absent": deps["PYTHONPATH"] is None and deps["PYTHONHOME"] is None,
            "all_21_versions_match": deps["versions"] == lock,
            "all_21_distribution_origins_inside_new_venv": all(Path(path).resolve() == site_root for path in deps["distribution_origins"].values()),
            "all_core_dependency_origins_inside_new_venv": all(Path(path).resolve().is_relative_to(site_root) for path in deps["module_origins"].values())}
        if not all(checks.values()):
            raise ValueError(f"New dependency identity checks failed: {checks}")
        stage("dependencies_verified", dependency_checks=checks, dependency_inventory=deps)
        origin_code = """import importlib,json,pathlib,sys
sys.path.insert(0,sys.argv[1]); names=json.loads(sys.argv[2])
print(json.dumps({name:str(pathlib.Path(importlib.import_module(name).__file__).resolve()) for name in names},ensure_ascii=True))"""
        _, log = execute([python, "-I", "-c", origin_code, source, json.dumps(config["core_modules"])],
                         logs, "core_source_origins", cwd=source)
        origins = read(log)
        if not all(Path(path).resolve().is_relative_to(source.resolve()) for path in origins.values()):
            raise ValueError("A core source module came from outside the extracted package")
        protocol_relative = relative_name(manifest["qualification_protocol"])
        protocol_path = source / protocol_relative
        protocol_digest = sha(protocol_path)
        if protocol_digest != manifest["qualification_protocol_sha256"]:
            raise ValueError("Extracted protocol differs from the package identity")
        _, log = execute([python, source / "freeze_ub4_r2.py", "--verify"], logs, "preserved_R1_R2_identity", cwd=source)
        old_identity = read(log)
        _, log = execute([python, source / runner_source, "verify", "--protocol", protocol_path],
                         logs, f"{release.upper()}_frozen_identity", cwd=source)
        candidate_identity = read(log)
        if old_identity.get("passed") is not True or candidate_identity.get("passed") is not True:
            raise ValueError("Extracted frozen identity did not verify")
        protocol = read(protocol_path)
        if (runner_source not in protocol["source_sha256"] or
                sha(source / runner_source) != protocol["source_sha256"][runner_source]):
            raise ValueError("Selected runner is not covered by the frozen candidate source identity")
        preserved_r3 = preserved_r4 = None
        if release in {"r4", "r5"}:
            r4_identity = candidate_identity
            if release == "r5":
                preserved_r4 = preserved_r4_identity(candidate_identity, source)
                _, log = execute([python, source / "validation_ub4_r4.py", "verify", "--protocol",
                                  source / "output/research/ub4_r4/paired_holdout/protocol.json"],
                                 logs, "preserved_R4_frozen_identity", cwd=source)
                r4_identity = read(log)
                if r4_identity.get("passed") is not True:
                    raise ValueError("Preserved R4 frozen source verification failed")
            preserved_r3 = preserved_r3_identity(r4_identity, source)
            _, log = execute([python, source / "validation_ub4_r3.py", "verify", "--protocol",
                              source / "output/research/ub4_r3/paired_holdout/protocol.json"],
                             logs, "preserved_R3_frozen_identity", cwd=source)
            if read(log).get("passed") is not True:
                raise ValueError("Preserved R3 frozen source verification failed")
        chosen = []
        for mode in ("truth_assisted", "rgb_physical"):
            selected = next((spec for spec in protocol["cases"] if spec.get("implementation") == "r3" and
                             spec.get("mode") == mode and spec.get("single") is False), None)
            if selected is None:
                raise ValueError(f"Protocol has no full-three-target {config['version']} {mode} case")
            chosen.append(selected)
        stage("source_and_protocol_verified", core_source_origins=origins, preserved_identity=old_identity,
              candidate_identity=candidate_identity, preserved_R3_identity=preserved_r3,
              preserved_R4_identity=preserved_r4,
              reference_protocol_sha256=protocol_digest, selected_cases=chosen)
        smoke = source / f"output/research/ub4_{release}/subset_package_smoke_replay"
        if smoke.exists():
            raise FileExistsError("Extracted package already contains the smoke output directory")
        replay_code = """import importlib,json,pathlib,sys
protocol_path=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]); role=sys.argv[3]
release=sys.argv[7]; runner=importlib.import_module(sys.argv[6])
def api(name):
 method=getattr(runner,name,None)
 if callable(method): return method
 if release in ('r4','r5') and getattr(runner,'IMPLEMENTATION_MAPPING',{}).get('r3')=='main_ub4_9_'+release:
  method=getattr(getattr(runner,'engine',None),name,None)
  if callable(method): return method
 raise RuntimeError('Selected release runner lacks required API: '+name)
read_json,sha,save,run_case=(api(name) for name in ('read_json','sha','save','run_case'))
protocol=read_json(protocol_path); reference=sha(protocol_path); chosen=[]
for mode in ('truth_assisted','rgb_physical'):
 chosen.append(next(spec for spec in protocol['cases'] if spec['implementation']=='r3' and spec['mode']==mode and spec.get('single') is False))
out.mkdir(parents=True,exist_ok=False)
state={'role':role,'reference_protocol_sha256':reference,'selected_cases':chosen,'rows':[],'complete':False,
'release':release,'validation_runner_module':runner.__name__,'candidate_engine_alias':'r3',
'full_protocol_replayed':False,'new_test_seeds_sampled':False,'external_independent_reproduction_completed':False}
save(out/'progress.json',state)
for spec in chosen:
 row=run_case(spec,out/'cases',role=role,protocol_digest=reference,timeout_s=protocol['timeout_s_per_case'])
 state['rows'].append(row); save(out/'progress.json',state,exclusive=False)
 print(json.dumps({'case':spec['label'],'passed':row['passed'],'wall_s':row['wall_s']},ensure_ascii=True),flush=True)
 if row.get('cleanup_unconfirmed'):
  raise RuntimeError('cleanup_unconfirmed; subset stops without starting another case')
state['complete']=True; state['passed']=all(row['passed'] for row in state['rows'])
original=read_json(protocol_path.parent/'summary.json'); by_label={row['spec']['label']:row for row in original['cases']}
state['reference_recorded_decision_physics_comparison']=[{'label':row['spec']['label'],
'equal':row.get('decision_physics_sha256')==by_label[row['spec']['label']].get('decision_physics_sha256')} for row in state['rows']]
state['bitwise_equality_is_not_the_only_acceptance_criterion']=True
save(out/'progress.json',state,exclusive=False); save(out/'summary.json',state)
print(json.dumps({'passed':state['passed'],'complete':True,'role':role},ensure_ascii=True),flush=True)
"""
        # A script-string process needs only the extracted source path, never
        # the original workspace. Do not import package code in this process.
        launcher_code = "import sys; sys.path.insert(0,sys.argv[4]); exec(sys.argv[5])"
        stage("subset_running", subset_output=str(smoke))
        timeout = 2 * float(protocol["timeout_s_per_case"]) + 180
        if release == "r5":
            execute([python, "-I", source / "reproduce_published_package.py", "_r5_subset", "--protocol", protocol_path,
                     "--output-root", smoke, "--manifest", source / INDEX],
                    logs, "subset_package_smoke_replay", cwd=source, timeout=timeout)
        else:
            execute([python, "-I", "-c", launcher_code, protocol_path, smoke, role, source, replay_code, runner_module, release],
                    logs, "subset_package_smoke_replay", cwd=source, timeout=timeout)
        subset = read(smoke / "summary.json")
        _, log = execute([python, source / runner_source, "verify", "--protocol", protocol_path],
                         logs, f"{release.upper()}_post_replay_identity", cwd=source)
        post_identity = read(log)
        post_preserved_r3 = post_preserved_r4 = None
        if release in {"r4", "r5"}:
            post_r4_identity = post_identity
            if release == "r5":
                post_preserved_r4 = preserved_r4_identity(post_identity, source)
                if post_preserved_r4 != preserved_r4:
                    raise ValueError("Preserved R4 identity changed during R5 package smoke replay")
                _, log = execute([python, source / "validation_ub4_r4.py", "verify", "--protocol",
                                  source / "output/research/ub4_r4/paired_holdout/protocol.json"],
                                 logs, "preserved_R4_post_replay_identity", cwd=source)
                post_r4_identity = read(log)
                if post_r4_identity.get("passed") is not True:
                    raise ValueError("Preserved R4 frozen source verification failed after R5 replay")
            post_preserved_r3 = preserved_r3_identity(post_r4_identity, source)
            if post_preserved_r3 != preserved_r3:
                raise ValueError("Preserved R3 identity changed during R4 package smoke replay")
            _, log = execute([python, source / "validation_ub4_r3.py", "verify", "--protocol",
                              source / "output/research/ub4_r3/paired_holdout/protocol.json"],
                             logs, "preserved_R3_post_replay_identity", cwd=source)
            if read(log).get("passed") is not True:
                raise ValueError("Preserved R3 source identity failed after R4 smoke replay")
        _, log = execute([python, source / "freeze_ub4_r2.py", "--verify"],
                         logs, "preserved_R1_R2_post_replay_identity", cwd=source)
        post_old_identity = read(log)
        passed = subset.get("complete") is True and subset.get("passed") is True and post_identity.get("passed") is True
        passed = passed and post_old_identity.get("passed") is True
        stage("completed" if passed else "completed_with_failures", finished_at=now(), passed=passed,
              subset_summary=subset, post_replay_identity=post_identity,
              subset_timing_scope=("R5 native plus independent per-case wall including wrapper startup; temporary request/clear acknowledged"
                  if release == "r5" else "historical native runner behavior retained"),
              post_preserved_R4_identity=post_preserved_r4,
              post_preserved_R3_identity=post_preserved_r3, post_preserved_R1_R2_identity=post_old_identity,
              scope=f"Two fixed {config['version']} full-three-target cases from the original protocol; not a full-protocol replay or external reproduction")
    except Exception as exc:
        stage("failed", finished_at=now(), passed=False, error_type=type(exc).__name__, error=str(exc))
        raise
    return audit


def main():
    if len(sys.argv) > 1 and sys.argv[1] in {"_case", "_r5_subset"}:
        # Explicitly use only this extracted source directory under -I.
        sys.path.insert(0, str(ROOT))
        internal = argparse.ArgumentParser(description="R5-only strict package smoke worker")
        if sys.argv[1] == "_case":
            internal.add_argument("--request", type=Path, required=True)
            args = internal.parse_args(sys.argv[2:])
            result = r5_smoke_helpers().wrapper_case(r5_smoke_helpers().project_path(args.request))
            if result.get("exception") or result.get("cleanup_confirmed") is not True:
                raise SystemExit(2)
        else:
            internal.add_argument("--protocol", type=Path, required=True)
            internal.add_argument("--output-root", type=Path, required=True)
            internal.add_argument("--manifest", type=Path, required=True)
            args = internal.parse_args(sys.argv[2:])
            result = r5_subset_smoke(args.protocol, args.output_root, args.manifest)
            print(json.dumps({"passed": result["passed"], "complete": result["complete"], "scope": result["role"]}), flush=True)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", choices=("r3", "r4", "r5"), default="r3")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--python-base", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.expected_sha256):
        parser.error("Expected archive SHA256 must be a 64-digit hex string")
    result = perform(args)
    print(json.dumps({key: result[key] for key in ("stage", "passed", "role", "reference_protocol_sha256")},
                     ensure_ascii=True, indent=2))
    if result["passed"] is not True:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
