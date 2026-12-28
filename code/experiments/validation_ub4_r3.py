"""Development and preregistered paired R2/R3 validation without result reuse.

The freeze command snapshots sources before sampling unseen evaluation seeds.
It does not render, generate a physical layout or run a simulator. A holdout run
only reads that frozen protocol; failures remain in its denominator.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import statistics
import subprocess
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parent
R2_PROTOCOL = ROOT / "output/research/ub4_r2_repair/qualification_protocol.json"
MODES = ("truth_assisted", "truth_physical", "rgb_assisted", "rgb_physical")
RELEASES = {"r2": "main_ub4_9_r2", "r3": "main_ub4_9_r3"}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject_constant)


def save(path, value, *, exclusive=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def project_path(path):
    target = Path(path)
    target = (ROOT / target).resolve() if not target.is_absolute() else target.resolve()
    if target == ROOT or not target.is_relative_to(ROOT):
        raise ValueError("Validation artifacts must remain inside this project")
    return target


def source_snapshot(implementation="r3"):
    parent = read_json(R2_PROTOCOL)
    found = set(parent["source_sha256"])
    found.update({R2_PROTOCOL.relative_to(ROOT).as_posix(),
                  R2_PROTOCOL.with_suffix(".sha256").relative_to(ROOT).as_posix(),
                  parent["source_bundle"]})
    pending = [ROOT / f"{RELEASES[implementation]}.py", Path(__file__).resolve()]
    pending += [ROOT / name for name in ("run_project_ub4_r3.py",)
                if implementation == "r3" and (ROOT / name).is_file()]
    if implementation == "r3":
        # Component coordinators use dynamic imports; AST imports alone do not
        # capture them. Pin every explicitly R3-named Python entry as well.
        pending += sorted(path for path in ROOT.glob("*ub4*r3*.py")
                          if path.is_file() and path.name != "package_ub4_r3.py")
    walked = set()
    while pending:
        path = pending.pop()
        if path in walked:
            continue
        if not path.is_file():
            raise FileNotFoundError(path)
        walked.add(path)
        found.add(path.relative_to(ROOT).as_posix())
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            names = ([item.name for item in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0
                     else [])
            for name in names:
                local = ROOT / f"{name.split('.')[0]}.py" if name else None
                if local is not None and local.is_file() and local not in walked:
                    pending.append(local)
    for name in ("run_project_ub4_r3.ps1", "prepare_ub4_r3_clean_env.py"):
        if implementation == "r3" and (ROOT / name).is_file():
            found.add(name)
    return {name: sha(ROOT / name) for name in sorted(found)}


def semantic_payload(report):
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()
                    if "wall" not in key.lower() and key not in {
                        "created_at", "elapsed_s", "planning_time_s", "search_elapsed_s"}}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value
    return clean({key: report.get(key) for key in (
        "summary", "dynamics", "trials", "planning", "ub4_r2_task_search",
        "ub4_r3_task_search", "ub4_r2_manipulation_safety", "terminal_task_planning_events",
        "ub4_r3_observation", "ub4_r3_rgb_recovery")})


def decision_physics_payload(report):
    """Common R2/R3 truth-task content; keep decisions, work and physics.

    Only R3-only optimization/observation telemetry and generated-versus-
    restored layout-cache loading status are omitted from this paired view.
    Their raw records and the complete semantic digest remain available.
    """
    omitted = {"r3_performance", "r3_optimization", "layout_cache_status",
               "ub4_r3_task_search", "ub4_r3_observation", "ub4_r3_rgb_recovery"}
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items() if key not in omitted}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value
    return clean(semantic_payload(report))


def layout_input(seed):
    """Inspect a deterministic cache identity; never generate a layout."""
    import numpy as np
    state = np.random.default_rng(seed).bit_generator.state
    signature = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    path = ROOT / f"output/research/data/layout_cache_v2/{signature}.json"
    result = {"relative_path": path.relative_to(ROOT).as_posix(), "present": path.is_file(),
              "rng_state_before_sha256": signature, "current_scene_sha256": sha(ROOT / "scene.xml")}
    if path.is_file():
        cache = read_json(path)
        result.update({"sha256": sha(path), "scene_sha256": cache.get("scene_sha256"),
                       "block_xy_m": cache.get("block_xy_m"),
                       "cache_identity_valid": cache.get("scene_sha256") == result["current_scene_sha256"] and
                       cache.get("rng_state_before_sha256") == signature})
    return result


def rgb_cache_checks(observation, recovery):
    records = observation.get("records", [])
    provenance_ok = True
    fresh = {}
    valid_cached = 0
    for row in records:
        if not row.get("valid"):
            continue
        source = row.get("source", "")
        is_cached = row.get("is_cached_estimate") is True
        try:
            stamp = float(row["timestamp_s"])
            measured = float(row["measurement_timestamp_s"])
            request = float(row["request_timestamp_s"])
            confidence = float(row["confidence"])
            xy = tuple(float(x) for x in row["xy_m"])
            values = (stamp, measured, request, confidence, *xy)
            provenance_ok &= len(xy) == 2 and all(math.isfinite(value) for value in values)
            provenance_ok &= stamp == measured and request >= measured and .35 <= confidence <= 1.
            key = (row.get("color"), measured, xy)
            if is_cached:
                valid_cached += 1
                age = float(row["original_measurement_age_s"])
                provenance_ok &= (math.isfinite(age) and 0. <= age <= 20. and
                    math.isclose(request - measured, age, rel_tol=0., abs_tol=1e-9) and
                    source == "fixed_rgb_cached_estimate_after_active_reobserve" and
                    row.get("is_current_RGB_measurement") is False and key in fresh and
                    confidence <= fresh.get(key, -1.) + 1e-12)
            else:
                provenance_ok &= (source == "fixed_rgb" and row.get("is_current_RGB_measurement") is True and
                                  math.isclose(request, measured, rel_tol=0., abs_tol=1e-9))
                if source == "fixed_rgb":
                    fresh[key] = confidence
        except (KeyError, TypeError, ValueError):
            provenance_ok = False
    return {
        "R3_no_unresolved_observation": recovery.get("unresolved_observation_count") == 0,
        "R3_RGB_correction_not_truth": recovery.get("truth_used_for_RGB_correction") is False,
        "R3_original_cached_timestamp_policy": recovery.get("cached_timestamp_policy") ==
            "original_measurement_time_not_request_time",
        "R3_valid_RGB_measurements_and_cached_provenance": provenance_ok,
    }


def report_checks(report, mode, expected_targets=3, implementation="r2"):
    summary = report.get("summary", {})
    planning = report.get("planning", {})
    feedback = planning.get("execution_feedback", {})
    observation = report.get("control_observation", {})
    rgb, physical = mode.startswith("rgb_"), mode.endswith("_physical")
    trials = report.get("trials", [])
    valid_colors = {row.get("color") for row in observation.get("records", []) if row.get("valid")}
    successful_colors = {row.get("target_color") for row in trials if row.get("success")}
    predicted = summary.get("max_predicted_safety_utilization")
    checks = {
        "all_requested_targets_complete": summary.get("successes") == summary.get("trials") == expected_targets,
        "no_persistent_contact_loss": summary.get("persistent_contact_loss_event_count") == 0,
        "no_payload_drop": summary.get("payload_drop_event_count") == 0,
        "no_numerical_abort": feedback.get("numerical_abort_count") == 0 and
            not report.get("ub4_r2_manipulation_safety", {}).get("numerical_abort_latched", True),
        "no_speed_contract_fault": planning.get("speed_contract", {}).get("fault_count") == 0,
        "predicted_gate_not_exceeded": isinstance(predicted, (int, float)) and
            math.isfinite(predicted) and 0 <= predicted <= 1.0,
        "requested_perception_mode": report.get("perception_mode") == ("rgb_closed_loop" if rgb else "ground_truth"),
        "requested_transport_mode": report.get("transport") == (
            "contact_friction_only_after_probe_lift" if physical else
            "probe_lift_verified_then_assisted_constraint"),
    }
    if rgb:
        checks["no_truth_xy_in_RGB_control"] = observation.get("truth_xy_used_in_rgb_control") is False
        checks["successful_grasps_have_valid_RGB_control_observation"] = successful_colors <= valid_colors
        # A rejected observation followed by an explicit valid reobservation is
        # recoverable feedback, not an automatic safety failure.
        checks["no_unhandled_payload_abort"] = report.get("payload_feedback", {}).get("active_abort") is False
        if implementation == "r3":
            checks.update(rgb_cache_checks(observation, report.get("ub4_r3_rgb_recovery", {})))
    else:
        checks["no_invalid_truth_control_observation"] = summary.get("invalid_control_observation_count") == 0
    return checks


def emit_worker_handshake(path, run_token, binding):
    """Record the actual Python process before importing any simulator code."""
    value = {"schema_version": 1, "started_at": now(), "run_token": run_token,
             "worker_pid": os.getpid(), "worker_parent_pid": os.getppid(),
             "python_executable": sys.executable, "python_prefix": sys.prefix,
             "validation_runner_sha256": sha(Path(__file__)), "binding": binding}
    save(project_path(path), value)
    return value


def worker_binding_checks(handshake, identity, *, expected, run_token, launcher_pid,
                          handshake_digest, runner_digest):
    """Allow either direct Python or the observed one-level Windows redirector.

    A PID relationship alone is insufficient: the unique invocation token,
    startup case parameters and final report must bind to the same handshake.
    """
    handshake = handshake if isinstance(handshake, dict) else {}
    identity = identity if isinstance(identity, dict) else {}
    actual, parent = handshake.get("worker_pid"), handshake.get("worker_parent_pid")
    pid_types_valid = type(actual) is int and actual > 0 and type(parent) is int and parent >= 0
    return {
        "startup_handshake_token_and_case": (
            handshake.get("run_token") == run_token and handshake.get("binding") == expected),
        "startup_python_launch_chain": bool(pid_types_valid and
            (actual == launcher_pid or parent == launcher_pid)),
        "startup_runner_and_environment": (
            handshake.get("validation_runner_sha256") == runner_digest and
            handshake.get("python_executable") == sys.executable and
            handshake.get("python_prefix") == sys.prefix),
        "final_report_matches_startup_handshake": bool(handshake_digest and
            identity.get("run_token") == run_token and identity.get("handshake_sha256") == handshake_digest and
            identity.get("worker_pid") == actual and identity.get("worker_parent_pid") == parent and
            identity.get("python_executable") == handshake.get("python_executable") and
            identity.get("python_prefix") == handshake.get("python_prefix") and
            all(identity.get(key) == value for key, value in expected.items())),
    }


def terminate_owned_worker(process):
    """Stop only this live child tree; venv redirectors need /T on Windows."""
    if process.poll() is not None:
        return {"method": "launcher_already_exited_no_pid_tree_kill", "launcher_pid": process.pid,
                "tree_termination_confirmed": os.name != "nt"}
    if os.name == "nt":
        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/taskkill.exe"
        try:
            stopped = subprocess.run([str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, text=True, encoding="mbcs", errors="replace", timeout=15)
            tree_confirmed = stopped.returncode == 0
            record = {"method": "Windows_taskkill_owned_launcher_tree", "launcher_pid": process.pid,
                      "tree_termination_confirmed": tree_confirmed, "returncode": stopped.returncode,
                      "output": stopped.stdout + stopped.stderr}
        except (OSError, subprocess.TimeoutExpired) as exc:
            record = {"method": "Windows_taskkill_owned_launcher_tree", "launcher_pid": process.pid,
                      "tree_termination_confirmed": False, "error": str(exc)}
        if not record["tree_termination_confirmed"]:
            process.kill()
        process.wait(timeout=15)
        return record
    process.kill()
    process.wait(timeout=15)
    return {"method": "direct_child_kill", "launcher_pid": process.pid,
            "tree_termination_confirmed": True}


def worker(args):
    binding = {key: getattr(args, key) for key in (
        "role", "implementation", "seed", "mode", "single", "label", "hash_seed",
        "query_delay_ms", "protocol_sha256")}
    handshake = emit_worker_handshake(args.handshake, args.run_token, binding)
    module = importlib.import_module(RELEASES[args.implementation])
    if args.query_delay_ms:
        search = importlib.import_module("task_search_ub4_9_r3" if args.implementation == "r3"
                                         else "task_search_ub4_9_r2")
        session = getattr(search, "R3TaskSession" if args.implementation == "r3" else "_TaskSession", None)
        if session is None:
            raise RuntimeError("Candidate must expose its task session class for the query-delay test")
        original = session.plan
        def delayed(self, *a, **kw):
            time.sleep(args.query_delay_ms / 1000.)
            return original(self, *a, **kw)
        session.plan = delayed
    arguments = [str(Path(__file__)), "--random", "--seed", str(args.seed),
        "--planner", "ustable", "--tracking", "stopgo", "--task-planner", "full",
        "--carry-mode", "physical" if args.mode.endswith("_physical") else "assisted",
        "--operation-hold", "brake", "--retries", "1", "--v2-experiment-label", args.label,
        "--report", str(args.report)]
    if args.mode.startswith("truth_"):
        arguments.append("--no-render")
    arguments += (["--instruction", "move red block to green zone"] if args.single else ["--auto"])
    sys.argv = arguments
    try:
        module.main_v2._configure_v2_cli()
        module.frozen_main.main()
    finally:
        if args.report.is_file():
            report = read_json(args.report)
            report["r3_validation_identity"] = {
                "role": args.role, "implementation": args.implementation,
                "seed": args.seed, "mode": args.mode, "single": args.single,
                "hash_seed": args.hash_seed, "query_delay_ms": args.query_delay_ms,
                "protocol_sha256": args.protocol_sha256, "worker_pid": handshake["worker_pid"],
                "worker_parent_pid": handshake["worker_parent_pid"],
                "run_token": args.run_token, "handshake_sha256": sha(args.handshake), "label": args.label,
                "python_executable": sys.executable, "python_prefix": sys.prefix,
                "implementation_file": module.__file__, "arguments": arguments[1:],
                "versions": {name: importlib.metadata.version(name)
                             for name in ("mujoco", "numpy", "opencv-python")},
                "initial_layout_cache": layout_input(args.seed),
            }
            save(args.report, report, exclusive=False)


def run_case(spec, out, *, role, protocol_digest=None, timeout_s=1800):
    out = project_path(out)
    label = spec["label"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        raise ValueError("Label must be a filename-safe ASCII identifier")
    out.mkdir(parents=True, exist_ok=True)
    report, log = out / f"{label}.json", out / f"{label}.log"
    result_path, started_path = out / f"{label}.result.json", out / f"{label}.started.json"
    handshake_path = out / f"{label}.handshake.json"
    if any(path.exists() for path in (report, log, result_path, started_path, handshake_path)):
        raise FileExistsError(f"Do not overwrite or silently reuse case {label}")
    before = source_snapshot(spec["implementation"])
    layout_before = layout_input(spec["seed"])
    run_token = secrets.token_hex(24)
    expected_binding = {"role": role, "implementation": spec["implementation"], "seed": spec["seed"],
        "mode": spec["mode"], "single": spec.get("single", False), "label": label,
        "hash_seed": spec.get("hash_seed", 0), "query_delay_ms": spec.get("query_delay_ms", 0.),
        "protocol_sha256": protocol_digest}
    command = [sys.executable, str(Path(__file__)), "_worker", "--implementation", spec["implementation"],
               "--seed", str(spec["seed"]), "--mode", spec["mode"], "--label", label,
               "--report", str(report), "--role", role, "--hash-seed", str(spec.get("hash_seed", 0)),
               "--query-delay-ms", str(spec.get("query_delay_ms", 0.)),
               "--run-token", run_token, "--handshake", str(handshake_path)]
    if protocol_digest:
        command += ["--protocol-sha256", protocol_digest]
    if spec.get("single"):
        command.append("--single")
    env = dict(os.environ)
    env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": str(spec.get("hash_seed", 0)),
                "PYTHONNOUSERSITE": "1"})
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    started = time.perf_counter()
    timed_out = False
    termination = None
    with log.open("x", encoding="utf-8") as handle:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        save(started_path, {"started_at": now(), "launcher_pid": process.pid, "run_token": run_token,
                            "handshake_path": handshake_path.relative_to(ROOT).as_posix(), "spec": spec,
                            "role": role, "protocol_sha256": protocol_digest, "source_sha256": before,
                            "layout_cache_before": layout_before})
        try:
            code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            termination = terminate_owned_worker(process)
            code = -999
            handle.write("\nVALIDATION TIMEOUT; failure preserved\n" +
                         json.dumps(termination, ensure_ascii=True) + "\n")
    elapsed = time.perf_counter() - started
    result = {"spec": spec, "role": role, "protocol_sha256": protocol_digest,
              "launcher_pid": process.pid, "run_token": run_token,
              "returncode": code, "timed_out": timed_out, "worker_tree_termination": termination,
              "wall_s": elapsed, "source_unchanged": before == source_snapshot(spec["implementation"]),
              "report_present": report.is_file(), "log_sha256": sha(log), "checks": {},
              "report_processing_valid": False}
    result["cleanup_unconfirmed"] = bool(timed_out and not (termination or {}).get("tree_termination_confirmed"))
    handshake, handshake_error = None, None
    if handshake_path.is_file():
        result["handshake_sha256"] = sha(handshake_path)
        try:
            handshake = read_json(handshake_path)
        except (ValueError, OSError) as exc:
            handshake_error = str(exc)
    result["worker_handshake"] = handshake
    result["worker_pid"] = handshake.get("worker_pid") if isinstance(handshake, dict) else None
    if handshake_error:
        result["invalid_handshake_error"] = handshake_error
    layout_after = layout_input(spec["seed"])
    result["initial_layout_cache"] = layout_after
    result["layout_cache_existed_before"] = layout_before["present"]
    if report.is_file():
        result["report_sha256"] = sha(report)
        try:
            payload = read_json(report)
            if not isinstance(payload, dict):
                raise ValueError("Report root must be a JSON object")
            result["checks"] = report_checks(payload, spec["mode"], 1 if spec.get("single") else 3,
                                              spec["implementation"])
            result["checks"]["requested_seed"] = payload.get("seed") == spec["seed"]
            identity = payload.get("r3_validation_identity", {})
            binding_checks = worker_binding_checks(handshake, identity, expected=expected_binding,
                run_token=run_token, launcher_pid=process.pid,
                handshake_digest=result.get("handshake_sha256"),
                runner_digest=before.get(Path(__file__).relative_to(ROOT).as_posix(), sha(Path(__file__))))
            result["checks"].update(binding_checks)
            result["checks"]["worker_report_identity"] = all(binding_checks.values())
            result["checks"]["initial_layout_input_identity"] = bool(
                layout_after.get("cache_identity_valid") and
                identity.get("initial_layout_cache") == layout_after and
                (not layout_before["present"] or layout_before.get("sha256") == layout_after.get("sha256")))
            result["summary"] = payload.get("summary")
            result["task_complete"] = result["checks"]["all_requested_targets_complete"]
            result["target_order"] = [trial.get("target_color") for trial in payload.get("trials", [])]
            result["semantic_sha256"] = hashlib.sha256(json.dumps(
                semantic_payload(payload), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            result["decision_physics_sha256"] = hashlib.sha256(json.dumps(
                decision_physics_payload(payload), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            result["report_processing_valid"] = True
        except (ValueError, TypeError, KeyError) as exc:
            result["invalid_report_error"] = str(exc)
    result["checks"]["report_processing_valid"] = result["report_processing_valid"]
    result["safety_checks_passed"] = bool(result["checks"]) and all(
        value for key, value in result["checks"].items() if key != "all_requested_targets_complete")
    result["passed"] = (code == 0 and not timed_out and result["source_unchanged"] and
                        bool(result["checks"]) and all(result["checks"].values()))
    save(result_path, result)
    return result


def historical_seeds():
    found = set()
    def walk(value, key=""):
        if isinstance(value, dict):
            for name, item in value.items():
                walk(item, str(name).lower())
        elif isinstance(value, list):
            for item in value:
                walk(item, key)
        elif (key in ("seed", "seeds") or key.endswith(("_seed", "_seeds"))) and not isinstance(value, bool):
            if isinstance(value, int) and value >= 0:
                found.add(value)
    scanned = 0
    for path in (ROOT / "output/research").rglob("*.json"):
        if any(part in {"venv", "wheelhouse"} for part in path.parts):
            continue
        if path.stat().st_size > 128 * 1024 * 1024:
            continue
        try:
            walk(read_json(path))
            scanned += 1
        except (ValueError, OSError):
            continue
    return found, scanned


def freeze(args):
    import freeze_ub4_r2
    old_identity = freeze_ub4_r2.verify()
    if not old_identity["passed"]:
        raise RuntimeError("Preserved R1/R2 identity no longer matches")
    out = project_path(args.output_root)
    if out.exists():
        raise FileExistsError("Use a new preregistration directory; existing protocols are never replaced")
    sources = source_snapshot("r3")
    observed, scanned = historical_seeds()
    observed.update(args.development_seeds)
    # The source snapshot is established before any evaluation seed is drawn.
    generator = random.SystemRandom()
    selected, specs = set(), []
    import numpy as np
    for mode, count in (("truth_assisted", args.truth_layouts), ("rgb_physical", args.rgb_physical_layouts)):
        for index in range(count):
            while True:
                seed = generator.randrange(1_000_000_000, 2_000_000_000)
                state = np.random.default_rng(seed).bit_generator.state
                state_hash = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
                cache = ROOT / f"output/research/data/layout_cache_v2/{state_hash}.json"
                if seed not in observed | selected and not cache.exists():
                    break
            selected.add(seed)
            order = ["r2", "r3"]
            generator.shuffle(order)
            for implementation in order:
                specs.append({"label": f"{mode}_{index + 1:02d}_{implementation}", "seed": seed,
                              "mode": mode, "implementation": implementation, "single": False,
                              "hash_seed": 0, "query_delay_ms": 0.})
    if sources != source_snapshot("r3"):
        raise RuntimeError("Source changed while preregistering; no protocol created")
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / "frozen_source_bundle.zip"
    with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED) as archive:
        for name in sources:
            archive.write(ROOT / name, name)
    payload = {
        "schema_version": 1, "release": "U-B4.9-R3-candidate", "frozen_at": now(),
        "role": "new_preregistered_paired_layout_evaluation_not_external_reproduction",
        "sources_frozen_before_seed_sampling": True, "physical_layouts_observed_at_freeze": False,
        "source_sha256": sources, "source_bundle": bundle.relative_to(ROOT).as_posix(),
        "source_bundle_sha256": sha(bundle), "parent_R2_protocol_sha256": sha(R2_PROTOCOL),
        "parent_identity_at_freeze": old_identity, "development_seeds": args.development_seeds,
        "historical_seed_records_scanned": scanned, "historical_seed_count_excluded": len(observed),
        "cases": specs, "timeout_s_per_case": args.timeout_s,
        "execution_policy": "serial CPU-heavy cases; fresh worker; streaming logs; failures not removed",
        "comparison_controls": ["same initial layout seed, scene and verified cached XY input",
            "same base tracker/grasp controller and safety thresholds; R3 active RGB recovery is the intended changed component",
            "same five speed scales", "same bounded task-search policy", "same retries",
            "same perception and transport mode within each pair", "no physics assistance in rgb_physical"],
        "acceptance": {
            "preserved_R1_R2_and_frozen_R3_identity": True,
            "all_R3_cases_complete": True, "all_R3_safety_checks_pass": True,
            "all_R3_process_and_source_qualification_pass": True,
            "R3_observed_layout_completions_not_below_R2": True,
            "every_pair_same_initial_layout_cache_sha256": True,
            "truth_pairs_same_recorded_decisions_work_and_physics_excluding_R3_only_telemetry": True,
            "runtime_improvement_reported_as_descriptive_paired_measurements_not_a_significance_claim": True,
        },
        "rules": ["Never change a seed, threshold, budget or candidate after opening this evaluation",
            "A failed or timed-out layout remains in the denominator",
            "A revised candidate requires a new protocol and new unseen cases; retain this result",
            "Seeds are new layouts under the same generator, not evidence of out-of-domain generalization",
            "Local clean environment is not external independent reproduction"],
    }
    manifest = out / "protocol.json"
    save(manifest, payload)
    with (out / "protocol.sha256").open("x", encoding="ascii") as handle:
        handle.write(sha(manifest) + "\n")
    return {"protocol": str(manifest), "protocol_sha256": sha(manifest),
            "case_count": len(specs), "unique_layouts": len(selected), "executed": False}


def verify(path):
    import freeze_ub4_r2
    path = project_path(path)
    protocol = read_json(path)
    mismatches = [name for name, digest in protocol["source_sha256"].items()
                  if not (ROOT / name).is_file() or sha(ROOT / name) != digest]
    parent = freeze_ub4_r2.verify()
    checks = {"source_identity": not mismatches,
              "protocol_sidecar": path.with_suffix(".sha256").read_text(encoding="ascii").strip() == sha(path),
              "source_bundle": sha(project_path(protocol["source_bundle"])) == protocol["source_bundle_sha256"],
              "R1_R2_preserved": parent["passed"],
              "R2_protocol": sha(R2_PROTOCOL) == protocol["parent_R2_protocol_sha256"]}
    return {"passed": all(checks.values()), "checks": checks,
            "source_mismatches": mismatches, "protocol_sha256": sha(path)}


def aggregate(protocol, rows, identity):
    pairs = {}
    for row in rows:
        spec = row["spec"]
        pairs.setdefault((spec["mode"], spec["seed"]), {})[spec["implementation"]] = row
    paired = []
    for (mode, seed), methods in pairs.items():
        r2, r3 = methods.get("r2", {}), methods.get("r3", {})
        p2 = (r2.get("summary") or {}).get("task_planning_wall_time_s")
        p3 = (r3.get("summary") or {}).get("task_planning_wall_time_s")
        paired.append({"mode": mode, "seed": seed, "R2_complete": r2.get("task_complete") is True,
                       "R3_complete": r3.get("task_complete") is True,
                       "R2_qualification_passed": r2.get("passed") is True,
                       "R3_qualification_passed": r3.get("passed") is True,
                       "same_initial_layout_cache": bool(r2.get("initial_layout_cache", {}).get("sha256")) and
                           r2.get("initial_layout_cache", {}).get("sha256") == r3.get("initial_layout_cache", {}).get("sha256"),
                       "same_recorded_decisions_work_and_physics": bool(r2.get("decision_physics_sha256")) and
                           r2.get("decision_physics_sha256") == r3.get("decision_physics_sha256"),
                       "R2_task_planning_wall_s": p2, "R3_task_planning_wall_s": p3,
                       "R3_to_R2_task_planning_ratio": p3 / p2 if p2 and p3 is not None else None})
    candidate = [row for row in rows if row["spec"]["implementation"] == "r3"]
    baseline = [row for row in rows if row["spec"]["implementation"] == "r2"]
    completed3 = sum(row.get("task_complete") is True for row in candidate)
    completed2 = sum(row.get("task_complete") is True for row in baseline)
    checks = {"frozen_identity": identity["passed"], "all_cases_recorded": len(rows) == len(protocol["cases"]),
              "all_R3_cases_complete": completed3 == len(candidate) == len(pairs),
              "all_R3_qualification_pass": len(candidate) == len(pairs) and
                  all(row.get("passed") is True for row in candidate),
              "all_R3_safety_checks_pass": all(row.get("safety_checks_passed") is True for row in candidate),
              "R3_observed_completions_not_below_R2": completed3 >= completed2,
              "every_pair_same_initial_layout_cache": all(row["same_initial_layout_cache"] for row in paired),
              "truth_pairs_same_recorded_decisions_work_and_physics": all(
                  row["same_recorded_decisions_work_and_physics"] for row in paired if row["mode"] == "truth_assisted")}
    ratios = [p["R3_to_R2_task_planning_ratio"] for p in paired
              if p["mode"] == "truth_assisted" and p["R3_to_R2_task_planning_ratio"] is not None]
    return {"created_at": now(), "role": protocol["role"], "checks": checks,
            "passed": all(checks.values()), "case_count": len(rows), "unique_layout_count": len(pairs),
            "R2_complete_layouts": completed2, "R3_complete_layouts": completed3,
            "R2_qualification_pass_layouts": sum(row.get("passed") is True for row in baseline),
            "R3_qualification_pass_layouts": sum(row.get("passed") is True for row in candidate),
            "paired_layouts": paired, "descriptive_median_truth_planning_ratio": statistics.median(ratios) if ratios else None,
            "cases": rows, "external_independent_reproduction_completed": False,
            "interpretation_limits": ["Small observed sample, not statistical proof of superiority",
                "New layouts from the same generator are not out-of-domain generalization",
                "Retain and report raw contact transitions, gaps and slip even when recovery succeeds",
                "A recovered RGB miss is retained in telemetry, not automatically a task failure"]}


def holdout(args):
    protocol_path = project_path(args.protocol)
    identity = verify(protocol_path)
    if not identity["passed"]:
        raise RuntimeError(identity)
    protocol = read_json(protocol_path)
    replay = args.command == "replay"
    out = project_path(args.output_root) if replay else protocol_path.parent
    if replay and out == protocol_path.parent:
        raise ValueError("Replay must write to a new directory, never to the original evaluation")
    if replay and out.exists() and not args.resume:
        raise FileExistsError("Replay output already exists; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    role = "registered_protocol_replay_not_fresh_test" if replay else protocol["role"]
    progress_path = out / "progress.json"
    if progress_path.exists():
        if not args.resume:
            raise FileExistsError("Evaluation already opened; --resume only continues unstarted cases")
        progress = read_json(progress_path)
        if progress["protocol_sha256"] != identity["protocol_sha256"] or progress.get("role") != role:
            raise RuntimeError("Resume protocol mismatch")
    else:
        progress = {"opened_at": now(), "protocol_sha256": identity["protocol_sha256"],
                    "reference_protocol_sha256": identity["protocol_sha256"], "role": role,
                    "rows": [], "complete": False}
        save(progress_path, progress)
    if progress.get("cleanup_unconfirmed") or any(
            row.get("cleanup_unconfirmed") for row in progress["rows"]):
        raise RuntimeError("cleanup_unconfirmed: prior worker cleanup is unconfirmed; resume refused without changing results")
    existing = {row["spec"]["label"]: row for row in progress["rows"]}
    for spec in protocol["cases"]:
        label = spec["label"]
        if label in existing:
            result_path = out / "cases" / f"{label}.result.json"
            if read_json(result_path) != existing[label]:
                raise RuntimeError("Prior result changed; resume refused")
            old = existing[label]
            if sha(out / "cases" / f"{label}.log") != old["log_sha256"]:
                raise RuntimeError("Prior log changed; resume refused")
            if old.get("report_present") and sha(out / "cases" / f"{label}.json") != old.get("report_sha256"):
                raise RuntimeError("Prior raw report changed; resume refused")
            if old.get("handshake_sha256") and sha(out / "cases" / f"{label}.handshake.json") != old["handshake_sha256"]:
                raise RuntimeError("Prior startup handshake changed; resume refused")
            continue
        checked = verify(protocol_path)
        if not checked["passed"]:
            raise RuntimeError(checked)
        print(json.dumps({"starting": label, "role": role}), flush=True)
        row = run_case(spec, out / "cases", role=role,
                       protocol_digest=identity["protocol_sha256"], timeout_s=protocol["timeout_s_per_case"])
        progress["rows"].append(row)
        save(progress_path, progress, exclusive=False)
        print(json.dumps({"case": label, "passed": row["passed"], "wall_s": row["wall_s"]}), flush=True)
        if row["cleanup_unconfirmed"]:
            progress["cleanup_unconfirmed"] = True
            progress["stopped_case"] = label
            save(progress_path, progress, exclusive=False)
            raise RuntimeError("cleanup_unconfirmed: timeout result and progress preserved; do not launch another case")
    progress["complete"] = True
    save(progress_path, progress, exclusive=False)
    result = aggregate({**protocol, "role": role}, progress["rows"], verify(protocol_path))
    result["reference_protocol_sha256"] = identity["protocol_sha256"]
    result["reference_protocol"] = protocol_path.relative_to(ROOT).as_posix()
    summary_path = out / "summary.json"
    if summary_path.exists():
        raise FileExistsError("Existing summary is immutable; inspect it rather than rewriting")
    save(summary_path, result)
    return {"passed": result["passed"], "checks": result["checks"], "summary": str(summary_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("develop")
    dev.add_argument("--implementation", choices=RELEASES, default="r3")
    dev.add_argument("--seed", type=int, required=True)
    dev.add_argument("--mode", choices=MODES, required=True)
    dev.add_argument("--label", required=True)
    dev.add_argument("--output-root", type=Path, required=True)
    dev.add_argument("--hash-seed", type=int, default=0)
    dev.add_argument("--query-delay-ms", type=float, default=0.)
    dev.add_argument("--single", action="store_true")
    dev.add_argument("--timeout-s", type=float, default=1800)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--output-root", type=Path, required=True)
    frozen.add_argument("--truth-layouts", type=int, default=8)
    frozen.add_argument("--rgb-physical-layouts", type=int, default=4)
    frozen.add_argument("--development-seeds", type=int, nargs="+", required=True)
    frozen.add_argument("--timeout-s", type=float, default=1800)
    checked = sub.add_parser("verify")
    checked.add_argument("--protocol", type=Path, required=True)
    run = sub.add_parser("holdout")
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    rerun = sub.add_parser("replay")
    rerun.add_argument("--protocol", type=Path, required=True)
    rerun.add_argument("--output-root", type=Path, required=True)
    rerun.add_argument("--resume", action="store_true")
    hidden = sub.add_parser("_worker")
    for name in ("implementation", "seed", "mode", "label", "hash-seed", "query-delay-ms"):
        source = next(action for action in dev._actions if action.dest == name.replace("-", "_"))
        hidden.add_argument("--" + name, type=source.type, default=source.default,
                            required=name in ("implementation", "seed", "mode", "label"))
    hidden.add_argument("--single", action="store_true")
    hidden.add_argument("--report", type=Path, required=True)
    hidden.add_argument("--role", required=True)
    hidden.add_argument("--protocol-sha256")
    hidden.add_argument("--run-token", required=True)
    hidden.add_argument("--handshake", type=Path, required=True)
    arguments = sys.argv[1:]
    if arguments and arguments[0] in {"--develop", "--freeze", "--verify", "--holdout", "--replay"}:
        arguments[0] = arguments[0][2:]
    args = parser.parse_args(arguments)
    if hasattr(args, "query_delay_ms") and not (math.isfinite(args.query_delay_ms) and 0 <= args.query_delay_ms < 1000):
        parser.error("Query delay must be finite and within [0,1000) ms")
    if hasattr(args, "timeout_s") and not (math.isfinite(args.timeout_s) and 1 <= args.timeout_s <= 7200):
        parser.error("Timeout must be finite and within [1,7200] s")
    if args.command == "_worker":
        worker(args)
        return
    if args.command == "develop":
        spec = {key: getattr(args, key) for key in ("implementation", "seed", "mode", "label", "hash_seed", "query_delay_ms", "single")}
        result = run_case(spec, args.output_root, role="observed_case_development_regression", timeout_s=args.timeout_s)
        result = {key: result[key] for key in ("passed", "wall_s", "checks", "semantic_sha256", "cleanup_unconfirmed") if key in result}
    elif args.command == "freeze":
        if not (1 <= args.truth_layouts <= 100 and 1 <= args.rgb_physical_layouts <= 100):
            parser.error("Both layout counts must be in [1,100]")
        result = freeze(args)
    elif args.command == "verify":
        result = verify(args.protocol)
    else:
        result = holdout(args)
    print(json.dumps(result, ensure_ascii=True, indent=2), flush=True)
    if result.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
