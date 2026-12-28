"""In-memory full controlled artifact graph; no simulation or live-graph hash.

The immutable original prefix and preregistered plan are read as fixtures.
Every second-execution native/wrapper output is SYNTHETIC and exists only in
memory. No active controlled output directory is read or written by this test.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import io
from pathlib import Path
from unittest.mock import patch
import zipfile

import controlled_validation_r5_v2 as guard
import package_release_r5 as publisher
import report_release_r5 as reporter
import validate_r5_publication as legacy
import validate_ub4_r4_runner as baseline_reports
import validate_ub4_r5_runner as candidate_reports


class Fixture:
    def __init__(self, *, baseline_failure=False):
        self.files, self.native, self.outer = {}, [], []
        root = publisher.ROOT
        self.plan_name = publisher.CONTROLLED_V2_PLAN
        self.plan = json.loads((root / self.plan_name).read_text(encoding="utf-8-sig"))
        self.protocol_name = self.plan["reference_protocol"]
        self.protocol = json.loads((root / self.protocol_name).read_text(encoding="utf-8-sig"))
        ledger_name = self.plan["original_interruption_ledger"]
        ledger = json.loads((root / ledger_name).read_text(encoding="utf-8-sig"))
        names = set(self.plan["reference_original_artifact_sha256"]) | set(self.plan["guard_source_sha256"]) | set(self.plan["preflight_input_sha256"])
        names.update((ledger_name, ledger["snapshot_progress"]["path"], publisher.RUNNER_SOURCE))
        for name in names:
            self.files[name] = (root / name).read_bytes()
        for item in ledger["completed_cases"]:
            layout = item["native_result"]["initial_layout_cache"]
            self.files[layout["relative_path"]] = (root / layout["relative_path"]).read_bytes()
        self.files[self.plan_name] = (root / self.plan_name).read_bytes()
        self.directory = self.plan_name.rsplit("/", 1)[0]
        self.awake = {"request_succeeded": True, "clear_succeeded": True, "same_thread_clear": True}
        original = guard.partial_original_bindings(self.plan, self.read, self.digest, self.exists)
        self.bound = dict(original["original_cache_sha256_by_seed"])
        layouts = {}
        for item in ledger["completed_cases"]:
            row = item["native_result"]
            layouts[str(row["spec"]["seed"])] = deepcopy(row["initial_layout_cache"])
        failed_once = False
        for index, spec in enumerate(self.plan["cases"]):
            seed = str(spec["seed"])
            after = deepcopy(layouts.get(seed))
            if after is None:
                name = "output/research/data/layout_cache_v2/SYNTHETIC_CONTROLLED_" + seed + ".json"
                self.put(name, {"fixture_only": True, "seed": spec["seed"]})
                after = {"present": True, "seed": spec["seed"], "relative_path": name, "sha256": self.digest(name)}
            before = deepcopy(layouts.get(seed, {"present": False, "sha256": None, "relative_path": after["relative_path"]}))
            layouts[seed] = deepcopy(after)
            fail = baseline_failure and not failed_once and spec["implementation"] == "r2" and spec["mode"] == "rgb_physical"
            failed_once |= fail
            self.make_case(index, spec, before, after, fail)
        self.finish()

    def put(self, name, value):
        self.files[name] = legacy.encoded(value)

    def read(self, name):
        return json.loads(self.files[name].decode("utf-8-sig"))

    def digest(self, name):
        return legacy.digest_bytes(self.files[name])

    def exists(self, name):
        return name in self.files

    def make_case(self, index, spec, before, after, fail):
        label = spec["label"]
        prefix = self.directory + "/cases/" + label
        outer_prefix = self.directory + "/outer/" + label
        native_pid, wrapper_pid = 30000 + index, 20000 + index
        token = "SYNTHETIC_NATIVE_" + str(index)
        expected = {"role": guard.ROLE, "protocol_sha256": self.digest(self.protocol_name), **spec}
        handshake = {"worker_pid": native_pid, "worker_parent_pid": wrapper_pid, "run_token": token,
            "binding": expected, "validation_runner_sha256": self.protocol["source_sha256"][publisher.RUNNER_SOURCE],
            "python_executable": "SYNTHETIC_PYTHON", "python_prefix": "SYNTHETIC_PREFIX"}
        self.put(prefix + ".handshake.json", handshake)
        raw = candidate_reports.candidate_report() if spec["implementation"] == "r3" else baseline_reports.truth_report()
        raw["seed"] = spec["seed"]
        if spec["mode"] == "rgb_physical":
            raw.update(perception_mode="rgb_closed_loop", transport="contact_friction_only_after_probe_lift",
                ub4_r3_rgb_recovery={"unresolved_observation_count": 0, "truth_used_for_RGB_correction": False,
                    "cached_timestamp_policy": "original_measurement_time_not_request_time"},
                control_observation={"truth_xy_used_in_rgb_control": False, "records": [
                    {"color": color, "valid": True, "source": "fixed_rgb", "timestamp_s": 10.,
                        "measurement_timestamp_s": 10., "request_timestamp_s": 10., "confidence": 1.,
                        "xy_m": [.1, .2], "is_cached_estimate": False, "is_current_RGB_measurement": True}
                    for color in ("red", "blue", "yellow")]})
        if fail:
            raw["summary"]["successes"] = 2
            raw["trials"][0]["success"] = False
        raw["dynamics"] = {"SYNTHETIC_NOT_PHYSICS": 1.}
        raw["r3_validation_identity"] = {**expected, "worker_pid": native_pid, "worker_parent_pid": wrapper_pid,
            "run_token": token, "handshake_sha256": self.digest(prefix + ".handshake.json"),
            "python_executable": "SYNTHETIC_PYTHON", "python_prefix": "SYNTHETIC_PREFIX",
            "implementation_file": "C:/SYNTHETIC/" + publisher.validation.IMPLEMENTATION_MAPPING[spec["implementation"]] + ".py",
            "initial_layout_cache": after}
        self.put(prefix + ".json", raw)
        self.files[prefix + ".log"] = b"SYNTHETIC_NO_ROBOT_EXECUTION\n"
        self.put(prefix + ".started.json", {"spec": spec, "role": guard.ROLE, "run_token": token,
            "protocol_sha256": self.digest(self.protocol_name), "source_sha256": self.protocol["source_sha256"],
            "layout_cache_before": before, "handshake_path": prefix + ".handshake.json", "launcher_pid": native_pid})
        checks = publisher.validation.report_checks(raw, spec["mode"], 3, spec["implementation"])
        checks.update({name: True for name in guard.NATIVE_SUPERVISION_CHECKS})
        native = {"spec": spec, "role": guard.ROLE, "protocol_sha256": self.digest(self.protocol_name),
            "launcher_pid": native_pid, "worker_pid": native_pid, "run_token": token, "worker_handshake": handshake,
            "handshake_sha256": self.digest(prefix + ".handshake.json"), "summary": raw["summary"],
            "returncode": 0, "timed_out": False, "wall_s": 1., "source_unchanged": True, "report_present": True,
            "report_processing_valid": True, "cleanup_unconfirmed": False, "log_sha256": self.digest(prefix + ".log"),
            "report_sha256": self.digest(prefix + ".json"), "checks": checks, "passed": not fail, "task_complete": not fail,
            "safety_checks_passed": True, "R5_annotation_valid": True, "initial_layout_cache": after,
            "navigation_recovery": raw.get("ub4_r5_navigation_recovery"),
            "refined_exit_execution": (raw.get("planning") or {}).get("refined_exit_execution"),
            "semantic_sha256": legacy.digest_bytes(json.dumps(publisher.validation.semantic_payload(raw), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()),
            "decision_physics_sha256": legacy.digest_bytes(json.dumps(publisher.validation.decision_physics_payload(raw), sort_keys=True, ensure_ascii=False, allow_nan=False).encode())}
        self.put(prefix + ".result.json", native)
        request = {"outer_token": "SYNTHETIC_OUTER_" + str(index), "spec": spec, "plan_sha256": self.digest(self.plan_name),
            "guard_sha256": self.plan["guard_source_sha256"], "reference_protocol_sha256": self.digest(self.protocol_name)}
        self.put(outer_prefix + ".request.json", request)
        wrapper = {"outer_token": request["outer_token"], "spec": spec, "worker_pid": wrapper_pid, "worker_parent_pid": 1000,
            "python_executable": "SYNTHETIC_PYTHON", "python_prefix": "SYNTHETIC_PREFIX",
            "guard_sha256": self.plan["guard_source_sha256"], "plan_sha256": self.digest(self.plan_name),
            "request_sha256": guard.object_sha(request)}
        self.put(outer_prefix + ".wrapper.handshake.json", wrapper)
        completion = {"outer_token": request["outer_token"], "spec": spec,
            "wrapper_handshake_sha256": guard.object_sha(wrapper), "native_result_sha256": self.digest(prefix + ".result.json"),
            "owned_children": [{"launcher_pid": native_pid, "run_token": token, "launcher_exited": True}],
            "native_launch_attempt_count": 1, "cleanup_confirmed": True,
            "native_owned_handshake_bound": True, "native_worker_alive_after_launcher_exit": False}
        self.put(outer_prefix + ".wrapper.complete.json", completion)
        self.files[outer_prefix + ".wrapper.log"] = b"SYNTHETIC_NO_PROCESS_EXECUTION\n"
        native_checks = guard.native_supervision_checks(native, completion)
        cache = guard.check_layout_before(spec, before, self.bound) and guard.bind_layout_after(spec, after, native, self.bound)
        row = {"spec": spec, "role": guard.ROLE, "reference_protocol_sha256": self.digest(self.protocol_name),
            "outer_supervision": {"launcher_pid": wrapper_pid, "launcher_returncode": 0, "elapsed_s": 2.,
                "budget_s": 1800., "exception": None, "outer_timed_out": False, "strict_wall_passed": True},
            "wrapper_binding_checks": guard.wrapper_binding_checks(wrapper, completion, request, wrapper_pid,
                python_executable="SYNTHETIC_PYTHON", python_prefix="SYNTHETIC_PREFIX"),
            "native_result_present": True, "native_result_relative_path": "cases/" + label + ".result.json",
            "native_result_sha256": self.digest(prefix + ".result.json"), "native_result_identity": True,
            "native_supervision_checks": native_checks, "native_passed": native["passed"], "native_wall_s": 1.,
            "strict_wall_passed": True, "source_and_guard_unchanged": True, "cleanup_confirmed": True,
            "cleanup_unconfirmed": False, "supervision_passed": all(native_checks.values()) and cache,
            "passed": native["passed"] and all(native_checks.values()) and cache, "metadata_errors": [],
            "wrapper_handshake_sha256": self.digest(outer_prefix + ".wrapper.handshake.json"),
            "wrapper_completion_sha256": self.digest(outer_prefix + ".wrapper.complete.json"),
            "layout_before": before, "layout_after": after, "mixed_cache_input_binding_passed": cache,
            "prelaunch_cache_matches_native_start": True, "bound_layout_cache_sha256": self.bound.get(str(spec["seed"])),
            "cache_execution_condition": "warm_restore" if before["present"] else "cold_generation_in_worker_budget",
            "execution_exposure_kind": "repeat_completed_native" if index < 11 else "repeat_interrupted_native" if index == 11 else "first_native_execution_of_fixed_protocol_case"}
        self.native.append(native)
        self.outer.append(row)
        self.put(outer_prefix + ".outer.result.json", row)

    def finish(self):
        aggregate = publisher.validation.aggregate({**self.protocol, "role": guard.ROLE}, self.native, {"passed": True})
        checks = guard.controlled_qualification_checks(self.plan, self.outer, aggregate, self.awake, True, self.bound)
        total_checks = {**checks, "all_native_cases_passed": all(row["passed"] for row in self.native)}
        summary = {"schema_version": 2, "role": guard.ROLE, "reference_protocol_sha256": self.digest(self.protocol_name),
            "replay_plan_sha256": self.digest(self.plan_name),
            "reference_original_formal_artifact_graph_sha256": self.plan["reference_original_formal_artifact_graph_sha256"],
            "reference_original_formal_artifact_count": self.plan["reference_original_formal_artifact_count"],
            "expected_case_count": 24, "completed_case_count": len(self.outer), "native_result_count": len(self.native),
            "native_passed_count": sum(row["passed"] for row in self.native), "strict_wall_passed_count": len(self.outer),
            "supervision_passed_count": sum(row["supervision_passed"] for row in self.outer),
            "strict_case_passed_count": sum(row["passed"] for row in self.outer),
            "candidate_controlled_qualification_checks": checks, "candidate_controlled_qualification_passed": all(checks.values()),
            "checks": total_checks, "passed": all(total_checks.values()), "keep_awake": self.awake,
            "cases": self.outer, "frozen_native_aggregate": aggregate, "mixed_cache_binding": guard.mixed_cache_summary(self.bound, self.outer),
            "original_native_complete": False, "original_native_qualification_passed": None, "original_strict_wall_gate_observed_failure": True}
        self.put(self.directory + "/summary.json", summary)
        self.put(self.directory + "/progress.json", {"role": guard.ROLE, "rows": self.outer, "complete": len(self.outer) == 24,
            "reference_protocol_sha256": self.digest(self.protocol_name), "replay_plan_sha256": self.digest(self.plan_name),
            "keep_awake": self.awake, "bound_layout_cache_sha256_by_seed": self.bound})

    def check(self):
        return publisher.controlled_validation_v2_bindings(self.plan_name, self.read, self.digest, self.exists, self.files)


def archive_check(fixture, *, manifest_change=None, content_change=None):
    """Verify an in-memory ZIP, not a release build or a live directory scan."""
    files = dict(fixture.files)
    queue = list(files)
    seen = set()
    def cache_edges(value):
        if isinstance(value, dict):
            if isinstance(value.get("relative_path"), str) and isinstance(value.get("sha256"), str):
                yield value["relative_path"], value["sha256"], "cache-input"
            for item in value.values():
                yield from cache_edges(item)
        elif isinstance(value, list):
            for item in value:
                yield from cache_edges(item)
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        if not name.endswith(".json"):
            continue
        value = json.loads(files[name].decode("utf-8-sig"))
        edges = list(publisher.archive_tools.declared_hashes(value)) + list(cache_edges(value))
        for relative, expected, _ in edges:
            if relative not in files:
                # These are immutable preregistration/parent dependencies;
                # synthetic new execution records already exist in memory.
                if relative.startswith(fixture.directory + "/"):
                    raise ValueError("No synthetic dependency may fall back to active output files")
                files[relative] = (publisher.ROOT / relative).read_bytes()
                queue.append(relative)
            if legacy.digest_bytes(files[relative]) != expected:
                raise ValueError("Fixture dependency differs before archive construction: " + relative)
    read = lambda name: json.loads(files[name].decode("utf-8-sig"))
    digest = lambda name: legacy.digest_bytes(files[name])
    exists = lambda name: name in files
    original = publisher.interrupted_original_bindings(fixture.protocol_name, publisher.INTERRUPTION_LEDGER, read, digest, exists, files)
    controlled = publisher.controlled_validation_v2_bindings(fixture.plan_name, read, digest, exists, files)
    controlled["status"] = "completed"
    prefix = fixture.protocol_name.rsplit("/", 1)[0] + "/"
    graph = {name: digest(name) for name in sorted(files) if name.startswith(prefix)}
    manifest = {"release": "U-B4.9-R5", "validation_runner_source": publisher.RUNNER_SOURCE,
        "candidate_engine_alias": "r3", "baseline_engine_alias": "r2", "implementation_mapping": publisher.validation.IMPLEMENTATION_MAPPING,
        "qualification_protocol": fixture.protocol_name, "qualification_protocol_sha256": digest(fixture.protocol_name),
        "qualification_complete": False, "qualification_passed": None,
        "qualification_field_scope": "original_frozen_native_summary_only_not_effective_release_promotion",
        "independent_runtime_budget": publisher.runtime_budget_record(fixture.protocol_name, read),
        "controlled_fixed24_replay": controlled, "original_interruption": original,
        "qualification_formal_artifact_count": len(graph), "qualification_formal_artifact_graph_sha256": guard.object_sha(graph),
        "preserved_R3_protocol": publisher.R3_PROTOCOL_NAME, "preserved_R3_protocol_sha256": publisher.validation.parent.R3_PROTOCOL_SHA256,
        "preserved_R3_artifact_count": publisher.validation.parent.R3_ARTIFACT_COUNT,
        "preserved_R3_artifact_graph_sha256": publisher.validation.parent.R3_ARTIFACT_GRAPH_SHA256,
        "preserved_R4_protocol": publisher.R4_PROTOCOL_NAME, "preserved_R4_protocol_sha256": publisher.validation.R4_PROTOCOL_SHA256,
        "preserved_R4_artifact_count": publisher.validation.R4_ARTIFACT_COUNT,
        "preserved_R4_artifact_graph_sha256": publisher.validation.R4_ARTIFACT_GRAPH_SHA256,
        "historical_provenance_json": [], "opaque_formal_invalid_reports": [],
        "installed_venv_included": False, "legacy_release_archives_embedded": False,
        "R4_post_archive_summary_and_isolated_audit_not_recursively_included": True,
        "offline_windows_cp314_wheels_included": False}
    if content_change:
        content_change(files)
    manifest.update(files={name: {"sha256": legacy.digest_bytes(value), "bytes": len(value)} for name, value in files.items()},
        file_count=len(files), payload_bytes=sum(len(value) for value in files.values()))
    if manifest_change:
        manifest_change(manifest)
    files[publisher.archive_tools.INDEX_NAME] = legacy.encoded(manifest)
    memory = io.BytesIO()
    original_zip = zipfile.ZipFile
    # Wheels/source snapshots are already compressed. A valid stored ZIP
    # exercises the same verifier without spending rollout CPU recompressing
    # hundreds of megabytes for each negative fixture.
    with original_zip(memory, "w", zipfile.ZIP_STORED) as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    payload = memory.getvalue()
    with patch.object(publisher.zipfile, "ZipFile", side_effect=lambda *a, **k: original_zip(io.BytesIO(payload), "r")), \
            patch.object(publisher.validation, "sha", return_value=legacy.digest_bytes(payload)):
        return publisher.verify_archive(Path("SYNTHETIC_IN_MEMORY_INTERRUPTED_R5_V2.zip"))


def run():
    checks, details = {}, {}
    fixture = Fixture()
    valid = fixture.check()
    checks["full_synthetic24_graph_with_actual_sealed_original_and_mixed_cache_binds"] = valid["complete"] and valid["candidate_controlled_qualification_passed"]
    failed = Fixture(baseline_failure=True).check()
    checks["baseline_task_failure_does_not_falsely_fail_candidate_supervision"] = failed["candidate_controlled_qualification_passed"] and not failed["all24_total_passed_observation"]
    before = {"dynamics": {"layout_cache_status": "generated_and_cached"}, "summary": {"simulated_task_s": 10.}}
    after = {"dynamics": {"layout_cache_status": "restored"}, "summary": {"simulated_task_s": 10.}}
    cache_diff = reporter.recorded_payload_differences(before, after)
    checks["full_payload_comparison_keeps_cache_status_difference"] = cache_diff["difference_count"] == 1 and cache_diff["differences"][0]["path"] == "/dynamics/layout_cache_status"
    after["summary"]["simulated_task_s"] = 11.
    physics_diff = reporter.recorded_payload_differences(before, after)
    checks["full_payload_comparison_cannot_normalize_away_physics_change"] = (physics_diff["difference_count"] == 2 and
        any(item["path"] == "/summary/simulated_task_s" for item in physics_diff["differences"]) and
        reporter.recorded_payload_differences({"x": -0.}, {"x": 0.})["difference_count"] == 1)
    def negative(name, change):
        altered = deepcopy(fixture)
        change(altered)
        checks[name], details[name] = legacy.rejected(altered.check)
    def mutate_json(f, name, change):
        value = f.read(name); change(value); f.put(name, value)
    prefix = fixture.directory + "/outer/" + fixture.plan["cases"][0]["label"]
    native_prefix = fixture.directory + "/cases/" + fixture.plan["cases"][0]["label"]
    negative("original_partial_bytes_changed_rejected", lambda f: f.files.__setitem__(f.protocol_name, f.files[f.protocol_name] + b" "))
    negative("invented_original_final_summary_rejected", lambda f: f.put(f.protocol_name.rsplit("/", 1)[0] + "/summary.json", {"passed": True}))
    negative("changed_fixed_spec_order_rejected", lambda f: mutate_json(f, f.plan_name, lambda value: value["cases"].reverse()))
    negative("semantically_same_plan_with_different_byte_SHA_rejected", lambda f: f.files.__setitem__(f.plan_name, f.files[f.plan_name] + b" "))
    negative("wrong_wrapper_token_rejected", lambda f: mutate_json(f, prefix + ".wrapper.handshake.json", lambda value: value.update(outer_token="WRONG")))
    negative("changed_native_raw_bytes_rejected", lambda f: f.files.__setitem__(native_prefix + ".json", f.files[native_prefix + ".json"] + b" "))
    negative("changed_initial_warm_cache_SHA_rejected", lambda f: mutate_json(f, f.plan_name, lambda value: value["initial_layout_inputs"][0].update(expected_layout_cache_sha256="0" * 64)))
    negative("cold_input_cannot_be_prewarmed_in_plan", lambda f: mutate_json(f, f.plan_name, lambda value: value["initial_layout_inputs"][12].update(expected_layout_cache_sha256="0" * 64)))
    negative("summary_cannot_hide_failed_awake_clear", lambda f: mutate_json(f, f.directory + "/summary.json", lambda value: value["keep_awake"].update(clear_succeeded=False)))
    negative("summary_cannot_omit_first_execution_case", lambda f: mutate_json(f, f.directory + "/summary.json", lambda value: value["cases"].pop()))
    negative("outer_elapsed_over_budget_cannot_keep_pass", lambda f: mutate_json(f, prefix + ".outer.result.json", lambda value: value["outer_supervision"].update(elapsed_s=1800.0001)))
    negative("new_result_cannot_reclassify_original_as_completed", lambda f: mutate_json(f, f.directory + "/summary.json", lambda value: value.update(original_native_complete=True)))
    ledger_name = fixture.plan["original_interruption_ledger"]
    negative("typed_interrupted_exitcode_cannot_be_filled", lambda f: mutate_json(f, ledger_name, lambda value: value["case_statuses"][11]["native_unknowns"].update(native_exitcode=0)))
    negative("later_process_absence_cannot_become_unknown_but_claimed_clean", lambda f: mutate_json(f, ledger_name, lambda value: value["owned_process_observation"].update(status="unknown")))
    def consistent_wall_overrun(f):
        f.outer[0]["outer_supervision"]["elapsed_s"] = 1800.0001
        f.put(prefix + ".outer.result.json", f.outer[0])
        f.finish()
    negative("self_consistent_summary_cannot_hide_actual_outer_overrun", consistent_wall_overrun)
    cleared = deepcopy(fixture)
    cleared.awake["clear_succeeded"] = False
    cleared.finish()
    failed_clear = cleared.check()
    checks["accurately_reported_clear_failure_is_publishable_but_not_qualified"] = failed_clear["complete"] and not failed_clear["candidate_controlled_qualification_passed"]
    archived = archive_check(fixture)
    checks["full_in_memory_archive_validates_partial_original_and_controlled24"] = archived["passed"] and archived["original_native_qualification_passed"] is None
    for name, change in (
        ("archive_cannot_invent_original_qualification", lambda value: value.update(qualification_complete=True, qualification_passed=True)),
        ("archive_cannot_hide_interrupted_ledger", lambda value: value.update(original_interruption=None)),
        ("archive_cannot_claim_original_wall_qualification", lambda value: value["independent_runtime_budget"].update(combined_native_and_strict_wall_candidate_qualification_passed=True)),
        ("archive_cannot_misstate_controlled_qualification", lambda value: value["controlled_fixed24_replay"].update(candidate_controlled_qualification_passed=False)),
    ):
        checks[name], details[name] = legacy.rejected(lambda change=change: archive_check(fixture, manifest_change=change))
    return {"scope": "PURE_IN_MEMORY_FULL_CONTROLLED_V2_ARTIFACT_BINDINGS_NO_ROBOT_NO_LIVE_GRAPH_HASH",
        "passed": all(checks.values()), "checks": checks, "details": details,
        "fixture_only_native_and_outer_records": True, "original_and_active_controlled_files_modified": False,
        "postprocessing_source_sha256": {name: publisher.validation.sha(publisher.ROOT / name) for name in
            ("package_release_r5.py", "report_release_r5.py", Path(__file__).name)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = publisher.validation.project_path(args.output)
    if target.exists():
        raise FileExistsError("Preserve previous contract evidence")
    result = run()
    publisher.validation.save(target, result)
    print(json.dumps({"passed": result["passed"], "check_count": len(result["checks"]),
        "failed": [key for key, value in result["checks"].items() if not value]}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
