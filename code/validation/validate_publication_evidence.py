"""Pure synthetic publication-chain checks; no simulation or new layouts.

All protocol/case/source bodies below live only in memory and are explicitly
fixtures. The only filesystem write is the requested new component result.
This postprocessing test is not a new scientific test set.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import zipfile
from unittest.mock import patch

import package_ub4_r3 as publisher
import validation_ub4_r3 as validation


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


class Fixture:
    protocol_name = "output/research/ub4_r3/synthetic_publication_fixture/protocol.json"
    directory = str(Path(protocol_name).parent).replace("\\", "/")
    role = "SYNTHETIC_COMPONENT_FIXTURE_NOT_A_HOLDOUT"
    cache_name = "output/research/data/layout_cache_v2/SYNTHETIC_NOT_A_LAYOUT.json"

    def __init__(self):
        self.files = {"validation_ub4_r3.py": b"SYNTHETIC_SOURCE_NOT_EXECUTABLE\n",
                      self.cache_name: encoded({"role": self.role, "not_a_physical_layout": True})}
        runner_hash = self.digest("validation_ub4_r3.py")
        self.specs = [{"label": "fixture_" + method, "implementation": method,
                       "seed": 71011, "mode": "truth_assisted", "single": False,
                       "hash_seed": 0, "query_delay_ms": 0.} for method in ("r2", "r3")]
        bundle_name = self.directory + "/frozen_source_bundle.zip"
        self.files[bundle_name] = b"SYNTHETIC_BUNDLE_NOT_FOR_EXTRACTION\n"
        self.protocol = {"role": self.role, "cases": self.specs,
            "source_sha256": {"validation_ub4_r3.py": runner_hash},
            "source_bundle": bundle_name, "source_bundle_sha256": self.digest(bundle_name)}
        self.files[self.protocol_name] = encoded(self.protocol)
        self.protocol_hash = self.digest(self.protocol_name)
        self.rows = []
        for index, spec in enumerate(self.specs):
            prefix = self.prefix(spec["label"])
            token, launcher, actual = "SYNTHETIC_TOKEN_" + spec["label"], 100 + index, 200 + index
            binding = {"role": self.role, "protocol_sha256": self.protocol_hash, **spec}
            handshake = {"run_token": token, "worker_pid": actual,
                "worker_parent_pid": launcher, "python_executable": "C:/synthetic/python.exe",
                "python_prefix": "C:/synthetic", "validation_runner_sha256": runner_hash,
                "binding": binding}
            self.files[prefix + ".handshake.json"] = encoded(handshake)
            handshake_hash = self.digest(prefix + ".handshake.json")
            layout = {"present": True, "relative_path": self.cache_name,
                      "sha256": self.digest(self.cache_name), "cache_identity_valid": True}
            identity = {**binding, "run_token": token, "handshake_sha256": handshake_hash,
                "worker_pid": actual, "worker_parent_pid": launcher,
                "python_executable": handshake["python_executable"],
                "python_prefix": handshake["python_prefix"], "initial_layout_cache": layout}
            raw = {"seed": spec["seed"], "summary": {"successes": 3, "trials": 3,
                "persistent_contact_loss_event_count": 0, "payload_drop_event_count": 0,
                "max_predicted_safety_utilization": .6, "invalid_control_observation_count": 0,
                "task_planning_wall_time_s": 2., "simulated_task_s": 10.},
                "planning": {"execution_feedback": {"numerical_abort_count": 0},
                             "speed_contract": {"fault_count": 0}},
                "ub4_r2_manipulation_safety": {"numerical_abort_latched": False},
                "perception_mode": "ground_truth", "transport": "probe_lift_verified_then_assisted_constraint",
                "trials": [{"target_color": color, "success": True}
                           for color in ("red", "blue", "yellow")],
                "dynamics": {"synthetic_physics_metric": 1.},
                "r3_validation_identity": identity}
            self.files[prefix + ".json"] = encoded(raw)
            self.files[prefix + ".log"] = b"SYNTHETIC_WORKER_NOT_A_SIMULATION\n"
            started = {"spec": spec, "role": self.role, "protocol_sha256": self.protocol_hash,
                "run_token": token, "launcher_pid": launcher,
                "source_sha256": self.protocol["source_sha256"],
                "handshake_path": prefix + ".handshake.json"}
            self.files[prefix + ".started.json"] = encoded(started)
            row = {"spec": spec, "role": self.role, "protocol_sha256": self.protocol_hash,
                "launcher_pid": launcher, "worker_pid": actual, "run_token": token,
                "worker_handshake": handshake, "handshake_sha256": handshake_hash,
                "returncode": 0, "timed_out": False, "source_unchanged": True,
                "report_processing_valid": True,
                "report_present": True, "initial_layout_cache": layout,
                "log_sha256": self.digest(prefix + ".log"),
                "report_sha256": self.digest(prefix + ".json"),
                "summary": raw["summary"], "task_complete": True,
                "semantic_sha256": digest_bytes(json.dumps(validation.semantic_payload(raw),
                    sort_keys=True, ensure_ascii=False, allow_nan=False).encode()),
                "decision_physics_sha256": digest_bytes(json.dumps(validation.decision_physics_payload(raw),
                    sort_keys=True, ensure_ascii=False, allow_nan=False).encode()),
                "checks": validation.report_checks(raw, spec["mode"], implementation=spec["implementation"]),
                "safety_checks_passed": True, "passed": True}
            self.rows.append(row)
        self.commit()

    def prefix(self, label):
        return self.directory + "/cases/" + label

    def read(self, name):
        return json.loads(self.files[name].decode("utf-8"), parse_constant=validation.reject_constant)

    def put(self, name, value):
        self.files[name] = encoded(value)

    def digest(self, name):
        return digest_bytes(self.files[name])

    def commit(self):
        for row in self.rows:
            self.put(self.prefix(row["spec"]["label"]) + ".result.json", row)
        self.put(self.directory + "/progress.json", {"complete": True, "role": self.role,
            "protocol_sha256": self.protocol_hash, "rows": self.rows})
        summary = validation.aggregate(self.protocol, self.rows, {"passed": True})
        summary["reference_protocol_sha256"] = self.protocol_hash
        self.put(self.directory + "/summary.json", summary)

    def check(self):
        return publisher.registered_evidence_bindings(self.protocol_name,
            self.read, self.digest, lambda name: name in self.files)

    def update_handshake(self, row_index, update):
        row = self.rows[row_index]
        prefix = self.prefix(row["spec"]["label"])
        handshake = self.read(prefix + ".handshake.json")
        handshake.update(update)
        self.put(prefix + ".handshake.json", handshake)
        row["worker_handshake"] = handshake
        row["handshake_sha256"] = self.digest(prefix + ".handshake.json")
        raw = self.read(prefix + ".json")
        raw["r3_validation_identity"]["handshake_sha256"] = row["handshake_sha256"]
        self.put(prefix + ".json", raw)
        row["report_sha256"] = self.digest(prefix + ".json")
        self.commit()


def rejected(function):
    try:
        function()
        return False, "unexpectedly accepted"
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return True, f"{type(exc).__name__}: {exc}"


def archive_check(fixture, historical=(), opaque=(), corrupt=None):
    files = deepcopy(fixture.files)
    manifest = {"files": {name: {"sha256": digest_bytes(value), "bytes": len(value)}
                           for name, value in files.items()},
        "file_count": len(files), "qualification_protocol": fixture.protocol_name,
        "qualification_protocol_sha256": fixture.protocol_hash,
        "historical_provenance_json": list(historical),
        "opaque_formal_invalid_reports": list(opaque)}
    if corrupt:
        files[corrupt] += b"ALTERED_AFTER_INDEX\n"
    files[publisher.archive_tools.INDEX_NAME] = encoded(manifest)
    memory = io.BytesIO()
    original_zip = zipfile.ZipFile
    with original_zip(memory, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    payload = memory.getvalue()
    with patch.object(publisher.zipfile, "ZipFile", side_effect=lambda *a, **k:
                      original_zip(io.BytesIO(payload), "r")), \
         patch.object(validation, "sha", return_value=digest_bytes(payload)):
        return publisher.verify_archive(Path("SYNTHETIC_IN_MEMORY_ONLY.zip"))


def run():
    checks, details = {}, {}
    normal = Fixture()
    bindings, opaque = normal.check()
    checks["normal_protocol_and_windows_redirector_chain_valid"] = bindings.get(normal.cache_name) == normal.digest(normal.cache_name) and not opaque

    def negative(name, mutate):
        case = Fixture()
        mutate(case)
        okay, detail = rejected(case.check)
        checks[name] = okay
        details[name] = detail

    negative("altered_formal_log_rejected", lambda f: f.files.__setitem__(f.prefix("fixture_r3") + ".log", b"ALTERED"))
    negative("altered_result_rejected", lambda f: f.put(f.prefix("fixture_r3") + ".result.json", {"altered": True}))
    def progress_drift(f):
        path = f.directory + "/progress.json"
        value = f.read(path)
        value["rows"][0]["task_complete"] = False
        f.put(path, value)
    negative("progress_summary_drift_rejected", progress_drift)
    def summary_drift(f):
        path = f.directory + "/summary.json"
        value = f.read(path)
        value["passed"] = False
        f.put(path, value)
    negative("summary_aggregate_drift_rejected", summary_drift)
    def wrong_spec(f):
        f.rows[1]["spec"] = {**f.rows[1]["spec"], "seed": 71012}
        f.commit()
    negative("wrong_protocol_seed_spec_rejected", wrong_spec)
    negative("altered_raw_report_hash_rejected", lambda f: f.files.__setitem__(f.prefix("fixture_r3") + ".json", b"{}"))
    negative("altered_handshake_hash_rejected", lambda f: f.files.__setitem__(f.prefix("fixture_r3") + ".handshake.json", b"{}"))
    negative("repinned_wrong_handshake_token_rejected", lambda f: f.update_handshake(1, {"run_token": "WRONG"}))
    negative("repinned_wrong_pid_chain_rejected", lambda f: f.update_handshake(1, {"worker_pid": 999, "worker_parent_pid": 998}))
    negative("repinned_wrong_runner_hash_rejected", lambda f: f.update_handshake(1, {"validation_runner_sha256": "0" * 64}))
    def raw_seed(f):
        prefix = f.prefix("fixture_r3")
        raw = f.read(prefix + ".json")
        raw["seed"] += 1
        f.put(prefix + ".json", raw)
        f.rows[1]["report_sha256"] = f.digest(prefix + ".json")
        f.commit()
    negative("repinned_wrong_raw_seed_rejected", raw_seed)
    def raw_physics(f):
        prefix = f.prefix("fixture_r3")
        raw = f.read(prefix + ".json")
        raw["dynamics"]["synthetic_physics_metric"] = 999.
        f.put(prefix + ".json", raw)
        f.rows[1]["report_sha256"] = f.digest(prefix + ".json")
        f.commit()
    negative("repinned_raw_physics_cannot_keep_old_semantic_digests", raw_physics)
    def row_summary(f):
        f.rows[1]["summary"] = {**f.rows[1]["summary"], "simulated_task_s": 999.}
        f.commit()
    negative("row_summary_must_match_raw_report", row_summary)
    def bad_process(f):
        f.rows[1]["returncode"] = 1
        f.commit()
    negative("passing_row_cannot_have_nonzero_exit", bad_process)
    def timed_out(f):
        f.rows[1]["timed_out"] = True
        f.commit()
    negative("passing_row_cannot_have_timeout", timed_out)
    def changed_source(f):
        f.rows[1]["source_unchanged"] = False
        f.commit()
    negative("passing_row_cannot_have_source_drift", changed_source)
    def incomplete_processing(f):
        f.rows[1]["report_processing_valid"] = False
        f.commit()
    negative("passing_row_cannot_have_incomplete_report_processing", incomplete_processing)
    def bad_worker_field(f):
        f.rows[1]["worker_pid"] = 999
        f.commit()
    negative("row_worker_pid_must_match_handshake", bad_worker_field)
    def unsafe_raw(f):
        prefix = f.prefix("fixture_r3")
        raw = f.read(prefix + ".json")
        raw["planning"]["speed_contract"]["fault_count"] = 1
        f.put(prefix + ".json", raw)
        row = f.rows[1]
        row["report_sha256"] = f.digest(prefix + ".json")
        row["semantic_sha256"] = digest_bytes(json.dumps(validation.semantic_payload(raw),
            sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
        row["decision_physics_sha256"] = digest_bytes(json.dumps(validation.decision_physics_payload(raw),
            sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
        f.commit()
    negative("repinned_unsafe_raw_cannot_remain_a_passing_row", unsafe_raw)

    failed = Fixture()
    row = failed.rows[0]
    del failed.files[failed.prefix(row["spec"]["label"]) + ".json"]
    row.update({"report_present": False, "passed": False, "task_complete": False,
                "safety_checks_passed": False, "summary": None, "returncode": 1})
    row.pop("report_sha256")
    row.pop("semantic_sha256")
    row.pop("decision_physics_sha256")
    failed.commit()
    bindings, opaque = failed.check()
    checks["failed_no_report_case_still_returns_actual_cache_binding"] = bindings.get(failed.cache_name) == failed.digest(failed.cache_name)

    invalid = deepcopy(failed)
    row = invalid.rows[0]
    raw_path = invalid.prefix(row["spec"]["label"]) + ".json"
    invalid.files[raw_path] = b"SYNTHETIC_INVALID_JSON_NOT_A_REPORT"
    row.update({"report_present": True, "report_sha256": invalid.digest(raw_path),
                "invalid_report_error": "synthetic JSON parse failure"})
    invalid.commit()
    _, opaque = invalid.check()
    checks["invalid_raw_JSON_retained_as_explicit_failed_opaque_bytes"] = raw_path in opaque
    root_list = deepcopy(invalid)
    root_list.files[raw_path] = b"[]"
    root_list.rows[0]["report_sha256"] = root_list.digest(raw_path)
    root_list.rows[0]["invalid_report_error"] = "Report root must be a JSON object"
    root_list.commit()
    try:
        _, opaque = root_list.check()
        checks["invalid_raw_root_list_can_be_retained_as_failed_evidence"] = raw_path in opaque
    except (ValueError, TypeError, AttributeError, KeyError) as exc:
        checks["invalid_raw_root_list_can_be_retained_as_failed_evidence"] = False
        details["invalid_raw_root_list_can_be_retained_as_failed_evidence"] = repr(exc)

    checks["normal_in_memory_archive_verifies"] = archive_check(Fixture())["passed"]
    history = Fixture()
    historical_name = "output/research/ub4_r3/development/SYNTHETIC_EARLIER_REVISION.json"
    history.put(historical_name, {"role": history.role,
        "source_sha256": {"validation_ub4_r3.py": "0" * 64}})
    checks["historical_development_hash_does_not_bind_final_source"] = archive_check(history, [historical_name])["passed"]
    checks["same_old_hash_without_historical_exemption_rejected"], _ = rejected(lambda: archive_check(history))
    checks["historical_bytes_still_integrity_verified"], _ = rejected(
        lambda: archive_check(history, [historical_name], corrupt=historical_name))
    checks["formal_protocol_cannot_be_historical_exemption"], _ = rejected(
        lambda: archive_check(Fixture(), [Fixture.protocol_name]))
    checks["formal_case_cannot_be_historical_exemption"], _ = rejected(
        lambda: archive_check(Fixture(), [Fixture().prefix("fixture_r3") + ".result.json"]))
    checks["arbitrary_formal_file_cannot_be_opaque_exemption"], _ = rejected(
        lambda: archive_check(Fixture(), opaque=[Fixture.protocol_name]))
    return {"scope": "PURE_SYNTHETIC_PUBLICATION_CONTRACTS_NO_SIMULATION_NO_NEW_LAYOUTS",
        "fixtures_in_memory_only": True, "source_or_results_modified": False,
        "checks": checks, "details": details, "passed": all(checks.values())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve prior publication-contract evidence")
    payload = run()
    validation.save(validation.project_path(args.output), payload)
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
