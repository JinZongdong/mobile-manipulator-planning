"""Pure in-memory R4 publication contracts; no simulation or new layouts."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import zipfile
from unittest.mock import patch

import package_release_r4 as publisher
import validate_publication_evidence as old_tests
import validation_ub4_r4 as validation

encoded, digest_bytes, rejected = old_tests.encoded, old_tests.digest_bytes, old_tests.rejected


class R3Fixture(old_tests.Fixture):
    protocol_name = publisher.R3_PROTOCOL_NAME
    directory = str(Path(protocol_name).parent).replace("\\", "/")


class Fixture(old_tests.Fixture):
    protocol_name = "output/research/ub4_r4/SYNTHETIC_PUBLICATION_FIXTURE/protocol.json"
    directory = str(Path(protocol_name).parent).replace("\\", "/")

    def __init__(self):
        super().__init__()
        self.files[publisher.RUNNER_SOURCE] = b"SYNTHETIC_R4_RUNNER_NOT_EXECUTABLE\n"
        self.protocol.update({"release": validation.RELEASE, "candidate_engine_alias": "r3",
            "implementation_mapping": validation.IMPLEMENTATION_MAPPING,
            "source_sha256": {name: self.digest(name) for name in ("validation_ub4_r3.py", publisher.RUNNER_SOURCE)}})
        self.put(self.protocol_name, self.protocol)
        self.protocol_hash = self.digest(self.protocol_name)
        for row in self.rows:
            prefix = self.prefix(row["spec"]["label"])
            row["protocol_sha256"] = self.protocol_hash
            started = self.read(prefix + ".started.json")
            started["protocol_sha256"] = self.protocol_hash
            started["source_sha256"] = self.protocol["source_sha256"]
            self.put(prefix + ".started.json", started)
            handshake = self.read(prefix + ".handshake.json")
            handshake["binding"]["protocol_sha256"] = self.protocol_hash
            handshake["validation_runner_sha256"] = self.digest(publisher.RUNNER_SOURCE)
            self.put(prefix + ".handshake.json", handshake)
            row["worker_handshake"], row["handshake_sha256"] = handshake, self.digest(prefix + ".handshake.json")
            raw = self.read(prefix + ".json")
            raw["r3_validation_identity"]["protocol_sha256"] = self.protocol_hash
            raw["r3_validation_identity"]["handshake_sha256"] = row["handshake_sha256"]
            if row["spec"]["implementation"] == "r3":
                raw.update({"report_schema_version": 19,
                    "software_variant": "ub4_9_r4_nominal_recovery_and_empty_hand_retraction",
                    "ub4_v9_release": {"version": "U-B4.9-R4"},
                    "ub4_r4_component_configuration": {"nominal_recovery_active": True, "final_failure_recovery_active": True},
                    "ub4_r4_observation_recovery": {"events": []}, "ub4_r4_final_failure_recovery": {"events": []}})
            self.store_raw(row, raw)
        self.commit()

    def store_raw(self, row, raw, *, digests=True):
        prefix = self.prefix(row["spec"]["label"])
        self.put(prefix + ".json", raw)
        row["report_sha256"] = self.digest(prefix + ".json")
        if digests:
            row["semantic_sha256"] = digest_bytes(json.dumps(validation.semantic_payload(raw),
                sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
            row["decision_physics_sha256"] = digest_bytes(json.dumps(validation.decision_physics_payload(raw),
                sort_keys=True, ensure_ascii=False, allow_nan=False).encode())

    def commit(self):
        for row in self.rows:
            self.put(self.prefix(row["spec"]["label"]) + ".result.json", row)
        self.put(self.directory + "/progress.json", {"complete": True, "role": self.role,
            "protocol_sha256": self.protocol_hash, "rows": self.rows})
        summary = validation.aggregate(self.protocol, self.rows, {"passed": True})
        summary["reference_protocol_sha256"] = self.protocol_hash
        self.put(self.directory + "/summary.json", summary)

    def check(self):
        return publisher.registered_evidence_bindings(self.protocol_name, self.read, self.digest,
            lambda name: name in self.files)


def archive_check(fixture, *, historical=(), corrupt=None, manifest_update=None, file_update=None):
    parent = R3Fixture()
    files = deepcopy(parent.files)
    for name, content in fixture.files.items():
        if name in files and files[name] != content:
            raise ValueError("Synthetic fixture source collision")
        files[name] = content
    if file_update:
        file_update(files)
    prefix = str(Path(parent.protocol_name).parent).replace("\\", "/") + "/"
    parent_graph = {name: digest_bytes(value) for name, value in sorted(parent.files.items()) if name.startswith(prefix)}
    parent_graph_sha = digest_bytes(json.dumps(parent_graph, sort_keys=True, separators=(",", ":")).encode())
    manifest = {"release": "U-B4.9-R4", "validation_runner_source": publisher.RUNNER_SOURCE,
        "candidate_engine_alias": "r3", "implementation_mapping": validation.IMPLEMENTATION_MAPPING,
        "files": {name: {"sha256": digest_bytes(value), "bytes": len(value)} for name, value in files.items()},
        "file_count": len(files), "payload_bytes": sum(len(value) for value in files.values()),
        "qualification_protocol": fixture.protocol_name, "qualification_protocol_sha256": fixture.protocol_hash,
        "qualification_complete": True, "qualification_passed": fixture.read(fixture.directory + "/summary.json")["passed"],
        "preserved_R3_protocol": parent.protocol_name, "preserved_R3_protocol_sha256": parent.protocol_hash,
        "preserved_R3_artifact_count": len(parent_graph), "preserved_R3_artifact_graph_sha256": parent_graph_sha,
        "historical_provenance_json": list(historical), "opaque_formal_invalid_reports": [],
        "installed_venv_included": False, "offline_windows_cp314_wheels_included": False}
    if manifest_update:
        manifest.update(manifest_update)
    if corrupt:
        files[corrupt] += b"ALTERED_AFTER_INDEX\n"
    files[publisher.archive_tools.INDEX_NAME] = encoded(manifest)
    memory = io.BytesIO()
    original_zip = zipfile.ZipFile
    with original_zip(memory, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    payload = memory.getvalue()
    # Only synthetic in-memory expected constants are substituted. The actual
    # frozen source and all 125 real R3 files are checked before and afterward.
    with patch.object(publisher.zipfile, "ZipFile", side_effect=lambda *a, **k: original_zip(io.BytesIO(payload), "r")), \
         patch.object(validation, "sha", return_value=digest_bytes(payload)), \
         patch.object(validation, "R3_PROTOCOL_SHA256", parent.protocol_hash), \
         patch.object(validation, "R3_ARTIFACT_COUNT", len(parent_graph)), \
         patch.object(validation, "R3_ARTIFACT_GRAPH_SHA256", parent_graph_sha):
        return publisher.verify_archive(Path("SYNTHETIC_IN_MEMORY_ONLY_R4.zip"))


def run():
    checks, details = {}, {}
    checks["actual_frozen_R3_69_sources_and_125_formal_files_preserved_before"] = validation.preserved_R3_identity()["passed"]
    old = old_tests.run()
    checks["all_original_R3_publication_negative_contracts_pass"] = old["passed"]
    fixture = Fixture()
    bindings, opaque = fixture.check()
    checks["R4_full_formal_binding_and_new_runner_key_valid"] = bindings.get(fixture.cache_name) == fixture.digest(fixture.cache_name) and not opaque

    def negative(name, mutate):
        case = Fixture()
        mutate(case)
        checks[name], details[name] = rejected(case.check)

    negative("altered_log_rejected", lambda f: f.files.__setitem__(f.prefix("fixture_r3") + ".log", b"CHANGED"))
    negative("repinned_old_R3_runner_hash_cannot_bind_R4", lambda f: f.update_handshake(1,
        {"validation_runner_sha256": f.digest("validation_ub4_r3.py")}))
    negative("repinned_wrong_token_cannot_bind_R4", lambda f: f.update_handshake(1, {"run_token": "WRONG"}))
    def partial_startup_source(f):
        name = f.prefix("fixture_r3") + ".started.json"
        started = f.read(name)
        started["source_sha256"] = {"validation_ub4_r3.py": f.digest("validation_ub4_r3.py")}
        f.put(name, started)
    negative("R4_startup_must_pin_full_closure_not_a_correct_subset", partial_startup_source)
    for field, value in (("report_schema_version", 18), ("software_variant", "ub4_9_r3_observation_and_exact_cache"),
                         ("ub4_v9_release", {"version": "U-B4.9-R3"}),
                         ("ub4_r4_component_configuration", {"nominal_recovery_active": False, "final_failure_recovery_active": True})):
        def mutate(f, field=field, value=value):
            raw = f.read(f.prefix("fixture_r3") + ".json")
            raw[field] = value
            f.store_raw(f.rows[1], raw)
            f.commit()
        negative("repinned_wrong_R4_" + field + "_cannot_pass", mutate)
    def change_raw(f):
        raw = f.read(f.prefix("fixture_r3") + ".json")
        raw["dynamics"]["synthetic_physics_metric"] = 999.
        f.store_raw(f.rows[1], raw, digests=False)
        f.commit()
    negative("repinned_raw_cannot_keep_old_derived_semantic_digests", change_raw)
    for field, value in (("returncode", 1), ("timed_out", True), ("source_unchanged", False),
                         ("report_processing_valid", False), ("cleanup_unconfirmed", True)):
        def mutate(f, field=field, value=value):
            f.rows[1][field] = value
            f.commit()
        negative("passing_R4_row_cannot_hide_" + field, mutate)
    def row_summary(f):
        f.rows[1]["summary"] = {**f.rows[1]["summary"], "simulated_task_s": 999.}
        f.commit()
    negative("R4_row_summary_must_be_recomputed_from_raw", row_summary)
    def summary_drift(f):
        name = f.directory + "/summary.json"
        summary = f.read(name)
        summary["passed"] = False
        f.put(name, summary)
    negative("R4_aggregate_must_follow_all_raw_case_outcomes", summary_drift)
    def progress_drift(f):
        name = f.directory + "/progress.json"
        progress = f.read(name)
        progress["rows"][0]["task_complete"] = False
        f.put(name, progress)
    negative("R4_progress_and_summary_must_match", progress_drift)
    checks["complete_dual_R3_R4_in_memory_archive_valid"] = archive_check(Fixture())["passed"]
    for name, kwargs in (
        ("package_wrong_release_rejected", {"manifest_update": {"release": "U-B4.9-R3"}}),
        ("package_old_runner_source_rejected", {"manifest_update": {"validation_runner_source": "validation_ub4_r3.py"}}),
        ("package_wrong_R3_fixed_graph_rejected", {"manifest_update": {"preserved_R3_artifact_graph_sha256": "0" * 64}}),
        ("R4_formal_cannot_be_historical_exemption", {"historical": [Fixture.protocol_name]}),
        ("R3_formal_cannot_be_historical_exemption", {"historical": [R3Fixture.protocol_name]}),
        ("package_cannot_misstate_actual_qualification", {"manifest_update": {"qualification_passed": False}}),
        ("indexed_raw_bytes_still_verified", {"corrupt": Fixture().prefix("fixture_r3") + ".json"}),
        ("installed_venv_not_allowed", {"file_update": lambda files: files.__setitem__("venv/Lib/site-packages/fake.py", b"NOT_ALLOWED")}),
        ("nested_old_release_zip_not_allowed", {"file_update": lambda files: files.__setitem__("old/UB4_9_R3_reproduction.zip", b"NOT_ALLOWED")}),
        ("zip_traversal_rejected", {"file_update": lambda files: files.__setitem__("../outside.txt", b"NOT_ALLOWED")}),
    ):
        checks[name], details[name] = rejected(lambda kwargs=kwargs: archive_check(Fixture(), **kwargs))
    historical = Fixture()
    name = "output/research/ub4_r4/development/SYNTHETIC_OLD_SOURCE.json"
    historical.put(name, {"source_sha256": {publisher.RUNNER_SOURCE: "0" * 64}, "role": "SYNTHETIC_EARLY_REVISION"})
    checks["historical_R4_dev_hash_is_not_claimed_as_final_source"] = archive_check(historical, historical=[name])["passed"]
    checks["historical_R4_dev_bytes_still_verified"], details["historical_R4_dev_bytes_still_verified"] = rejected(
        lambda: archive_check(historical, historical=[name], corrupt=name))
    checks["actual_frozen_R3_69_sources_and_125_formal_files_preserved_after"] = validation.preserved_R3_identity()["passed"]
    return {"scope": "PURE_IN_MEMORY_R4_PUBLICATION_CONTRACTS_NO_SIMULATION_NO_NEW_SEEDS",
        "fixtures_in_memory_only": True, "passed": all(checks.values()), "checks": checks, "details": details,
        "inherited_R3_publication_contract_count": len(old["checks"]), "inherited_R3_publication_passed": old["passed"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = validation.project_path(args.output)
    if target.exists():
        raise FileExistsError("Preserve prior publication component evidence")
    result = run()
    validation.save(target, result)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
