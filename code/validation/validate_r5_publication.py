"""Pure in-memory R5 publication contracts; no rollout or fresh test seed."""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch
import zipfile

import package_release_r5 as publisher
import validate_r4_publication as old_tests
import validate_ub4_r4_runner as R4_reports
import validate_ub4_r5_runner as R5_reports
import validation_ub4_r5 as validation
import reproduce_published_package as reproducer
import report_release_r5 as reporter

encoded, digest_bytes, rejected = old_tests.encoded, old_tests.digest_bytes, old_tests.rejected


class R4Fixture(old_tests.Fixture):
    protocol_name = publisher.R4_PROTOCOL_NAME
    directory = str(Path(protocol_name).parent).replace("\\", "/")


class Fixture(old_tests.Fixture):
    protocol_name = "output/research/ub4_r5/SYNTHETIC_PUBLICATION_FIXTURE/protocol.json"
    directory = str(Path(protocol_name).parent).replace("\\", "/")

    def __init__(self):
        super().__init__()
        self.files[publisher.RUNNER_SOURCE] = b"SYNTHETIC_R5_RUNNER_NOT_EXECUTABLE\n"
        self.protocol.update({"release": validation.RELEASE, "candidate_engine_alias": "r3", "baseline_engine_alias": "r2",
            "implementation_mapping": validation.IMPLEMENTATION_MAPPING,
            "source_sha256": {name: self.digest(name) for name in ("validation_ub4_r3.py", "validation_ub4_r4.py", publisher.RUNNER_SOURCE)}})
        self.put(self.protocol_name, self.protocol)
        self.protocol_hash = self.digest(self.protocol_name)
        for row in self.rows:
            prefix = self.prefix(row["spec"]["label"])
            row["protocol_sha256"] = self.protocol_hash
            started = self.read(prefix + ".started.json")
            started["protocol_sha256"], started["source_sha256"] = self.protocol_hash, self.protocol["source_sha256"]
            self.put(prefix + ".started.json", started)
            handshake = self.read(prefix + ".handshake.json")
            handshake["binding"]["protocol_sha256"], handshake["validation_runner_sha256"] = self.protocol_hash, self.digest(publisher.RUNNER_SOURCE)
            self.put(prefix + ".handshake.json", handshake)
            row["worker_handshake"], row["handshake_sha256"] = handshake, self.digest(prefix + ".handshake.json")
            identity = self.read(prefix + ".json")["r3_validation_identity"]
            identity["protocol_sha256"], identity["handshake_sha256"] = self.protocol_hash, row["handshake_sha256"]
            module = validation.IMPLEMENTATION_MAPPING[row["spec"]["implementation"]]
            identity["implementation_file"] = "C:/SYNTHETIC_NOT_EXECUTABLE/" + module + ".py"
            raw = R5_reports.candidate_report() if row["spec"]["implementation"] == "r3" else R4_reports.truth_report()
            raw["dynamics"] = {"synthetic_physics_metric": 1.}
            raw["r3_validation_identity"] = identity
            row.update({"navigation_recovery": raw.get("ub4_r5_navigation_recovery"), "R5_annotation_valid": True,
                "refined_exit_execution": (raw.get("planning") or {}).get("refined_exit_execution"),
                "cleanup_unconfirmed": False, "summary": raw.get("summary"),
                "checks": validation.report_checks(raw, row["spec"]["mode"], 3, row["spec"]["implementation"])})
            self.store_raw(row, raw)
        self.commit()

    def store_raw(self, row, raw, *, digests=True):
        prefix = self.prefix(row["spec"]["label"])
        self.put(prefix + ".json", raw)
        row["report_sha256"] = self.digest(prefix + ".json")
        if digests:
            row["semantic_sha256"] = digest_bytes(json.dumps(validation.semantic_payload(raw), sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
            row["decision_physics_sha256"] = digest_bytes(json.dumps(validation.decision_physics_payload(raw), sort_keys=True, ensure_ascii=False, allow_nan=False).encode())

    def commit(self):
        for row in self.rows:
            self.put(self.prefix(row["spec"]["label"]) + ".result.json", row)
        self.put(self.directory + "/progress.json", {"complete": True, "role": self.role,
            "protocol_sha256": self.protocol_hash, "rows": self.rows})
        summary = validation.aggregate(self.protocol, self.rows, {"passed": True})
        summary["reference_protocol_sha256"] = self.protocol_hash
        self.put(self.directory + "/summary.json", summary)

    def check(self):
        return publisher.registered_evidence_bindings(self.protocol_name, self.read, self.digest, lambda name: name in self.files)


def graph(files, protocol_name):
    prefix = str(Path(protocol_name).parent).replace("\\", "/") + "/"
    selected = {name: digest_bytes(value) for name, value in sorted(files.items()) if name.startswith(prefix)}
    return selected, digest_bytes(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode())


def archive_check(fixture, *, historical=(), manifest_update=None, file_update=None, corrupt=None):
    r3, r4 = old_tests.R3Fixture(), R4Fixture()
    files = {}
    for record in (r3, r4, fixture):
        for name, value in record.files.items():
            if name in files and files[name] != value:
                raise ValueError("Conflicting synthetic parent file")
            files[name] = value
    if file_update:
        file_update(files)
    graph3, sha3 = graph(r3.files, r3.protocol_name)
    graph4, sha4 = graph(r4.files, r4.protocol_name)
    graph5, sha5 = graph(files, fixture.protocol_name)
    manifest = {"release": "U-B4.9-R5", "validation_runner_source": publisher.RUNNER_SOURCE,
        "candidate_engine_alias": "r3", "baseline_engine_alias": "r2", "implementation_mapping": validation.IMPLEMENTATION_MAPPING,
        "qualification_protocol": fixture.protocol_name, "qualification_protocol_sha256": fixture.protocol_hash,
        "qualification_complete": True, "qualification_passed": fixture.read(fixture.directory + "/summary.json")["passed"],
        "qualification_field_scope": "original_frozen_native_summary_only_not_effective_release_promotion",
        "independent_runtime_budget": publisher.runtime_budget_record(fixture.protocol_name, fixture.read),
        "controlled_fixed24_replay": {"status": "not_performed", "candidate_controlled_qualification_passed": False,
            "original_run_not_requalified": True, "new_independent_layout_count": 0},
        "qualification_formal_artifact_count": len(graph5), "qualification_formal_artifact_graph_sha256": sha5,
        "preserved_R3_protocol": r3.protocol_name, "preserved_R3_protocol_sha256": r3.protocol_hash,
        "preserved_R3_artifact_count": len(graph3), "preserved_R3_artifact_graph_sha256": sha3,
        "preserved_R4_protocol": r4.protocol_name, "preserved_R4_protocol_sha256": r4.protocol_hash,
        "preserved_R4_artifact_count": len(graph4), "preserved_R4_artifact_graph_sha256": sha4,
        "files": {name: {"sha256": digest_bytes(value), "bytes": len(value)} for name, value in files.items()},
        "file_count": len(files), "payload_bytes": sum(len(value) for value in files.values()),
        "historical_provenance_json": list(historical), "opaque_formal_invalid_reports": [],
        "R4_post_archive_summary_and_isolated_audit_not_recursively_included": True,
        "legacy_release_archives_embedded": False, "installed_venv_included": False, "offline_windows_cp314_wheels_included": False}
    if manifest_update:
        manifest.update(manifest_update)
    if corrupt:
        files[corrupt] += b"SYNTHETIC_CORRUPTION_AFTER_INDEX\n"
    files[publisher.archive_tools.INDEX_NAME] = encoded(manifest)
    memory = io.BytesIO()
    original = zipfile.ZipFile
    with original(memory, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    payload = memory.getvalue()
    with patch.object(publisher.zipfile, "ZipFile", side_effect=lambda *a, **k: original(io.BytesIO(payload), "r")), \
         patch.object(validation, "sha", return_value=digest_bytes(payload)), \
         patch.object(validation.parent, "R3_PROTOCOL_SHA256", r3.protocol_hash), \
         patch.object(validation.parent, "R3_ARTIFACT_COUNT", len(graph3)), \
         patch.object(validation.parent, "R3_ARTIFACT_GRAPH_SHA256", sha3), \
         patch.object(validation, "R4_PROTOCOL_SHA256", r4.protocol_hash), \
         patch.object(validation, "R4_ARTIFACT_COUNT", len(graph4)), \
         patch.object(validation, "R4_ARTIFACT_GRAPH_SHA256", sha4):
        return publisher.verify_archive(Path("SYNTHETIC_IN_MEMORY_R5_ONLY.zip"))


def run():
    checks, details = {}, {}
    checks["actual_R3_R4_frozen_graphs_preserved_before"] = validation.preserved_R4_identity()["passed"]
    old = old_tests.run()
    checks["all_original_R4_and_R3_publication_contracts_pass"] = old["passed"]
    fixture = Fixture()
    caches, opaque = fixture.check()
    checks["normal_R5_full_graph_with_actual_R4_baseline_and_R5_runner_valid"] = caches[fixture.cache_name] == fixture.digest(fixture.cache_name) and not opaque
    def negative(name, change):
        case = Fixture()
        change(case)
        checks[name], details[name] = rejected(case.check)
    negative("old_R4_runner_digest_cannot_bind_R5", lambda f: f.update_handshake(1, {"validation_runner_sha256": f.digest("validation_ub4_r4.py")}))
    for field, value in (("returncode", 1), ("timed_out", True), ("source_unchanged", False),
        ("report_processing_valid", False), ("R5_annotation_valid", False)):
        def change(f, field=field, value=value):
            f.rows[1][field] = value
            f.commit()
        negative("passing_row_cannot_hide_" + field, change)
    def wrong_module(f):
        raw = f.read(f.prefix("fixture_r3") + ".json")
        raw["r3_validation_identity"]["implementation_file"] = "C:/synthetic/main_ub4_9_r4.py"
        f.store_raw(f.rows[1], raw)
        f.commit()
    negative("R5_metadata_cannot_hide_actual_R4_module", wrong_module)
    def wrong_nav_annotation(f):
        f.rows[1]["navigation_recovery"] = None
        f.commit()
    negative("row_annotation_must_match_raw_navigation_evidence", wrong_nav_annotation)
    def wrong_exit_annotation(f):
        f.rows[1]["refined_exit_execution"] = None
        f.commit()
    negative("row_annotation_must_match_raw_protected_execution_evidence", wrong_exit_annotation)
    def old_baseline(f):
        raw = f.read(f.prefix("fixture_r2") + ".json")
        raw.update({"report_schema_version": 17, "software_variant": "old_R2", "ub4_v9_release": {"version": "U-B4.9-R2"}})
        f.store_raw(f.rows[0], raw)
        f.commit()
    negative("alias_r2_baseline_cannot_be_old_actual_R2", old_baseline)
    def changed_raw(f):
        raw = f.read(f.prefix("fixture_r3") + ".json")
        raw["dynamics"]["synthetic_physics_metric"] = 999.
        f.store_raw(f.rows[1], raw, digests=False)
        f.commit()
    negative("repinned_raw_still_requires_recomputed_derived_digests", changed_raw)
    failed = Fixture()
    failed.rows[1].update(passed=False, safety_checks_passed=False, R5_annotation_valid=False,
        R5_annotation_error="synthetic late annotation error")
    failed.rows[1].pop("navigation_recovery")
    failed.commit()
    caches, opaque = failed.check()
    checks["failed_annotation_evidence_is_retained_not_rewritten_as_pass"] = bool(caches) and not opaque and failed.read(failed.directory + "/summary.json")["passed"] is False
    checks["full_R3_R4_R5_in_memory_archive_valid"] = archive_check(Fixture())["passed"]
    for name, kwargs in (
        ("wrong_release_rejected", {"manifest_update": {"release": "U-B4.9-R4"}}),
        ("wrong_runner_rejected", {"manifest_update": {"validation_runner_source": "validation_ub4_r4.py"}}),
        ("old_R2_baseline_mapping_rejected", {"manifest_update": {"implementation_mapping": {"r2": "main_ub4_9_r2", "r3": "main_ub4_9_r5"}}}),
        ("R3_formal_not_historical", {"historical": [old_tests.R3Fixture.protocol_name]}),
        ("R4_formal_not_historical", {"historical": [R4Fixture.protocol_name]}),
        ("R5_formal_not_historical", {"historical": [Fixture.protocol_name]}),
        ("R3_fixed_graph_mismatch_rejected", {"manifest_update": {"preserved_R3_artifact_graph_sha256": "0" * 64}}),
        ("R4_fixed_graph_mismatch_rejected", {"manifest_update": {"preserved_R4_artifact_graph_sha256": "0" * 64}}),
        ("R5_formal_graph_mismatch_rejected", {"manifest_update": {"qualification_formal_artifact_graph_sha256": "0" * 64}}),
        ("actual_qualification_cannot_be_rewritten", {"manifest_update": {"qualification_passed": False}}),
        ("native_qualification_cannot_hide_independent_wall_budget", {"manifest_update": {"independent_runtime_budget": {"combined_native_and_strict_wall_candidate_qualification_passed": True}}}),
        ("absent_controlled_replay_cannot_be_reported_passed", {"manifest_update": {"controlled_fixed24_replay": {"candidate_controlled_qualification_passed": True}}}),
        ("raw_bytes_are_checked", {"corrupt": Fixture().prefix("fixture_r3") + ".json"}),
        ("old_R4_ZIP_not_embedded", {"file_update": lambda files: files.__setitem__("old/UB4_9_R4_reproduction.zip", b"FORBIDDEN")}),
        ("R4_post_archive_summary_not_recursed", {"file_update": lambda files: files.__setitem__("output/research/ub4_r4/clean_runtime_summary.json", b"{}")}),
        ("R4_isolated_audit_not_recursed", {"file_update": lambda files: files.__setitem__("output/research/ub4_r4/isolated_package_acceptance_v1/reproduction_audit.json", b"{}")}),
        ("installed_environment_not_reused", {"file_update": lambda files: files.__setitem__(".venv/Lib/site-packages/fake.py", b"FORBIDDEN")}),
        ("zip_traversal_rejected", {"file_update": lambda files: files.__setitem__("../outside.txt", b"FORBIDDEN")}),
    ):
        checks[name], details[name] = rejected(lambda kwargs=kwargs: archive_check(Fixture(), **kwargs))
    history = Fixture()
    name = "output/research/ub4_r5/development/SYNTHETIC_EARLIER_SOURCE.json"
    history.put(name, {"source_sha256": {publisher.RUNNER_SOURCE: "0" * 64}})
    checks["earlier_development_source_is_byte_pinned_not_rebound_to_final"] = archive_check(history, historical=[name])["passed"]
    checks["earlier_development_bytes_still_checked"], details["earlier_development_bytes_still_checked"] = rejected(lambda: archive_check(history, historical=[name], corrupt=name))
    for release, config in reproducer.RELEASE_CONFIG.items():
        manifest = {"release": config["version"], "validation_runner_source": config["runner_source"],
            "files": {config["runner_source"]: {}}}
        if release != "r3":
            manifest.update(candidate_engine_alias="r3", implementation_mapping=(
                {"r2": "main_ub4_9_r2", "r3": "main_ub4_9_r4"} if release == "r4" else validation.IMPLEMENTATION_MAPPING))
        checks["isolated_reproducer_selects_correct_" + release + "_runner"] = reproducer.selected_runner(manifest, release) == config["runner_source"]
        bad = deepcopy(manifest)
        bad["release"] = "wrong"
        checks["isolated_reproducer_rejects_wrong_" + release + "_release"], _ = rejected(lambda: reproducer.selected_runner(bad, release))
        if release != "r3":
            bad = deepcopy(manifest)
            bad["implementation_mapping"] = {"r2": "main_ub4_9_r2", "r3": "main_ub4_9_r3"}
            checks["isolated_reproducer_rejects_wrong_" + release + "_alias"], _ = rejected(lambda: reproducer.selected_runner(bad, release))
    r5_identity = {"parent_R4_identity": {"passed": True, "artifact_count": 125,
        "artifact_graph_sha256": validation.R4_ARTIFACT_GRAPH_SHA256}}
    with patch.object(reproducer, "read", return_value={"source_sha256": {"synthetic": "hash"}}), \
         patch.object(reproducer, "sha", return_value=validation.R4_PROTOCOL_SHA256):
        checks["isolated_R5_reproducer_requires_preserved_R4_complete_graph"] = reproducer.preserved_r4_identity(r5_identity, Path("SYNTHETIC"))["passed"]
        wrong = deepcopy(r5_identity)
        wrong["parent_R4_identity"]["artifact_graph_sha256"] = "0" * 64
        checks["isolated_R5_reproducer_rejects_changed_parent_graph"], _ = rejected(lambda: reproducer.preserved_r4_identity(wrong, Path("SYNTHETIC")))
    parsed = ast.parse(Path(reproducer.__file__).read_text(encoding="utf-8-sig"))
    replay_sources = [node.value.value for node in ast.walk(parsed) if isinstance(node, ast.Assign) and
        any(isinstance(target, ast.Name) and target.id == "replay_code" for target in node.targets) and isinstance(node.value, ast.Constant)]
    checks["R5_isolated_subset_source_compiles_without_execution"] = len(replay_sources) == 1 and compile(replay_sources[0], "synthetic_replay", "exec") is not None
    checks["R5_reproducer_explicit_scope_not_external_or_full_replay"] = "not_full_protocol_not_external" in reproducer.release_config("r5")["role"]
    checks["R5_reproducer_source_origin_audit_covers_both_new_modules"] = {"nav_ub4_9_r5", "execution_navigation_ub4_9_r5"} <= set(reproducer.release_config("r5")["core_modules"])
    original = reporter.common.Reader()
    plan, amendment = original.read(reporter.PLAN), original.read(reporter.AMENDMENT)
    class PlanReader:
        def __init__(self, base, correction):
            self.base, self.correction = deepcopy(base), deepcopy(correction)
        def read(self, path):
            return deepcopy(self.base if path == reporter.PLAN else self.correction)
        def pin(self, path):
            return reporter.PLAN_SHA256
    fixture_plan = reporter.read_plan(PlanReader(plan, amendment))
    checks["fixed_report_plan_keeps_12_cases_36_targets_10_seeds"] = fixture_plan["passed"] and len(fixture_plan["specs"]) == 12
    bad = deepcopy(plan)
    bad["cases"] = bad["cases"][:-1]
    checks["report_cannot_drop_missing_case_from_fixed_denominator"] = not reporter.read_plan(PlanReader(bad, amendment))["passed"]
    bad = deepcopy(amendment)
    bad["case_label_overrides"]["r5_truth_102337_v1"] = "replacement"
    checks["report_cannot_invent_extra_replacement_label"] = not reporter.read_plan(PlanReader(plan, bad))["passed"]
    missing = [{"result": None, "expected_targets": 3, "qualification_passed": False, "task_complete": False, "observed_successes": None} for _ in range(12)]
    missing_count = reporter.common.counts(missing)
    checks["unrun_report_cases_remain_unknown_and_in_fixed_36_target_denominator"] = (missing_count["expected_cases"] == 12 and
        missing_count["expected_target_denominator"] == 36 and missing_count["reports_with_unknown_successes"] == 12 and missing_count["unexecuted_or_missing_results"] == 12)
    class ComponentReader:
        def __init__(self, payload): self.payload = payload
        def read(self, path, **kwargs): return deepcopy(self.payload)
    checks["report_accepts_real_list_shaped_component_contracts"] = reporter.component(ComponentReader({"passed": True, "checks": [{"passed": True}, {"passed": True}]}), "SYNTHETIC_COMPONENT.json")["passed"]
    checks["report_rejects_failed_list_shaped_component_even_with_true_top_flag"] = not reporter.component(ComponentReader({"passed": True, "checks": [{"passed": False}]}), "SYNTHETIC_COMPONENT.json")["passed"]
    selections = [{"implementation": "r3", "mode": mode, "seed": 71011, "label": "SYNTHETIC_" + mode, "single": False}
        for mode in ("truth_assisted", "rgb_physical")]
    class SmokeReader:
        def read(self, path, **kwargs):
            if str(path).endswith("audit.json"):
                return {"release": "U-B4.9-R5", "stage": "completed_with_failures", "passed": False,
                    "network_dependency_installation": False, "copied_installed_site_packages": False,
                    "full_protocol_replayed": False, "external_independent_reproduction_completed": False,
                    "archive": str(validation.ROOT / "SYNTHETIC_ARCHIVE.zip"), "archive_sha256": "synthetic_identity",
                    "isolated_source": str(validation.ROOT / "SYNTHETIC_SOURCE"), "reference_protocol_sha256": "synthetic_identity",
                    "selected_cases": selections, "subset_summary": {"complete": True, "reference_protocol_sha256": "synthetic_identity",
                        "rows": [{"spec": spec, "task_complete": False, "passed": False} for spec in selections]}}
            if str(path).endswith("PACKAGE_MANIFEST.json"):
                return {"release": "U-B4.9-R5", "validation_runner_source": "validation_ub4_r5.py",
                    "implementation_mapping": validation.IMPLEMENTATION_MAPPING, "qualification_protocol_sha256": "synthetic_identity"}
            return {"cases": selections}
        def pin(self, path): return "synthetic_identity"
    incomplete_smoke = reporter.package_smoke(SmokeReader(), "SYNTHETIC/audit.json", "SYNTHETIC/protocol.json")
    checks["two_recorded_failed_package_cases_remain_completed_failed_not_pass_or_unrun"] = (incomplete_smoke["status"] == "completed_with_failures" and
        incomplete_smoke["passed"] is False and incomplete_smoke["both_fixed_cases_recorded_even_if_not_qualified"])
    checks["actual_R3_R4_frozen_graphs_preserved_after"] = validation.preserved_R4_identity()["passed"]
    return {"scope": "PURE_IN_MEMORY_R5_PUBLICATION_CONTRACTS_NO_PHYSICS_OR_NEW_SEEDS", "fixtures_in_memory_only": True,
        "passed": all(checks.values()), "checks": checks, "details": details,
        "inherited_R4_publication_contract_count": len(old["checks"]), "inherited_R3_publication_contract_count": old["inherited_R3_publication_contract_count"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = validation.project_path(args.output)
    if target.exists():
        raise FileExistsError("Preserve previous publication contract outputs")
    result = run()
    validation.save(target, result)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
