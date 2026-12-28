"""Pure in-memory package-external warm-replay artifact binding contracts.

No live controlled output is read; no archive compression, installation,
power request, process, simulator or new seed is run by this suite.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import package_release_r5 as publisher
import replay_published_fixed24_r5 as warm
import validate_controlled_publication_r5_v2 as reference_fixture


class WarmView:
    ROLE = warm.ROLE
    def __getattr__(self, name):
        return getattr(self._base, name)


class Fixture(reference_fixture.Fixture):
    def __init__(self, *, reference_failure=False, repeated_failure=False):
        reference = reference_fixture.Fixture(baseline_failure=reference_failure)
        self.files = dict(reference.files)
        root = publisher.ROOT
        for name in warm.GUARD_FILES:
            self.files[name] = (root / name).read_bytes()
        controlled = reference.check()
        controlled["status"] = "completed"
        manifest = {"release": "U-B4.9-R5", "controlled_fixed24_replay": controlled,
            "files": {name: {"sha256": self.digest(name), "bytes": len(value)} for name, value in self.files.items()}}
        self.put("PACKAGE_MANIFEST.json", manifest)
        self.put("SYNTHETIC_AUTHOR_CLEAN_AUDIT.json", {"SYNTHETIC_NOT_AN_ACTUAL_ENVIRONMENT": True})
        self.directory = "output/research/ub4_r5/SYNTHETIC_DELIVERY_WARM_FIXTURE"
        self.plan_name = self.directory + "/replay_plan.json"
        self.protocol_name, self.protocol = reference.protocol_name, reference.protocol
        layouts = {str(row["spec"]["seed"]): deepcopy(row["initial_layout_cache"]) for row in reference.native}
        caches = {seed: {"relative_path": info["relative_path"], "sha256": info["sha256"]} for seed, info in layouts.items()}
        self.plan = {"schema_version": 1, "role": warm.ROLE, "expected_case_count": 24,
            "cases": deepcopy(reference.plan["cases"]), "reference_protocol": self.protocol_name,
            "reference_protocol_sha256": self.digest(self.protocol_name), "original_source_sha256": self.protocol["source_sha256"],
            "package_manifest_sha256": self.digest("PACKAGE_MANIFEST.json"),
            "reference_controlled_plan": reference.plan_name,
            "reference_controlled_summary": reference.directory + "/summary.json",
            "reference_controlled_summary_sha256": self.digest(reference.directory + "/summary.json"),
            "reference_guard_source_sha256": reference.plan["guard_source_sha256"],
            "guard_source_sha256": {name: self.digest(name) for name in warm.GUARD_FILES},
            "layout_cache_by_seed": caches, "wall_budget_s_per_case": 1800., "native_timeout_s_per_case": 1800.,
            "full_warm_replay": True, "new_independent_layout_count": 0,
            "new_test_seeds_sampled": False, "external_independent_reproduction_completed": False,
            "clean_environment_audit": {"path": "SYNTHETIC_AUTHOR_CLEAN_AUDIT.json", "sha256": self.digest("SYNTHETIC_AUTHOR_CLEAN_AUDIT.json")}}
        self.put(self.plan_name, self.plan)
        self.expected_plan_sha256 = self.digest(self.plan_name)
        self.native, self.outer, self.bound = [], [], {seed: info["sha256"] for seed, info in layouts.items()}
        self.awake = {"request_succeeded": True, "clear_succeeded": True, "same_thread_clear": True}
        failed_once = False
        # Only the data-helper role is parameterized, never a source module or
        # the frozen runtime. All generated second-execution records are fake.
        original_guard = reference_fixture.guard
        view = WarmView()
        view.ROLE = warm.ROLE
        view._base = original_guard
        with patch.object(reference_fixture, "guard", view):
            for index, spec in enumerate(self.plan["cases"]):
                fail = repeated_failure and not failed_once and spec["implementation"] == "r2" and spec["mode"] == "rgb_physical"
                failed_once |= fail
                before = deepcopy(layouts[str(spec["seed"])])
                self.make_case(index, spec, before, deepcopy(before), fail)
                self.outer[-1]["full_warm_input_binding_passed"] = True
                self.put(self.directory + "/outer/" + spec["label"] + ".outer.result.json", self.outer[-1])
        self.reference = reference
        self.finish_warm()

    def finish_warm(self):
        aggregate = publisher.validation.aggregate({**self.protocol, "role": warm.ROLE}, self.native, {"passed": True})
        checks = warm.qualification_checks(self.plan, self.outer, aggregate, self.awake, True)
        old = {row["spec"]["label"]: row for row in self.reference.native}
        comparisons = []
        for row in self.native:
            label = row["spec"]["label"]
            first = old[label]
            comparisons.append({"label": label, "same_task_complete": row["task_complete"] is first["task_complete"],
                "same_target_successes": row["summary"]["successes"] == first["summary"]["successes"],
                "same_native_qualification": row["passed"] is first["passed"],
                "same_recorded_decision_physics": bool(row.get("decision_physics_sha256")) and row.get("decision_physics_sha256") == first.get("decision_physics_sha256")})
        match = len(comparisons) == 24 and all(row["same_task_complete"] and row["same_target_successes"] and row["same_native_qualification"] for row in comparisons)
        digests = len(comparisons) == 24 and all(row["same_recorded_decision_physics"] for row in comparisons)
        summary = {"schema_version": 1, "role": warm.ROLE, "replay_plan_sha256": self.digest(self.plan_name),
            "reference_protocol_sha256": self.digest(self.protocol_name), "cases": self.outer, "native_rows": self.native,
            "frozen_native_aggregate": aggregate, "keep_awake": self.awake, "strict_checks": checks,
            "candidate_controlled_qualification_passed": all(checks.values()), "all24_native_passed": all(row["passed"] for row in self.native),
            "reference_outcome_comparison": comparisons, "reference_task_outcomes_all_match": match,
            "recorded_decision_physics_all_match": digests, "reproduction_acceptance_passed": all(checks.values()) and match,
            "passed": all(checks.values()) and all(row["passed"] for row in self.native), "complete": len(self.outer) == 24,
            **warm.summary_counts(self.outer, self.native)}
        self.put(self.directory + "/summary.json", summary)
        self.put(self.directory + "/progress.json", {"role": warm.ROLE, "rows": self.outer, "complete": len(self.outer) == 24,
            "reference_protocol_sha256": self.digest(self.protocol_name), "replay_plan_sha256": self.digest(self.plan_name), "keep_awake": self.awake})

    def check(self):
        return publisher.published_warm_replay_bindings(self.plan_name, self.read, self.digest, self.exists, self.expected_plan_sha256)

    def repin_failed_raw_identity(self, field, value):
        index = next(index for index, row in enumerate(self.native) if row["spec"]["implementation"] == "r2" and not row["passed"])
        native, outer = self.native[index], self.outer[index]
        label = native["spec"]["label"]
        prefix = self.directory + "/cases/" + label
        outer_prefix = self.directory + "/outer/" + label
        raw = self.read(prefix + ".json")
        if field in {"seed", "perception_mode", "transport"}:
            raw[field] = value
        else:
            raw["r3_validation_identity"][field] = value
        self.put(prefix + ".json", raw)
        native["report_sha256"] = self.digest(prefix + ".json")
        for name, payload in (("semantic_sha256", publisher.validation.semantic_payload(raw)),
                              ("decision_physics_sha256", publisher.validation.decision_physics_payload(raw))):
            native[name] = reference_fixture.legacy.digest_bytes(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())
        self.put(prefix + ".result.json", native)
        completion = self.read(outer_prefix + ".wrapper.complete.json")
        completion["native_result_sha256"] = self.digest(prefix + ".result.json")
        self.put(outer_prefix + ".wrapper.complete.json", completion)
        outer["native_result_sha256"] = self.digest(prefix + ".result.json")
        outer["wrapper_completion_sha256"] = self.digest(outer_prefix + ".wrapper.complete.json")
        self.put(outer_prefix + ".outer.result.json", outer)
        self.finish_warm()


def run():
    checks, details = {}, {}
    normal = Fixture()
    valid = normal.check()
    checks["full24_package_external_warm_graph_binds"] = valid["complete"] and valid["reproduction_acceptance_passed"]
    failed_fixture = Fixture(reference_failure=True, repeated_failure=True)
    exact_failure = failed_fixture.check()
    checks["correctly_reproduced_baseline_failure_is_not_a_reproduction_failure"] = (exact_failure["reproduction_acceptance_passed"] and
        exact_failure["candidate_qualification_passed"] and not exact_failure["all24_native_passed"])
    mismatch = Fixture(reference_failure=False, repeated_failure=True).check()
    checks["candidate_pass_without_matching_baseline_table_is_not_full_reproduction"] = mismatch["candidate_qualification_passed"] and not mismatch["reproduction_acceptance_passed"]
    def negative(name, change):
        fixture = deepcopy(normal); change(fixture)
        checks[name], details[name] = reference_fixture.legacy.rejected(fixture.check)
    def modify(fixture, name, action):
        data = fixture.read(name); action(data); fixture.put(name, data)
    first = normal.plan["cases"][0]["label"]
    native_prefix = normal.directory + "/cases/" + first
    outer_prefix = normal.directory + "/outer/" + first
    negative("changed_warm_native_raw_bytes_rejected", lambda f: f.files.__setitem__(native_prefix + ".json", f.files[native_prefix + ".json"] + b" "))
    negative("changed_warm_wrapper_token_rejected", lambda f: modify(f, outer_prefix + ".wrapper.handshake.json", lambda value: value.update(outer_token="WRONG")))
    negative("changed_reference_cache_identity_rejected", lambda f: modify(f, f.plan_name, lambda value: next(iter(value["layout_cache_by_seed"].values())).update(sha256="0" * 64)))
    negative("same_semantics_but_cross_plan_SHA_rejected", lambda f: f.files.__setitem__(f.plan_name, f.files[f.plan_name] + b" "))
    negative("summary_cannot_hide_over_budget_outer_wall", lambda f: modify(f, outer_prefix + ".outer.result.json", lambda value: value["outer_supervision"].update(elapsed_s=1800.0001)))
    negative("summary_cannot_fake_reference_outcomes", lambda f: modify(f, f.directory + "/summary.json", lambda value: value.update(reference_task_outcomes_all_match=False)))
    negative("summary_cannot_fake_reproduction_acceptance", lambda f: modify(f, f.directory + "/summary.json", lambda value: value.update(reproduction_acceptance_passed=False)))
    negative("summary_cannot_hide_awake_clear_failure", lambda f: modify(f, f.directory + "/summary.json", lambda value: value["keep_awake"].update(clear_succeeded=False)))
    negative("published_payload_changed_after_prepare_rejected", lambda f: f.files.__setitem__(publisher.RUNNER_SOURCE, f.files[publisher.RUNNER_SOURCE] + b"\n"))
    for field, value in (("role", "WRONG_FINAL_ROLE"), ("implementation_file", "C:/SYNTHETIC/main_ub4_9_r5.py"), ("seed", -1),
                         ("perception_mode", "ground_truth"), ("transport", "probe_lift_verified_then_assisted_constraint")):
        altered = deepcopy(failed_fixture)
        altered.repin_failed_raw_identity(field, value)
        name = "failed_baseline_rehashed_final_" + field + "_cannot_self_attest_source"
        checks[name], details[name] = reference_fixture.legacy.rejected(altered.check)
    return {"scope": "PURE_IN_MEMORY_DELIVERY_WARM_BINDING_NO_ARCHIVE_COMPRESSION_OR_ROBOT",
        "passed": all(checks.values()), "checks": checks, "details": details,
        "postprocessing_source_sha256": {name: publisher.validation.sha(publisher.ROOT / name) for name in
            ("package_release_r5.py", "report_release_r5.py", Path(__file__).name)},
        "native_and_outer_rows_are_explicit_synthetic_fixtures": True, "no_active_controlled_output_read_or_written": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); target = publisher.validation.project_path(args.output)
    if target.exists(): raise FileExistsError("Preserve earlier warm binding contract results")
    result = run(); publisher.validation.save(target, result)
    print(json.dumps({"passed": result["passed"], "check_count": len(result["checks"]), "failed": [name for name, value in result["checks"].items() if not value]}))
    if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__": main()
