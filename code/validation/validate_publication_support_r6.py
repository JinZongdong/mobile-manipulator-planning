"""Small pure fixtures for the separate R6 publication/reproduction support.

No robot imports, no subprocesses, no venv creation and no real archive build.
All archives/native graphs below are small synthetic test inputs.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import controlled_replay_r5 as reviewed
import package_release_r6 as pub
import replay_published_fixed24_r6 as replay
import reproduce_published_package_r6 as clean


def specs():
    result = []
    for i in range(12):
        for implementation in ("r2", "r3"):
            result.append({"implementation": implementation, "seed": 9000 + i,
                "mode": "truth_assisted" if i < 8 else "rgb_physical", "single": False,
                "label": f"case{i:02}_{implementation}", "hash_seed": 0, "query_delay_ms": 0.})
    return result


class FixtureValidator:
    helpers = reviewed
    current_root = Path("C:/new_extracted_source")

    def verify(self, path):
        return {"passed": True}

    def verify_plan(self, path):
        return {"passed": True}

    def configure_private_helpers(self, role):
        pass

    @staticmethod
    def report_checks(raw, mode, targets, implementation):
        return {"all_requested_targets_complete": raw["summary"]["successes"] == targets,
            "requested_perception_mode": raw["perception"] == mode,
            "requested_transport_mode": raw["transport"] == ("physical" if mode.endswith("physical") else "assisted"),
            "actual_release": raw["release"] == implementation,
            "physics_safe": raw["physics_safe"] is True,
            "actual_R6_or_R5_implementation_module": Path(raw["r3_validation_identity"]["implementation_file"]).resolve()
                == (FixtureValidator.current_root / ("main_ub4_9_r5.py" if implementation == "r2" else "main_ub4_9_r6.py")).resolve()}

    @staticmethod
    def semantic_payload(raw):
        return {key: value for key, value in raw.items() if key != "r3_validation_identity"}

    decision_physics_payload = semantic_payload

    @staticmethod
    def native_supervision_checks(native, completion):
        result = reviewed.native_supervision_checks(native, completion)
        result.pop("native_R5_annotation_valid", None)
        return result

    @staticmethod
    def aggregate(protocol, rows, identity, power):
        checks = {"identity": identity["passed"], "complete": len(rows) == len(protocol["cases"]),
            "R6_qualified": all(row["native_passed"] is True for row in rows if row["spec"]["implementation"] == "r3"),
            "awake": all(power.get(name) is True for name in ("request_succeeded", "clear_succeeded", "same_thread_clear"))}
        return {"checks": checks, "passed": all(checks.values())}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class NormativeFixture:
    """In-memory recorded metadata only; never a real qualified protocol."""
    def __init__(self, sources=None):
        self.files = {}
        self.directory = "output/research/ub4_r6/development/synthetic_fixed18"
        self.previous = self.directory + "/protocol.json"
        self.plan = self.directory + "/plan.json"
        self.summary = self.directory + "/summary.json"
        self.binding = self.directory + "/requirements_binding.json"
        self.bundle = self.directory + "/source_bundle.zip"
        sources = sources or {"synthetic.py": "a" * 64}
        self.put(pub.ACCEPTED_FIVE_PILOT_LEDGER, {"complete": True, "completed_case_count": 5,
            "registered_case_count": 5, "evidence_integrity_passed": True, "pilot_acceptance_observed": True,
            "all_expected_typed_branches_observed": True, "source_sha256": sources})
        self.accepted_pilot_pin = self.digest(pub.ACCEPTED_FIVE_PILOT_LEDGER)
        self.files[pub.ACCEPTED_PILOT_HISTORY] = b"synthetic closed five-pilot history bytes; not an actual archive\x00"
        self.accepted_history_pin = self.digest(pub.ACCEPTED_PILOT_HISTORY)
        # Preserve the real immutable specification bytes, while every result,
        # source map, protocol and plan below is non-executable synthetic data.
        self.files[pub.NORMATIVE_V1] = (pub.ROOT / pub.NORMATIVE_V1).read_bytes()
        self.files[pub.NORMATIVE_V2] = (pub.ROOT / pub.NORMATIVE_V2).read_bytes()
        self.files[pub.NORMATIVE_V3] = (pub.ROOT / pub.NORMATIVE_V3).read_bytes()
        self.files[pub.HISTORICAL_D4_LEDGER] = (pub.ROOT / pub.HISTORICAL_D4_LEDGER).read_bytes()
        v3 = self.read(pub.NORMATIVE_V3)
        cases = [{"implementation": "r3", "seed": row["seed"], "mode": row["mode"], "single": False,
            "label": row["label"], "hash_seed": int(row["python_hash_seed"]),
            "query_delay_ms": float(row["development_delay_perturbation_ms"])} for row in v3["fixed_case_order"]]
        role = "observed_development_regression_not_new_test"
        graph = hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.put(pub.ACCEPTED_PILOT_HISTORY_MANIFEST, {"archive": pub.ACCEPTED_PILOT_HISTORY,
            "archive_sha256": self.accepted_history_pin, "accepted_pilot_audit_sha256": self.accepted_pilot_pin,
            "pilot_source_graph_sha256": graph, "all_member_readback_exact": True,
            "archive_history_only_not_development18_or_formal_qualification": True})
        self.files[self.bundle] = b"synthetic frozen source bytes\x00not a robot archive\xff"
        self.put(self.previous, {"source_sha256": sources, "cases": cases, "dataset_role": role,
            "source_bundle": self.bundle, "source_bundle_sha256": self.digest(self.bundle)})
        self.put(self.plan, {"cases": cases, "role": role, "output_root": self.directory,
            "reference_protocol": self.previous, "reference_protocol_sha256": self.digest(self.previous)})
        self.put(self.summary, {"complete": True, "passed": True, "expected_case_count": 18,
            "completed_case_count": 18, "native_qualified_count": 18, "dataset_role": role,
            "plan_sha256": self.digest(self.plan), "rows": [{"spec": spec, "native_passed": True,
                "native_task_complete": True, "native_summary": {"successes": 3}} for spec in cases]})
        self.put(self.binding, {"requirements_path": pub.NORMATIVE_V3,
            "requirements_sha256": self.digest(pub.NORMATIVE_V3), "original_v2_sha256": self.digest(pub.NORMATIVE_V2),
            "original_v1_sha256": self.digest(pub.NORMATIVE_V1), "execution_plan_sha256": self.digest(self.plan),
            "source_graph_sha256": graph, "same_original_sixteen_specs_and_order": True,
            "append_only_two_previously_observed_specs": True, "case_count": 18,
            "distinct_observed_layout_count": 16, "targets_per_case": 3, "requested_targets_total": 54,
            "accepted_pilot_audit_path": pub.ACCEPTED_FIVE_PILOT_LEDGER,
            "accepted_pilot_audit_sha256": self.accepted_pilot_pin})
        ledger_rows = []
        for spec in cases:
            # The literal canonical map is independently copied from the
            # reviewed monitor schema, not from the publication implementation.
            artifacts = self.artifact_paths(spec["label"])
            for key, name in artifacts.items():
                self.files[name] = ("synthetic original artifact:" + spec["label"] + ":" + key + "\n").encode()
            self.put(artifacts["native"], {"spec": spec, "passed": True, "summary": {"successes": 3},
                "run_token": "independent-owned-token-" + spec["label"], "initial_layout_cache": {"sha256": "c" * 64}})
            primitive = {"kind": "strict_empty20mm", "native_tol_m": .005, "acceptance_radius_m": .020} if spec["seed"] == 1734953015 else {
                "kind": "original_native67mm", "native_tol_m": .05, "acceptance_radius_m": .067}
            typed = [{"primitive": primitive, "checkpoint_verified": True, "parent_plan_and_drive_returned_true": True,
                "replan_completion_verified": True, "successful_checkpoint_additional_recomputation": {"fixture_recorded_postcondition": True},
                "continuous_geometry_and_dispatch_checks": {"fixture_recorded_continuous_check": True}}] \
                if spec["seed"] in (1734953015,1614255207,1759251300) else []
            ledger_rows.append({"spec": spec, "original_native_qualified": True,
                "raw_report_present": True, "original_task_complete": True, "evidence_integrity_passed": True,
                "semantic_sha256_recomputed": "d" * 64, "decision_physics_sha256_recomputed": "e" * 64,
                "candidate_additional_evidence": {"typed_checkpoint_evidence": typed},
                "original_metrics": {"successes": 3}, "artifact_sha256": {key: self.digest(name) for key, name in artifacts.items()}})
        self.put(pub.DEVELOPMENT_LEDGER, {"role": "synthetic_closed_result_metadata_not_an_experiment",
            "source_root": "C:/original/source", "complete": True, "evidence_integrity_passed": True,
            "original_summary_passed": True, "completed_case_count": 18,
            "development18_candidate_acceptance_observed": True, "all_expected_typed_branches_observed": True,
            "canonical_expected_branches": {str(seed): True for seed in (1734953015, 1614255207, 1759251300)},
            "seed102679_repeatability": {"complete": True, "passed": True,
                "semantic_sha256": ["d" * 64] * 3, "decision_physics_sha256": ["e" * 64] * 3,
                "layout_cache_sha256": ["c" * 64] * 3, "three_unique_owned_run_tokens": True},
            "final_checks": {key: True for key in ("all_eighteen_original_closed", "summary_matches_registered_sealed_rows",
                "original_aggregate_recomputed", "all_original_ten_artifacts_per_case_still_exact",
                "final_source_plan_bundle_original_failure_pins", "supervisor_snapshot")},
            "registered_case_count": 18, "source_sha256": sources, "requirements_sha256": self.digest(pub.NORMATIVE_V3),
            "requirements_binding_sha256": self.digest(self.binding), "accepted_five_pilot_audit_sha256": self.accepted_pilot_pin,
            "protocol_sha256": self.digest(self.previous), "plan_sha256": self.digest(self.plan),
            "source_graph_sha256": graph, "bundle_sha256": self.digest(self.bundle), "rows": ledger_rows})
        self.formal = {"source_sha256": sources, "development_audits": [{"path": self.summary,
            "sha256": self.digest(self.summary), "plan_sha256": self.digest(self.plan)}]}

    def put(self, name, value):
        self.files[name] = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()

    def artifact_paths(self, label):
        return {"raw": self.directory + "/cases/" + label + ".json",
            "native": self.directory + "/cases/" + label + ".result.json",
            "log": self.directory + "/cases/" + label + ".log",
            "started": self.directory + "/cases/" + label + ".started.json",
            "handshake": self.directory + "/cases/" + label + ".handshake.json",
            "outer": self.directory + "/outer/" + label + ".outer.result.json",
            "request": self.directory + "/outer/" + label + ".request.json",
            "wrapper_handshake": self.directory + "/outer/" + label + ".wrapper.handshake.json",
            "completion": self.directory + "/outer/" + label + ".wrapper.complete.json",
            "wrapper_log": self.directory + "/outer/" + label + ".wrapper.log"}

    def read(self, name):
        return json.loads(self.files[name])

    def digest(self, name):
        return hashlib.sha256(self.files[name]).hexdigest()

    def bindings(self):
        # Fixture-only external pin: production stays None until the actual
        # eighteen closes. Semantic negative fixtures intentionally reconnect
        # this explicit synthetic pin rather than fail trivially on its hash.
        pin = self.digest(pub.DEVELOPMENT_LEDGER) if pub.DEVELOPMENT_LEDGER in self.files else "a" * 64
        with patch.object(pub, "DEVELOPMENT_LEDGER_SHA256", pin), \
                patch.object(pub, "ACCEPTED_FIVE_PILOT_SHA256", self.accepted_pilot_pin), \
                patch.object(pub, "ACCEPTED_PILOT_HISTORY_SHA256", self.accepted_history_pin):
            return pub.development_requirements_bindings(self.formal,
                read_json=self.read, digest=self.digest, exists=lambda name: name in self.files)

    def rechain(self):
        plan = self.read(self.plan)
        plan["reference_protocol_sha256"] = self.digest(self.previous)
        self.put(self.plan, plan)
        summary = self.read(self.summary); summary["plan_sha256"] = self.digest(self.plan)
        self.put(self.summary, summary)
        binding = self.read(self.binding); binding["execution_plan_sha256"] = self.digest(self.plan)
        self.put(self.binding, binding)
        ledger = self.read(pub.DEVELOPMENT_LEDGER)
        ledger.update(protocol_sha256=self.digest(self.previous), plan_sha256=self.digest(self.plan),
            requirements_binding_sha256=self.digest(self.binding))
        self.put(pub.DEVELOPMENT_LEDGER, ledger)
        self.formal["development_audits"] = [{"path": self.summary, "sha256": self.digest(self.summary),
            "plan_sha256": self.digest(self.plan)}]


class NormativeBindingsContracts(unittest.TestCase):
    def test_unfilled_actual_ledger_pin_is_fail_closed_even_for_complete_fixture(self):
        fixture = NormativeFixture()
        with patch.object(pub, "DEVELOPMENT_LEDGER_SHA256", None), \
                patch.object(pub, "ACCEPTED_FIVE_PILOT_SHA256", fixture.accepted_pilot_pin), \
                patch.object(pub, "ACCEPTED_PILOT_HISTORY_SHA256", fixture.accepted_history_pin):
            with self.assertRaises(ValueError):
                pub.development_requirements_bindings(fixture.formal,
                    read_json=fixture.read, digest=fixture.digest, exists=lambda n: n in fixture.files)

    def test_historical_D4_ledger_is_preserved_but_cannot_replace_eighteen(self):
        fixture = NormativeFixture()
        self.assertIn(pub.HISTORICAL_D4_LEDGER, pub.SUPPORT_FILES)
        self.assertEqual(fixture.digest(pub.HISTORICAL_D4_LEDGER), pub.HISTORICAL_D4_LEDGER_SHA256)
        fixture.files[pub.DEVELOPMENT_LEDGER] = fixture.files[pub.HISTORICAL_D4_LEDGER]
        with self.assertRaises(ValueError): fixture.bindings()

    def test_accepted_pilot_receipt_is_present_pinned_and_same_source(self):
        for mutation in ("missing", "changed_bytes", "different_source_reconnected"):
            fixture = NormativeFixture()
            if mutation == "missing": del fixture.files[pub.ACCEPTED_FIVE_PILOT_LEDGER]
            elif mutation == "changed_bytes": fixture.files[pub.ACCEPTED_FIVE_PILOT_LEDGER] += b"tamper\n"
            else:
                pilot = fixture.read(pub.ACCEPTED_FIVE_PILOT_LEDGER); pilot["source_sha256"] = {"other.py": "f" * 64}
                fixture.put(pub.ACCEPTED_FIVE_PILOT_LEDGER, pilot)
                fixture.accepted_pilot_pin = fixture.digest(pub.ACCEPTED_FIVE_PILOT_LEDGER)
                binding = fixture.read(fixture.binding); binding["accepted_pilot_audit_sha256"] = fixture.accepted_pilot_pin
                fixture.put(fixture.binding, binding)
                ledger = fixture.read(pub.DEVELOPMENT_LEDGER); ledger["accepted_five_pilot_audit_sha256"] = fixture.accepted_pilot_pin
                fixture.put(pub.DEVELOPMENT_LEDGER, ledger); fixture.rechain()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_reconnected_sixteen_cannot_stand_in_for_eighteen(self):
        fixture = NormativeFixture()
        for path in (fixture.previous, fixture.plan):
            data = fixture.read(path); data["cases"] = data["cases"][:16]; fixture.put(path, data)
        summary = fixture.read(fixture.summary)
        summary.update(rows=summary["rows"][:16], expected_case_count=16, completed_case_count=16, native_qualified_count=16)
        fixture.put(fixture.summary, summary)
        ledger = fixture.read(pub.DEVELOPMENT_LEDGER)
        ledger.update(rows=ledger["rows"][:16], completed_case_count=16, registered_case_count=16)
        fixture.put(pub.DEVELOPMENT_LEDGER, ledger); fixture.rechain()
        with self.assertRaises(ValueError): fixture.bindings()

    def test_accepted_pilot_history_cannot_be_missing_changed_or_disconnected(self):
        for mutation in ("missing_archive", "changed_binary", "missing_manifest", "wrong_source", "wrong_receipt"):
            fixture = NormativeFixture()
            if mutation == "missing_archive": del fixture.files[pub.ACCEPTED_PILOT_HISTORY]
            elif mutation == "changed_binary": fixture.files[pub.ACCEPTED_PILOT_HISTORY] += b"changed"
            elif mutation == "missing_manifest": del fixture.files[pub.ACCEPTED_PILOT_HISTORY_MANIFEST]
            else:
                record = fixture.read(pub.ACCEPTED_PILOT_HISTORY_MANIFEST)
                record["pilot_source_graph_sha256" if mutation == "wrong_source" else "accepted_pilot_audit_sha256"] = "f" * 64
                fixture.put(pub.ACCEPTED_PILOT_HISTORY_MANIFEST, record)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_actual_checkpoint_return_or_continuous_proof_cannot_be_missing(self):
        for field in ("checkpoint_verified", "parent_plan_and_drive_returned_true", "replan_completion_verified",
                "successful_checkpoint_additional_recomputation", "continuous_geometry_and_dispatch_checks"):
            fixture = NormativeFixture(); ledger = fixture.read(pub.DEVELOPMENT_LEDGER)
            row = next(r for r in ledger["rows"] if r["spec"]["seed"] == 1734953015)
            row["candidate_additional_evidence"]["typed_checkpoint_evidence"][0][field] = None
            fixture.put(pub.DEVELOPMENT_LEDGER, ledger)
            with self.subTest(field=field), self.assertRaises(ValueError): fixture.bindings()

    def test_repeat_native_cache_or_owned_token_disagrees_after_hash_reconnection(self):
        for mutation in ("duplicate_token", "different_cache"):
            fixture = NormativeFixture(); ledger = fixture.read(pub.DEVELOPMENT_LEDGER)
            rows = [r for r in ledger["rows"] if r["spec"]["seed"] == 102679]
            first = fixture.artifact_paths(rows[0]["spec"]["label"])["native"]
            second = fixture.artifact_paths(rows[1]["spec"]["label"])["native"]
            data = fixture.read(second)
            if mutation == "duplicate_token": data["run_token"] = fixture.read(first)["run_token"]
            else: data["initial_layout_cache"]["sha256"] = "f" * 64
            fixture.put(second, data)
            rows[1]["artifact_sha256"]["native"] = fixture.digest(second)
            fixture.put(pub.DEVELOPMENT_LEDGER, ledger)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_only_current_D6_ledger_path_can_close_this_release(self):
        current = "output/research/ub4_r6/diagnostics/finalD6_414_fixed18_independent_audit_v1.json"
        historical = "output/research/ub4_r6/diagnostics/finalD2_414_fixed16_independent_audit_v1.json"
        self.assertEqual(pub.DEVELOPMENT_LEDGER, current)
        self.assertIn(current, pub.SUPPORT_FILES)
        self.assertNotIn(historical, pub.SUPPORT_FILES)
        fixture = NormativeFixture()
        self.assertTrue(fixture.bindings()["passed"])
        fixture.files[historical] = fixture.files.pop(current)
        # Even otherwise identical synthetic evidence at the old D2 path is
        # not the new D4 ledger; no real historical result is rewritten here.
        with self.assertRaises(ValueError):
            fixture.bindings()
        fixture.files[current] = fixture.files[historical]
        old_graph = fixture.read(current)
        old_graph["source_graph_sha256"] = "f" * 64
        fixture.put(current, old_graph)
        with self.assertRaises(ValueError):
            fixture.bindings()

    def test_native18_alone_cannot_replace_D6_typed_or_repeat_acceptance(self):
        for mutation in ("missing_acceptance", "false_acceptance", "null_acceptance", "typed_false",
                         "typed_actual_missing", "semantic_false", "common_false", "repeat_digest_changed", "integrity_false"):
            with self.subTest(mutation=mutation):
                fixture = NormativeFixture()
                ledger = fixture.read(pub.DEVELOPMENT_LEDGER)
                self.assertTrue(all(row["original_native_qualified"] for row in ledger["rows"]))
                if mutation == "missing_acceptance": del ledger["development18_candidate_acceptance_observed"]
                elif mutation == "false_acceptance": ledger["development18_candidate_acceptance_observed"] = False
                elif mutation == "null_acceptance": ledger["development18_candidate_acceptance_observed"] = None
                elif mutation == "typed_false": ledger["all_expected_typed_branches_observed"] = False
                elif mutation == "typed_actual_missing":
                    next(row for row in ledger["rows"] if row["spec"]["seed"] == 1734953015)["candidate_additional_evidence"]["typed_checkpoint_evidence"] = []
                elif mutation == "semantic_false": ledger["seed102679_repeatability"]["semantic_sha256"][0] = "f" * 64
                elif mutation == "common_false": ledger["seed102679_repeatability"]["decision_physics_sha256"][0] = "f" * 64
                elif mutation == "repeat_digest_changed":
                    next(row for row in ledger["rows"] if row["spec"]["seed"] == 102679)["decision_physics_sha256_recomputed"] = "f" * 64
                elif mutation == "integrity_false": ledger["evidence_integrity_passed"] = False
                fixture.put(pub.DEVELOPMENT_LEDGER, ledger)
                with self.assertRaises(ValueError): fixture.bindings()

    def test_actual_normative_order_binds_recorded_identity_without_new_ROOT_comparison(self):
        fixture = NormativeFixture()
        result = fixture.bindings()
        self.assertTrue(result["passed"])
        self.assertEqual((result["case_count"], result["distinct_observed_layout_count"], result["targets_per_case"]), (18, 16, 3))
        self.assertFalse(result["recorded_absolute_source_roots_compared_to_current_ROOT"])
        self.assertEqual(fixture.read(pub.DEVELOPMENT_LEDGER)["source_root"], "C:/original/source")

    def test_missing_normative_members_or_changed_parent_bytes_reject(self):
        for mutation in ("missing_v1", "missing_v2", "missing_v3", "changed_parent", "rewritten_v2_and_binding"):
            fixture = NormativeFixture()
            if mutation == "changed_parent": fixture.put(pub.NORMATIVE_V1, {"changed": True})
            elif mutation == "rewritten_v2_and_binding":
                changed = fixture.read(pub.NORMATIVE_V2); changed["purpose"] = "changed normative specification"
                fixture.put(pub.NORMATIVE_V2, changed)
                binding = fixture.read(fixture.binding); binding["requirements_sha256"] = fixture.digest(pub.NORMATIVE_V2)
                fixture.put(fixture.binding, binding)
            else: del fixture.files[{"missing_v1": pub.NORMATIVE_V1, "missing_v2": pub.NORMATIVE_V2, "missing_v3": pub.NORMATIVE_V3}[mutation]]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_rechained_wrong_order_or_seventeen_cases_cannot_replace_fixed_eighteen(self):
        for mutation in ("reorder", "missing_case"):
            fixture = NormativeFixture()
            previous, plan = fixture.read(fixture.previous), fixture.read(fixture.plan)
            altered = list(reversed(plan["cases"])) if mutation == "reorder" else plan["cases"][:-1]
            previous["cases"] = plan["cases"] = altered
            fixture.put(fixture.previous, previous); fixture.put(fixture.plan, plan); fixture.rechain()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_different_plan_missing_pin_or_duplicate_development_reference_reject(self):
        for mutation in ("wrong_plan", "missing_pin", "duplicate_reference"):
            fixture = NormativeFixture()
            if mutation == "wrong_plan":
                value = fixture.read(fixture.binding); value["execution_plan_sha256"] = "f" * 64
                fixture.put(fixture.binding, value)
            elif mutation == "missing_pin": del fixture.formal["development_audits"][0]["sha256"]
            else: fixture.formal["development_audits"].append(deepcopy(fixture.formal["development_audits"][0]))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_wrong_requirements_path_digest_or_source_graph_reject(self):
        for key, value in (("requirements_path", pub.NORMATIVE_V1), ("requirements_sha256", "b" * 64),
                           ("source_graph_sha256", "c" * 64), ("targets_per_case", True)):
            fixture = NormativeFixture(); binding = fixture.read(fixture.binding); binding[key] = value
            fixture.put(fixture.binding, binding)
            with self.subTest(field=key), self.assertRaises(ValueError): fixture.bindings()

    def test_rechained_bool_or_float_case_aliases_do_not_match_typed_requirements(self):
        for key, value in (("hash_seed", False), ("single", 0), ("query_delay_ms", False), ("seed", 102679.0)):
            fixture = NormativeFixture()
            for name in (fixture.previous, fixture.plan):
                recorded = fixture.read(name); recorded["cases"][0][key] = value
                fixture.put(name, recorded)
            fixture.rechain()
            with self.subTest(field=key), self.assertRaises(ValueError): fixture.bindings()

    def test_closed_result_ledger_must_match_this_protocol_plan_and_typed_rows(self):
        for mutation in ("incomplete", "wrong_protocol", "wrong_plan", "wrong_source", "wrong_order", "bool_count"):
            fixture = NormativeFixture(); ledger = fixture.read(pub.DEVELOPMENT_LEDGER)
            if mutation == "incomplete": ledger["complete"] = False
            elif mutation == "wrong_protocol": ledger["protocol_sha256"] = "f" * 64
            elif mutation == "wrong_plan": ledger["plan_sha256"] = "f" * 64
            elif mutation == "wrong_source": ledger["source_graph_sha256"] = "f" * 64
            elif mutation == "wrong_order": ledger["rows"].reverse()
            else: ledger["completed_case_count"] = True
            fixture.put(pub.DEVELOPMENT_LEDGER, ledger)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_all_ten_originals_for_each_case_and_binary_bundle_enter_digest_closure(self):
        fixture = NormativeFixture(); result = fixture.bindings()
        original_paths = {name for row in fixture.read(fixture.plan)["cases"]
            for name in fixture.artifact_paths(row["label"]).values()}
        self.assertEqual(len(original_paths), 180)
        self.assertTrue(original_paths.issubset(result["files_sha256"]))
        self.assertTrue(all(result["files_sha256"][name] == fixture.digest(name) for name in original_paths))
        self.assertEqual(result["files_sha256"][fixture.bundle], fixture.digest(fixture.bundle))

    def test_missing_or_changed_original_bytes_are_not_hidden_by_passed_metadata(self):
        for key in ("raw", "native", "log", "started", "handshake", "outer", "request",
                    "wrapper_handshake", "completion", "wrapper_log"):
            for mutation in ("missing", "changed"):
                fixture = NormativeFixture()
                label = fixture.read(fixture.plan)["cases"][0]["label"]
                name = fixture.artifact_paths(label)[key]
                if mutation == "missing": del fixture.files[name]
                else: fixture.files[name] += b"changed after audit\n"
                with self.subTest(artifact=key, mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_original_artifact_pin_set_is_exact_and_every_pin_is_a_real_sha(self):
        for mutation in ("wrong_native_pin", "missing_raw_pin", "extra_pin", "none_pin", "not_sha_pin"):
            fixture = NormativeFixture(); ledger = fixture.read(pub.DEVELOPMENT_LEDGER)
            pins = ledger["rows"][0]["artifact_sha256"]
            if mutation == "wrong_native_pin": pins["native"] = "f" * 64
            elif mutation == "missing_raw_pin": del pins["raw"]
            elif mutation == "extra_pin": pins["unregistered_diagnostic"] = "a" * 64
            elif mutation == "none_pin": pins["completion"] = None
            else: pins["wrapper_handshake"] = "not-a-sha"
            fixture.put(pub.DEVELOPMENT_LEDGER, ledger)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_binary_source_bundle_must_match_protocol_ledger_and_selected_directory(self):
        for mutation in ("missing", "changed_binary", "wrong_ledger_pin", "wrong_protocol_pin", "different_directory"):
            fixture = NormativeFixture()
            if mutation == "missing": del fixture.files[fixture.bundle]
            elif mutation == "changed_binary": fixture.files[fixture.bundle] = b"different frozen binary\x00\xfe"
            elif mutation == "wrong_ledger_pin":
                ledger = fixture.read(pub.DEVELOPMENT_LEDGER); ledger["bundle_sha256"] = "f" * 64
                fixture.put(pub.DEVELOPMENT_LEDGER, ledger)
            else:
                previous = fixture.read(fixture.previous)
                if mutation == "wrong_protocol_pin": previous["source_bundle_sha256"] = "f" * 64
                else:
                    previous["source_bundle"] = "output/research/ub4_r6/development/another/source_bundle.zip"
                    fixture.files[previous["source_bundle"]] = fixture.files[fixture.bundle]
                fixture.put(fixture.previous, previous); fixture.rechain()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): fixture.bindings()

    def test_each_original_row_requires_raw_presence_task_completion_and_integrity(self):
        for field in ("raw_report_present", "original_task_complete", "evidence_integrity_passed"):
            fixture = NormativeFixture(); ledger = fixture.read(pub.DEVELOPMENT_LEDGER)
            ledger["rows"][0][field] = False; fixture.put(pub.DEVELOPMENT_LEDGER, ledger)
            with self.subTest(field=field), self.assertRaises(ValueError): fixture.bindings()


def graph(root, *, recorded_source_root="C:/original/source"):
    root = Path(root)
    out = root / "formal"
    cases = specs()
    sources = {"validation_ub4_r6.py": "a" * 64}
    protocol = {"dataset_role": pub.FORMAL_ROLE, "cases": cases,
        "source_sha256": sources, "implementation_mapping": {"r2": "main_ub4_9_r5", "r3": "main_ub4_9_r6"}}
    write(out / "protocol.json", protocol)
    digest = pub.sha(out / "protocol.json")
    plan = {"role": pub.FORMAL_ROLE, "cases": cases, "reference_protocol_sha256": digest,
        "guard_source_sha256": {"guard.py": "b" * 64}, "output_root": "formal"}
    write(out / "plan.json", plan)
    rows = []
    for index, spec in enumerate(cases):
        label = spec["label"]
        prefix, outer = out / "cases" / label, out / "outer" / label
        binding = {key: spec[key] for key in ("implementation", "seed", "mode", "single", "label", "hash_seed", "query_delay_ms")}
        binding.update(role=pub.FORMAL_ROLE, protocol_sha256=digest)
        token, launcher = "native_" + label, 10000 + index
        handshake = {"run_token": token, "binding": binding, "worker_pid": launcher, "worker_parent_pid": 50,
            "validation_runner_sha256": sources["validation_ub4_r6.py"],
            "python_executable": "C:/original/venv/Scripts/python.exe", "python_prefix": "C:/original/venv"}
        write(prefix.with_suffix(".handshake.json"), handshake)
        identity = {**binding, **{key: handshake[key] for key in ("worker_pid", "worker_parent_pid", "python_executable", "python_prefix")},
            "run_token": token, "handshake_sha256": pub.sha(prefix.with_suffix(".handshake.json")),
            "implementation_file": str(Path(recorded_source_root) / (protocol["implementation_mapping"][spec["implementation"]] + ".py")),
            "arguments": ["--report", str(Path(recorded_source_root) / "formal/cases" / (label + ".json"))]}
        raw = {"r3_validation_identity": identity, "seed": spec["seed"], "summary": {"successes": 2 if spec["implementation"] == "r2" else 3},
            "perception": spec["mode"], "transport": "physical" if spec["mode"].endswith("physical") else "assisted",
            "release": spec["implementation"], "physics_safe": True}
        write(prefix.with_suffix(".json"), raw)
        prefix.with_suffix(".log").write_text("fixture\n", encoding="utf-8")
        checks = {**{name: True for name in reviewed.NATIVE_SUPERVISION_CHECKS},
                  **FixtureValidator.report_checks(raw, spec["mode"], 3, spec["implementation"])}
        checks["actual_R6_or_R5_implementation_module"] = True  # It was true in the historical original source root.
        cache = root / "cache" / (str(spec["seed"]) + ".json")
        write(cache, {"seed": spec["seed"]})
        native = {"spec": spec, "role": pub.FORMAL_ROLE, "protocol_sha256": digest, "launcher_pid": launcher,
            "worker_pid": launcher, "run_token": token, "returncode": 1 if spec["implementation"] == "r2" else 0,
            "timed_out": False, "cleanup_unconfirmed": False, "source_unchanged": True, "report_present": True,
            "report_processing_valid": True, "handshake_sha256": pub.sha(prefix.with_suffix(".handshake.json")),
            "wall_s": 8.,
            "worker_handshake": handshake, "report_sha256": pub.sha(prefix.with_suffix(".json")),
            "log_sha256": pub.sha(prefix.with_suffix(".log")), "summary": raw["summary"],
            "checks": checks, "passed": spec["implementation"] == "r3", "task_complete": spec["implementation"] == "r3",
            "semantic_sha256": pub.object_sha(FixtureValidator.semantic_payload(raw)),
            "decision_physics_sha256": pub.object_sha(FixtureValidator.decision_physics_payload(raw)),
            "initial_layout_cache": {"relative_path": cache.relative_to(root).as_posix(), "present": True, "sha256": pub.sha(cache),
                                     "cache_identity_valid": True}, "layout_cache_existed_before": True,
            "safety_checks_passed": True}
        raw["r3_validation_identity"]["initial_layout_cache"] = deepcopy(native["initial_layout_cache"])
        write(prefix.with_suffix(".json"), raw)
        native.update(report_sha256=pub.sha(prefix.with_suffix(".json")),
            semantic_sha256=pub.object_sha(FixtureValidator.semantic_payload(raw)),
            decision_physics_sha256=pub.object_sha(FixtureValidator.decision_physics_payload(raw)))
        write(prefix.with_suffix(".result.json"), native)
        write(prefix.with_suffix(".started.json"), {"spec": spec, "role": pub.FORMAL_ROLE, "protocol_sha256": digest,
            "source_sha256": sources, "run_token": token, "launcher_pid": launcher,
            "handshake_path": prefix.with_suffix(".handshake.json").relative_to(root).as_posix(),
            "layout_cache_before": deepcopy(native["initial_layout_cache"])})
        request = {"spec": spec, "outer_token": "outer_" + label, "plan_sha256": pub.sha(out / "plan.json"),
            "reference_protocol_sha256": digest, "guard_sha256": plan["guard_source_sha256"],
            "output_root": "formal", "plan_path": "formal/plan.json"}
        write(outer.with_suffix(".request.json"), request)
        wrapper = {"spec": spec, "outer_token": request["outer_token"], "worker_pid": 20000 + index,
            "worker_parent_pid": 60, "guard_sha256": request["guard_sha256"], "plan_sha256": request["plan_sha256"],
            "request_sha256": reviewed.object_sha(request), "python_executable": handshake["python_executable"],
            "python_prefix": handshake["python_prefix"]}
        write(outer.with_suffix(".wrapper.handshake.json"), wrapper)
        completion = {"spec": spec, "outer_token": request["outer_token"], "wrapper_handshake_sha256": reviewed.object_sha(wrapper),
            "native_result_sha256": pub.sha(prefix.with_suffix(".result.json")), "cleanup_confirmed": True,
            "owned_children": [{"launcher_pid": launcher, "run_token": token, "launcher_exited": True}],
            "native_owned_handshake_bound": True, "native_worker_alive_after_launcher_exit": False}
        completion["native_result_relative_path"] = "cases/" + label + ".result.json"
        write(outer.with_suffix(".wrapper.complete.json"), completion)
        row = {"spec": spec, "native_result_sha256": pub.sha(prefix.with_suffix(".result.json")),
            "wrapper_handshake_sha256": pub.sha(outer.with_suffix(".wrapper.handshake.json")),
            "wrapper_completion_sha256": pub.sha(outer.with_suffix(".wrapper.complete.json")),
            "outer_supervision": {"launcher_pid": wrapper["worker_pid"], "elapsed_s": 10.,
                "strict_wall_passed": True, "launcher_returncode": 0, "exception": None},
            "native_passed": native["passed"], "supervision_passed": True, "strict_wall_passed": True,
            "cleanup_confirmed": True, "cleanup_unconfirmed": False, "metadata_errors": [],
            "native_result_identity": True, "source_and_guard_unchanged": True,
            "native_result_relative_path": "cases/" + label + ".result.json",
            "layout_before": deepcopy(native["initial_layout_cache"]),
            "wrapper_binding_checks": reviewed.wrapper_binding_checks(wrapper, completion, request, wrapper["worker_pid"],
                python_executable=wrapper["python_executable"], python_prefix=wrapper["python_prefix"]),
            "native_supervision_checks": FixtureValidator.native_supervision_checks(native, completion)}
        write(outer.with_suffix(".outer.result.json"), row)
        rows.append({**row, "native_summary": native["summary"], "native_task_complete": native["task_complete"],
                     "R6_plan_byte_identity_before_and_after": True})
    power = {"request_succeeded": True, "clear_succeeded": True, "same_thread_clear": True}
    checks = FixtureValidator.aggregate(protocol, rows, {"passed": True}, power)["checks"]
    summary = {"complete": True, "rows": rows, "plan_sha256": pub.sha(out / "plan.json"), "keep_awake": power,
               "passed": True, "checks": checks, "dataset_role": pub.FORMAL_ROLE,
               "implementation_mapping": protocol["implementation_mapping"]}
    write(out / "summary.json", summary)
    write(out / "progress.json", {"complete": True, "rows": rows, "plan_sha256": summary["plan_sha256"], "keep_awake": power})
    return out


def rechain_raw(root, label, mutate):
    out = Path(root) / "formal"
    prefix, outer = out / "cases" / label, out / "outer" / label
    raw = pub.read(prefix.with_suffix(".json"))
    mutate(raw)
    write(prefix.with_suffix(".json"), raw)
    native = pub.read(prefix.with_suffix(".result.json"))
    native.update(report_sha256=pub.sha(prefix.with_suffix(".json")),
                  semantic_sha256=pub.object_sha(FixtureValidator.semantic_payload(raw)),
                  decision_physics_sha256=pub.object_sha(FixtureValidator.decision_physics_payload(raw)))
    write(prefix.with_suffix(".result.json"), native)
    completion = pub.read(outer.with_suffix(".wrapper.complete.json"))
    completion["native_result_sha256"] = pub.sha(prefix.with_suffix(".result.json"))
    write(outer.with_suffix(".wrapper.complete.json"), completion)
    row = pub.read(outer.with_suffix(".outer.result.json"))
    row.update(native_result_sha256=pub.sha(prefix.with_suffix(".result.json")),
               wrapper_completion_sha256=pub.sha(outer.with_suffix(".wrapper.complete.json")))
    write(outer.with_suffix(".outer.result.json"), row)
    for name in ("summary.json", "progress.json"):
        data = pub.read(out / name)
        data["rows"] = [{**item, **row} if item["spec"]["label"] == label else item for item in data["rows"]]
        write(out / name, data)


def rechain_native_and_outer(root, label, mutate):
    out = Path(root) / "formal"
    prefix, outer = out / "cases" / label, out / "outer" / label
    native = pub.read(prefix.with_suffix(".result.json"))
    mutate(native)
    write(prefix.with_suffix(".result.json"), native)
    completion = pub.read(outer.with_suffix(".wrapper.complete.json"))
    completion["native_result_sha256"] = pub.sha(prefix.with_suffix(".result.json"))
    write(outer.with_suffix(".wrapper.complete.json"), completion)
    row = pub.read(outer.with_suffix(".outer.result.json"))
    row.update(native_result_sha256=pub.sha(prefix.with_suffix(".result.json")),
               wrapper_completion_sha256=pub.sha(outer.with_suffix(".wrapper.complete.json")))
    write(outer.with_suffix(".outer.result.json"), row)
    for name in ("summary.json", "progress.json"):
        data = pub.read(out / name)
        data["rows"] = [{**item, **row} if item["spec"]["label"] == label else item for item in data["rows"]]
        write(out / name, data)


def rechain_recorded_environment(root, label, prefix_value):
    out = Path(root) / "formal"
    prefix, outer = out / "cases" / label, out / "outer" / label
    handshake = pub.read(prefix.with_suffix(".handshake.json"))
    handshake["python_prefix"] = prefix_value
    write(prefix.with_suffix(".handshake.json"), handshake)
    raw = pub.read(prefix.with_suffix(".json"))
    raw["r3_validation_identity"].update(python_prefix=prefix_value,
        handshake_sha256=pub.sha(prefix.with_suffix(".handshake.json")))
    write(prefix.with_suffix(".json"), raw)
    native = pub.read(prefix.with_suffix(".result.json"))
    native.update(worker_handshake=handshake, handshake_sha256=pub.sha(prefix.with_suffix(".handshake.json")),
                  report_sha256=pub.sha(prefix.with_suffix(".json")))
    write(prefix.with_suffix(".result.json"), native)
    wrapper = pub.read(outer.with_suffix(".wrapper.handshake.json"))
    wrapper["python_prefix"] = prefix_value
    write(outer.with_suffix(".wrapper.handshake.json"), wrapper)
    completion = pub.read(outer.with_suffix(".wrapper.complete.json"))
    completion.update(wrapper_handshake_sha256=reviewed.object_sha(wrapper),
        native_result_sha256=pub.sha(prefix.with_suffix(".result.json")))
    write(outer.with_suffix(".wrapper.complete.json"), completion)
    row = pub.read(outer.with_suffix(".outer.result.json"))
    request = pub.read(outer.with_suffix(".request.json"))
    row.update(native_result_sha256=pub.sha(prefix.with_suffix(".result.json")),
        wrapper_handshake_sha256=pub.sha(outer.with_suffix(".wrapper.handshake.json")),
        wrapper_completion_sha256=pub.sha(outer.with_suffix(".wrapper.complete.json")),
        wrapper_binding_checks=reviewed.wrapper_binding_checks(wrapper, completion, request, wrapper["worker_pid"],
            python_executable=wrapper["python_executable"], python_prefix=wrapper["python_prefix"]))
    write(outer.with_suffix(".outer.result.json"), row)
    for name in ("summary.json", "progress.json"):
        data = pub.read(out / name)
        data["rows"] = [{**item, **row} if item["spec"]["label"] == label else item for item in data["rows"]]
        write(out / name, data)


class PublicationContracts(unittest.TestCase):
    def test_paths_reject_platform_escapes(self):
        for name in ("../x", "/x", "C:/x", "a\\b", "a//b", "a/./b", "a./b", "NUL.txt", "x:ads", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                pub.safe_name(name)

    def test_fixed_selection_is_first_in_original_order(self):
        cases = specs()
        selected = pub.fixed_cases({"cases": cases})
        self.assertEqual([row["label"] for row in selected], ["case00_r3", "case08_r3"])
        self.assertEqual(pub.fixed_cases({"cases": cases}, full=True), cases)
        selected[0]["seed"] = 1
        self.assertEqual(cases[1]["seed"], 9000)

    def test_invalid_fixed_protocols_reject(self):
        for kind in ("incomplete", "single", "duplicate_method", "missing_rgb"):
            cases = specs()
            if kind == "incomplete": cases.pop()
            elif kind == "single": cases[0]["single"] = True
            elif kind == "duplicate_method": cases[0]["implementation"] = "r3"
            else:
                for row in cases: row["mode"] = "truth_assisted"
            with self.subTest(kind=kind), self.assertRaises(ValueError): pub.fixed_cases({"cases": cases})

    def test_formal_fixed24_requires_eight_truth_four_rgb_pairs(self):
        for changed_pair in (7, 8):
            cases = specs()
            for row in cases[2 * changed_pair:2 * changed_pair + 2]:
                row["mode"] = "rgb_physical" if changed_pair == 7 else "truth_assisted"
            self.assertEqual(len(cases), 24)
            self.assertEqual(len({row["seed"] for row in cases}), 12)
            for full in (False, True):
                with self.subTest(changed_pair=changed_pair, full=full), self.assertRaises(ValueError):
                    pub.fixed_cases({"cases": cases}, full=full)

    def test_formal_seeds_cannot_be_reused_across_modes_or_hash_variants(self):
        for kind in ("cross_mode", "different_hash"):
            cases = specs()
            for row in cases[16:18]:
                row["seed"] = cases[0]["seed"]
                if kind == "different_hash":
                    row["mode"] = "truth_assisted"
                    row["hash_seed"] = 123
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                pub.fixed_cases({"cases": cases}, full=True)

    def test_formal_seed_and_mode_types_are_explicit(self):
        for field, value in (("seed", True), ("seed", -1), ("mode", "unknown")):
            cases = specs()
            for row in cases[:2]:
                row[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                pub.fixed_cases({"cases": cases})

    def test_full_graph_binds_failed_baseline_without_current_python_path(self):
        with tempfile.TemporaryDirectory() as temp:
            graph(temp)
            value = pub.recorded_run_bindings(temp, "formal/protocol.json", FixtureValidator())
            self.assertTrue(value["passed"])
            self.assertEqual(len(value["layout_cache_by_seed"]), 12)
            self.assertFalse(value["all_native_qualified_observation"])
            self.assertFalse(value["historical_paths_compared_to_current_root"])

    def test_fully_rechained_failed_baseline_identity_and_modes_reject(self):
        mutations = {
            "seed": lambda raw: raw.update(seed=1),
            "role": lambda raw: raw["r3_validation_identity"].update(role="different_role"),
            "module": lambda raw: raw["r3_validation_identity"].update(implementation_file="C:/old/main_ub4_9_r6.py"),
            "module_same_basename_wrong_root": lambda raw: raw["r3_validation_identity"].update(implementation_file="C:/wrong/source/main_ub4_9_r5.py"),
            "perception": lambda raw: raw.update(perception="rgb_physical"),
            "transport": lambda raw: raw.update(transport="physical"),
            "token": lambda raw: raw["r3_validation_identity"].update(run_token="different"),
        }
        for name, change in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                graph(temp)
                rechain_raw(temp, "case00_r2", change)
                with self.assertRaises(ValueError): pub.recorded_run_bindings(temp, "formal/protocol.json", FixtureValidator())

    def test_newly_executed_results_cannot_use_historical_path_exception(self):
        with tempfile.TemporaryDirectory() as temp:
            graph(temp)
            with self.assertRaises(ValueError):
                pub.recorded_run_bindings(temp, "formal/protocol.json", FixtureValidator(), historical=False)

    def test_new_runtime_explicit_root_and_worker_environment(self):
        for mutation in (None, "old_root", "old_venv"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                previous = FixtureValidator.current_root
                try:
                    FixtureValidator.current_root = Path(temp)
                    graph(temp, recorded_source_root=temp)
                    expected = {"source_root": temp, "python_executable": "C:/original/venv/Scripts/python.exe",
                                "venv_prefix": "C:/original/venv"}
                    if mutation == "old_root":
                        rechain_raw(temp, "case00_r2", lambda raw: raw["r3_validation_identity"].update(
                            implementation_file="C:/old/source/main_ub4_9_r5.py"))
                    elif mutation == "old_venv":
                        rechain_recorded_environment(temp, "case00_r2", "C:/old/reused_venv")
                    if mutation is None:
                        self.assertTrue(pub.recorded_run_bindings(temp, "formal/protocol.json", FixtureValidator(),
                            historical=False, expected_runtime=expected)["passed"])
                    else:
                        with self.assertRaises(ValueError):
                            pub.recorded_run_bindings(temp, "formal/protocol.json", FixtureValidator(),
                                historical=False, expected_runtime=expected)
                finally:
                    FixtureValidator.current_root = previous

    def test_rechained_native_derived_outcomes_and_safety_reject(self):
        for field in ("task_complete", "safety_checks_passed"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                graph(temp)
                rechain_native_and_outer(temp, "case00_r2", lambda row: row.update({field: not row[field]}))
                with self.assertRaises(ValueError):
                    pub.recorded_run_bindings(temp, "formal/protocol.json", FixtureValidator())

    def test_native_wall_must_fit_strict_budget_and_its_actual_outer_wall(self):
        for value in (1800.001, 10.01, -1.):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temp:
                graph(temp)
                rechain_native_and_outer(temp, "case00_r2", lambda row: row.update(wall_s=value))
                with self.assertRaises(ValueError):
                    pub.recorded_run_bindings(temp, "formal/protocol.json", FixtureValidator())

    def test_no_summary_false_flag_or_incomplete_progress_reclassification(self):
        for kind in ("missing_summary", "summary_false", "incomplete_progress", "wall_over"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                out = graph(temp)
                if kind == "missing_summary": (out / "summary.json").unlink()
                elif kind == "summary_false":
                    value = pub.read(out / "summary.json"); value["passed"] = False; write(out / "summary.json", value)
                elif kind == "incomplete_progress":
                    value = pub.read(out / "progress.json"); value["complete"] = False; write(out / "progress.json", value)
                else:
                    for name in ("summary.json", "progress.json"):
                        value = pub.read(out / name); value["rows"][0]["outer_supervision"]["elapsed_s"] = 1800.001; write(out / name, value)
                    target = out / "outer/case00_r2.outer.result.json"
                    value = pub.read(target); value["outer_supervision"]["elapsed_s"] = 1800.001; write(target, value)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    pub.recorded_run_bindings(temp, "formal/protocol.json", FixtureValidator())

    def test_worker_binding_is_recorded_environment_not_new_root(self):
        with tempfile.TemporaryDirectory() as temp:
            out = graph(temp)
            spec = specs()[0]
            native = pub.read(out / "cases/case00_r2.result.json")
            handshake = pub.read(out / "cases/case00_r2.handshake.json")
            identity = pub.read(out / "cases/case00_r2.json")["r3_validation_identity"]
            protocol = pub.read(out / "protocol.json")
            self.assertTrue(all(pub.recorded_worker_checks(handshake, identity, spec, protocol, native,
                pub.sha(out / "cases/case00_r2.handshake.json")).values()))
            identity["python_prefix"] = "C:/new/venv"
            self.assertFalse(all(pub.recorded_worker_checks(handshake, identity, spec, protocol, native,
                pub.sha(out / "cases/case00_r2.handshake.json")).values()))


class ReproductionContracts(unittest.TestCase):
    def gate(self, *, baseline=True, mismatch=False, physics_difference=False, safety=False):
        chosen = specs()[:2] if baseline else [specs()[1]]
        outcomes = [{"label": row["label"], "spec": row, "passed": row["implementation"] == "r3",
            "task_complete": row["implementation"] == "r3", "successes": 2 if row["implementation"] == "r2" else 3,
            "decision_physics_sha256": "a" * 64} for row in chosen]
        actual = deepcopy(outcomes)
        if mismatch: actual[0]["successes"] = 1
        if physics_difference: actual[0]["decision_physics_sha256"] = "b" * 64
        rows = [{"spec": row, "supervision_passed": True, "strict_wall_passed": True} for row in chosen]
        return replay.reproduction_gate(chosen, outcomes, rows, actual, {"candidate_physics": not safety},
            power={"request_succeeded": True, "clear_succeeded": True, "same_thread_clear": True}, source_identity=True)

    def test_faithful_baseline_failure_is_reproduction_pass(self):
        result = self.gate()
        self.assertTrue(result["reproduction_acceptance_passed"])
        self.assertFalse(result["all_native_qualified_observation"])

    def test_matching_task_outcomes_required(self):
        self.assertFalse(self.gate(mismatch=True)["reproduction_acceptance_passed"])

    def test_bitwise_physics_is_separate_observation(self):
        result = self.gate(physics_difference=True)
        self.assertTrue(result["reproduction_acceptance_passed"])
        self.assertFalse(result["recorded_decision_physics_all_match"])

    def test_original_candidate_physics_failure_not_waived(self):
        self.assertFalse(self.gate(safety=True)["reproduction_acceptance_passed"])

    def test_base_interpreter_must_be_independent_exact_runtime(self):
        facts = {"prefix": "C:/Python", "base_prefix": "C:/Python", "python": "3.14.7",
                 "implementation": "CPython", "platform": "Windows", "machine": "AMD64"}
        self.assertTrue(all(clean.base_interpreter_checks(facts).values()))
        for key, value in (("prefix", "C:/old/venv"), ("python", "3.14.8"), ("platform", "Linux")):
            self.assertFalse(all(clean.base_interpreter_checks({**facts, key: value}).values()))

    def test_runtime_cannot_switch_to_another_equal_version_venv_after_preparation(self):
        with tempfile.TemporaryDirectory() as temp:
            root, first, second = Path(temp) / "source", Path(temp) / "venv_A", Path(temp) / "old_venv_B"
            prepared = {"facts": {"executable": str(first / "Scripts/python.exe"), "prefix": str(first),
                "versions": {"numpy": "2.5.3"}, "core_origins": {"control": str(root / "control.py")}},
                "checks": {"identical_version_and_source": True}, "passed": True}
            certificate = {"isolated_source": str(root), "new_python": prepared["facts"]["executable"],
                "venv": str(first), "fresh_venv_created": True, "environment_verified": True,
                "strict_environment_commands_passed": True}
            self.assertTrue(all(replay.bound_environment_checks(prepared, prepared, certificate, root).values()))
            for key, value in (("prefix", str(second)), ("executable", str(second / "Scripts/python.exe"))):
                current = deepcopy(prepared); current["facts"][key] = value
                self.assertEqual(current["facts"]["versions"], prepared["facts"]["versions"])
                self.assertFalse(all(replay.bound_environment_checks(current, prepared, certificate, root).values()))

    def test_two_case_acceptance_never_claims_full_or_external(self):
        smoke = {"scope": "smoke", "complete": True, "native_outcomes": [{}, {}], "reproduction_acceptance_passed": True}
        result = clean.final_acceptance({"environment": True}, smoke, [{"passed": True}], True, True)
        self.assertTrue(result["passed"])
        self.assertFalse(result["full24_replayed"])
        self.assertFalse(result["external_independent_reproduction_completed"])
        self.assertFalse(clean.final_acceptance({"environment": True}, smoke, [{"passed": False}], True, True)["passed"])

    def test_unknown_native_outcomes_cannot_match_unknown_reference(self):
        chosen = [specs()[1]]
        unknown = [{"spec": chosen[0], "label": chosen[0]["label"], "passed": None,
                    "task_complete": None, "successes": None}]
        result = replay.reproduction_gate(chosen, unknown,
            [{"spec": chosen[0], "supervision_passed": True, "strict_wall_passed": True}], unknown,
            {"candidate": True}, power={"request_succeeded": True, "clear_succeeded": True, "same_thread_clear": True},
            source_identity=True)
        self.assertFalse(result["reproduction_acceptance_passed"])

    def test_runtime_origins_must_all_resolve_to_new_source_and_venv(self):
        with tempfile.TemporaryDirectory() as temp:
            root, venv = Path(temp) / "new_source", Path(temp) / "new_venv"
            lock = {"dependency" + str(i): "1.0" for i in range(21)}
            facts = {"python": "3.14.7", "implementation": "CPython", "platform": "Windows", "machine": "AMD64",
                "prefix": str(venv), "base_prefix": str(Path(temp) / "base"), "versions": lock,
                "distribution_origins": {name: str(venv / "Lib/site-packages") for name in lock},
                "core_origins": {name: str(root / (name + ".py")) for name in replay.CORE_MODULES},
                "dependency_origins": {name: str(venv / "Lib/site-packages" / name / "__init__.py")
                                       for name in ("mujoco", "numpy", "cv2", "matplotlib")},
                "user_site": False, "PYTHONPATH": None, "PYTHONHOME": None}
            self.assertTrue(all(replay.runtime_checks(facts, root, venv, lock).values()))
            for key, name in (("core_origins", "control"), ("dependency_origins", "numpy"),
                              ("distribution_origins", "dependency0")):
                changed = deepcopy(facts); changed[key][name] = str(Path(temp) / "old_source/origin.py")
                self.assertFalse(all(replay.runtime_checks(changed, root, venv, lock).values()))

    def test_every_new_runtime_helper_origin_is_required_from_extracted_source(self):
        helpers = {"grasp_parking_recovery_r6", "recovery_task_session_r6", "release_pose_r6",
            "rgb_visibility_r6", "rgb_perception_r6", "pick_feedback_recovery_r6",
            "pick_navigation_recovery_r6", "pick_arrival_precision_r6", "probe_motion_r6",
            "nav_phase_lattice_r6", "geometric_astar_memo_r6", "exact_zero_turn_r6",
            "transport_policy_r6", "clearance_penalty_precompute_r6", "postplacement_rgb_epoch_r6",
            "phase_payload_context_r6", "release_center_r6", "strict_parking_precision_r6",
            "departure_readiness_r6", "legacy_body_axis_exit_r6"}
        self.assertTrue(helpers.issubset(replay.CORE_MODULES))
        self.assertEqual(len(replay.CORE_MODULES), len(set(replay.CORE_MODULES)))
        with tempfile.TemporaryDirectory() as temp:
            root, venv = Path(temp) / "new_source", Path(temp) / "new_venv"
            lock = {"dependency" + str(i): "1.0" for i in range(21)}
            facts = {"python": "3.14.7", "implementation": "CPython", "platform": "Windows", "machine": "AMD64",
                "prefix": str(venv), "base_prefix": str(Path(temp) / "base"), "versions": lock,
                "distribution_origins": {name: str(venv / "Lib/site-packages") for name in lock},
                "core_origins": {name: str(root / (name + ".py")) for name in replay.CORE_MODULES},
                "dependency_origins": {name: str(venv / "Lib/site-packages" / name / "__init__.py")
                                       for name in ("mujoco", "numpy", "cv2", "matplotlib")},
                "user_site": False, "PYTHONPATH": None, "PYTHONHOME": None}
            self.assertTrue(all(replay.runtime_checks(facts, root, venv, lock).values()))
            for name in sorted(helpers):
                for mutation in ("old_source", "missing"):
                    changed = deepcopy(facts)
                    if mutation == "old_source":
                        changed["core_origins"][name] = str(Path(temp) / "old_source" / (name + ".py"))
                    else:
                        del changed["core_origins"][name]
                    with self.subTest(helper=name, mutation=mutation):
                        self.assertFalse(all(replay.runtime_checks(changed, root, venv, lock).values()))

    def test_postplacement_epoch_origin_cannot_be_missing_or_from_previous_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root, venv = Path(temp) / "published_source", Path(temp) / "new_venv"
            helper = "postplacement_rgb_epoch_r6"
            self.assertIn(helper, replay.CORE_MODULES)
            facts = {"prefix": str(venv), "base_prefix": str(Path(temp) / "base"),
                "core_origins": {name: str(root / (name + ".py")) for name in replay.CORE_MODULES}}
            gate = "actual_core_origins_from_extracted_source"
            self.assertTrue(replay.runtime_checks(facts, root, venv, {})[gate])
            for mutation in ("missing", "old_source"):
                changed = deepcopy(facts)
                if mutation == "missing": del changed["core_origins"][helper]
                else: changed["core_origins"][helper] = str(Path(temp) / "previous_source" / (helper + ".py"))
                with self.subTest(mutation=mutation):
                    self.assertFalse(replay.runtime_checks(changed, root, venv, {})[gate])

    def test_strict_precision_origin_must_be_present_and_from_new_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root, venv = Path(temp) / "published_source", Path(temp) / "new_venv"
            name = "strict_parking_precision_r6"
            self.assertEqual(len(replay.CORE_MODULES), 32)
            self.assertIn(name, replay.CORE_MODULES)
            facts = {"prefix": str(venv), "base_prefix": str(Path(temp) / "base"),
                "core_origins": {key: str(root / (key + ".py")) for key in replay.CORE_MODULES}}
            gate = "actual_core_origins_from_extracted_source"
            self.assertTrue(replay.runtime_checks(facts, root, venv, {})[gate])
            for mutation in ("missing", "old_source"):
                changed = deepcopy(facts)
                if mutation == "missing": del changed["core_origins"][name]
                else: changed["core_origins"][name] = str(Path(temp) / "old_source" / (name + ".py"))
                with self.subTest(mutation=mutation):
                    self.assertFalse(replay.runtime_checks(changed, root, venv, {})[gate])

    def test_departure_readiness_origin_is_required_in_exact32_new_source_modules(self):
        with tempfile.TemporaryDirectory() as temp:
            root, venv = Path(temp) / "published_source", Path(temp) / "new_venv"
            name = "departure_readiness_r6"
            self.assertEqual(len(replay.CORE_MODULES), 32)
            self.assertEqual(len(set(replay.CORE_MODULES)), 32)
            self.assertIn(name, replay.CORE_MODULES)
            facts = {"prefix": str(venv), "base_prefix": str(Path(temp) / "base"),
                "core_origins": {key: str(root / (key + ".py")) for key in replay.CORE_MODULES}}
            gate = "actual_core_origins_from_extracted_source"
            self.assertTrue(replay.runtime_checks(facts, root, venv, {})[gate])
            for mutation in ("missing", "old_source", "unexpected_module"):
                changed = deepcopy(facts)
                if mutation == "missing":
                    del changed["core_origins"][name]
                elif mutation == "old_source":
                    changed["core_origins"][name] = str(Path(temp) / "old_source" / (name + ".py"))
                else:
                    changed["core_origins"]["unknown_departure_adapter"] = str(root / "unknown_departure_adapter.py")
                with self.subTest(mutation=mutation):
                    self.assertFalse(replay.runtime_checks(changed, root, venv, {})[gate])

    def test_body_axis_exit_origin_is_required_from_this_exact32_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root, venv = Path(temp) / "published_source", Path(temp) / "new_venv"
            name = "legacy_body_axis_exit_r6"
            self.assertEqual(len(replay.CORE_MODULES), 32)
            self.assertEqual(len(set(replay.CORE_MODULES)), 32)
            facts = {"prefix": str(venv), "base_prefix": str(Path(temp) / "base"),
                "core_origins": {key: str(root / (key + ".py")) for key in replay.CORE_MODULES}}
            gate = "actual_core_origins_from_extracted_source"
            self.assertTrue(replay.runtime_checks(facts, root, venv, {})[gate])
            for mutation in ("missing", "old_source", "unexpected_module"):
                changed = deepcopy(facts)
                if mutation == "missing":
                    del changed["core_origins"][name]
                elif mutation == "old_source":
                    changed["core_origins"][name] = str(Path(temp) / "old_source" / (name + ".py"))
                else:
                    changed["core_origins"]["unknown_body_axis_adapter"] = str(root / "unknown_body_axis_adapter.py")
                with self.subTest(mutation=mutation):
                    self.assertFalse(replay.runtime_checks(changed, root, venv, {})[gate])

    def test_clean_command_provenance_recomputes_timing_awake_and_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            directory, support = Path(temp) / "logs", {"support.py": "a" * 64}
            directory.mkdir()
            names = ["base_interpreter", "create_venv", "offline_install", "pip_check", "runtime_identity"]
            audit = {"commands": []}
            for name in names:
                log, err = directory / (name + ".log"), directory / (name + ".stderr.log")
                log.write_text("fixture", encoding="utf-8"); err.write_text("", encoding="utf-8")
                record = {"passed": True, "cleanup_confirmed": True, "supervisor_source_unchanged": True,
                    "strict_outer_supervision": {"elapsed_s": 1., "budget_s": 600., "strict_wall_passed": True,
                        "launcher_returncode": 0, "exception": None},
                    "keep_awake": {"request_succeeded": True, "clear_succeeded": True, "same_thread_clear": True},
                    "stdout_sha256": pub.sha(log), "stderr_sha256": pub.sha(err)}
                path = directory / (name + ".command.json"); write(path, record)
                sources_path = directory / (name + ".r6_sources.json")
                write(sources_path, {"source_sha256": support, "passed": True, "legacy_command_sha256": pub.sha(path)})
                audit["commands"].append({"name": name, "passed": True, "command_record_sha256": pub.sha(path),
                    "r6_sources_record_sha256": pub.sha(sources_path)})
            self.assertTrue(replay.clean_command_bindings(Path(temp) / "audit.json", audit, support, smoke=True))
            with self.assertRaises(ValueError): replay.clean_command_bindings(Path(temp) / "audit.json", audit, support, smoke=False)
            path = directory / "offline_install.command.json"
            changed = pub.read(path); changed["strict_outer_supervision"]["elapsed_s"] = 601.; write(path, changed)
            sources_path = directory / "offline_install.r6_sources.json"
            source_record = pub.read(sources_path); source_record["legacy_command_sha256"] = pub.sha(path); write(sources_path, source_record)
            audit["commands"][2].update(command_record_sha256=pub.sha(path), r6_sources_record_sha256=pub.sha(sources_path))
            with self.assertRaises(ValueError): replay.clean_command_bindings(Path(temp) / "audit.json", audit, support, smoke=True)

    def test_full_warm_requires_unchanged_two_case_raw_artifact_rebinding(self):
        with tempfile.TemporaryDirectory() as temp:
            root, archive = Path(temp) / "source", Path(temp) / "fixture.zip"
            root.mkdir()
            write(root / pub.INDEX, {"publication_support_sha256": {"support.py": "a" * 64}})
            with zipfile.ZipFile(archive, "x") as handle:
                handle.writestr(pub.INDEX, (root / pub.INDEX).read_bytes())
            manifest_sha = pub.sha(root / pub.INDEX)
            summary_path = root / "subset/summary.json"
            write(summary_path, {"scope": "smoke", "reproduction_acceptance_passed": True, "plan_sha256": "a" * 64})
            audit_path = Path(temp) / "audit.json"
            audit = {"release": "U-B4.9-R6", "environment_verified": True, "manifest_sha256": manifest_sha,
                "isolated_source": str(root), "new_python": sys.executable, "venv": sys.prefix,
                "fresh_venv_created": True, "strict_environment_commands_passed": True, "passed": True,
                "smoke_complete": True, "smoke_reproduction_acceptance_passed": True,
                "archive": str(archive), "archive_sha256": pub.sha(archive),
                "smoke_summary": {"path": str(summary_path), "sha256": pub.sha(summary_path)}}
            write(audit_path, audit)
            with patch.object(replay, "ROOT", root), patch.object(replay, "clean_command_bindings", return_value=True), \
                    patch.object(replay, "verify_completed_replay", return_value={"reproduction_acceptance_passed": True}) as binder:
                replay.clean_audit_identity(audit_path, manifest_sha)
                binder.assert_called_once_with(summary_path.parent / "replay_plan.json", "a" * 64)
                summary_path.write_text("{}", encoding="utf-8")
                with self.assertRaises(ValueError): replay.clean_audit_identity(audit_path, manifest_sha)


class ArchiveContracts(unittest.TestCase):
    def setUp(self):
        content = b"# synthetic non-executable fixture\n"
        fixture = NormativeFixture({"validation_ub4_r6.py": hashlib.sha256(content).hexdigest()})
        patcher = patch.object(pub, "DEVELOPMENT_LEDGER_SHA256", fixture.digest(pub.DEVELOPMENT_LEDGER))
        patcher.start(); self.addCleanup(patcher.stop)
        pilot_patcher = patch.object(pub, "ACCEPTED_FIVE_PILOT_SHA256", fixture.accepted_pilot_pin)
        pilot_patcher.start(); self.addCleanup(pilot_patcher.stop)
        history_patcher = patch.object(pub, "ACCEPTED_PILOT_HISTORY_SHA256", fixture.accepted_history_pin)
        history_patcher.start(); self.addCleanup(history_patcher.stop)

    def archive(self, directory, *, missing=False, corrupt=False, duplicate=False, unsafe=False, installed=False, bad_manifest=False):
        directory = Path(directory)
        payload = {"validation_ub4_r6.py": b"# synthetic non-executable fixture\n"}
        source_pins = {name: hashlib.sha256(content).hexdigest() for name, content in payload.items()}
        protocol = {"dataset_role": pub.FORMAL_ROLE, "cases": specs(), "source_sha256": source_pins}
        normative = NormativeFixture(source_pins)
        protocol["development_audits"] = normative.formal["development_audits"]
        protocol_name = "formal/protocol.json"
        payload[protocol_name] = json.dumps(protocol).encode()
        for name in pub.SUPPORT_FILES:
            payload[name] = b"# small publication-support fixture\n"
        payload.update(normative.files)
        if installed: payload["venv/Lib/site-packages/copied.py"] = b"# forbidden installed environment\n"
        files = {name: {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)} for name, content in payload.items()}
        manifest = {"schema_version": 1, "release": "U-B4.9-R6", "qualification_passed": True,
            "files": files, "file_count": len(files),
            "payload_bytes": sum(info["bytes"] for info in files.values()), "frozen_robot_source_sha256": source_pins,
            "publication_support_sha256": {name: files[name]["sha256"] for name in pub.SUPPORT_FILES},
            "development_requirements_bindings": normative.bindings(),
            "qualification_protocol": protocol_name, "qualification_protocol_sha256": files[protocol_name]["sha256"]}
        if bad_manifest: manifest["qualification_passed"] = False
        path = directory / "fixture.zip"
        with zipfile.ZipFile(path, "x") as archive:
            for index, (name, content) in enumerate(payload.items()):
                if missing and index == 0: continue
                archive.writestr(name, b"changed" if corrupt and index == 0 else content)
            archive.writestr(pub.INDEX, json.dumps(manifest))
            if duplicate:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    archive.writestr("VALIDATION_UB4_R6.py", b"case collision")
            if unsafe: archive.writestr("../outside.txt", b"escape")
        return path

    def test_small_byte_archive_verifies_without_claiming_physics(self):
        self.assertEqual((pub.MAX_FILES, pub.MAX_MEMBER_BYTES, pub.MAX_TOTAL_BYTES),
                         (20000, 512 * 1024**2, 8 * 1024**3))
        with tempfile.TemporaryDirectory() as temp:
            path = self.archive(temp)
            result = pub.verify_archive(path, pub.sha(path))
            self.assertTrue(result["passed"])
            self.assertFalse(result["independent_physics_recomputed_by_this_archive_check"])

    def test_archive_missing_corrupt_duplicate_and_traversal_reject(self):
        for kind in ("missing", "corrupt", "duplicate", "unsafe", "installed", "bad_manifest"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                path = self.archive(temp, **{kind: True})
                with self.assertRaises(ValueError): pub.verify_archive(path, pub.sha(path))

    def test_explicit_archive_pin_is_required(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.archive(temp)
            with self.assertRaises(ValueError): pub.verify_archive(path, "f" * 64)

    def test_R6_release_guide_and_bench_documents_are_required_byte_pinned_support(self):
        documents = {"REPRODUCIBILITY_UB4_R6.md", "README.md",
            "output/research/ub4_r6/bench_validation_plan_r6.md",
            "output/research/ub4_r6/bench_manipulation_contact_addendum.md",
            "output/research/ub4_r6/bench_manipulation_contact_protocol_template.json"}
        self.assertTrue(documents.issubset(pub.SUPPORT_FILES))
        self.assertEqual(len(pub.SUPPORT_FILES), len(set(pub.SUPPORT_FILES)))
        self.assertNotIn("output/research/bench_validation_plan.md", pub.SUPPORT_FILES)
        for mutation in ("changed_bytes", "removed_with_reconnected_manifest"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                original = self.archive(temp)
                with zipfile.ZipFile(original) as archive:
                    payload = {name: archive.read(name) for name in archive.namelist()}
                guide = "REPRODUCIBILITY_UB4_R6.md"
                if mutation == "changed_bytes":
                    payload[guide] = b"changed documentation must not silently rebind\n"
                else:
                    del payload[guide]
                    manifest = json.loads(payload[pub.INDEX])
                    del manifest["files"][guide]
                    del manifest["publication_support_sha256"][guide]
                    manifest["file_count"] = len(manifest["files"])
                    manifest["payload_bytes"] = sum(row["bytes"] for row in manifest["files"].values())
                    payload[pub.INDEX] = json.dumps(manifest).encode()
                changed = Path(temp) / "changed.zip"
                with zipfile.ZipFile(changed, "x") as archive:
                    for name, content in payload.items(): archive.writestr(name, content)
                with self.assertRaises(ValueError): pub.verify_archive(changed, pub.sha(changed))

    def test_extraction_is_new_directory_and_manifest_drift_rejects(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.archive(temp)
            root = Path(temp) / "new_source"
            manifest, digest = clean.extract_verified(path, root, pub.sha(path))
            self.assertEqual(pub.verify_directory(root, digest), manifest)
            with self.assertRaises(FileExistsError): clean.extract_verified(path, root, pub.sha(path))
            (root / "validation_ub4_r6.py").write_bytes(b"changed")
            with self.assertRaises(ValueError): pub.verify_directory(root, digest)

    def test_normative_and_closed_ledger_members_cannot_be_removed_or_changed(self):
        required = {pub.NORMATIVE_V1, pub.NORMATIVE_V2, pub.NORMATIVE_V3, pub.HISTORICAL_D4_LEDGER,
            pub.DEVELOPMENT_LEDGER, pub.ACCEPTED_FIVE_PILOT_LEDGER}
        self.assertTrue(required.issubset(pub.SUPPORT_FILES))
        for name in sorted(required):
            for mutation in ("changed_bytes", "removed_with_reconnected_manifest"):
                with self.subTest(name=name, mutation=mutation), tempfile.TemporaryDirectory() as temp:
                    original = self.archive(temp)
                    with zipfile.ZipFile(original) as archive:
                        payload = {key: archive.read(key) for key in archive.namelist()}
                    if mutation == "changed_bytes":
                        payload[name] = b"changed normative/evidence member\n"
                    else:
                        del payload[name]
                        manifest = json.loads(payload[pub.INDEX])
                        del manifest["files"][name]
                        del manifest["publication_support_sha256"][name]
                        manifest["file_count"] = len(manifest["files"])
                        manifest["payload_bytes"] = sum(row["bytes"] for row in manifest["files"].values())
                        payload[pub.INDEX] = json.dumps(manifest).encode()
                    changed = Path(temp) / "changed.zip"
                    with zipfile.ZipFile(changed, "x") as archive:
                        for key, content in payload.items(): archive.writestr(key, content)
                    with self.assertRaises(ValueError): pub.verify_archive(changed, pub.sha(changed))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.output:
        support_hashes = {name: pub.sha(pub.ROOT / name) if (pub.ROOT / name).is_file() else None
                          for name in pub.SUPPORT_FILES}
        missing_support = [name for name, digest in support_hashes.items() if digest is None]
        pub.save(args.output, {"schema_version": 1, "role": "pure_small_synthetic_fixtures_not_actual_reproduction",
            "passed": result.wasSuccessful(), "tests_run": result.testsRun,
            "failures": len(result.failures), "errors": len(result.errors),
            "source_sha256": support_hashes,
            "missing_real_support_files": missing_support,
            "support_input_snapshot_complete": not missing_support,
            "actual_development_or_formal_qualification_checked": False,
            "publication_resource_limits": {"maximum_files": pub.MAX_FILES,
                "maximum_member_bytes": pub.MAX_MEMBER_BYTES, "maximum_total_bytes": pub.MAX_TOTAL_BYTES},
            "capacity_change_is_not_a_physical_or_statistical_gate_change": True,
            "simulation_executed": False, "new_venv_created": False,
            "real_publication_archive_built": False, "small_synthetic_fixture_archives_only": True,
            "new_formal_holdout_created": False, "external_reproduction_completed": False})
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
