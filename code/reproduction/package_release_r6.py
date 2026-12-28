"""Byte-pinned R6 publication support, separate from the robot source freeze.

Building requires a completed, qualified, newly preregistered R5/R6 fixed24.
Failed and incomplete older evidence remains historical, never requalified.
Importing this module does not import a robot or construct a simulator.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
INDEX = "PACKAGE_MANIFEST_R6.json"
FORMAL_ROLE = "preregistered_unseen_layouts_not_external_reproduction"
LOCK = "requirements-reproduction-v3.txt"
WHEEL_ROOT = "output/research/ub4_r3/clean_environment"
SUPPORT_FILES = ("package_release_r6.py", "reproduce_published_package_r6.py",
                 "replay_published_fixed24_r6.py", "validate_publication_support_r6.py",
                 "REPRODUCIBILITY_UB4_R6.md",
                 "README.md",
                 "output/research/ub4_r6/development_acceptance_requirements_v1.json",
                 "output/research/ub4_r6/development_acceptance_requirements_v2.json",
                 "output/research/ub4_r6/development_acceptance_requirements_v3.json",
                 "output/research/ub4_r6/diagnostics/finalD4_414_fixed16_independent_audit_v1.json",
                 "output/research/ub4_r6/diagnostics/finalD6_414_fixed18_independent_audit_v1.json",
                 "output/research/ub4_r6/diagnostics/feedback_recovery_five414_independent_audit_v1.json",
                 "output/research/ub4_r6/bench_validation_plan_r6.md",
                 "output/research/ub4_r6/bench_manipulation_contact_addendum.md",
                 "output/research/ub4_r6/bench_manipulation_contact_protocol_template.json",
                 "output/research/ub4_r6/development_repairs/bench_document_history_restore_v1.json",
                 "output/research/ub4_r6/development_repairs/bench_plan_pre_restore_20261026.md",
                 "output/research/ub4_r6/development_repairs/publication_resource_limit_v1.json")
# Archive-resource capacity only: every physical/statistical qualification,
# member/file-count/path/byte-identity check remains unchanged.
MAX_FILES, MAX_MEMBER_BYTES, MAX_TOTAL_BYTES = 20000, 512 * 1024**2, 8 * 1024**3
NORMATIVE_V1 = "output/research/ub4_r6/development_acceptance_requirements_v1.json"
NORMATIVE_V2 = "output/research/ub4_r6/development_acceptance_requirements_v2.json"
NORMATIVE_V3 = "output/research/ub4_r6/development_acceptance_requirements_v3.json"
HISTORICAL_D4_LEDGER = "output/research/ub4_r6/diagnostics/finalD4_414_fixed16_independent_audit_v1.json"
HISTORICAL_D4_LEDGER_SHA256 = "d3c8ccbf3b92def9120591dd5cc90c95e432ecb9cb064cae88d3139ca48a6c10"
DEVELOPMENT_LEDGER = "output/research/ub4_r6/diagnostics/finalD6_414_fixed18_independent_audit_v1.json"
# Deliberately unready until the actual eighteen-case independent audit closes.
# Never substitute a prefix hash, a guessed value, or a previous sixteen-case ledger.
DEVELOPMENT_LEDGER_SHA256 = "8941e0128fd4df018471938f059735ea4120cfc76bb5a858d831ea7bb7e52926"
ACCEPTED_FIVE_PILOT_SHA256 = "ad36c64a08fde2a906d51ab40ad6448e849bc540347fdb771e0c48678ab1105c"
ACCEPTED_FIVE_PILOT_LEDGER = "output/research/ub4_r6/diagnostics/feedback_recovery_five414_independent_audit_v1.json"
ACCEPTED_PILOT_HISTORY = "output/research/ub4_r6/development/accepted_D6_feedback_pilots_history_v1/accepted_D6_feedback_pilots_history_v1.zip"
ACCEPTED_PILOT_HISTORY_MANIFEST = "output/research/ub4_r6/development/accepted_D6_feedback_pilots_history_v1/archive_manifest.json"
ACCEPTED_PILOT_HISTORY_SHA256 = "e0fc29d665baef5695a8900c4bf283f9f39ff0fd51760d58d4d811af8c799a34"  # Authorized real archive and all-member readback completed.
NORMATIVE_SHA256 = {
    NORMATIVE_V1: "012cbf4ba4705ca3f03bb6e9a375103de7a758a5956eb8f2c1e1807a203f466f",
    NORMATIVE_V2: "d70fadd6d488c60d04c9b5a798915487ad321e0e0aa482a707d9ce031929dbc3",
    NORMATIVE_V3: "9ff3ed76c63e9ae52c6501d75ff39bd8ae998c92999eb023d44771aa546c46cc",
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def read(path):
    def reject(value):
        raise ValueError("Non-finite JSON: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def safe_name(name):
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError("Archive name must be a nonempty relative string")
    if any(char in name for char in '\\:<>"|?*') or PurePosixPath(name).is_absolute() or PureWindowsPath(name).drive:
        raise ValueError("Unsafe archive path")
    parts = name.split("/")
    if any(part in ("", ".", "..") or part.rstrip(" .") != part for part in parts):
        raise ValueError("Unsafe archive component")
    if any(part.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                                          *(f"LPT{i}" for i in range(1, 10))} for part in parts):
        raise ValueError("Windows device archive component")
    return name


def inside(root, name):
    root = Path(root).resolve()
    path = root.joinpath(*PurePosixPath(safe_name(name)).parts).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("File escapes its declared source root")
    return path


def d6_candidate_acceptance_checks(ledger):
    """Recheck the real eighteen-case writer's full acceptance conjunction."""
    rows = ledger.get("rows", [])
    repeat = [row for row in rows if isinstance(row, dict) and row.get("spec", {}).get("seed") == 102679]
    recorded = ledger.get("seed102679_repeatability") or {}
    sha_domain = lambda value: isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None
    digests = {key: [row.get(key) for row in repeat] for key in
               ("semantic_sha256_recomputed", "decision_physics_sha256_recomputed")}
    expected = ledger.get("canonical_expected_branches") or {}
    def actual_branch(seed):
        primitive = {"kind": "strict_empty20mm", "native_tol_m": .005, "acceptance_radius_m": .020} if seed == 1734953015 else {
            "kind": "original_native67mm", "native_tol_m": .05, "acceptance_radius_m": .067}
        return any(isinstance(event, dict) and event.get("primitive") == primitive
            and event.get("checkpoint_verified") is True and event.get("parent_plan_and_drive_returned_true") is True
            and event.get("replan_completion_verified") is True
            and bool(event.get("successful_checkpoint_additional_recomputation"))
            and all(value is True for value in event["successful_checkpoint_additional_recomputation"].values())
            and (seed != 1734953015 or bool(event.get("continuous_geometry_and_dispatch_checks"))
                and all(value is True for value in event["continuous_geometry_and_dispatch_checks"].values()))
            for row in rows if row.get("spec", {}).get("seed") == seed
            for event in (row.get("candidate_additional_evidence", {}).get("typed_checkpoint_evidence") or []))
    final = ledger.get("final_checks") or {}
    return {"declared_D6_candidate_acceptance": ledger.get("development18_candidate_acceptance_observed") is True,
        "original_native_qualification": len(rows) == 18 and ledger.get("original_summary_passed") is True
            and all(row.get("original_native_qualified") is True and row.get("original_task_complete") is True for row in rows),
        "original_audit_integrity": ledger.get("evidence_integrity_passed") is True,
        "complete_final_closure": ledger.get("complete") is True and all(final.get(key) is True for key in
            ("all_eighteen_original_closed", "summary_matches_registered_sealed_rows", "original_aggregate_recomputed",
             "all_original_ten_artifacts_per_case_still_exact", "final_source_plan_bundle_original_failure_pins", "supervisor_snapshot"))
            and all(value is True for value in final.values()),
        "actual_expected_checkpoint_branches": ledger.get("all_expected_typed_branches_observed") is True
            and all(expected.get(str(seed)) is True and actual_branch(seed) for seed in (1734953015, 1614255207, 1759251300)),
        "three_independent_repeats_qualified": len(repeat) == 3 and recorded.get("complete") is True
            and recorded.get("passed") is True and all(row.get("original_native_qualified") is True for row in repeat),
        "repeat_semantic_and_common_exact": recorded.get("semantic_sha256") == digests["semantic_sha256_recomputed"]
            and recorded.get("decision_physics_sha256") == digests["decision_physics_sha256_recomputed"]
            and all(len(values) == 3 and all(sha_domain(value) for value in values) and len(set(values)) == 1 for values in digests.values()),
        "repeat_cache_and_owned_processes": recorded.get("three_unique_owned_run_tokens") is True
            and isinstance(recorded.get("layout_cache_sha256"), list) and len(recorded["layout_cache_sha256"]) == 3
            and all(sha_domain(value) for value in recorded["layout_cache_sha256"]) and len(set(recorded["layout_cache_sha256"])) == 1}


def development_requirements_bindings(protocol, *, read_json, digest, exists):
    """Pure normative/recorded-evidence binding, not a monitor or physics gate.

    Recorded absolute worker/source identities stay historical. Only declared
    relative artifact paths and bytes are connected here; actual new-runtime
    origins remain the responsibility of the existing reproduction checks.
    """
    def need(value, message):
        if not value:
            raise ValueError("Development requirements binding: " + message)
    files = {}
    def bind_file(name, expected=None):
        name = safe_name(name)
        need(exists(name), "missing " + name)
        value = digest(name)
        need(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "invalid byte identity: " + name)
        need(expected is None or value == expected, "changed bytes: " + name)
        files[name] = value
        return value
    def bind_pinned_file(name, expected):
        need(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
             "explicit artifact byte pin is required")
        return bind_file(name, expected)
    def load(name, expected=None):
        bind_file(name, expected)
        data = read_json(name)
        need(isinstance(data, dict), "JSON object required: " + name)
        return data
    def load_pinned(name, expected):
        need(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
             "explicit artifact byte pin is required")
        return load(name, expected)
    def source_graph(values):
        return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    def integer(mapping, key, expected):
        return type(mapping.get(key)) is int and mapping[key] == expected
    try:
        v1, v2 = load_pinned(NORMATIVE_V1, NORMATIVE_SHA256[NORMATIVE_V1]), load_pinned(NORMATIVE_V2, NORMATIVE_SHA256[NORMATIVE_V2])
        v3 = load_pinned(NORMATIVE_V3, NORMATIVE_SHA256[NORMATIVE_V3])
        need(v2.get("original_v1_sha256") == files[NORMATIVE_V1], "v2 parent-v1 bytes differ")
        need(v3.get("original_v2_sha256") == files[NORMATIVE_V2] and v3.get("original_v1_sha256") == files[NORMATIVE_V1]
             and v3.get("fixed_case_order", [])[:16] == v2.get("fixed_case_order")
             and [(row.get("seed"), row.get("mode"), row.get("label")) for row in v3.get("fixed_case_order", [])[16:]] == [
                 (714243693, "truth_assisted", "observed_former_D4_truth07_714243693"),
                 (1620910534, "rgb_physical", "observed_former_D4_rgb02_1620910534")],
             "v3 must preserve both parents and the exact original sixteen prefix plus two observed identities")
        need(integer(v3, "expected_case_count", 18) and integer(v3, "expected_distinct_layout_count", 16)
             and integer(v3, "expected_requested_target_total", 54) and integer(v3, "requested_target_count_per_case", 3)
             and v3.get("single_for_every_case") is False
             and v3.get("hard_acceptance_requirements") == v2.get("hard_acceptance_requirements")
             and v3.get("seed_102679_repeatability_requirements") == v2.get("seed_102679_repeatability_requirements"),
             "eighteen full three-target invocations and every original hard gate remain required")
        required = []
        for row in v3.get("fixed_case_order", []):
            need(isinstance(row, dict) and type(row.get("seed")) is int and row["seed"] >= 0
                 and row.get("mode") in {"truth_assisted", "rgb_physical"} and row.get("single") is False
                 and isinstance(row.get("label"), str) and re.fullmatch(r"[A-Za-z0-9_-]+", row["label"]) is not None,
                 "invalid normative case identity")
            hash_seed, delay = row.get("python_hash_seed"), row.get("development_delay_perturbation_ms")
            need(isinstance(hash_seed, str) and hash_seed.isascii() and hash_seed.isdigit()
                 and str(int(hash_seed)) == hash_seed and 0 <= int(hash_seed) <= 4294967295,
                 "invalid normative hash seed")
            need(type(delay) in (int, float) and math.isfinite(delay) and 0 <= delay < 1000,
                 "invalid normative delay")
            required.append({"implementation": "r3", "seed": row["seed"], "mode": row["mode"],
                "single": False, "label": row["label"], "hash_seed": int(hash_seed), "query_delay_ms": float(delay)})
        need(len(required) == 18 and len({row["label"] for row in required}) == 18
             and len({row["seed"] for row in required}) == 16, "normative case count/order domain differs")
        def same_cases(values):
            return bool(isinstance(values, list) and len(values) == len(required) and all(
                isinstance(got, dict) and set(got) == set(wanted)
                and type(got.get("seed")) is int and type(got.get("hash_seed")) is int
                and type(got.get("single")) is bool
                and all(type(got.get(key)) is str for key in ("implementation", "mode", "label"))
                and type(got.get("query_delay_ms")) in (int, float)
                and math.isfinite(got["query_delay_ms"]) and got == wanted
                for got, wanted in zip(values, required)))
        refs = protocol.get("development_audits")
        need(isinstance(refs, list) and refs and all(isinstance(row, dict) for row in refs),
             "formal protocol has no development references")
        need(len({row.get("path") for row in refs}) == len(refs), "duplicated development references")
        candidates = []
        for ref in refs:
            name = safe_name(ref["path"])
            need(name.startswith("output/research/ub4_r6/development/") and PurePosixPath(name).name == "summary.json",
                 "reference must be an explicit canonical development summary")
            summary = load_pinned(name, ref.get("sha256"))
            directory = PurePosixPath(name).parent
            plan_name = str(directory / "plan.json")
            plan = load_pinned(plan_name, ref.get("plan_sha256"))
            need(summary.get("plan_sha256") == files[plan_name], "summary and plan bytes disagree")
            previous_name = safe_name(plan["reference_protocol"])
            previous = load_pinned(previous_name, plan.get("reference_protocol_sha256"))
            need(PurePosixPath(previous_name).parent == directory and plan.get("output_root") == str(directory),
                 "development plan directory differs")
            need(isinstance(previous.get("source_sha256"), dict) and previous["source_sha256"],
                 "development source map is absent")
            need(previous.get("source_sha256") == protocol.get("source_sha256"), "development source differs from formal source")
            binding_name = str(directory / "requirements_binding.json")
            if not exists(binding_name):
                continue
            binding = load(binding_name)
            need(binding.get("requirements_path") == NORMATIVE_V3
                 and binding.get("requirements_sha256") == files[NORMATIVE_V3]
                 and binding.get("original_v2_sha256") == files[NORMATIVE_V2]
                 and binding.get("original_v1_sha256") == files[NORMATIVE_V1], "requirements path/hash chain differs")
            need(binding.get("execution_plan_sha256") == files[plan_name], "requirements refer to a different plan")
            need(same_cases(plan.get("cases")) and same_cases(previous.get("cases")),
                 "development case count, order or typed identity differs")
            need(binding.get("same_original_sixteen_specs_and_order") is True
                 and binding.get("append_only_two_previously_observed_specs") is True and integer(binding, "case_count", 18)
                 and integer(binding, "distinct_observed_layout_count", 16) and integer(binding, "targets_per_case", 3)
                 and integer(binding, "requested_targets_total", 54)
                 and binding.get("accepted_pilot_audit_path") == ACCEPTED_FIVE_PILOT_LEDGER
                 and binding.get("accepted_pilot_audit_sha256") == ACCEPTED_FIVE_PILOT_SHA256,
                 "requirements metadata differs from actual plan")
            graph = source_graph(previous["source_sha256"])
            need(binding.get("source_graph_sha256") == graph, "requirements source graph differs")
            need(previous.get("dataset_role") == plan.get("role") == summary.get("dataset_role")
                 == "observed_development_regression_not_new_test", "development role changed")
            rows = summary.get("rows")
            need(summary.get("complete") is True and summary.get("passed") is True
                 and integer(summary, "expected_case_count", 18) and integer(summary, "completed_case_count", 18)
                 and integer(summary, "native_qualified_count", 18) and isinstance(rows, list)
                 and same_cases([row.get("spec") for row in rows])
                 and all(row.get("native_passed") is True and row.get("native_task_complete") is True
                     and integer(row.get("native_summary") or {}, "successes", 3) for row in rows),
                 "development result is incomplete or inconsistent with its original full-task outcomes")
            candidates.append({"summary": name, "plan": plan_name, "protocol": previous_name,
                "requirements_binding": binding_name, "source_graph_sha256": graph})
        need(len(candidates) == 1, "one exact normative eighteen-case development reference is required")
        selected = candidates[0]
        pilot = load_pinned(ACCEPTED_FIVE_PILOT_LEDGER, ACCEPTED_FIVE_PILOT_SHA256)
        need(pilot.get("complete") is True and integer(pilot, "completed_case_count", 5)
             and integer(pilot, "registered_case_count", 5) and pilot.get("evidence_integrity_passed") is True
             and pilot.get("pilot_acceptance_observed") is True and pilot.get("all_expected_typed_branches_observed") is True
             and pilot.get("source_sha256") == protocol.get("source_sha256"),
             "Accepted pilot receipt is absent, failed, or belongs to different source bytes")
        bind_pinned_file(ACCEPTED_PILOT_HISTORY, ACCEPTED_PILOT_HISTORY_SHA256)
        pilot_history = load(ACCEPTED_PILOT_HISTORY_MANIFEST)
        need(pilot_history.get("archive") == ACCEPTED_PILOT_HISTORY
             and pilot_history.get("archive_sha256") == files[ACCEPTED_PILOT_HISTORY]
             and pilot_history.get("accepted_pilot_audit_sha256") == files[ACCEPTED_FIVE_PILOT_LEDGER]
             and pilot_history.get("pilot_source_graph_sha256") == selected["source_graph_sha256"]
             and pilot_history.get("all_member_readback_exact") is True
             and pilot_history.get("archive_history_only_not_development18_or_formal_qualification") is True,
             "Complete accepted-pilot history is absent or disconnected from its original receipt/source")
        # The historic D4 sixteen-case result is preserved as its own bytes,
        # never used in place of the new eighteen-case acceptance.
        load_pinned(HISTORICAL_D4_LEDGER, HISTORICAL_D4_LEDGER_SHA256)
        ledger = load_pinned(DEVELOPMENT_LEDGER, DEVELOPMENT_LEDGER_SHA256)
        ledger_rows = ledger.get("rows")
        need(all(d6_candidate_acceptance_checks(ledger).values()),
             "D6 eighteen-case actual checkpoints, reproducibility, native or independent acceptance is absent or failed")
        need(ledger.get("complete") is True and ledger.get("evidence_integrity_passed") is True
             and integer(ledger, "completed_case_count", 18) and integer(ledger, "registered_case_count", 18)
             and ledger.get("protocol_sha256") == files[selected["protocol"]]
             and ledger.get("plan_sha256") == files[selected["plan"]]
             and ledger.get("source_graph_sha256") == selected["source_graph_sha256"]
             and ledger.get("source_sha256") == protocol.get("source_sha256")
             and ledger.get("requirements_sha256") == files[NORMATIVE_V3]
             and ledger.get("requirements_binding_sha256") == files[selected["requirements_binding"]]
             and ledger.get("accepted_five_pilot_audit_sha256") == ACCEPTED_FIVE_PILOT_SHA256
             and isinstance(ledger_rows, list) and same_cases([row.get("spec") for row in ledger_rows])
             and all(row.get("original_native_qualified") is True
                 and row.get("raw_report_present") is True and row.get("original_task_complete") is True
                 and row.get("evidence_integrity_passed") is True
                 and integer(row.get("original_metrics") or {}, "successes", 3) for row in ledger_rows),
             "closed independent result ledger differs from this actual development run")
        suffixes = {"raw": ("cases", ".json"), "native": ("cases", ".result.json"),
            "log": ("cases", ".log"), "started": ("cases", ".started.json"),
            "handshake": ("cases", ".handshake.json"), "outer": ("outer", ".outer.result.json"),
            "request": ("outer", ".request.json"), "wrapper_handshake": ("outer", ".wrapper.handshake.json"),
            "completion": ("outer", ".wrapper.complete.json"), "wrapper_log": ("outer", ".wrapper.log")}
        directory = PurePosixPath(selected["summary"]).parent
        for spec, row in zip(required, ledger_rows):
            pins = row.get("artifact_sha256")
            need(isinstance(pins, dict) and set(pins) == set(suffixes), "each closed case requires its exact ten original artifact pins")
            for key, (folder, suffix) in suffixes.items():
                bind_pinned_file(str(directory / folder / (spec["label"] + suffix)), pins[key])
        repeats = [spec for spec in required if spec["seed"] == 102679]
        native_repeats = [load_pinned(str(directory / "cases" / (spec["label"] + ".result.json")),
            files[str(directory / "cases" / (spec["label"] + ".result.json"))]) for spec in repeats]
        tokens = [row.get("run_token") for row in native_repeats]
        caches = [(row.get("initial_layout_cache") or {}).get("sha256") for row in native_repeats]
        need(len(tokens) == 3 and all(isinstance(value, str) and value for value in tokens) and len(set(tokens)) == 3
             and caches == ledger["seed102679_repeatability"]["layout_cache_sha256"]
             and all(row.get("passed") is True and row.get("spec") == spec
                 and integer(row.get("summary") or {}, "successes", 3) for row, spec in zip(native_repeats, repeats)),
             "Independent repeat cache/process/task facts differ from the bound original native bytes")
        previous = load_pinned(selected["protocol"], files[selected["protocol"]])
        bundle_name = safe_name(previous.get("source_bundle"))
        need(PurePosixPath(bundle_name).parent == directory and PurePosixPath(bundle_name).name == "source_bundle.zip",
             "development source bundle belongs to a different directory")
        need(previous.get("source_bundle_sha256") == ledger.get("bundle_sha256"),
             "development source bundle and independent ledger disagree")
        bind_pinned_file(bundle_name, previous.get("source_bundle_sha256"))
        return {"passed": True, "normative_v1": NORMATIVE_V1, "normative_v2": NORMATIVE_V2, "normative_v3": NORMATIVE_V3,
            "fixed18": selected, "independent_ledger": DEVELOPMENT_LEDGER,
            "historical_D4_ledger": HISTORICAL_D4_LEDGER,
            "accepted_five_pilot_ledger": ACCEPTED_FIVE_PILOT_LEDGER,
            "accepted_five_pilot_history": ACCEPTED_PILOT_HISTORY,
            "case_count": 18, "distinct_observed_layout_count": 16, "targets_per_case": 3, "requested_targets_total": 54,
            "files_sha256": files, "recorded_absolute_source_roots_compared_to_current_ROOT": False,
            "new_physics_or_qualification_rule_executed": False}
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed development normative/evidence binding") from exc


def directory_development_requirements(root, protocol):
    root = Path(root).resolve()
    return development_requirements_bindings(protocol,
        read_json=lambda name: read(inside(root, name)),
        digest=lambda name: sha(inside(root, name)),
        exists=lambda name: inside(root, name).is_file())


def exact_lock(path):
    result = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)", line)
        if match is None:
            raise ValueError("The reproduction lock must contain exact versions")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in result:
            raise ValueError("Duplicate dependency lock")
        result[name] = match[2]
    if len(result) != 21:
        raise ValueError("The complete 21-package lock is required")
    return result


def fixed_cases(protocol, full=False):
    cases = protocol.get("cases", [])
    if len(cases) != 24 or len({row.get("label") for row in cases}) != 24:
        raise ValueError("Publication requires the complete, uniquely labelled fixed24")
    if any(row.get("single") is not False for row in cases):
        raise ValueError("Every published task must contain all three targets")
    if any(row.get("implementation") not in ("r2", "r3") for row in cases):
        raise ValueError("Expected the explicit frozen R5/R6 implementation aliases")
    if any(type(row.get("seed")) is not int or row["seed"] < 0 or
           row.get("mode") not in ("truth_assisted", "rgb_physical") for row in cases):
        raise ValueError("Every published layout needs a valid independent seed and declared mode")
    paired = {}
    for row in cases:
        key = tuple(row.get(name) for name in ("seed", "mode", "single", "hash_seed", "query_delay_ms"))
        aliases = paired.setdefault(key, set())
        if row["implementation"] in aliases:
            raise ValueError("Duplicate method in a fixed layout pair")
        aliases.add(row["implementation"])
    if len(paired) != 12 or any(aliases != {"r2", "r3"} for aliases in paired.values()):
        raise ValueError("Each fixed layout needs exactly one R5 and one R6 case")
    if len({row["seed"] for row in cases}) != 12:
        raise ValueError("The formal fixed24 must contain twelve independent layout seeds")
    if {mode: sum(key[1] == mode for key in paired) for mode in ("truth_assisted", "rgb_physical")} != {
            "truth_assisted": 8, "rgb_physical": 4}:
        raise ValueError("The formal fixed24 requires eight truth and four RGB physical layout pairs")
    if full:
        return deepcopy(cases)
    chosen = []
    for mode in ("truth_assisted", "rgb_physical"):
        spec = next((row for row in cases if row["implementation"] == "r3" and row["mode"] == mode), None)
        if spec is None:
            raise ValueError("Both a truth and an RGB physical full task are required")
        chosen.append(deepcopy(spec))
    return chosen


def recorded_worker_checks(handshake, identity, spec, protocol, native, handshake_sha, *, report_relative_name=None):
    """Historical paths bind to their historical launch, not today's Python/root."""
    expected = {name: spec[name] for name in
                ("implementation", "seed", "mode", "single", "label", "hash_seed", "query_delay_ms")}
    expected.update(role=protocol["dataset_role"], protocol_sha256=native["protocol_sha256"])
    pid, parent = handshake.get("worker_pid"), handshake.get("worker_parent_pid")
    token = native.get("run_token")
    recorded_file = str(identity.get("implementation_file", ""))
    arguments = identity.get("arguments")
    recorded_root_valid = False
    if report_relative_name is not None and isinstance(arguments, list) and arguments.count("--report") == 1:
        try:
            recorded_report = arguments[arguments.index("--report") + 1]
            kind = PureWindowsPath if PureWindowsPath(recorded_file).drive else PurePosixPath
            module_path, report_path = kind(recorded_file), kind(recorded_report)
            expected_report = module_path.parent.joinpath(*PurePosixPath(safe_name(report_relative_name)).parts)
            recorded_root_valid = (module_path.is_absolute() and report_path.is_absolute()
                and report_path == expected_report and ".." not in module_path.parts and ".." not in report_path.parts)
        except (ValueError, TypeError, IndexError):
            recorded_root_valid = False
    return {
        "nonempty_invocation_token": isinstance(token, str) and bool(token),
        "recorded_launcher_chain": type(pid) is int and pid > 0 and type(parent) is int and parent >= 0
            and (pid == native.get("launcher_pid") or parent == native.get("launcher_pid")),
        "startup_binding": handshake.get("binding") == expected and handshake.get("run_token") == token,
        "runner_bytes": handshake.get("validation_runner_sha256") == protocol["source_sha256"]["validation_ub4_r6.py"],
        "final_binding": all(identity.get(key) == value for key, value in expected.items())
            and identity.get("run_token") == token and identity.get("handshake_sha256") == handshake_sha,
        "recorded_environment": bool(handshake.get("python_executable")) and bool(handshake.get("python_prefix"))
            and all(identity.get(key) == handshake.get(key) for key in
                    ("worker_pid", "worker_parent_pid", "python_executable", "python_prefix")),
        "actual_implementation_basename": str(identity.get("implementation_file", "")).replace("\\", "/").rsplit("/", 1)[-1]
            == protocol["implementation_mapping"][spec["implementation"]] + ".py",
        "recorded_module_and_report_share_original_source_root": report_relative_name is None or recorded_root_valid,
    }


def recorded_run_bindings(root, protocol_name, validator, *, formal=True, historical=True, expected_runtime=None):
    """Recompute native/outer/raw bindings for every baseline and candidate row."""
    root = Path(root).resolve()
    if not historical:
        if (not isinstance(expected_runtime, dict) or Path(expected_runtime.get("source_root", "")).resolve() != root
                or not expected_runtime.get("python_executable") or not expected_runtime.get("venv_prefix")):
            raise ValueError("New runtime binding requires an explicit source root, Python executable and venv")
    path = inside(root, protocol_name)
    out, protocol = path.parent, read(path)
    identity = validator.verify(path)
    plan_path = out / "plan.json"
    plan, summary, progress = read(plan_path), read(out / "summary.json"), read(out / "progress.json")
    if identity.get("passed") is not True or validator.verify_plan(plan_path).get("passed") is not True:
        raise ValueError("The source/protocol/plan identity did not verify")
    if formal:
        fixed_cases(protocol, full=True)
        if protocol.get("dataset_role") != FORMAL_ROLE:
            raise ValueError("Observed development cannot be presented as new formal testing")
    specs, rows = protocol["cases"], summary.get("rows", [])
    if (summary.get("complete") is not True or progress.get("complete") is not True
            or progress.get("rows") != rows or [row.get("spec") for row in rows] != specs
            or summary.get("plan_sha256") != sha(plan_path) or progress.get("plan_sha256") != sha(plan_path)):
        raise ValueError("Incomplete, duplicated, reordered or disconnected native evidence")
    protocol_sha = sha(path)
    if (plan.get("reference_protocol_sha256") != protocol_sha or plan.get("cases") != specs
            or plan.get("output_root") != out.relative_to(root).as_posix()
            or plan.get("role") != protocol["dataset_role"]
            or summary.get("dataset_role") != protocol["dataset_role"]
            or summary.get("implementation_mapping") != protocol["implementation_mapping"]):
        raise ValueError("Protocol, plan and aggregate role/configuration disagree")
    layouts, outcomes = {}, []
    validator.configure_private_helpers(plan["role"])
    for spec, row in zip(specs, rows):
        label = spec["label"]
        if re.fullmatch(r"[A-Za-z0-9_-]+", label) is None:
            raise ValueError("Unsafe case label")
        prefix = out / "cases" / label
        native = read(prefix.with_suffix(".result.json"))
        raw = read(prefix.with_suffix(".json"))
        started = read(prefix.with_suffix(".started.json"))
        handshake_path = prefix.with_suffix(".handshake.json")
        handshake = read(handshake_path)
        outer_base = out / "outer" / label
        outer = read(outer_base.with_suffix(".outer.result.json"))
        request = read(outer_base.with_suffix(".request.json"))
        wrapper_path = outer_base.with_suffix(".wrapper.handshake.json")
        completion_path = outer_base.with_suffix(".wrapper.complete.json")
        wrapper, completion = read(wrapper_path), read(completion_path)
        augmented = {"native_summary", "native_task_complete", "R6_plan_byte_identity_before_and_after"}
        if ({key: value for key, value in row.items() if key not in augmented} != outer
                or sha(prefix.with_suffix(".result.json")) != outer.get("native_result_sha256")
                or outer.get("native_result_sha256") != completion.get("native_result_sha256")
                or sha(wrapper_path) != outer.get("wrapper_handshake_sha256")
                or sha(completion_path) != outer.get("wrapper_completion_sha256")
                or sha(prefix.with_suffix(".json")) != native.get("report_sha256")
                or sha(prefix.with_suffix(".log")) != native.get("log_sha256")
                or native.get("spec") != spec or request.get("spec") != spec or started.get("spec") != spec
                or request.get("plan_sha256") != sha(plan_path)
                or request.get("reference_protocol_sha256") != protocol_sha
                or native.get("protocol_sha256") != protocol_sha
                or started.get("protocol_sha256") != protocol_sha
                or started.get("source_sha256") != protocol["source_sha256"]
                or started.get("role") != protocol["dataset_role"]
                or started.get("run_token") != native.get("run_token")
                or started.get("launcher_pid") != native.get("launcher_pid")
                or native.get("handshake_sha256") != sha(handshake_path)
                or native.get("worker_handshake") != handshake
                or request.get("guard_sha256") != plan["guard_source_sha256"]
                or request.get("output_root") != plan["output_root"]
                or request.get("plan_path") != plan_path.relative_to(root).as_posix()):
            raise ValueError("Broken native/startup/raw/wrapper/plan graph: " + label)
        wrapper_checks = validator.helpers.wrapper_binding_checks(wrapper, completion, request,
            outer["outer_supervision"]["launcher_pid"],
            python_executable=wrapper.get("python_executable") if historical else expected_runtime["python_executable"],
            python_prefix=wrapper.get("python_prefix") if historical else expected_runtime["venv_prefix"])
        process_checks = recorded_worker_checks(handshake, raw.get("r3_validation_identity") or {},
            spec, protocol, native, sha(handshake_path), report_relative_name=prefix.with_suffix(".json").relative_to(root).as_posix())
        native_checks = validator.native_supervision_checks(native, completion)
        if not historical:
            identity_record = raw.get("r3_validation_identity") or {}
            expected_module = root / (protocol["implementation_mapping"][spec["implementation"]] + ".py")
            if (Path(identity_record.get("implementation_file", "")).resolve() != expected_module.resolve()
                    or any(record.get("python_executable") != expected_runtime["python_executable"]
                           or record.get("python_prefix") != expected_runtime["venv_prefix"]
                           for record in (wrapper, handshake, identity_record))):
                raise ValueError("A newly executed worker came from the old source root or Python environment")
        raw_checks = validator.report_checks(raw, spec["mode"], 3 if not spec["single"] else 1, spec["implementation"])
        # The immutable reference was produced under its recorded original
        # source root. This one identity predicate is independently replaced,
        # never a physical/RGB gate and never a change to canonical raw bytes.
        # Newly executed package results explicitly request historical=False.
        module_key = "actual_R6_or_R5_implementation_module"
        if historical and module_key in raw_checks:
            raw_checks[module_key] = bool(process_checks["actual_implementation_basename"]
                and process_checks["recorded_module_and_report_share_original_source_root"])
        if (not all(wrapper_checks.values()) or not all(process_checks.values()) or not all(native_checks.values())
                or any(native.get("checks", {}).get(name) is not value for name, value in raw_checks.items())
                or raw.get("seed") != spec["seed"] or native.get("summary") != raw.get("summary")
                or row.get("native_summary") != raw.get("summary")
                or native.get("role") != protocol["dataset_role"]
                or native.get("worker_pid") != handshake.get("worker_pid")
                or type(native.get("task_complete")) is not bool
                or native.get("task_complete") is not raw_checks["all_requested_targets_complete"]
                or row.get("native_task_complete") is not raw_checks["all_requested_targets_complete"]
                or row.get("native_passed") is not native.get("passed")
                or native.get("passed") is not (all(value is True for value in native.get("checks", {}).values())
                    and native.get("returncode") == 0 and native.get("source_unchanged") is True
                    and native.get("timed_out") is False and native.get("cleanup_unconfirmed") is False)
                or native.get("semantic_sha256") != object_sha(validator.semantic_payload(raw))
                or native.get("decision_physics_sha256") != object_sha(validator.decision_physics_payload(raw))):
            raise ValueError("Native physics, outcomes or worker identity differ from recorded bytes: " + label)
        expected_safety = bool(native.get("checks")) and all(value is True for key, value in native["checks"].items()
            if key != "all_requested_targets_complete")
        if native.get("safety_checks_passed") is not expected_safety:
            raise ValueError("Native derived safety flag differs from the complete recorded checks")
        monitor = outer.get("outer_supervision") or {}
        wall = monitor.get("elapsed_s")
        native_wall = native.get("wall_s")
        if (isinstance(wall, bool) or not isinstance(wall, (int, float)) or not math.isfinite(wall)
                or not 0 <= wall <= 1800. or monitor.get("strict_wall_passed") is not True
                or isinstance(native_wall, bool) or not isinstance(native_wall, (int, float)) or not math.isfinite(native_wall)
                or not 0 <= native_wall <= 1800. or native_wall > wall + 1e-6
                or monitor.get("launcher_returncode") != 0 or monitor.get("exception") is not None
                or outer.get("strict_wall_passed") is not True or outer.get("supervision_passed") is not True
                or outer.get("cleanup_confirmed") is not True or completion.get("cleanup_confirmed") is not True
                or outer.get("cleanup_unconfirmed") is not False or outer.get("metadata_errors")
                or outer.get("wrapper_exception") is not None
                or outer.get("wrapper_binding_checks") != wrapper_checks
                or outer.get("native_supervision_checks") != native_checks
                or outer.get("native_result_identity") is not True
                or outer.get("source_and_guard_unchanged") is not True
                or completion.get("native_result_relative_path") != "cases/" + label + ".result.json"
                or outer.get("native_result_relative_path") != "cases/" + label + ".result.json"
                or row.get("R6_plan_byte_identity_before_and_after") is not True):
            raise ValueError("Strict wall, metadata or owned cleanup failed: " + label)
        cache = native.get("initial_layout_cache") or {}
        before = started.get("layout_cache_before") or {}
        if (cache.get("cache_identity_valid") is not True
                or (raw.get("r3_validation_identity") or {}).get("initial_layout_cache") != cache
                or outer.get("layout_before") != before
                or native.get("layout_cache_existed_before") is not before.get("present")
                or (before.get("present") is True and before.get("sha256") != cache.get("sha256"))
                or started.get("handshake_path") != handshake_path.relative_to(root).as_posix()):
            raise ValueError("Recorded layout/startup/raw identity differs: " + label)
        cache_name = safe_name(cache.get("relative_path"))
        if cache.get("present") is not True or sha(inside(root, cache_name)) != cache.get("sha256"):
            raise ValueError("An actual recorded layout input is absent or changed")
        previous = layouts.setdefault(str(spec["seed"]), {"path": cache_name, "sha256": cache["sha256"]})
        if previous != {"path": cache_name, "sha256": cache["sha256"]}:
            raise ValueError("Paired methods did not use identical layout bytes")
        outcomes.append({"label": label, "spec": spec, "passed": native["passed"],
            "task_complete": native["task_complete"], "successes": (native.get("summary") or {}).get("successes"),
            "decision_physics_sha256": native["decision_physics_sha256"]})
    recomputed = validator.aggregate(protocol, rows, identity, summary.get("keep_awake", {}))
    if (summary.get("checks") != recomputed["checks"] or summary.get("passed") is not recomputed["passed"]
            or summary.get("passed") is not True or progress.get("keep_awake") != summary.get("keep_awake")):
        raise ValueError("The original candidate aggregate did not recompute")
    return {"passed": True, "case_count": len(specs), "protocol_sha256": protocol_sha,
        "plan_sha256": sha(plan_path), "summary_sha256": sha(out / "summary.json"),
        "layout_cache_by_seed": layouts, "outcomes": outcomes,
        "all_native_qualified_observation": all(item["passed"] for item in outcomes),
        "baseline_failures_are_preserved": True, "historical_paths_compared_to_current_root": not historical}


def validator_module():
    return importlib.import_module("validation_ub4_r6")


def collect(protocol_path, *, include_wheels=True):
    validator = validator_module()
    protocol_path = Path(protocol_path).resolve()
    protocol_name = protocol_path.relative_to(ROOT).as_posix()
    protocol = read(protocol_path)
    normative = directory_development_requirements(ROOT, protocol)
    bound = recorded_run_bindings(ROOT, protocol_name, validator)
    # Reuse only the preserved R5 publisher's explicit finite history graph.
    history = importlib.import_module("package_release_r5").collect(validator.OLD_PROTOCOL, include_wheels)
    entries = deepcopy(history["files"])
    def add(path, reason, expected=None):
        path = Path(path).resolve()
        name = path.relative_to(ROOT).as_posix()
        safe_name(name)
        value = sha(path)
        if expected is not None and value != expected:
            raise ValueError("Declared payload changed: " + name)
        if name in entries and entries[name]["sha256"] != value:
            raise ValueError("A frozen historical payload was modified: " + name)
        entries[name] = {"sha256": value, "bytes": path.stat().st_size, "reason": reason}
    for name, digest in protocol["source_sha256"].items():
        add(inside(ROOT, name), "complete R6 frozen source/data closure", digest)
    for path in sorted(protocol_path.parent.rglob("*")):
        if path.is_file():
            add(path, "complete unaltered new R6 formal artifact graph")
    for item in bound["layout_cache_by_seed"].values():
        add(inside(ROOT, item["path"]), "actual paired formal layout input", item["sha256"])
    for name in SUPPORT_FILES:
        add(ROOT / name, "post-freeze nonalgorithm publication support")
    for name, digest in normative["files_sha256"].items():
        add(inside(ROOT, name), "byte-bound normative development acceptance and closed result chain", digest)
    # Preserve failed development records and their existing byte snapshots;
    # do not invent archives for earlier digest-only developmental versions.
    for directory in (ROOT / "output/research/ub4_r6/development", ROOT / "output/research/ub4_r6/components"):
        if directory.exists():
            for path in sorted(directory.rglob("*")):
                if path.is_file() and path.suffix in (".json", ".log", ".txt", ".zip", ".sha256"):
                    add(path, "historical development/component evidence; not new formal qualification")
    wheels = read(ROOT / WHEEL_ROOT / "wheelhouse_manifest.json")
    lock = exact_lock(ROOT / LOCK)
    if {name: info["version"] for name, info in wheels["packages"].items()} != lock:
        raise ValueError("The wheelhouse is not the exact 21-package dependency lock")
    if include_wheels:
        for info in wheels["packages"].values():
            name = safe_name(info["filename"])
            if "/" in name or not name.endswith(".whl"):
                raise ValueError("Invalid offline wheel name")
            add(ROOT / WHEEL_ROOT / "wheelhouse" / name, "offline exact dependency wheel", info["sha256"])
    if len(entries) > MAX_FILES or sum(row["bytes"] for row in entries.values()) > MAX_TOTAL_BYTES:
        raise ValueError("Publication exceeds its declared finite archive limits")
    support = {name: entries[name]["sha256"] for name in SUPPORT_FILES}
    return {"schema_version": 1, "release": "U-B4.9-R6", "created_at": now(),
        "qualification_protocol": protocol_name, "qualification_protocol_sha256": sha(protocol_path),
        "qualification_passed": True, "recorded_formal_bindings": bound,
        "development_requirements_bindings": normative,
        "frozen_robot_source_sha256": protocol["source_sha256"], "publication_support_sha256": support,
        "nonalgorithm_support_is_outside_robot_source_freeze": True,
        "requirements": LOCK, "requirements_sha256": sha(ROOT / LOCK), "dependency_lock": lock,
        "wheelhouse_manifest": WHEEL_ROOT + "/wheelhouse_manifest.json",
        "offline_wheels_included": include_wheels, "runtime": {"python": "3.14.7", "implementation": "CPython", "platform": "Windows", "machine": "AMD64"},
        "preserved_R5": {"original_qualification_passed": history.get("qualification_passed"),
                         "original_interruption": history.get("original_interruption"),
                         "controlled_fixed24_replay": history.get("controlled_fixed24_replay")},
        "older_failed_and_unknown_states_reclassified": False, "external_reproduction_completed": False,
        "file_count": len(entries), "payload_bytes": sum(row["bytes"] for row in entries.values()),
        "files": {name: entries[name] for name in sorted(entries)}}


def build(protocol_path, destination, *, include_wheels=True):
    manifest = collect(protocol_path, include_wheels=include_wheels)
    destination = Path(destination).resolve()
    if not destination.is_relative_to(ROOT) or destination == ROOT:
        raise ValueError("Publication destination must be a fresh file in this workspace")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, info in manifest["files"].items():
            path = inside(ROOT, name)
            if sha(path) != info["sha256"]:
                raise ValueError("Payload changed while publishing")
            archive.write(path, name)
        archive.writestr(INDEX, json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    checked = verify_archive(destination, sha(destination))
    return {"archive": str(destination), "sha256": sha(destination), "verification": checked}


def inspect_archive(archive, expected_sha256):
    archive = Path(archive).resolve(strict=True)
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256) or sha(archive) != expected_sha256:
        raise ValueError("Publication archive byte pin differs")
    with zipfile.ZipFile(archive) as handle:
        infos = handle.infolist()
        names = [safe_name(info.filename) for info in infos]
        if (len(names) != len(set(name.casefold() for name in names)) or len(names) > MAX_FILES + 1
                or any(info.is_dir() or stat.S_ISLNK(info.external_attr >> 16)
                       or info.file_size > MAX_MEMBER_BYTES for info in infos)
                or sum(info.file_size for info in infos) > MAX_TOTAL_BYTES):
            raise ValueError("Duplicate, linked, oversized or non-file archive payload")
        manifest = json.loads(handle.read(INDEX).decode("utf-8-sig"))
        if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1
                or manifest.get("release") != "U-B4.9-R6" or manifest.get("qualification_passed") is not True):
            raise ValueError("Unexpected publication manifest schema/release/declared qualification")
        files = manifest.get("files", {})
        if not isinstance(files, dict) or not files:
            raise ValueError("The publication manifest requires a nonempty file map")
        for name, entry in files.items():
            safe_name(name)
            if (not isinstance(entry, dict) or type(entry.get("bytes")) is not int or entry["bytes"] < 0
                    or not isinstance(entry.get("sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None
                    or any(part.casefold() in {"venv", ".venv", "site-packages", "__pycache__"}
                           for part in PurePosixPath(name).parts) or name.casefold().endswith(".pyc")):
                raise ValueError("Invalid file metadata or installed-environment archive member")
        if set(names) != set(files) | {INDEX} or manifest.get("file_count") != len(files):
            raise ValueError("Archive is not the exact declared manifest")
        for name, info in files.items():
            content = handle.read(name)
            if len(content) != info.get("bytes") or hashlib.sha256(content).hexdigest() != info.get("sha256"):
                raise ValueError("Archive member bytes differ: " + name)
        if manifest.get("payload_bytes") != sum(info["bytes"] for info in files.values()):
            raise ValueError("Payload size accounting differs")
        if set(manifest.get("publication_support_sha256", {})) != set(SUPPORT_FILES):
            raise ValueError("Published support and R6 documentation member set differs")
        for key in ("frozen_robot_source_sha256", "publication_support_sha256"):
            if not manifest.get(key) or any(files.get(name, {}).get("sha256") != digest
                                          for name, digest in manifest[key].items()):
                raise ValueError("Frozen source/support maps are disconnected")
        name = safe_name(manifest["qualification_protocol"])
        if files[name]["sha256"] != manifest["qualification_protocol_sha256"]:
            raise ValueError("Formal protocol byte identity is disconnected")
        protocol = json.loads(handle.read(name))
        fixed_cases(protocol, full=True)
        if protocol.get("dataset_role") != FORMAL_ROLE or protocol.get("source_sha256") != manifest["frozen_robot_source_sha256"]:
            raise ValueError("Development or different source cannot replace published formal evidence")
        def archived_json(name):
            return json.loads(handle.read(safe_name(name)).decode("utf-8-sig"),
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Non-finite JSON: " + value)))
        normative = development_requirements_bindings(protocol,
            read_json=archived_json,
            digest=lambda name: hashlib.sha256(handle.read(safe_name(name))).hexdigest(),
            exists=lambda name: safe_name(name) in files)
        if normative != manifest.get("development_requirements_bindings"):
            raise ValueError("Archive normative development/evidence chain differs")
        if sha(archive) != expected_sha256:
            raise ValueError("Archive changed during verification")
        return manifest


def verify_archive(archive, expected_sha256):
    manifest = inspect_archive(archive, expected_sha256)
    return {"passed": True, "release": manifest["release"], "file_count": manifest["file_count"],
        "archive_sha256": expected_sha256, "scope": "archive_and_manifest_byte_identity_only; no simulator execution",
        "formal_qualification_checked": False, "qualification_passed": None,
        "independent_physics_recomputed_by_this_archive_check": False}


def verify_directory(root, expected_manifest_sha256):
    root = Path(root).resolve()
    path = root / INDEX
    if sha(path) != expected_manifest_sha256:
        raise ValueError("Extracted manifest byte pin differs")
    manifest = read(path)
    for name, info in manifest["files"].items():
        target = inside(root, name)
        if not target.is_file() or target.stat().st_size != info["bytes"] or sha(target) != info["sha256"]:
            raise ValueError("Extracted payload drift: " + name)
    protocol = read(inside(root, manifest["qualification_protocol"]))
    if directory_development_requirements(root, protocol) != manifest.get("development_requirements_bindings"):
        raise ValueError("Extracted normative development/evidence chain differs")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--protocol", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("verify-archive")
    check.add_argument("--archive", type=Path, required=True)
    check.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    result = build(args.protocol, args.output) if args.command == "build" else verify_archive(args.archive, args.expected_sha256)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
