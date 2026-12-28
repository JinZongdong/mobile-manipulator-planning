"""Prepared adopted-D6 read-only formal24 auditor; only closed rows admit raw.

This outside414 tool never freezes a protocol, chooses a seed, launches a
worker, renders or steps physics. Baseline physical failures remain failures,
separate from identity/supervision. No output is created merely by import.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import sys
import time
from types import CodeType
import zipfile

ROOT = Path(__file__).resolve().parent
# The exact same outside414 file may be reviewed here and then copied to Root.
if ROOT.name == "r6_formal_audit_next" and ROOT.parent.name == "output":
    ROOT = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "output/research/ub4_r6/diagnostics/finalD6_414_formal24_independent_audit_v1.json"
FORMAL_ROLE = "preregistered_unseen_layouts_not_external_reproduction"
GRAPH_SHA = "5eacad55af4d09cf151f3cc3e9640ba099e039be5e105cc7913a6998a4347460"
DEVELOPMENT_LEDGER = "output/research/ub4_r6/diagnostics/finalD6_414_fixed18_independent_audit_v1.json"
DEVELOPMENT_LEDGER_SHA = "8941e0128fd4df018471938f059735ea4120cfc76bb5a858d831ea7bb7e52926"
DEVELOPMENT_PRODUCER_SHA = "2ebad00c84078b464761419a9337fbaee62f2856db84ac91e36084f3a15611ce"
D6_SOURCE_PINS = {
    "main_ub4_9_r6.py": "c1db50b55b5fdd176961cd786f0572bdb4adc16b7b799ec6192e2f1cbf43d342",
    "manipulation_guard_r6.py": "0b1f743ef9354e86bdb6edd19f874e9f1bd69ebe2fd3c308444dff33b7e2cee4",
    "pick_feedback_recovery_r6.py": "7f2bcc153a8aaa3a9468c5650925fb4b8f7a0aa0ded745b9f7f6f1ae886828dc",
    "pick_navigation_recovery_r6.py": "abbfabb1aa5af11d94872d19770d5a5a5326cd5105724c6844f9b3237b2392da",
    "task_manipulation_r6.py": "fd4b5763b5175b94504ade62b61a5b7288a8a7837ca436266c504416bc819fb8",
}
D6_HISTORY_PINS = {
    "audit_feedback_development18_r6.py": DEVELOPMENT_PRODUCER_SHA,
    "output/research/ub4_r6/development_acceptance_requirements_v3.json": "9ff3ed76c63e9ae52c6501d75ff39bd8ae998c92999eb023d44771aa546c46cc",
    "output/research/ub4_r6/diagnostics/finalD4_414_formal24_independent_audit_v1.json": "b6350b53006a58979dfadb1bbb0d495733c5ed7df27352d7fbfa7a69241534b8",
    "output/research/ub4_r6/diagnostics/bounded_recovery_five414_independent_audit_v1.json": "1bac5c382a7226c733a59b0d10da67dbe5cf8be64b36558cf1611c5154319356",
    "output/research/ub4_r6/diagnostics/feedback_recovery_five414_independent_audit_v1.json": "ad36c64a08fde2a906d51ab40ad6448e849bc540347fdb771e0c48678ab1105c",
}
PUBLICATION_SUPPORT_PINS = {
    "package_release_r6.py": "f6364e0f061bd0f2a6de73ed84b9f41ef6845166c3786dadf637e3ccb925d8dd",
    "replay_published_fixed24_r6.py": "fde59f90a510fdd3bb7e72b222ef6295296744ca2c43f9b307d1b8f28dc1e9f8",
}
HELPER_PINS = {
    "audit_final406_fixed16_r6.py": "9969ee3a1c745cb0407fdefd10269ea419c24c9156b02f67c92d0d43183c6338",
    "audit_departure_observation175_C_r6.py": "6fc715fc52ad7ce70193507e7838509a4f660896834c2246b3ec4e97a6499432",
    "audit_dual_sign_pair414_r6.py": "8b7479b5a5240e22fa3a6cacbf2ebcd794b8d766c450a02f82b45e37149c3ac5",
    "audit_pre_D2_adoption_history_r6.py": "e6d8b5ae6a5743b7edd19a791bdb21c728f7e82d92ea6bf3081de11c0f241024",
    "audit_continuous_strict_three414_r6.py": "80b1452af77029e331fe14640183bf0e179c90c3e5cbb09027be3151a152afd4",
    "audit_finalD4_414_fixed16_r6.py": "2f5ee301149d73244887e6311eeb5d1d2e4d75126559f0b89e1f3d80813a2169",
    "audit_postclose_settle_receipts_r6.py": "e1c69f6a03e98b6abb89d785f6c466ea1f9df2fc7ccbbf5a5fd39e0d17e46729",
    **PUBLICATION_SUPPORT_PINS,
}
ARTIFACT_SUFFIXES = {"raw": ("cases", ".json"), "native": ("cases", ".result.json"),
    "log": ("cases", ".log"), "started": ("cases", ".started.json"), "handshake": ("cases", ".handshake.json"),
    "outer": ("outer", ".outer.result.json"), "request": ("outer", ".request.json"),
    "wrapper_handshake": ("outer", ".wrapper.handshake.json"), "completion": ("outer", ".wrapper.complete.json"),
    "wrapper_log": ("outer", ".wrapper.log")}
HISTORY_ARCHIVES = (
    ("isolated_departure412_history_v1/preservation_manifest.json", "members",
     "52b826151a9e5b468f56ef012299edd9b4ed9678ffbbac41304c51d0556d5430"),
    ("isolated_departure_C412_history_v1/archive_manifest.json", "metadata_member_map",
     "b39aab6897af155af0607b5548d3d49a76dd7580632479cd7ec95c46d3b6a10e"),
    ("isolated_D414_reverse_failed_history_v1/archive_manifest.json", "original_member_map",
     "d7e406112f35e76a04b897bc1097551933e1cd64cc23937fabc8e5b07bd4b757"),
    ("closedC412_audit_support_history_v1/archive_manifest.json", "original_files",
     "131d3956a013f719e7ac87142ad10e2046815c913525bb04d33b7726d51ff760"),
    ("isolated_D2_414_dual_sign_history_v1/archive_manifest.json", "original_member_map",
     "9fd1475bb13014627583e89725d0a193291c0e77eaf7da9d184668b8cf71424a"),
    ("bench_D2_closed_loop_history_v1/archive_readback_v1.json", "member_sha256",
     "4320b7e0c24e4d145ba4d8cb107c0e6fa65378b4fafa48d9cada31e10bdca599"),
)

def verify_reviewed_pins(pins, digest):
    """Fail closed before executing any reviewed helper's module body."""
    for name, pin in pins.items():
        if not isinstance(pin, str) or re.fullmatch(r"[0-9a-f]{64}", pin) is None:
            raise ValueError("Reviewed independent audit helper has no final pin: " + name)
        if digest(name) != pin:
            raise ValueError("Reviewed independent audit helper changed: " + name)
    return True


verify_reviewed_pins(HELPER_PINS, lambda name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest())
import audit_final406_fixed16_r6 as s
import audit_departure_observation175_C_r6 as c_helpers
import audit_dual_sign_pair414_r6 as body_helpers
import audit_pre_D2_adoption_history_r6 as history_helpers
import audit_continuous_strict_three414_r6 as typed_helpers
import audit_finalD4_414_fixed16_r6 as development_helpers
import package_release_r6 as publication_helpers
import replay_published_fixed24_r6 as replay_helpers
import audit_postclose_settle_receipts_r6 as postclose_helpers


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compact(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inside(name):
    # Historical bench metadata contains Windows separators. Normalize only
    # this local lookup, never rewrite its recorded original JSON bytes.
    require(isinstance(name, str), "Relative artifact path required")
    result = s.path(name.replace("\\", "/")).resolve(strict=True)
    require(result.is_relative_to(ROOT) and result.is_file(), "Artifact left the actual Root")
    return result


def paired_cases_checks(cases):
    typed = isinstance(cases, list) and len(cases) == 24
    labels, seeds, groups = [], [], {}
    for spec in cases if isinstance(cases, list) else ():
        valid = (isinstance(spec, dict) and set(spec) == {"implementation", "seed", "mode", "single", "label", "hash_seed", "query_delay_ms"}
            and spec.get("implementation") in {"r2", "r3"} and type(spec.get("seed")) is int and spec["seed"] >= 0
            and spec.get("mode") in {"truth_assisted", "rgb_physical"} and spec.get("single") is False
            and type(spec.get("hash_seed")) is int and spec["hash_seed"] == 0
            and type(spec.get("query_delay_ms")) in (int, float) and math.isfinite(spec["query_delay_ms"])
            and spec["query_delay_ms"] == 0. and isinstance(spec.get("label"), str)
            and re.fullmatch(r"[A-Za-z0-9_-]+", spec["label"]) is not None)
        typed = typed and valid
        if not valid:
            continue
        labels.append(spec["label"])
        seeds.append(spec["seed"])
        groups.setdefault((spec["seed"], spec["mode"]), []).append(spec["implementation"])
    modes = Counter(mode for _, mode in groups)
    return {"exact24_typed_full_three_target_invocations": typed,
        "each_layout_paired_once_R5_R6": len(groups) == 12 and all(sorted(value) == ["r2", "r3"] for value in groups.values()),
        "twelve_distinct_seeds_no_cross_mode_reuse": len(set(seeds)) == 12,
        "eight_truth_four_RGB_layouts": modes == {"truth_assisted": 8, "rgb_physical": 4},
        "twentyfour_unique_labels": len(labels) == len(set(labels)) == 24}


def admit_closed_prefix(progress, plan, expected_plan_sha, previous_seals):
    require(progress.get("plan_sha256") == expected_plan_sha, "Progress belongs to another exact plan")
    require(progress.get("role") == plan.get("role") and type(progress.get("complete")) is bool,
        "Progress role/completion domain differs")
    rows = progress.get("rows")
    require(isinstance(rows, list) and len(previous_seals) <= len(rows) <= len(plan["cases"]), "Closed prefix shrank or exceeded its plan")
    require(all(isinstance(row, dict) and row.get("spec") == plan["cases"][i]
        and s.digest(row.get("spec")) == s.digest(plan["cases"][i]) for i, row in enumerate(rows)),
        "Only the exact registered closed-row prefix may be read")
    require([s.digest(row) for row in rows[:len(previous_seals)]] == previous_seals, "Previously sealed rows changed")
    if progress.get("complete") is True:
        require(len(rows) == len(plan["cases"]), "Incomplete prefix cannot declare completion")
    return rows


def source_identity(protocol):
    actual = {name: s.sha(inside(name)) for name in protocol["source_sha256"]}
    old = s.read(s.OLD)["source_sha256"]
    checks = {"actual_D6_414_source_bytes": len(actual) == 414 and actual == protocol["source_sha256"],
        "actual_D6_414_compact_graph": compact(actual) == GRAPH_SHA,
        "original339_subset_bytes": len(old) == 339 and all(actual.get(name) == value for name, value in old.items()),
        "original339_protocol_bytes": s.sha(s.OLD) == s.OLD_SHA,
        "auditor_not_in_scientific_closure": Path(__file__).name not in actual,
        "reviewed_D6_five_sources_helper_and_validator": all(actual.get(name) == pin for name, pin in D6_SOURCE_PINS.items())
            and actual.get("legacy_body_axis_exit_r6.py") == "f1b9acab65572e9c9d9411b5ac88379ff17d155b2aa6d7f7785c2ee065e32296"
            and actual.get("validation_ub4_r6.py") == "0259cf01400628f9f23bffbb7c1465428d5bf7efda4dee6e84d12fff2a2393f5"}
    return checks, s.digest(actual)


def archived_sources_match(path, pins):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        return (len(names) == len(set(names)) == len(pins) and set(names) == set(pins)
            and all(hashlib.sha256(archive.read(name)).hexdigest() == value for name, value in pins.items()))


def history_identity():
    """Finite named archives only; never scans an active/future run directory."""
    sources, archives = [], []
    for name, root, run, protocol_pin, bundle_pin, _ in history_helpers.SPECS:
        directory = root / "output/research/ub4_r6/development" / run
        protocol = s.read(directory / "protocol.json")
        immutable_current = name in {"B412", "C412", "D1_414", "D2_414"}
        checks = {"protocol_bytes": s.sha(directory / "protocol.json") == protocol_pin,
            "bundle_bytes": s.sha(directory / "source_bundle.zip") == bundle_pin == protocol["source_bundle_sha256"],
            "all_original_archived_source_bytes": archived_sources_match(directory / "source_bundle.zip", protocol["source_sha256"]),
            "immutable_isolated_source_if_applicable": not immutable_current or all(s.sha(root / key) == value
                for key, value in protocol["source_sha256"].items())}
        sources.append({"name": name, "protocol_sha256": protocol_pin, "bundle_sha256": bundle_pin,
            "checks": checks, "Root_historical_current_source_not_compared_after_adoption": not immutable_current})
    for relative, mapkey, manifest_pin in HISTORY_ARCHIVES:
        manifest_path = ROOT / "output/research/ub4_r6/development" / relative
        manifest = s.read(manifest_path)
        archive_path = inside(manifest["archive"])
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            require(len(names) == len(set(names)) <= 150 and sum(row.file_size for row in archive.infolist()) <= 512 * 1024**2,
                "Historical archive finite bound changed")
            used, matches = set(), []
            for key, row in manifest[mapkey].items():
                candidates = [name for name in names if name == key or name.endswith("/" + key)]
                require(len(candidates) == 1, "Ambiguous historical archive member")
                name = candidates[0]
                data = archive.read(name)
                expected = row if mapkey == "member_sha256" else row["sha256"]
                matches.append(hashlib.sha256(data).hexdigest() == expected and (mapkey == "member_sha256" or len(data) == row["bytes"]))
                used.add(name)
            extras = set(names) - used
            pin = manifest.get("payload_manifest_sha256", manifest.get("contents_manifest_sha256"))
            extra_ok = not extras or (len(extras) == 1 and pin is not None
                and hashlib.sha256(archive.read(next(iter(extras)))).hexdigest() == pin)
        checks = {"manifest_pinned": s.sha(manifest_path) == manifest_pin,
            "archive_pinned": s.sha(archive_path) == manifest["archive_sha256"],
            "all_original_members_pinned": all(matches) and len(matches) == len(manifest[mapkey]) and extra_ok,
            "member_count": len(names) == manifest.get("member_count", manifest.get("archive_member_count"))}
        archives.append({"manifest": str(manifest_path.relative_to(ROOT)), "manifest_sha256": manifest_pin,
            "archive_sha256": manifest["archive_sha256"], "checks": checks})
    adopted_history = development_helpers.preserved_identity()
    d6_history = {name: s.sha(inside(name)) == pin for name, pin in D6_HISTORY_PINS.items()}
    formal_failure = s.read(inside("output/research/ub4_r6/diagnostics/finalD4_414_formal24_independent_audit_v1.json"))
    d6_history["original_closed_formal_failure_remains_failed"] = formal_failure.get("complete") is True \
        and formal_failure.get("audit_evidence_integrity_passed") is True \
        and formal_failure.get("original_formal_qualification_observed") is False
    return {"sources": sources, "archives": archives, "adopted_D4_history": adopted_history,
        "D6_prior_failures_pilot_normative_and_producer": d6_history,
        "passed": all(all(row["checks"].values()) for row in sources + archives) and bool(adopted_history)
            and all(adopted_history.values()) and all(d6_history.values()),
        "old_qualification_results_reclassified": False}


def pinned_compiled_code_equal(actual, expected):
    """Exact immutable code fields, independent of marshal reference encoding."""
    if not isinstance(actual, CodeType) or not isinstance(expected, CodeType):
        return False
    fields = ("co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals", "co_stacksize", "co_flags",
        "co_code", "co_names", "co_varnames", "co_freevars", "co_cellvars", "co_filename", "co_name", "co_qualname",
        "co_firstlineno", "co_linetable", "co_exceptiontable")
    if any(getattr(actual, name) != getattr(expected, name) for name in fields) or len(actual.co_consts) != len(expected.co_consts):
        return False
    return all(pinned_compiled_code_equal(left, right) if isinstance(left, CodeType) or isinstance(right, CodeType)
               else type(left) is type(right) and left == right for left, right in zip(actual.co_consts, expected.co_consts))


def private_facade_origin(module, *, original_name, allowed_file_override, expected_module_name,
                          anchors, source_pins, root=None):
    """Verify a declared private adapter without mistaking its runner alias.

    R6 intentionally overwrites two private modules' __file__ for worker
    dispatch. Their loader/spec and untouched function code must still come
    from their byte-pinned original source, not a foreign module with an alias.
    Source compilation here never executes a module, function or worker.
    """
    root = (root or ROOT).resolve()
    original, facade = root / (original_name + ".py"), root / (allowed_file_override + ".py")
    spec = getattr(module, "__spec__", None)
    checks = {}
    code_evidence = {}
    try:
        checks = {"declared_private_module_name": getattr(module, "__name__", None) == expected_module_name
                and getattr(spec, "name", None) == expected_module_name,
            "expected_R6_runner_file_override": Path(module.__file__).resolve() == facade,
            "original_spec_origin": Path(spec.origin).resolve() == original,
            "original_loader_path": Path(spec.loader.path).resolve() == original,
            "original_module_ROOT": Path(module.ROOT).resolve() == root}
        source = original.read_bytes()
        checks["original_source_byte_pin"] = hashlib.sha256(source).hexdigest() == source_pins.get(original.name)
        checks["R6_runner_source_byte_pin"] = hashlib.sha256(facade.read_bytes()).hexdigest() == source_pins.get(facade.name)
        for name in anchors:
            function = getattr(module, name, None)
            code = getattr(function, "__code__", None)
            filename_matches = isinstance(code, CodeType) and Path(code.co_filename).resolve() == original
            # Use the already-checked actual filename to retain exact nested
            # co_filename spelling while comparing full serialized code.
            compiled = compile(source, code.co_filename if filename_matches else str(original),
                               "exec", dont_inherit=True, optimize=sys.flags.optimize)
            expected = [value for value in compiled.co_consts if isinstance(value, CodeType) and value.co_name == name]
            unchanged = filename_matches and len(expected) == 1 and pinned_compiled_code_equal(code, expected[0])
            own_globals = getattr(function, "__globals__", None) is module.__dict__
            checks["original_function_" + name] = unchanged and own_globals
            code_evidence[name] = {"co_filename": None if code is None else code.co_filename,
                "original_filename_and_compiled_pinned_code_equal": unchanged, "same_private_module_globals": own_globals}
    except (OSError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        checks["origin_metadata_parseable"] = False
        code_evidence["origin_error_type"] = type(exc).__name__
    return {"path": str(getattr(module, "__file__", None)), "origin_kind": "declared_private_R6_runner_facade",
        "original_source": str(original), "expected_file_override": str(facade),
        "spec_origin": getattr(spec, "origin", None), "checks": checks, "function_code_origins": code_evidence,
        "actual_ROOT_origin": bool(checks) and all(value is True for value in checks.values()),
        "module_code_or_function_executed_by_origin_check": False}


def runtime_origins(v, modules, source_pins):
    objects = {"validation_ub4_r6": v, "validation_ub4_r5": v.parent,
        "validation_ub4_r4": v.parent.parent, "validation_ub4_r3": v.engine,
        "audit_final406_fixed16_r6": s, "audit_departure_observation175_C_r6": c_helpers,
        "audit_dual_sign_pair414_r6": body_helpers, "audit_pre_D2_adoption_history_r6": history_helpers,
        "audit_continuous_strict_three414_r6": typed_helpers, "audit_finalD4_414_fixed16_r6": development_helpers,
        "package_release_r6": publication_helpers, "replay_published_fixed24_r6": replay_helpers,
        "audit_postclose_settle_receipts_r6": postclose_helpers, **modules}
    if "main" in sys.modules:
        objects["main"] = sys.modules["main"]
    result = {name: {"path": str(Path(module.__file__).resolve()),
        "actual_ROOT_origin": Path(module.__file__).resolve() == ROOT / (name + ".py")}
        for name, module in objects.items()}
    result["validation_ub4_r5"] = private_facade_origin(v.parent, original_name="validation_ub4_r5",
        allowed_file_override="validation_ub4_r6", expected_module_name="_r6_private_R5_adapter",
        anchors=("worker", "freeze", "run_case", "report_checks"), source_pins=source_pins)
    result["validation_ub4_r3"] = private_facade_origin(v.engine, original_name="validation_ub4_r3",
        allowed_file_override="validation_ub4_r6", expected_module_name="_ub4_r4_isolated_process_engine",
        anchors=("historical_seeds", "worker_binding_checks", "run_case", "emit_worker_handshake", "layout_input"),
        source_pins=source_pins)
    overrides = {"engine_native_run_case_is_preserved_original": v.engine.run_case is v._native_run_case,
        "engine_report_checks_is_R6": v.engine.report_checks is v.report_checks,
        "engine_source_snapshot_is_R6": v.engine.source_snapshot is v.source_snapshot,
        "engine_semantic_is_R6": v.engine.semantic_payload is v.semantic_payload,
        "engine_common_is_R6": v.engine.decision_physics_payload is v.decision_physics_payload,
        "worker_is_private_R5_worker": v.worker is v.parent.worker,
        "engine_release_mapping_is_R6": v.engine.RELEASES == v.IMPLEMENTATION_MAPPING,
        "parent_release_mapping_is_R6": v.parent.IMPLEMENTATION_MAPPING == v.IMPLEMENTATION_MAPPING}
    for name in ("validation_ub4_r3", "validation_ub4_r5"):
        result[name]["declared_R6_override_identity_checks"] = overrides
        result[name]["actual_ROOT_origin"] = result[name]["actual_ROOT_origin"] and all(overrides.values())
    return result


def candidate_evidence(spec, raw, native_passed, *, body_reader, projection_reader, legacy, epoch, typed_reader=None):
    if spec["implementation"] == "r2":
        return {"applicable": False, "reason": "frozen_R5_baseline_not_required_to_report_D4_or_new_RGB_epochs"}, True
    require(spec["implementation"] == "r3", "Unknown implementation alias")
    if raw is None:
        return {"applicable": True, "raw_available": False, "unknown_not_imputed_zero": True}, native_passed is not True
    body = body_reader(raw, legacy)
    body_checks = body.get("original_helper_checks_recomputed")
    body_valid = (body.get("reported") is True and isinstance(body_checks, dict) and bool(body_checks)
        and all(value is True for value in body_checks.values())
        and all(row.get("independent_geometry_contract_certificate_recomputed") is True for row in body.get("executions", [])))
    result = {"applicable": True, "actual_D4_body_axis_execution_evidence": body,
        "D4_recorded_safety_evidence_valid": body_valid,
        "original_probes": raw.get("ub4_r6_original_probes"),
        "release_and_RGB_feedback": raw.get("ub4_r6_departure_readiness"),
        "actual_strict_composition_flag": raw.get("ub4_r6_component_configuration", {}).get("failed_probe_stricter_precision_inputs_active")}
    typed_valid = True
    if typed_reader is not None and body.get("reported") is not True:
        # An early failed worker may have written a parseable raw report
        # before creating this section. Keep that closed failure and unknown
        # typed evidence; do not enter a reader that indexes a missing section.
        typed_valid = False
        result["typed_checkpoint_evidence"] = None
        result["typed_evidence_unavailable_without_original_body_section"] = True
        result["typed_unknown_not_imputed_zero_or_success"] = True
        result["D4_successful_typed_controls_and_postconditions_recomputed"] = None
    elif typed_reader is not None:
        typed_body, typed = typed_reader(raw, legacy)
        typed_valid = typed_body == body and all(
            isinstance(row.get("successful_checkpoint_additional_recomputation"), dict)
            and bool(row["successful_checkpoint_additional_recomputation"])
            and all(value is True for value in row["successful_checkpoint_additional_recomputation"].values())
            and (row.get("primitive") != legacy.STRICT20 or (
                isinstance(row.get("continuous_geometry_and_dispatch_checks"), dict)
                and bool(row["continuous_geometry_and_dispatch_checks"])
                and all(value is True for value in row["continuous_geometry_and_dispatch_checks"].values())))
            for row in typed if row.get("checkpoint_verified") is True)
        result["typed_checkpoint_evidence"] = typed
        result["D4_successful_typed_controls_and_postconditions_recomputed"] = typed_valid
        result["unseen_formal_layout_not_required_to_trigger_an_observed_seed_specific_branch"] = True
    projection_valid = True
    if spec["mode"] == "rgb_physical":
        original_epochs = raw.get("ub4_r6_postplacement_rgb_reference")
        if not isinstance(original_epochs, dict) or not isinstance(original_epochs.get("events"), list):
            projection_valid = False
            result["RGB_projection_epoch_summaries"] = None
            result["RGB_epoch_evidence_unavailable_or_invalid_section_unknown_not_zero"] = True
        else:
            projections = projection_reader(raw, epoch)
            successes = (raw.get("summary") or {}).get("successes")
            projection_valid = (type(successes) is int and (native_passed is not True or successes == 3)
                and len(projections) == successes
                and all(row.get("projection_recomputed_passed") is True for row in projections))
            result["RGB_projection_epoch_summaries"] = [{key: row.get(key) for key in ("target_color", "time_s", "measurement_id",
                "area_px", "frame_sha256", "evidence_id", "geometry_count", "geometry_category_counts", "checks", "projection_recomputed_passed", "extra_render_count")}
                for row in projections]
        result["RGB_projection_evidence_valid_for_completed_targets"] = projection_valid
    # A faithfully reported failed candidate is never promoted by this audit.
    # Positive native qualification must additionally have its recorded proofs.
    return result, native_passed is not True or (body_valid and typed_valid and projection_valid)


def qualification_observed(complete, original_passed, recomputed_passed, audit_integrity, *, run_closed=False):
    if not complete:
        return False if run_closed else None
    return original_passed is True and recomputed_passed is True and audit_integrity is True


def actual_typed_trigger_checks(spec, evidence, legacy):
    """Every actual dispatch needs its certificate; unseen seeds need no trigger."""
    if spec["implementation"] == "r2":
        return True
    require(spec["implementation"] == "r3", "Unknown implementation alias")
    rows = evidence.get("typed_checkpoint_evidence")
    if rows is None:
        return None
    return isinstance(rows, list) and all(isinstance(row, dict)
        and row.get("primitive") in (legacy.ORIGINAL67, legacy.STRICT20)
        and row.get("geometry_and_original_contract_recomputed") is True for row in rows)


def postclose_evidence(spec, raw, native_passed, *, evaluator=None):
    if spec["implementation"] == "r2":
        return {"applicable": False, "reason": "frozen_R5_baseline_has_no_D6_settle_receipt_requirement"}, True
    require(spec["implementation"] == "r3", "Unknown implementation alias")
    evidence, supported = (evaluator or postclose_helpers.evaluate)(raw, native_passed)
    # The frozen reader honestly retains missing bounded-history/probe links
    # as unknown, separately from its checks of fields that were recorded.
    # A positive native verdict cannot turn those unknown links into a full
    # independent receipt proof. Never rewrite the original native verdict.
    events = evidence.get("events")
    if native_passed is True and isinstance(events, list) and any(row.get("unknown") for row in events):
        evidence = {**evidence, "positive_native_receipt_completeness": None,
            "receipt_unknowns_prevent_full_independent_integrity": True,
            "original_native_qualification_not_changed": True}
        return evidence, None
    return evidence, supported


def original_artifacts_still_exact(rows, digest_or_none):
    for row in rows:
        pins = row.get("artifact_sha256")
        if not isinstance(pins, dict) or set(pins) != set(ARTIFACT_SUFFIXES):
            return False
        for key, (folder, suffix) in ARTIFACT_SUFFIXES.items():
            # An original absence remains an absence; it is not a synthesized
            # report or proof of physical success. Its row keeps unknowns.
            if digest_or_none(folder, row["spec"]["label"] + suffix) != pins[key]:
                return False
    return True


def evidence_status(values):
    values = list(values)
    return False if any(value is False for value in values) else None if any(value is not True for value in values) else True


def unavailable_native_row(index, recorded, protocol, plan, v, directory, expected_plan_sha, *, parse_error=None):
    """Retain a closed outer failure even when the worker never wrote metadata.

    Actual outer flags are copied, not recast as native verdicts. Missing
    process/physics facts remain null. This is not a substitute native result.
    """
    spec = recorded["spec"]
    require(s.digest(spec) == s.digest(plan["cases"][index]), "Closed failed row differs from registered slot")
    paths = {key: directory / folder / (spec["label"] + suffix)
        for key, (folder, suffix) in ARTIFACT_SUFFIXES.items()}
    hashes = {key: s.sha(path) if path.is_file() else None for key, path in paths.items()}
    documents, invalid = {}, {}
    for key in ("native", "outer", "started", "request", "handshake", "wrapper_handshake", "completion"):
        if hashes[key] is None:
            documents[key] = None
            continue
        try:
            value = s.read(paths[key])
            require(isinstance(value, dict), "JSON metadata is not an object")
            documents[key] = value
        except (OSError, ValueError, TypeError) as exc:
            documents[key] = None
            invalid[key] = {"type": type(exc).__name__, "message": str(exc)}
    if parse_error is not None:
        invalid["raw"] = parse_error
    native, outer, request, wrapper, completion = (documents[key] for key in
        ("native", "outer", "request", "wrapper_handshake", "completion"))
    timing = (outer or {}).get("outer_supervision")
    timing = timing if isinstance(timing, dict) else None
    current, source_digest = source_identity(protocol)
    augments = {"native_summary", "native_task_complete", "R6_plan_byte_identity_before_and_after"}
    checks = {"registered_closed_spec_and_index": True,
        "actual_D4_source_identity": all(current.values()),
        "closed_row_outer_exact": None if outer is None else {key: value for key, value in recorded.items() if key not in augments} == outer,
        "native_result_presence_not_fabricated": None if outer is None else outer.get("native_result_present") is (native is not None),
        "present_native_result_byte_link": None if native is None or outer is None else (
            outer.get("native_result_sha256") == hashes["native"]
            and (completion is None or completion.get("native_result_sha256") == hashes["native"])),
        "wrapper_artifact_bytes_match_original_outer": None if outer is None else (
            outer.get("wrapper_handshake_sha256") == hashes["wrapper_handshake"]
            and outer.get("wrapper_completion_sha256") == hashes["completion"]),
        "partial_request_original_plan_and_protocol": None if request is None else (
            s.digest(request.get("spec")) == s.digest(spec) and request.get("plan_sha256") == expected_plan_sha
            and request.get("reference_protocol_sha256") == plan["reference_protocol_sha256"]
            and request.get("guard_sha256") == plan["guard_source_sha256"]),
        "complete_native_worker_binding_unavailable": None,
        "raw_physics_or_report_checks_not_recomputed": None}
    wrappers, supervision = None, None
    if request is not None and wrapper is not None and completion is not None and timing is not None:
        try:
            wrappers = v.helpers.wrapper_binding_checks(wrapper, completion, request, timing["launcher_pid"])
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            invalid["wrapper_recomputation"] = {"type": type(exc).__name__, "message": str(exc)}
    if native is not None and completion is not None:
        try:
            supervision = v.native_supervision_checks(native, completion)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            invalid["native_supervision_recomputation"] = {"type": type(exc).__name__, "message": str(exc)}
    checks["present_case_bytes_and_absences_unchanged"] = hashes == {
        key: s.sha(path) if path.is_file() else None for key, path in paths.items()}
    native_passed = native.get("passed") if native is not None and type(native.get("passed")) is bool else None
    task_complete = native.get("task_complete") if native is not None and type(native.get("task_complete")) is bool else None
    native_wall = native.get("wall_s") if native is not None else None
    return {"index": index + 1, "spec": spec, "audited_at_UTC": s.now(),
        "evidence_binding_checks": checks, "evidence_integrity_passed": evidence_status(checks.values()),
        "complete_native_audit_available": False,
        "partial_evidence_scope": "closed_outer_and_present_artifact_bytes_only; native/process/physics_unknown_not_imputed",
        "missing_artifacts": [key for key, value in hashes.items() if value is None], "invalid_metadata": invalid,
        "artifact_sha256": hashes, "source406_digest": source_digest, "raw_report_present": hashes["raw"] is not None,
        "actual_outer_record": outer, "actual_present_native_record": native, "recorded_closed_progress_row": recorded,
        "recorded_outer_supervision_passed": recorded.get("supervision_passed"),
        "recorded_outer_strict_wall_passed": recorded.get("strict_wall_passed"),
        "recorded_outer_native_passed": recorded.get("native_passed"),
        "original_native_qualified": native_passed, "original_task_complete": task_complete,
        "original_native_returncode": native.get("returncode") if native is not None else None,
        "original_native_verdict_independently_verified": None, "failed_report_checks": None,
        "recomputed_raw_check_values_sha256": None, "semantic_sha256_recomputed": None,
        "decision_physics_sha256_recomputed": None, "native_worker_process_binding_checks": None,
        "wrapper_process_binding_checks": wrappers, "native_supervision_binding_checks": supervision,
        "outcome_category": "closed_outer_failure_or_unknown_with_unavailable_native_process_or_raw_evidence",
        "strict_outer_wall_s": timing.get("elapsed_s") if timing is not None else None,
        "native_wall_s": native_wall, "original_metrics": None, "single_task_choose_wall_s": None,
        "maximum_single_task_choose_wall_s": None, "unreported_other_full_revalidation_wall_s": None,
        "trials": None, "original_failure_reclassified": False}


def audit_closed_row(index, recorded, ctx):
    directory, spec = ctx["base"], recorded["spec"]
    required = ("raw", "native", "outer", "started", "request", "handshake", "wrapper_handshake", "completion")
    missing = any(not (directory / ARTIFACT_SUFFIXES[key][0] / (spec["label"] + ARTIFACT_SUFFIXES[key][1])).is_file()
        for key in required)
    if missing:
        return unavailable_native_row(index, recorded, ctx["protocol"], ctx["plan"], ctx["validator"], directory, ctx["plan_sha256"])
    try:
        row = s.audit_row(index, recorded, ctx["protocol"], ctx["plan"], ctx["validator"])
        row["complete_native_audit_available"] = True
        return row
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        return unavailable_native_row(index, recorded, ctx["protocol"], ctx["plan"], ctx["validator"], directory,
            ctx["plan_sha256"], parse_error={"type": type(exc).__name__, "message": str(exc)})
    except ValueError as exc:
        if not str(exc).startswith("nonfiniteJSON:"):
            raise
        return unavailable_native_row(index, recorded, ctx["protocol"], ctx["plan"], ctx["validator"], directory,
            ctx["plan_sha256"], parse_error={"type": type(exc).__name__, "message": str(exc)})


def method_counts(rows):
    result = {}
    for alias in ("r2", "r3"):
        selected = [row for row in rows if row["spec"]["implementation"] == alias]
        successes = [(row.get("original_metrics") or {}).get("successes") for row in selected]
        known = all(type(value) is int for value in successes)
        result[alias] = {"closed": len(selected),
            "native_qualified": sum(row["original_native_qualified"] is True for row in selected),
            "objects_successful": sum(successes) if known else None,
            "unknown_success_metric_count": sum(type(value) is not int for value in successes)}
    return result


def development_identity(protocol, expected_ledger_sha, *, binder=None, reader=None, digest=None):
    """Bind the real accepted D6 eighteen before admitting a formal protocol.

    The external ledger SHA is supplied only after that run closes. Its
    protocol/plan/source/v3 normative chain and all180 original artifacts are
    rechecked by the same pure publication binder, never by a new monitor.
    """
    require(expected_ledger_sha == DEVELOPMENT_LEDGER_SHA,
            "Explicit actually accepted closed D6 eighteen ledger SHA required")
    binder = binder or (lambda p: publication_helpers.directory_development_requirements(ROOT, p))
    reader = reader or (lambda name: s.read(inside(name)))
    digest = digest or (lambda name: s.sha(inside(name)))
    name = DEVELOPMENT_LEDGER
    require(publication_helpers.DEVELOPMENT_LEDGER == name
            and publication_helpers.DEVELOPMENT_LEDGER_SHA256 == DEVELOPMENT_LEDGER_SHA
            and digest(name) == expected_ledger_sha,
            "Closed D6 development ledger differs from the external pin or adopted v3 publisher")
    ledger = reader(name)
    require(ledger.get("auditor_sha256") == DEVELOPMENT_PRODUCER_SHA,
            "Closed development audit producer differs from reviewed D6 writer")
    binding = binder(protocol)
    require(binding.get("passed") is True and binding.get("independent_ledger") == name
            and binding.get("files_sha256", {}).get(name) == expected_ledger_sha,
            "Closed development bytes are not bound to this formal protocol")
    require(binding.get("fixed18", {}).get("summary") ==
            "output/research/ub4_r6/development/finalD6_414_fixed18_v1/summary.json"
            and binding.get("normative_v3") == "output/research/ub4_r6/development_acceptance_requirements_v3.json"
            and binding.get("case_count") == 18 and binding.get("requested_targets_total") == 54,
            "Formal protocol selected a different development batch")
    acceptance = publication_helpers.d6_candidate_acceptance_checks(ledger)
    require(bool(acceptance) and all(value is True for value in acceptance.values()),
            "D6 native/typed/repeat/integrity candidate acceptance is incomplete")
    return {"external_ledger_sha256": expected_ledger_sha, "binding": binding,
            "D6_candidate_acceptance_checks": acceptance,
            "original_development_results_modified_or_reclassified": False}


def initialize(plan_path, expected_plan_sha, expected_development_sha):
    require(re.fullmatch(r"[0-9a-f]{64}", expected_plan_sha or "") is not None, "Explicit external plan SHA required")
    plan_path = Path(plan_path).resolve(strict=True)
    require(plan_path.is_relative_to(ROOT) and plan_path.name == "plan.json" and s.sha(plan_path) == expected_plan_sha,
        "Current plan differs from external pin or actual Root")
    plan = s.read(plan_path)
    protocol_path = inside(plan["reference_protocol"])
    protocol = s.read(protocol_path)
    directory = plan_path.parent
    bundle = inside(protocol["source_bundle"])
    checks = {"protocol_and_bundle_in_same_registered_directory": protocol_path.parent == bundle.parent == directory,
        "plan_protocol_exact_byte_pin": s.sha(protocol_path) == plan["reference_protocol_sha256"]
            == protocol_path.with_suffix(".sha256").read_text(encoding="ascii").strip(),
        "formal_role_original1800_budget": plan.get("role") == protocol.get("dataset_role") == FORMAL_ROLE
            and plan.get("wall_budget_s_per_case") == plan.get("native_timeout_s_per_case") == protocol.get("timeout_s_per_case") == 1800.,
        "plan_exact_cases_and_output": plan.get("cases") == protocol.get("cases") and plan.get("output_root") == directory.relative_to(ROOT).as_posix(),
        "source_bundle_byte_pin": s.sha(bundle) == protocol["source_bundle_sha256"],
        "source_bundle_exact414_members": archived_sources_match(bundle, protocol["source_sha256"])}
    checks.update(paired_cases_checks(plan.get("cases")))
    checks.update(source_identity(protocol)[0])
    checks["audit_helper_sources_pinned"] = all(s.sha(ROOT / name) == pin for name, pin in HELPER_PINS.items())
    require(all(checks.values()), "Formal24 independent initialization failed: " + repr(checks))
    v = importlib.import_module("validation_ub4_r6")
    v.configure_private_helpers(plan["role"])
    require(len(replay_helpers.CORE_MODULES) == len(set(replay_helpers.CORE_MODULES)) == 32,
            "Reviewed actual-origin module set changed")
    modules = {name: importlib.import_module(name) for name in replay_helpers.CORE_MODULES}
    origins = runtime_origins(v, modules, protocol["source_sha256"])
    checks.update({"actual_ROOT_runtime_origins": all(row["actual_ROOT_origin"] for row in origins.values()),
        "actual_ROOT_complete_AST_closure": v.ROOT.resolve() == ROOT and v.source_snapshot() == protocol["source_sha256"],
        "original_frozen_protocol_verifier": v.verify(protocol_path).get("passed") is True,
        "original_frozen_plan_verifier": v.verify_plan(plan_path).get("passed") is True,
        "original_guard_closure": v.supervisor_source_hashes() == plan["guard_source_sha256"]})
    history = history_identity()
    checks["all_named_historical_source_and_archive_members"] = history["passed"]
    development = development_identity(protocol, expected_development_sha)
    checks["closed_D6_development_v3_candidate_acceptance_and_all180_bytes"] = development["binding"]["passed"] is True
    require(all(checks.values()), "Formal24 runtime/history initialization failed")
    s.ROOT, s.BASE, s.PROTOCOL_SHA, s.PLAN_SHA = ROOT, directory, plan["reference_protocol_sha256"], expected_plan_sha
    s.source_identity = source_identity
    return {"plan_path": plan_path, "plan_sha256": expected_plan_sha, "plan": plan, "protocol": protocol,
        "protocol_path": protocol_path, "bundle_path": bundle, "bundle_sha256": protocol["source_bundle_sha256"],
        "base": directory, "validator": v, "modules": modules, "initial_checks": checks, "initial_history": history,
        "initial_development": development, "expected_development_sha256": expected_development_sha,
        "origins": origins, "auditor_sha256": s.sha(__file__)}


def stable_identity(ctx):
    return (s.sha(ctx["plan_path"]) == ctx["plan_sha256"] and s.sha(ctx["protocol_path"]) == ctx["plan"]["reference_protocol_sha256"]
        and s.sha(ctx["bundle_path"]) == ctx["bundle_sha256"] and s.sha(__file__) == ctx["auditor_sha256"]
        and all(s.sha(ROOT / name) == pin for name, pin in HELPER_PINS.items())
        and s.sha(inside(publication_helpers.DEVELOPMENT_LEDGER)) == ctx["expected_development_sha256"])


def write_ledger(ctx, rows, complete, *, final=None, original=None, recomputed=None, exception=None):
    integrity = (all(ctx["initial_checks"].values()) and all(row["evidence_integrity_passed"] is True for row in rows)
        and (final is None or bool(final) and all(final.values())) and exception is None)
    counts = method_counts(rows)
    unknowns = sum(value["unknown_success_metric_count"] for value in counts.values())
    record = {"schema_version": 1, "role": "independent_closed_row_formal24_audit_not_external_reproduction",
        "updated_at_UTC": s.now(), "source_root": str(ROOT), "source_count": 414, "source_graph_sha256": GRAPH_SHA,
        "plan": ctx["plan_path"].relative_to(ROOT).as_posix(), "plan_sha256": ctx["plan_sha256"],
        "protocol_sha256": ctx["plan"]["reference_protocol_sha256"], "bundle_sha256": ctx["bundle_sha256"],
        "audit_source_sha256": ctx["auditor_sha256"], "audit_helper_source_sha256": HELPER_PINS,
        "initial_checks": ctx["initial_checks"], "initial_history": ctx["initial_history"], "final_checks": final,
        "initial_development_acceptance_and_byte_bindings": ctx["initial_development"],
        "complete": complete, "original_run_closed": final is not None, "completed_case_count": len(rows), "registered_case_count": 24,
        "audit_evidence_integrity_passed": integrity, "integrity_scope": "registered_closed_prefix_only_until_complete",
        "auditor_exit_code_scope": "recorded_evidence_integrity_not_native_qualification",
        "original_summary_passed": None if original is None else original.get("passed"),
        "original_formal_qualification_observed": qualification_observed(complete,
            None if original is None else original.get("passed"), None if recomputed is None else recomputed.get("passed"), integrity,
            run_closed=final is not None),
        "counts_by_alias": counts, "unknown_success_metric_count": unknowns,
        "partial_native_evidence_case_count": sum(row.get("complete_native_audit_available") is False for row in rows),
        "partial_native_evidence_scope": "outer facts and artifact bytes preserved; absent native/process/physics fields remain null",
        "original_aggregate_recomputed": recomputed, "rows": rows, "auditor_exception": exception,
        "baseline_physical_failure_is_not_supervision_failure": True,
        "D4_components_or_three_RGB_epochs_required_from_R5_baseline": False,
        "D6_postclose_receipts_required_from_R5_baseline": False,
        "specific_observed_seed_canonical_triggers_required_from_new_formal": False,
        "old_or_current_native_failures_reclassified": False, "original_artifacts_modified": False,
        "transitive_main_definition_module_imported": "main" in sys.modules,
        "main_main_entrypoint_invoked": False,
        "MuJoCo_Env_model_MjData_FK_physics_render_worker_or_new_seed_created": False,
        "external_reproduction_claimed": False}
    s.save(OUT, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", "--plan-path", dest="plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-development-audit-sha256", required=True,
                        help="Root-supplied SHA of the actually closed accepted D6 eighteen-case ledger")
    args = parser.parse_args()
    require(not OUT.exists(), "Preserve existing independent audit; never resume/overwrite it")
    ctx = initialize(args.plan, args.expected_plan_sha256, args.expected_development_audit_sha256)
    rows, seals = [], []
    write_ledger(ctx, rows, False)
    try:
        while True:
            try:
                progress = s.read(ctx["base"] / "progress.json")
            except (OSError, ValueError):
                time.sleep(30.)
                continue
            closed = admit_closed_prefix(progress, ctx["plan"], ctx["plan_sha256"], seals)
            require(progress.get("release") == ctx["protocol"].get("release"), "Progress belongs to another release")
            for index in range(len(rows), len(closed)):
                require(stable_identity(ctx), "Pinned plan/protocol/bundle/auditor bytes changed")
                row = audit_closed_row(index, closed[index], ctx)
                row["ROOT_D6_414_source_digest"] = row.pop("source406_digest")
                row["evidence_binding_checks"] = {key.replace("406", "D6_414"): value for key, value in row["evidence_binding_checks"].items()}
                raw = None
                if row["complete_native_audit_available"]:
                    raw = s.read(ctx["base"] / "cases" / (row["spec"]["label"] + ".json"))
                    evidence, supports = candidate_evidence(row["spec"], raw, row["original_native_qualified"],
                        body_reader=body_helpers.body_evidence, projection_reader=c_helpers.projection_evidence,
                        legacy=ctx["modules"]["legacy_body_axis_exit_r6"], epoch=ctx["modules"]["postplacement_rgb_epoch_r6"],
                        typed_reader=typed_helpers.typed_evidence)
                else:
                    evidence, supports = {"applicable": row["spec"]["implementation"] == "r3",
                        "not_recomputed_without_native_process_and_raw_evidence": True, "unknown_not_imputed_zero": True}, None
                row["candidate_additional_evidence"] = evidence
                settle, settle_supports = postclose_evidence(row["spec"], raw, row["original_native_qualified"])
                row["postclose_settle_receipt_evidence"] = settle
                row["runtime_module_origins"] = runtime_origins(ctx["validator"], ctx["modules"], ctx["protocol"]["source_sha256"])
                row["evidence_binding_checks"].update({"all_imported_audit_modules_from_actual_ROOT": all(
                    value["actual_ROOT_origin"] for value in row["runtime_module_origins"].values()),
                    "positive_R6_native_verdict_supported_by_recorded_D4_certificates": supports,
                    "each_actual_typed_trigger_has_legal_primitive_and_geometry": actual_typed_trigger_checks(
                        row["spec"], evidence, ctx["modules"]["legacy_body_axis_exit_r6"]),
                    "positive_R6_native_verdict_supported_by_recorded_D6_postclose_receipts": settle_supports,
                    "pinned_bytes_unchanged_after_additional_audit": stable_identity(ctx)})
                row["evidence_integrity_passed"] = evidence_status([row["evidence_integrity_passed"], *row["evidence_binding_checks"].values()])
                rows.append(row)
                seals.append(s.digest(closed[index]))
                write_ledger(ctx, rows, False)
                print(json.dumps({"closed_case": len(rows), "label": row["spec"]["label"],
                    "original_native_qualified": row["original_native_qualified"], "evidence_integrity": row["evidence_integrity_passed"]}), flush=True)
            run_closed = progress.get("complete") is True or isinstance(progress.get("finished_at"), str)
            if run_closed and (ctx["base"] / "summary.json").is_file():
                summary = s.read(ctx["base"] / "summary.json")
                recomputed = ctx["validator"].aggregate(ctx["protocol"], summary["rows"],
                    {"passed": all(ctx["initial_checks"].values())}, summary["keep_awake"])
                complete = len(rows) == 24
                final = {"registered_closed_order_and_original_completion_honest": summary.get("complete") is complete
                    and progress.get("complete") is complete
                    and summary.get("rows") == closed and summary.get("plan_sha256") == ctx["plan_sha256"],
                    "original_aggregate_recomputed_without_baseline_waiver": all(summary.get(key) == value for key, value in recomputed.items()),
                    "current414_and339_final_bytes": all(source_identity(ctx["protocol"])[0].values()),
                    "historical_source_archive_members_unchanged": history_identity() == ctx["initial_history"],
                    "original_closed_D6_development_ledger_v3_plan_source_and_all180_bytes_still_exact":
                        development_identity(ctx["protocol"], ctx["expected_development_sha256"]) == ctx["initial_development"],
                    "all_plan_protocol_bundle_auditor_pins_still_exact": stable_identity(ctx),
                    "complete_AST_source_and_supervisor_snapshot_unchanged": ctx["validator"].source_snapshot() == ctx["protocol"]["source_sha256"]
                        and ctx["validator"].supervisor_source_hashes() == ctx["plan"]["guard_source_sha256"]}
                final["all_original_case_artifact_bytes_and_absences_still_exact"] = original_artifacts_still_exact(rows,
                    lambda folder, name: s.sha(ctx["base"] / folder / name) if (ctx["base"] / folder / name).is_file() else None)
                last_progress = s.read(ctx["base"] / "progress.json")
                final["closed_progress_unchanged_after_final_recompute"] = (
                    last_progress.get("complete") is complete and last_progress.get("keep_awake") == summary.get("keep_awake")
                    and admit_closed_prefix(last_progress, ctx["plan"], ctx["plan_sha256"], seals) == closed)
                record = write_ledger(ctx, rows, complete, final=final, original=summary, recomputed=recomputed)
                print(json.dumps({"complete": complete, "original_run_closed": True, "audit_integrity": record["audit_evidence_integrity_passed"],
                    "original_formal_qualification_observed": record["original_formal_qualification_observed"], "audit_sha256": s.sha(OUT)}), flush=True)
                return 0 if record["audit_evidence_integrity_passed"] else 1
            time.sleep(30.)
    except BaseException as exc:
        write_ledger(ctx, rows, False, exception={"type": type(exc).__name__, "message": str(exc)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
