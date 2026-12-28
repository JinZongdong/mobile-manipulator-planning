"""Freeze and verify an independent R2 repair protocol, never rewriting R1."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

import ub4_final_release_audit_v2


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output/research/ub4_r2_repair"
MANIFEST = OUT / "qualification_protocol.json"
SIDECAR = OUT / "qualification_protocol.sha256"
ENTRIES = ("run_project_ub4_r2.py", "main_ub4_9_r2.py", "validate_ub4_r2_system.py",
           "validate_ub4_r2_speed.py", "validate_ub4_r2_execution.py",
           "validate_ub4_r2_task_search.py", "validate_ub4_r2_boundaries.py",
           "freeze_ub4_r2.py", "qualify_ub4_r2.py")
NON_PYTHON = ("scene.xml", "requirements-lock.txt", "requirements-reproduction-v3.txt",
              "run_project_ub4_r2.ps1",
              "output/research/data/ub4_v6_joint_model.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def closure():
    pending = [ROOT / name for name in ENTRIES]
    found = set()
    while pending:
        path = pending.pop()
        if path in found:
            continue
        found.add(path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0
                     else [])
            for name in names:
                if name:
                    local = ROOT / f"{name.split('.')[0]}.py"
                    if local.is_file() and local not in found:
                        pending.append(local)
    return sorted({str(path.relative_to(ROOT)).replace("\\", "/") for path in found} |
                  set(NON_PYTHON))


def specifications():
    specs = [{"case": "task", "seed": seed, "label": f"task_{seed}"}
             for seed in (102107, 102223, 102337, 102451, 102563, 102679, 81119, 71011)]
    specs += [{"case": "task", "seed": 102679, "label": "task_102679_delayed",
               "query_delay_ms": 2., "hash_seed": 123}]
    specs += [{"case": "feedback", "seed": seed, "label": f"feedback_{seed}"}
              for seed in (84701, 86257)]
    specs += [{"case": "task", "seed": 71011, "label": "physical_71011",
               "single": True, "physical": True}]
    return specs


def layout_files():
    """Pin cached initial layouts as inputs, not merely the scene file."""
    result = {}
    for seed in sorted({spec["seed"] for spec in specifications()}):
        state = np.random.default_rng(seed).bit_generator.state
        signature = hashlib.sha256(json.dumps(state, sort_keys=True).encode("utf-8")).hexdigest()
        relative = f"output/research/data/layout_cache_v2/{signature}.json"
        path = ROOT / relative
        cached = json.loads(path.read_text(encoding="utf-8"))
        if (cached["scene_sha256"] != sha(ROOT / "scene.xml") or
                cached["rng_state_before_sha256"] != signature):
            raise RuntimeError(f"invalid cached initial layout for seed {seed}")
        result[str(seed)] = relative
    return result


def freeze():
    if MANIFEST.exists() or SIDECAR.exists():
        raise FileExistsError("R2 protocol already exists; verify it, do not overwrite")
    parent = ub4_final_release_audit_v2.verify()
    if not parent["passed"]:
        raise RuntimeError("Original frozen R1 identity failed")
    layouts = layout_files()
    sources = sorted(set(closure()) | set(layouts.values()))
    bundle = OUT / "frozen_source_bundle.zip"
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED) as archive:
        for relative in sources:
            archive.write(ROOT / relative, relative)
    payload = {
        "schema_version": 1, "release": "U-B4.9-R2",
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "role": "post-repair observed-case qualification, not fresh sealed evaluation",
        "new_holdout": False, "external_independent_reproduction": False,
        "observed_development_cases": [102679],
        "additional_preflight_diagnostic": {
            "RGB_physical_seed71011": "Both R1 and R2 failed near-grasp RGB occlusion; retained as an unresolved perception limitation, not a four-patch success claim",
            "R1_report": "output/research/ub4_r2_repair/preflight_tasks/r1_rgb_physical_71011.json",
            "R2_report": "output/research/ub4_r2_repair/preflight_tasks/rgb_physical_71011_preflight.json",
        },
        "execution_policy": "one CPU-heavy worker at a time; fresh child for every case",
        "source_sha256": {name: sha(ROOT / name) for name in sources},
        "initial_layout_inputs": layouts,
        "source_bundle": str(bundle.relative_to(ROOT)).replace("\\", "/"),
        "source_bundle_sha256": sha(bundle),
        "original_R1": parent,
        "runtime": {"python": sys.version,
                    **{name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "opencv-python")}},
        "cases": specifications(),
        "acceptance": {
            "original_R1_freeze_preserved": True,
            "all_component_contracts_pass": True,
            "all_six_previous_layouts_complete": True,
            "red_alias_and_normal_anchors_complete": True,
            "zero_persistent_contact_loss_drop_numerical_invalid_observation": True,
            "zero_speed_contract_faults": True,
            "max_predicted_safety_utilization_at_most_one": True,
            "repeated_102679_decisions_and_physics_semantically_equal": True,
            "known_feedback_trigger_completes_replacement": True,
            "known_quiet_feedback_case_has_no_unnecessary_action": True,
            "single_physical_grasp_truth_perception_example_complete": True,
        },
        "rules": [
            "Do not delete failures or rerun until a success replaces them",
            "A required code change invalidates this qualification; create a new protocol revision",
            "Wall durations are recorded honestly and excluded only from semantic equality",
            "The single physical example uses truth perception and does not establish RGB physical task success",
            "The paired RGB preflight failures remain reported; this patch does not change perception policy",
        ],
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    SIDECAR.write_text(sha(MANIFEST) + "\n", encoding="ascii")
    return payload


def verify():
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mismatches = [name for name, expected in payload["source_sha256"].items()
                  if not (ROOT / name).is_file() or sha(ROOT / name) != expected]
    parent = ub4_final_release_audit_v2.verify()
    result = {"manifest_sha256": sha(MANIFEST), "source_mismatches": mismatches,
              "sidecar_matches": sha(MANIFEST) == SIDECAR.read_text(encoding="ascii").strip(),
              "source_bundle_matches": sha(ROOT / payload["source_bundle"]) == payload["source_bundle_sha256"],
              "original_R1_passed": parent["passed"]}
    result["passed"] = bool(result["sidecar_matches"] and result["source_bundle_matches"] and
                            not mismatches and parent["passed"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze == args.verify:
        parser.error("choose exactly one of --freeze or --verify")
    if args.freeze:
        value = freeze()
        print(json.dumps({"manifest": str(MANIFEST), "sources": len(value["source_sha256"]),
                          "manifest_sha256": sha(MANIFEST)}, ensure_ascii=False))
    else:
        value = verify()
        print(json.dumps(value, ensure_ascii=False))
        if not value["passed"]:
            raise SystemExit(1)
