"""Verify a layout change without rewriting any scientific results."""
from __future__ import annotations
import argparse
import ast
from datetime import datetime
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "archive/workspace_layout_20261027"
BASELINE = OUT / "preserved_before.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    opts = parser.parse_args()
    layout = read(ROOT / "code/maintenance/layout_manifest.json")
    if opts.baseline:
        if BASELINE.exists():
            raise RuntimeError("Do not overwrite the pre-organization baseline")
        publication = read(ROOT / "output/maintenance/cleanup_20261027/protected_publication_closure_before.json")
        extra = read(ROOT / "output/maintenance/cleanup_20261027/cleanup_plan.json")
        # The earlier successful cleanup audit supplies the unchanged evidence
        # baseline. Root hashes were independently recorded before this move.
        # In particular, the newly restyled figure generator must use today's
        # pre-move hash rather than the earlier cleanup's historical hash.
        files = {name: {"sha256": item["sha256"], "bytes": item["bytes"]}
                 for name, item in publication["files"].items()}
        for name, pin in extra["protected_additional_sha256"].items():
            files.setdefault(name, {"sha256": pin})
        for item in layout["entries"]:
            path = ROOT / item["organized"]
            if sha(path) != item["sha256"]:
                raise RuntimeError("Pre-move source identity changed: " + item["original"])
            files[item["original"]] = {"sha256": item["sha256"], "bytes": item["bytes"]}
        for ext in ("png", "pdf", "svg"):
            name = "output/research/figures/fig01_system_and_pipeline." + ext
            path = ROOT / name
            files[name] = {"sha256": sha(path), "bytes": path.stat().st_size}
        save(BASELINE.name, {"created_at": datetime.now().astimezone().isoformat(), "files": files,
                             "scope": "previous verified protection manifests plus actual pre-move root hashes and current fig01"})
        print(f"Pre-organization byte baseline saved: {len(files)} files", flush=True)
        return 0

    checks, details = {}, {}
    baseline = read(BASELINE)
    mismatches = []
    for name, item in baseline["files"].items():
        path = ROOT / name
        if not path.is_file() or sha(path) != item["sha256"]:
            mismatches.append(name)
    checks["all_original_scientific_files_exact"] = not mismatches
    details["preserved_files_checked"] = len(baseline["files"])
    details["changed_or_missing"] = mismatches
    checks["all_organized_sources_exact"] = all(
        sha(ROOT / item["organized"]) == item["sha256"] for item in layout["entries"])
    syntax_errors = []
    for path in (ROOT / "code").rglob("*.py"):
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except SyntaxError as exc:
            syntax_errors.append(str(exc))
    checks["organized_python_syntax"] = not syntax_errors
    details["syntax_errors"] = syntax_errors
    print("Content and syntax checks finished", flush=True)

    v = importlib.import_module("validation_ub4_r6")
    protocol = ROOT / "output/research/ub4_r6/paired_holdout_finalD6_414_v1/protocol.json"
    identity = v.verify(protocol)
    checks["original_R6_protocol_and_414_source_closure"] = identity.get("passed") is True
    audit = importlib.import_module("audit_finalD6_414_formal24_r6")
    checks["original_history_and_archive_identity"] = audit.history_identity().get("passed") is True
    publisher = importlib.import_module("package_release_r6")
    package = publisher.collect(protocol, include_wheels=False)
    checks["original_publication_collection_and_formal_bindings"] = (
        package.get("qualification_passed") is True and
        package.get("recorded_formal_bindings", {}).get("passed") is True)
    details["publishable_file_count_without_wheels"] = package.get("file_count")
    print("Original freeze and publication path checks finished", flush=True)

    entry_results = {}
    for entry in ("run_project_ub4_r6.py", "run_project_ub4_r5.py", "main_ub4_7.py", "main_v3.py"):
        p = subprocess.run([sys.executable, "-B", str(ROOT / entry), "--help"],
                           cwd=ROOT / "code", capture_output=True, timeout=90)
        (OUT / (Path(entry).stem + "_help.log")).write_bytes(p.stdout + p.stderr)
        entry_results[entry] = {"returncode": p.returncode, "stdout_bytes": len(p.stdout), "stderr_bytes": len(p.stderr)}
        checks[entry + "_help_from_other_directory"] = p.returncode == 0 and len(p.stdout) > 0
    details["entrypoints"] = entry_results

    import numpy as np
    from sim import SimEnv
    env = SimEnv(render=False)
    env.reset()
    env.step(500)
    checks["original_XML_load_and_500_physics_steps"] = bool(
        np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all() and env.data.time >= 1.)
    details["physics_smoke_simulation_s"] = float(env.data.time)
    env.close_visual()
    checks["figure_view_same_file"] = (ROOT / "figures/paper/fig01_system_and_pipeline.png").samefile(
        ROOT / "output/research/figures/fig01_system_and_pipeline.png")
    checks["result_view_same_file"] = (ROOT / "results/current_r6/paired_holdout_finalD6_414_v1/protocol.json").samefile(protocol)
    result = {"completed_at": datetime.now().astimezone().isoformat(), "passed": all(checks.values()),
              "checks": checks, "details": details,
              "scope": "directory migration, byte integrity, original source/evidence qualification and simulation smoke; not a new task benchmark"}
    save("verification.json", result)
    print(json.dumps({"passed": result["passed"], "checks": checks}, ensure_ascii=False, indent=2), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
