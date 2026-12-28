"""Author-side R6 new-source/new-venv two-case reproduction.

The two cases are the first published R6 truth and RGB-physical complete
tasks, never new seeds. No installed environment is copied. Every actual
external command uses the previously reviewed strict wall/awake watchdog.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import sys
import zipfile

import package_release_r6 as publication

ROOT = Path(__file__).resolve().parent
ROLE = "author_side_r6_clean_source_new_venv_two_fixed_cases_not_external"


def command(arguments, directory, name, *, cwd, timeout=600.):
    legacy = importlib.import_module("reproduce_published_package")
    own_sources = {filename: publication.sha(ROOT / filename) for filename in publication.SUPPORT_FILES}
    record, log = legacy.strict_r5_command(arguments, Path(directory), name, cwd=Path(cwd), timeout=timeout)
    if own_sources != {filename: publication.sha(ROOT / filename) for filename in publication.SUPPORT_FILES}:
        raise ValueError("R6 publication supervision changed during an external command")
    # The command's actual timer/process/power record is retained without
    # renaming its original R5 helper scope. R6 adds its separate source pin.
    publication.save(Path(directory) / (name + ".r6_sources.json"), {"source_sha256": own_sources,
        "legacy_command_sha256": publication.sha(Path(directory) / (name + ".command.json")),
        "legacy_watchdog_used_unchanged": True, "passed": record["passed"]})
    return record, log


def extract_verified(archive, destination, expected_archive_sha256):
    manifest = publication.inspect_archive(archive, expected_archive_sha256)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as handle:
        for name in sorted(set(manifest["files"]) | {publication.INDEX}):
            target = publication.inside(destination, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(handle.read(name))
    if publication.sha(archive) != expected_archive_sha256:
        raise ValueError("Original archive changed while extracting")
    manifest_sha = publication.sha(destination / publication.INDEX)
    publication.verify_directory(destination, manifest_sha)
    return manifest, manifest_sha


def base_interpreter_checks(facts):
    return {"independent_base_interpreter": Path(facts["prefix"]).resolve() == Path(facts["base_prefix"]).resolve(),
        "published_python_version": facts.get("python") == "3.14.7",
        "published_python_implementation": facts.get("implementation") == "CPython",
        "published_windows_amd64": facts.get("platform") == "Windows" and facts.get("machine", "").lower() in ("amd64", "x86_64")}


def final_acceptance(environment_checks, smoke, commands, manifest_unchanged, archive_unchanged):
    checks = {"actual_clean_environment_verified": bool(environment_checks) and all(value is True for value in environment_checks.values()),
        "two_complete_fixed_tasks_reproduced": smoke.get("scope") == "smoke" and smoke.get("complete") is True
            and len(smoke.get("native_outcomes", [])) == 2 and smoke.get("reproduction_acceptance_passed") is True,
        "all_external_commands_strict_and_clean": bool(commands) and all(row.get("passed") is True for row in commands),
        "original_payload_manifest_unchanged": manifest_unchanged is True,
        "original_archive_unchanged": archive_unchanged is True}
    return {"checks": checks, "passed": all(checks.values()),
        "full24_replayed": False, "new_independent_layout_count": 0,
        "external_independent_reproduction_completed": False}


def perform(args):
    archive, base = Path(args.archive).resolve(strict=True), Path(args.python_base).resolve(strict=True)
    out = Path(args.output_root).resolve()
    if out == ROOT or not out.is_relative_to(ROOT) or out.exists():
        raise ValueError("Use a fresh isolated output directory inside this workspace")
    manifest = publication.inspect_archive(archive, args.expected_sha256)
    for filename, digest in manifest["publication_support_sha256"].items():
        if publication.sha(ROOT / filename) != digest:
            raise ValueError("Run the published support-tool version; support source differs")
    out.mkdir(parents=True, exist_ok=False)
    logs, source, venv = out / "logs", out / "source", out / "venv"
    audit_path = out / "reproduction_audit.json"
    audit = {"schema_version": 1, "release": "U-B4.9-R6", "role": ROLE, "started_at": publication.now(),
        "archive": str(archive), "archive_sha256": args.expected_sha256, "passed": False,
        "fresh_venv_created": False, "environment_verified": False, "strict_environment_commands_passed": False,
        "copied_installed_site_packages": False, "network_dependency_installation": False,
        "new_test_seeds_sampled": False, "full24_replayed": False,
        "external_independent_reproduction_completed": False, "commands": []}
    def stage(name, **details):
        audit.update(stage=name, **details)
        if audit_path.exists():
            # Only this newly created live audit is updated. Immutable
            # environment certificates and reference artifacts are separate.
            with audit_path.open("w", encoding="utf-8") as stream:
                json.dump(audit, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
        else:
            publication.save(audit_path, audit)
        print(json.dumps({"stage": name}, ensure_ascii=True), flush=True)
    def execute(arguments, name, *, cwd=source, timeout=600.):
        record, log = command(arguments, logs, name, cwd=cwd, timeout=timeout)
        audit["commands"].append({"name": name, "passed": record["passed"],
            "command_record_sha256": publication.sha(logs / (name + ".command.json")),
            "r6_sources_record_sha256": publication.sha(logs / (name + ".r6_sources.json"))})
        return log
    stage("created")
    try:
        manifest, manifest_sha = extract_verified(archive, source, args.expected_sha256)
        stage("source_extracted", isolated_source=str(source), manifest_sha256=manifest_sha,
              manifest_file_count=manifest["file_count"])
        if manifest.get("offline_wheels_included") is not True:
            raise ValueError("Offline wheels are required for this acceptance")
        lock = publication.exact_lock(source / publication.LOCK)
        wheel_manifest = publication.read(source / manifest["wheelhouse_manifest"])
        if {name: row["version"] for name, row in wheel_manifest["packages"].items()} != lock:
            raise ValueError("Packaged wheel lock differs from exact dependencies")
        for row in wheel_manifest["packages"].values():
            filename = publication.safe_name(row["filename"])
            if "/" in filename or not filename.endswith(".whl") or publication.sha(source / publication.WHEEL_ROOT / "wheelhouse" / filename) != row["sha256"]:
                raise ValueError("Packaged wheel bytes differ")
        probe = "import json,sys,platform; print(json.dumps({'prefix':sys.prefix,'base_prefix':sys.base_prefix,'python':platform.python_version(),'implementation':platform.python_implementation(),'platform':platform.system(),'machine':platform.machine()},ensure_ascii=True))"
        facts = publication.read(execute([base, "-I", "-B", "-c", probe], "base_interpreter", cwd=out))
        base_checks = base_interpreter_checks(facts)
        if not all(base_checks.values()):
            raise ValueError("The published independent base interpreter is required")
        execute([base, "-I", "-B", "-m", "venv", venv], "create_venv", cwd=out)
        python = venv / "Scripts/python.exe"
        stage("new_venv_created", fresh_venv_created=True, new_python=str(python), venv=str(venv), base_interpreter=facts)
        execute([python, "-I", "-B", "-m", "pip", "install", "--no-index", "--no-cache-dir", "--only-binary=:all:",
                 "--find-links", source / publication.WHEEL_ROOT / "wheelhouse", "--requirement", source / publication.LOCK,
                 "--report", out / "pip_install_report.json"], "offline_install")
        execute([python, "-I", "-B", "-m", "pip", "check"], "pip_check")
        inventory_path = out / "runtime_inventory.json"
        # -I drops script-directory imports, so insert only the explicitly
        # extracted source root in a fresh interpreter before running a tool.
        entry = "import pathlib,runpy,sys; p=pathlib.Path(sys.argv.pop(1)); sys.path.insert(0,str(p.parent)); sys.argv[0]=str(p); runpy.run_path(str(p),run_name='__main__')"
        replay = source / "replay_published_fixed24_r6.py"
        execute([python, "-I", "-B", "-c", entry, replay, "environment", "--output", inventory_path], "runtime_identity")
        runtime = publication.read(inventory_path)
        if runtime.get("passed") is not True or not all(runtime.get("checks", {}).values()):
            raise ValueError("Actual new-venv dependency/module origins did not pass")
        environment_checks = {**base_checks, **runtime["checks"]}
        stage("environment_verified", environment_verified=True, strict_environment_commands_passed=True,
              environment_checks=environment_checks, runtime_inventory_sha256=publication.sha(inventory_path))
        certificate = out / "environment_certificate.json"
        publication.save(certificate, {**deepcopy(audit), "passed": False,
            "certificate_scope": "actual_clean_environment_only; two tasks have not yet run",
            "frozen_certificate_before_task_launch": True})
        replay_out = source / "output/research/ub4_r6/published_subset_replay"
        prepared_log = execute([python, "-I", "-B", "-c", entry, replay, "prepare", "--scope", "smoke",
            "--output-root", replay_out, "--expected-manifest-sha256", manifest_sha, "--clean-audit", certificate], "prepare_two_fixed_cases")
        prepared = publication.read(prepared_log)
        execute([python, "-I", "-B", "-c", entry, replay, "run", "--plan", prepared["plan"],
                 "--expected-plan-sha256", prepared["plan_sha256"]], "two_complete_fixed_cases", timeout=2 * 1800. + 180.)
        verification_log = execute([python, "-I", "-B", "-c", entry, replay, "verify", "--plan", prepared["plan"],
            "--expected-plan-sha256", prepared["plan_sha256"]], "independent_two_case_artifact_binding")
        replay_verification = publication.read(verification_log)
        if replay_verification.get("reproduction_acceptance_passed") is not True:
            raise ValueError("Freshly replayed native artifacts did not independently verify")
        smoke = publication.read(replay_out / "summary.json")
        unchanged = publication.verify_directory(source, manifest_sha) is not None
        final = final_acceptance(environment_checks, smoke, audit["commands"], unchanged,
                                 publication.sha(archive) == args.expected_sha256)
        stage("completed", **final, smoke_complete=smoke.get("complete"),
            smoke_reproduction_acceptance_passed=smoke.get("reproduction_acceptance_passed"),
            independently_rebound_smoke_artifacts=replay_verification,
            smoke_summary={"path": str(replay_out / "summary.json"), "sha256": publication.sha(replay_out / "summary.json")},
            original_formal_reference_unchanged=True, finished_at=publication.now())
        return audit
    except BaseException as exc:
        stage("failed", exception={"type": type(exc).__name__, "message": str(exc)}, passed=False, finished_at=publication.now())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--python-base", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    result = perform(parser.parse_args())
    print(json.dumps({key: value for key, value in result.items() if key not in ("commands",)}, ensure_ascii=True))
    if result.get("passed") is not True:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
