"""Build an author-side clean venv from exact cached wheels, without networking.

This never copies an installed site-packages directory and never claims an
external independent reproduction. Existing destination directories are refused.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import email
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "requirements-reproduction-v3.txt"
DEFAULT_OUTPUT = ROOT / "output/research/ub4_r3/clean_environment"


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_new(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def locked_requirements(path=LOCK):
    found = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)", line)
        if not match:
            raise ValueError(f"Only exact package pins are accepted: {line!r}")
        name, version = canonical(match[1]), match[2]
        if name in found:
            raise ValueError(f"Duplicate requirement: {name}")
        found[name] = version
    return found


def compatible_tag(tag):
    """The checked experiment platform is regular CPython on Windows x64."""
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise RuntimeError("This offline wheel selection targets Windows x64 only")
    parts = tag.split("-")
    if len(parts) != 3:
        return False
    interpreter, abi, platform_tag = parts
    if platform_tag not in ("any", "win_amd64"):
        return False
    if interpreter == "py3" and abi == "none":
        return True
    match = re.fullmatch(r"cp(\d)(\d+)", interpreter)
    if not match:
        return False
    version = (int(match[1]), int(match[2]))
    current = sys.version_info[:2]
    if abi == "abi3":
        return version[0] == current[0] == 3 and version <= current
    return version == current and abi in (interpreter, "none")


def discover_cached_wheels(cache, requirements):
    candidates = {}
    for path in sorted(Path(cache).rglob("*.body")):
        try:
            if not zipfile.is_zipfile(path):
                continue
            with zipfile.ZipFile(path) as archive:
                metadata_files = [name for name in archive.namelist()
                                  if name.endswith(".dist-info/METADATA")]
                if len(metadata_files) != 1:
                    continue
                metadata = email.message_from_bytes(archive.read(metadata_files[0]))
                name, version = canonical(metadata.get("Name", "")), metadata.get("Version")
                if requirements.get(name) != version:
                    continue
                wheel_files = [name for name in archive.namelist()
                               if name.endswith(".dist-info/WHEEL")]
                if len(wheel_files) != 1:
                    continue
                wheel = email.message_from_bytes(archive.read(wheel_files[0]))
                tags = wheel.get_all("Tag", [])
                compatible = [tag for tag in tags if compatible_tag(tag)]
                if not compatible:
                    continue
                # Select one compatible expanded tag; wheel bytes are unchanged.
                tag = compatible[0]
                filename = f"{name.replace('-', '_')}-{version}-{tag}.whl"
                row = {"name": name, "version": version, "filename": filename,
                       "cached_wheel": str(path.resolve()), "wheel_tags": tags,
                       "bytes": path.stat().st_size, "sha256": sha(path)}
                prior = candidates.get(name)
                if prior and prior["sha256"] != row["sha256"]:
                    raise ValueError(f"Different cached wheels for the same exact pin: {name}")
                candidates[name] = row
        except (PermissionError, zipfile.BadZipFile):
            continue
    missing = sorted(set(requirements) - set(candidates))
    if missing:
        raise FileNotFoundError(f"Exact compatible wheels missing: {missing}")
    return candidates


def clean_subprocess_environment():
    env = {key: value for key, value in os.environ.items()
           if key.upper() not in {"PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"}
           and not key.upper().startswith("PIP_")}
    env.update({"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONIOENCODING": "utf-8", "PIP_CONFIG_FILE": os.devnull,
                "PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
    return env


def run_recorded(command, log, env, timeout=600):
    process = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                             text=True, encoding="utf-8", errors="replace", timeout=timeout)
    with log.open("x", encoding="utf-8") as handle:
        handle.write(process.stdout + "\n" + process.stderr)
    if process.returncode:
        raise RuntimeError(f"Command failed ({process.returncode}); preserved {log}")
    return process.stdout


def prepare(output, cache, audit_existing=False):
    destination = Path(output).resolve()
    if destination == ROOT or not destination.is_relative_to(ROOT):
        raise ValueError("Output must be a new directory inside this project")
    requirements = locked_requirements()
    wheelhouse = destination / "wheelhouse"
    if audit_existing:
        manifest = json.loads((destination / "wheelhouse_manifest.json").read_text(encoding="utf-8"))
        if manifest["requirements_sha256"] != sha(LOCK):
            raise RuntimeError("Existing wheelhouse refers to a different dependency lock")
        for row in manifest["packages"].values():
            if sha(wheelhouse / row["filename"]) != row["sha256"]:
                raise RuntimeError("Existing wheelhouse integrity mismatch")
    else:
        candidates = discover_cached_wheels(cache, requirements)
        destination.mkdir(parents=True, exist_ok=False)
        wheelhouse.mkdir()
        manifest = {
            "schema_version": 1, "created_at": datetime.now().astimezone().isoformat(),
            "role": "author_side_offline_clean_environment_not_external_reproduction",
            "requirements_sha256": sha(LOCK), "network_installation": False,
            "copied_installed_site_packages": False, "packages": candidates,
        }
        for row in candidates.values():
            target = wheelhouse / row["filename"]
            with Path(row["cached_wheel"]).open("rb") as source, target.open("xb") as handle:
                shutil.copyfileobj(source, handle)
            if sha(target) != row["sha256"]:
                raise RuntimeError(f"Wheel copy integrity mismatch: {target.name}")
        save_new(destination / "wheelhouse_manifest.json", manifest)
    env = clean_subprocess_environment()
    venv = destination / "venv"
    interpreter = venv / "Scripts/python.exe"
    if not audit_existing:
        run_recorded([sys.executable, "-I", "-m", "venv", str(venv)],
                     destination / "create_venv.log", env)
        run_recorded([str(interpreter), "-I", "-m", "pip", "install", "--no-index",
                      "--no-cache-dir", "--only-binary=:all:", "--find-links", str(wheelhouse),
                      "--requirement", str(LOCK), "--report", str(destination / "pip_install_report.json")],
                     destination / "pip_install.log", env)
    audit_suffix = "_verified" if audit_existing else ""
    run_recorded([str(interpreter), "-I", "-m", "pip", "check"],
                 destination / f"pip_check{audit_suffix}.log", env)
    inspect_code = """import importlib,importlib.metadata,json,os,pathlib,site,sys
names=json.loads(sys.argv[1]); modules=('mujoco','numpy','cv2','matplotlib')
print(json.dumps({'python':sys.version,'executable':sys.executable,'prefix':sys.prefix,
'base_prefix':sys.base_prefix,'sys_path':sys.path,'user_site_enabled':site.ENABLE_USER_SITE,
'PYTHONPATH':os.environ.get('PYTHONPATH'),'PYTHONHOME':os.environ.get('PYTHONHOME'),
'versions':{n:importlib.metadata.version(n) for n in names},
'distribution_origins':{n:str(importlib.metadata.distribution(n).locate_file('')) for n in names},
'module_origins':{n:importlib.import_module(n).__file__ for n in modules}},ensure_ascii=True))"""
    stdout = run_recorded([str(interpreter), "-I", "-c", inspect_code,
                           json.dumps(list(requirements))], destination / f"inventory{audit_suffix}.log", env)
    inventory = json.loads(stdout)
    expected_prefix = str(venv.resolve()).casefold()
    site_directory = (venv / "Lib/site-packages").resolve()
    checks = {
        "new_venv_prefix": inventory["prefix"].casefold() == expected_prefix,
        "base_interpreter_separate_from_venv": inventory["prefix"] != inventory["base_prefix"],
        "user_site_disabled": inventory["user_site_enabled"] is False,
        "PYTHONPATH_absent": inventory["PYTHONPATH"] is None,
        "PYTHONHOME_absent": inventory["PYTHONHOME"] is None,
        "all_exact_versions_match": inventory["versions"] == requirements,
        "all_locked_distributions_installed_inside_new_venv": all(
            Path(origin).resolve() == site_directory for origin in inventory["distribution_origins"].values()),
        "all_core_module_origins_inside_new_venv": all(
            Path(origin).resolve().is_relative_to(site_directory) for origin in inventory["module_origins"].values()),
        "original_project_venv_not_on_sys_path": all(
            not Path(path).resolve().is_relative_to(ROOT / ".venv") for path in inventory["sys_path"] if path),
    }
    report = {**manifest, "python_executable": str(interpreter.resolve()),
              "installed_dependency_count": len(requirements), "inventory": inventory,
              "checks": checks, "dependency_installation_passed": all(checks.values()),
              "project_runtime_validation_completed": False,
              "external_independent_reproduction_completed": False,
              "next_step": "Run frozen candidate source/physics qualification in fresh processes using this interpreter with PYTHONPATH/PYTHONHOME cleared; record separately"}
    report["audit_of_existing_offline_installed_venv"] = audit_existing
    if audit_existing:
        report["prior_audit_record_preserved"] = "clean_environment.json"
        report["prior_audit_issue"] = "Windows stdout decoding corrupted non-ASCII paths; corrected by ASCII JSON, no package reinstall or source mutation"
    report_path = destination / f"clean_environment{audit_suffix}.json"
    save_new(report_path, report)
    if not report["dependency_installation_passed"]:
        raise RuntimeError(f"Clean environment identity checks failed: {checks}")
    return {"passed": True, "interpreter": str(interpreter), "packages": len(requirements),
            "report": str(report_path),
            "external_independent_reproduction_completed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("LOCALAPPDATA", "")) / "pip/Cache")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--audit-existing", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.cache, args.audit_existing), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
