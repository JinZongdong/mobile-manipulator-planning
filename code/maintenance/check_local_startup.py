"""Local startup repair acceptance; never launches a complete task benchmark."""
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import project

OUT = ROOT / "archive/startup_fix_20261108"
OUT.mkdir(parents=True, exist_ok=True)
checks = {}
details = {"python": sys.version, "executable": sys.executable}
checks["python_3147"] = sys.version_info[:3] == (3, 14, 7)
requirements = {}
for line in (ROOT / "environment/requirements-reproduction-v3.txt").read_text().splitlines():
    if "==" in line and not line.lstrip().startswith("#"):
        name, version = line.strip().split("==")
        requirements[name] = {"expected": version, "actual": importlib.metadata.version(name)}
checks["all_21_dependencies_exact"] = len(requirements) == 21 and all(
    v["expected"] == v["actual"] for v in requirements.values())
details["dependencies"] = requirements

navigation_before = project.digest(ROOT / "README.md")
windows_ps = Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
child = subprocess.run(
    [str(windows_ps), "-NoProfile", "-ExecutionPolicy", "Restricted", "-Command",
     "& '.\\run_project.cmd' run --help; exit $LASTEXITCODE"],
    cwd=ROOT, capture_output=True, timeout=120)
(OUT / "restricted_powershell_help.log").write_bytes(child.stdout + child.stderr)
checks["cmd_entry_under_restricted_Windows_PowerShell"] = child.returncode == 0 and len(child.stdout) > 1000
details["restricted_powershell_returncode"] = child.returncode
checks["navigation_restored_after_command"] = project.digest(ROOT / "README.md") == navigation_before

with project.compatibility():
    import numpy as np
    from sim import SimEnv
    env = SimEnv(render=True, width=320, height=240)
    try:
        env.reset()
        env.step(500)
        image = env.render()
        checks["physics_500_steps_finite"] = bool(np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all())
        checks["RGB_OpenGL_render"] = image.shape == (240, 320, 3) and image.dtype == np.uint8
        details["simulation_time_s"] = float(env.data.time)
        details["render_shape"] = list(image.shape)
    finally:
        env.close_visual()
    frozen = json.loads((ROOT / "output/research/ub4_r6/paired_holdout_finalD6_414_v1/protocol.json").read_text())
    checks["all_414_frozen_files_unchanged"] = len(frozen["source_sha256"]) == 414 and all(
        project.digest(ROOT / name) == pin for name, pin in frozen["source_sha256"].items())
checks["compatibility_files_cleaned"] = not project.STATE.exists() and not (ROOT / "main.py").exists()
checks["navigation_restored_after_physics_probe"] = project.digest(ROOT / "README.md") == navigation_before
result = {"completed_at": datetime.now().astimezone().isoformat(), "passed": all(checks.values()),
          "checks": checks, "details": details,
          "scope": "local startup and graphics restoration only; no new full-task, holdout or independent reproduction claim"}
(OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"passed": result["passed"], "checks": checks}, ensure_ascii=False, indent=2))
raise SystemExit(0 if result["passed"] else 1)
