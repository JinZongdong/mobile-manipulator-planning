"""Real short-process probe of the V2 supervisor, not a robot experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import controlled_validation_r5_v2 as supervision
import probe_replay_supervision_r5 as infrastructure


def power_snapshot():
    """Read AC status only; never modify a power plan or display policy."""
    import ctypes
    from ctypes import wintypes
    record = {"observed_at_utc": supervision.now(), "api_succeeded": False,
        "AC_line_status": None, "battery_saver_flag": None,
        "primary_source": "https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-system_power_status",
        "scope": "Point-in-time OS report, not continuous power or wakefulness proof"}
    try:
        class PowerStatus(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ubyte) for name in (
                "ACLineStatus", "BatteryFlag", "BatteryLifePercent", "SystemStatusFlag")] + [
                ("BatteryLifeTime", wintypes.DWORD), ("BatteryFullLifeTime", wintypes.DWORD)]
        if ctypes.sizeof(PowerStatus) != 12:
            raise RuntimeError("Unexpected Windows power-status ABI")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        function = kernel.GetSystemPowerStatus
        function.argtypes = [ctypes.POINTER(PowerStatus)]
        function.restype = wintypes.BOOL
        status = PowerStatus()
        record["api_succeeded"] = bool(function(ctypes.byref(status)))
        if record["api_succeeded"]:
            record.update(AC_line_status=int(status.ACLineStatus),
                battery_saver_flag=int(status.SystemStatusFlag))
        else:
            record["error_code"] = ctypes.get_last_error()
    except (OSError, RuntimeError, AttributeError) as exc:
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
    return record


def run_probe():
    tool_sha = supervision.sha(__file__)
    shared_probe_sha = supervision.sha(infrastructure.__file__)
    power_before = power_snapshot()
    previous = infrastructure.guard
    try:
        infrastructure.guard = supervision
        result = infrastructure.run_probe()
    finally:
        infrastructure.guard = previous
    result["probe_adapter_source_sha256"] = tool_sha
    result["probe_source_sha256"] = tool_sha
    result["shared_probe_source_sha256"] = shared_probe_sha
    result["probe_support_source_sha256"] = {
        Path(infrastructure.__file__).resolve().relative_to(supervision.ROOT).as_posix(): shared_probe_sha}
    power_after = power_snapshot()
    result["power_condition_snapshots"] = [power_before, power_after]
    result["checks"]["AC_online_at_both_probe_observations"] = all(
        item["api_succeeded"] is True and item["AC_line_status"] == 1
        for item in result["power_condition_snapshots"])
    result["checks"]["both_probe_sources_unchanged"] = (
        supervision.sha(__file__) == tool_sha and
        supervision.sha(infrastructure.__file__) == shared_probe_sha)
    result["passed"] = all(result["checks"].values())
    result["scope"] = "Two short self-created Windows diagnostic processes using the V2 supervisor; no robot or new sample"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = supervision.project_path(args.output)
    if target.exists():
        raise FileExistsError("Preserve every earlier infrastructure probe")
    result = run_probe()
    supervision.save(target, result)
    print(json.dumps({"passed": result["passed"], "check_count": len(result["checks"]),
        "failed": [key for key, value in result["checks"].items() if not value]}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
