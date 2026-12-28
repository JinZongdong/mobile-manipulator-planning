"""Organized workspace launcher, without changing any frozen robot source.

Editable sources live under code/. During a command, byte-exact temporary
compatibility copies occupy their original root paths. This preserves imports,
__file__, subprocess paths, source hashes and original evidence identities.
The copies are removed on exit; an interrupted run is recovered under a lock.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "code/maintenance/layout_manifest.json"
STATE_DIR = ROOT / "code/maintenance/.runtime"
STATE = STATE_DIR / "active.json"
METHODS = {
    "r6": "run_project_ub4_r6.py", "r5": "run_project_ub4_r5.py",
    "p1": "run_project_ub4_p1.py",
    "p1l": "run_project_ub4_p1l.py",
    "p1v3": "run_project_ub4_p1v3.py",
    "p1v5": "run_project_ub4_p1v5.py",
    "p1v6": "run_project_ub4_p1v6.py",
    "p1sp3": "run_project_ub4_p1sp3.py",
    "r6lp": "run_project_ub4_r6_lockpark.py",
    "ub4.9": "run_project_final.py", "ub4.7": "main_ub4_7.py",
    "ub4.1": "main_v3.py",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inside(name):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError(f"Path outside the project: {name}")
    return path


def read_manifest():
    data = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    originals, targets = set(), set()
    for item in data["entries"]:
        if Path(item["original"]).name != item["original"]:
            raise ValueError("Compatibility paths must be root filenames")
        if item["original"] in originals or item["organized"] in targets:
            raise ValueError("Duplicate layout mapping")
        originals.add(item["original"]); targets.add(item["organized"])
        inside(item["original"]); inside(item["organized"])
    return data


def hidden(path, enabled=True):
    if os.name == "nt":
        api = ctypes.windll.kernel32
        attrs = api.GetFileAttributesW(str(path))
        if attrs == -1:
            raise OSError(f"Cannot read file attributes: {path}")
        attrs = attrs | 2 if enabled else attrs & ~2
        if not api.SetFileAttributesW(str(path), attrs):
            raise OSError(f"Cannot set file attributes: {path}")


def alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        api = ctypes.windll.kernel32
        api.OpenProcess.restype = ctypes.c_void_p
        handle = api.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            status = ctypes.c_ulong()
            api.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            return bool(api.GetExitCodeProcess(handle, ctypes.byref(status))) and status.value == 259
        finally:
            api.CloseHandle.argtypes = [ctypes.c_void_p]
            api.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False


@contextmanager
def exclusive():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = STATE_DIR / "workspace.lock"
    with path.open("a+b") as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b"0"); lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("已有项目命令正在运行，请等待它结束后再启动。") from exc
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def save_state(state):
    temp = STATE.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows indexers can hold a just-written journal without delete sharing.
    for attempt in range(12):
        try:
            os.replace(temp, STATE)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(.05 * (attempt + 1), .4))


def cleanup(state):
    conflicts = []
    for item in reversed(state["files"]):
        path = inside(item["original"])
        if path.exists():
            if digest(path) != item["runtime_sha256"]:
                conflicts.append(item["original"])
                continue
            path.unlink()
        if item.get("backup"):
            backup = inside(item["backup"])
            if backup.exists():
                shutil.copy2(backup, path)
                hidden(path, item.get("was_hidden", False))
                backup.unlink()
    if conflicts:
        raise RuntimeError("运行期间以下兼容文件被修改，已保留原位防止丢失：" + ", ".join(conflicts))
    STATE.unlink(missing_ok=True)


@contextmanager
def compatibility():
    with exclusive():
        if STATE.exists():
            previous = json.loads(STATE.read_text(encoding="utf-8"))
            if alive(previous.get("worker_pid")):
                raise RuntimeError("上次启动的子进程仍在运行，暂不清理它依赖的文件。")
            cleanup(previous)
        plan = read_manifest()
        state = {"owner_pid": os.getpid(), "worker_pid": None, "files": [],
                 "started_at": datetime.now().astimezone().isoformat()}
        save_state(state)
        try:
            for entry in plan["entries"]:
                source, target = inside(entry["organized"]), inside(entry["original"])
                if not source.is_file():
                    raise FileNotFoundError(source)
                row = {"original": entry["original"], "runtime_sha256": digest(source)}
                if target.exists():
                    if entry["original"] not in plan["runtime_overlay_allowlist"]:
                        raise RuntimeError(f"原路径存在未登记文件，拒绝覆盖：{target}")
                    backup = STATE_DIR / (entry["original"] + ".restore")
                    if backup.exists():
                        raise RuntimeError(f"Previous backup requires review: {backup}")
                    shutil.copy2(target, backup)
                    row["backup"] = backup.relative_to(ROOT).as_posix()
                    row["was_hidden"] = bool(getattr(target.stat(), "st_file_attributes", 0) & 2)
                state["files"].append(row)
                save_state(state)  # recovery record is durable before materialization
                shutil.copy2(source, target)
                hidden(target)
            yield state
        finally:
            # subprocess commands always join their worker before returning.
            cleanup(state)


def interpreter():
    # Respect the interpreter deliberately selected by the caller, especially
    # an independently created reproduction environment.
    return Path(sys.executable)


def execute(entry, arguments, state, python=None, show_status=False, status_interval=20.):
    path = inside(entry)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None); env.pop("PYTHONHOME", None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    if path.suffix == ".py":
        command = [str(python or interpreter()), str(path), *arguments]
    elif path.suffix == ".ps1":
        shell = shutil.which("pwsh") or shutil.which("powershell")
        if not shell:
            raise RuntimeError("找不到 PowerShell")
        command = [shell, "-NoProfile", "-File", str(path), *arguments]
    elif path.suffix == ".js":
        node = shutil.which("node")
        if not node:
            raise RuntimeError("找不到 Node.js")
        command = [node, str(path), *arguments]
    else:
        raise ValueError("Unsupported script type")
    log = reader = None
    if show_status:
        log_dir = ROOT / "results/manual/logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".console.log")
        log = log_path.open("x", encoding="utf-8")
        state["console_log"] = str(log_path.relative_to(ROOT))
        print("[运行状态] 完整任务规划期间小车会保持静止；每20秒显示一次运行状态。", flush=True)
        print(f"[运行日志] {log_path.relative_to(ROOT)}", flush=True)
    worker = subprocess.Popen(command, cwd=ROOT, env=env,
                              stdout=subprocess.PIPE if show_status else None,
                              stderr=subprocess.STDOUT if show_status else None,
                              text=show_status, encoding="utf-8" if show_status else None,
                              errors="replace" if show_status else None)
    state["worker_pid"] = worker.pid; save_state(state)
    started = last_output = time.monotonic()
    def relay():
        nonlocal last_output
        for line in worker.stdout:
            last_output = time.monotonic()
            print(line, end="", flush=True)
            log.write(line); log.flush()
    if show_status:
        reader = threading.Thread(target=relay, daemon=True)
        reader.start()
    try:
        if not show_status:
            code = worker.wait()
        else:
            while True:
                try:
                    code = worker.wait(timeout=status_interval)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() - last_output >= status_interval:
                        message = (f"[运行状态] 程序仍在运行，已运行 {time.monotonic()-started:.0f} 秒；"
                                   "等待下一条任务进度。完整任务规划时小车会静止。")
                        print(message, flush=True)
                        log.write(message + "\n"); log.flush()
    except KeyboardInterrupt:
        # Only terminate the process tree created by this launcher.
        try:
            import psutil
            children = psutil.Process(worker.pid).children(recursive=True)
            for child in reversed(children):
                child.terminate()
            psutil.wait_procs(children, timeout=8)
            for child in children:
                if child.is_running():
                    child.kill()
        except (ImportError, ProcessLookupError):
            if os.name == "nt" and worker.poll() is None:
                # Windows venv python.exe is a redirector with a real Python
                # child; stop that owned tree before deleting compatibility files.
                subprocess.run(["taskkill", "/PID", str(worker.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=15, check=False)
        worker.terminate()
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            worker.kill(); worker.wait()
        code = 130
    finally:
        if reader is not None:
            reader.join(timeout=10)
            worker.stdout.close()
        if log is not None:
            log.close()
        state["worker_pid"] = None; save_state(state)
    return code


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("项目统一入口\n\n"
              "  project.py run [--method r6|r5|p1|p1l|p1v3|p1v5|p1v6|p1sp3|r6lp|ub4.7|ub4.1] [原运行参数]\n"
              "  project.py figure 01|03|all\n"
              "  project.py check\n"
              "  project.py script 文件名.py|.ps1|.js [原脚本参数]\n"
              "  project.py list\n\n"
              "代码在 code/ 编辑；论文图片在 figures/paper；检查结果在 results/maintenance。")
        return 0
    command = args.pop(0)
    mapping = {e["original"]: e for e in read_manifest()["entries"]}
    if command == "list":
        for method, entry in METHODS.items():
            print(f"{method:8s} {mapping[entry]['organized']}")
        return 0
    if command == "run":
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--method", choices=METHODS, default="r6")
        opts, rest = parser.parse_known_args(args)
        jobs = [(METHODS[opts.method], rest)]
    elif command == "figure":
        if len(args) != 1 or args[0] not in ("01", "03", "all"):
            raise ValueError("请指定 figure 01、figure 03 或 figure all")
        names = ["redraw_figure" + args[0] + ".py"] if args[0] != "all" else [
            "publication_figures.py", "redraw_figure01.py", "redraw_figure03.py",
            "research_extension_figures.py", "publication_tables.py"]
        jobs = [(name, []) for name in names]
        if args[0] == "all":
            jobs.insert(-1, ("turning_response_calibration.py", ["--figure-only"]))
    elif command == "check":
        jobs = [("code/maintenance/verify_workspace_layout.py", args)]
    elif command == "script":
        if not args:
            raise ValueError("请指定要运行的 Python 文件名")
        requested = args.pop(0).replace("\\", "/")
        entry = next((item["original"] for item in mapping.values()
                      if requested in (item["original"], item["organized"])), None)
        if entry is None or Path(entry).suffix not in (".py", ".ps1", ".js"):
            raise ValueError("脚本不在目录映射中；请查看 code/README.md")
        jobs = [(entry, args)]
    else:
        raise ValueError(f"未知命令：{command}")
    with compatibility() as state:
        for entry, arguments in jobs:
            if arguments and arguments[0] == "--":
                arguments = arguments[1:]
            print(f"[project] {mapping.get(entry, {}).get('organized', entry)}", flush=True)
            noninteractive = ("--auto" in arguments or "--instruction" in arguments or
                              any(a.startswith("--instruction=") for a in arguments))
            status = (command == "run" and noninteractive and
                      not any(a in ("--help", "-h") for a in arguments))
            result = execute(entry, arguments, state, show_status=status)
            if result:
                return result
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[project] {exc}", file=sys.stderr)
        raise SystemExit(1)
