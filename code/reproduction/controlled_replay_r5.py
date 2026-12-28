"""Additional fixed-24 replay supervision; never edits frozen robot/runner files.

Native results are retained verbatim in cases/. A separate outer/ record uses
perf_counter across wrapper launch, execution and observed exit. A warm-cache
replay is not a fresh sample, a cold-start speed comparison or external replay.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time


ROOT=Path(__file__).resolve().parent
BUDGET_S=1800.0
POLL_S=.05
ROLE="controlled_fixed24_warm_cache_replay_not_new_test_not_external_reproduction"
ES_CONTINUOUS=0x80000000
ES_SYSTEM_REQUIRED=0x00000001
GUARD_FILES=("controlled_replay_r5.py","validate_controlled_replay_r5.py")
NATIVE_SUPERVISION_CHECKS=("requested_perception_mode","requested_transport_mode","requested_seed",
    "startup_handshake_token_and_case","startup_python_launch_chain","startup_runner_and_environment",
    "final_report_matches_startup_handshake","worker_report_identity","initial_layout_input_identity",
    "report_processing_valid","actual_R5_candidate_or_R4_baseline_release",
    "R4_both_declared_recovery_components_active")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
        parse_constant=lambda value:(_ for _ in ()).throw(ValueError("Nonfinite JSON: "+value)))


def save(path,value,exclusive=True):
    payload=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x" if exclusive else "w",encoding="utf-8") as stream:
        stream.write(payload)


def optional_record(path,errors,kind):
    if not Path(path).is_file():
        return None
    try:
        value=read(path)
        if not isinstance(value,dict):
            raise TypeError("Metadata root must be an object")
        return value
    except (OSError,ValueError,TypeError) as exc:
        errors.append({"kind":kind,"path":str(path),"error_type":type(exc).__name__,"error":str(exc)})
        return None


def project_path(path):
    path=Path(path);path=(ROOT/path).resolve() if not path.is_absolute() else path.resolve()
    if path==ROOT or not path.is_relative_to(ROOT):
        raise ValueError("Outputs and protocol references must stay inside the workspace")
    return path


def relative(path):
    return project_path(path).relative_to(ROOT).as_posix()


def object_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",", ":"),
        ensure_ascii=True,allow_nan=False).encode("ascii")).hexdigest()


def source_hashes():
    return {name:sha(ROOT/name) for name in GUARD_FILES}


def artifact_graph(directory):
    files={path.relative_to(ROOT).as_posix():sha(path) for path in sorted(Path(directory).rglob("*")) if path.is_file()}
    return {"artifact_count":len(files),"artifact_graph_sha256":object_sha(files),"artifact_sha256":files}


def windows_execution_state(flags):
    import ctypes
    from ctypes import wintypes
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    function=kernel.SetThreadExecutionState
    function.argtypes=[wintypes.DWORD];function.restype=wintypes.DWORD
    return int(function(flags))


class TemporarySystemRequired:
    """The request belongs to one temporary thread and is cleared there."""
    def __init__(self,api=None):
        self.api=api or windows_execution_state
        self.stop=threading.Event();self.ready=threading.Event()
        self.record={"request_flags":ES_CONTINUOUS|ES_SYSTEM_REQUIRED,"clear_flags":ES_CONTINUOUS,
            "request_succeeded":False,"clear_succeeded":False,"same_thread_clear":False,
            "power_plan_changed":False,"display_policy_changed":False,"manual_sleep_prevented":False,
            "meaning":"OS request acknowledgement, not instrumented proof that the system never slept"}

    def _thread(self):
        self.record["request_thread_id"]=threading.get_ident()
        try:
            self.record["request_succeeded"]=bool(self.api(ES_CONTINUOUS|ES_SYSTEM_REQUIRED))
            self.ready.set()
            if self.record["request_succeeded"]:
                self.stop.wait()
        except BaseException as exc:
            self.record["request_error"]={"type":type(exc).__name__,"message":str(exc)}
        finally:
            self.ready.set()
            try:
                self.record["clear_succeeded"]=bool(self.api(ES_CONTINUOUS))
            except BaseException as exc:
                self.record["clear_error"]={"type":type(exc).__name__,"message":str(exc)}
            self.record["same_thread_clear"]=threading.get_ident()==self.record["request_thread_id"]

    def __enter__(self):
        self.thread=threading.Thread(target=self._thread,name="temporary-system-required",daemon=False)
        self.thread.start()
        if not self.ready.wait(10):
            self.stop.set();self.thread.join(10)
            raise RuntimeError("SystemRequired setup did not acknowledge; no worker may start")
        if self.record["request_succeeded"] is not True:
            self.stop.set();self.thread.join(10)
            raise RuntimeError("SystemRequired setup failed; no worker may start")
        return self

    def __exit__(self,*exc):
        self.stop.set();self.thread.join(10)
        if self.thread.is_alive():
            self.record["clear_succeeded"]=False
            self.record["clear_error"]={"type":"ThreadJoinTimeout","message":"clear not confirmed"}
        return False


def process_alive(pid):
    """Read-only Windows query. Never use os.kill(pid,0) on Windows."""
    if type(pid) is not int or pid<=0:
        return None
    if os.name!="nt":
        return None
    import ctypes
    from ctypes import wintypes
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype=wintypes.BOOL
    kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:
        return False if ctypes.get_last_error()==87 else None
    try:
        code=wintypes.DWORD()
        return (code.value==259) if kernel.GetExitCodeProcess(handle,ctypes.byref(code)) else None
    finally:
        kernel.CloseHandle(handle)


def deferred_owned_launch(factory,on_owned=None):
    """Retain the new handle before honoring SIGINT during Popen creation."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Owned launcher creation must occur on the supervising main thread")
    pending=[];previous=signal.getsignal(signal.SIGINT)
    def interrupted(signum,frame):
        pending.append(signum)
    signal.signal(signal.SIGINT,interrupted)
    try:
        process=factory()
        process._controlled_replay_pending_sigint=bool(pending)
        if on_owned is not None:
            on_owned(process)
        return process
    finally:
        signal.signal(signal.SIGINT,previous)


class OwnedLauncher:
    def __init__(self,factory):
        self.factory,self.owned=factory,[]
    def __call__(self):
        return deferred_owned_launch(self.factory,on_owned=self.owned.append)


def watch_process(launch,terminate,*,budget_s=BUDGET_S,clock=time.perf_counter,sleeper=time.sleep):
    """No Windows wait(timeout) is used as the outer elapsed-time criterion.

    Startup is included. If OS process creation itself blocks, the elapsed
    gate still fails on return; this is not a hard-real-time OS guarantee.
    """
    start=clock();process=None
    row={"budget_s":budget_s,"started_at":now(),"outer_timed_out":False,
        "launcher_pid":None,"launcher_returncode":None,"exception":None,"interrupted":False,
        "termination":None,"startup_included":True,"Windows_wait_timeout_used_as_wall_gate":False}
    try:
        process=launch();row["launcher_pid"]=process.pid
        if getattr(process,"_controlled_replay_pending_sigint",False):
            raise KeyboardInterrupt("User interrupted launcher creation; owned handle retained")
        while True:
            code=process.poll()
            elapsed=clock()-start
            if code is not None:
                row["launcher_returncode"]=code
                break
            if elapsed>=budget_s:
                row["outer_timed_out"]=True
                break
            sleeper(min(POLL_S,max(0.,budget_s-elapsed)))
    except BaseException as exc:
        row["exception"]={"type":type(exc).__name__,"message":str(exc)}
        row["interrupted"]=isinstance(exc,(KeyboardInterrupt,SystemExit))
    finally:
        if process is None and len(getattr(launch,"owned",[]))==1:
            # A second SIGINT while restoring the old handler must not lose
            # the handle already registered before that handler was restored.
            process=launch.owned[0]
            row["launcher_pid"]=process.pid
        if process is not None:
            try:
                if process.poll() is None:
                    row["termination"]=terminate(process)
                row["launcher_returncode"]=process.poll()
            except BaseException as exc:
                row["termination"]={"tree_termination_confirmed":False,"error_type":type(exc).__name__,"error":str(exc)}
        row["elapsed_s"]=clock()-start
        row["finished_at"]=now()
        row["strict_wall_passed"]=(row["exception"] is None and not row["outer_timed_out"] and
            math.isfinite(row["elapsed_s"]) and 0<=row["elapsed_s"]<=budget_s)
    return row,process


def worker_command_identity(args,kwargs,runner_path):
    """Only the frozen run_case's exact _worker launch can be tracked."""
    command=kwargs.get("args",args[0] if args else None)
    if (not isinstance(command,(list,tuple)) or len(command)<4 or kwargs.get("shell") or
            str(command[0])!=sys.executable or str(command[2])!="_worker"):
        return None
    try:
        if Path(command[1]).resolve()!=Path(runner_path).resolve():
            return None
        index=command.index("--run-token")
        token=command[index+1]
    except (ValueError,IndexError,TypeError):
        return None
    return {"run_token":token,"command_sha256":object_sha(list(command))} if isinstance(token,str) and token else None


class NativeLaunchTracker:
    """Transparent factory: arguments/environment/stdout/cwd are never changed."""
    def __init__(self,original,runner_path):
        self.original,self.runner_path=original,runner_path
        self.owned=[]
        self.launch_attempt_count=0

    def __call__(self,*args,**kwargs):
        identity=worker_command_identity(args,kwargs,self.runner_path)
        if identity is None:
            return self.original(*args,**kwargs)
        self.launch_attempt_count+=1
        process=deferred_owned_launch(lambda:self.original(*args,**kwargs),
            on_owned=lambda child:self.owned.append((child,identity)))
        if getattr(process,"_controlled_replay_pending_sigint",False):
            raise KeyboardInterrupt("User interrupted native creation; owned handle retained for finally")
        return process


def wrapper_binding_checks(handshake,completion,request,launcher_pid,*,python_executable=None,python_prefix=None):
    handshake=handshake if isinstance(handshake,dict) else {}
    completion=completion if isinstance(completion,dict) else {}
    actual,parent=handshake.get("worker_pid"),handshake.get("worker_parent_pid")
    valid_pids=type(actual) is int and actual>0 and type(parent) is int and parent>=0
    return {"wrapper_unique_token_and_spec":handshake.get("outer_token")==request["outer_token"] and handshake.get("spec")==request["spec"],
        "wrapper_one_level_owned_launch_chain":bool(valid_pids and (actual==launcher_pid or parent==launcher_pid)),
        "wrapper_python_environment":handshake.get("python_executable")== (python_executable or sys.executable) and
            handshake.get("python_prefix")== (python_prefix or sys.prefix),
        "wrapper_guard_and_plan_identity":handshake.get("guard_sha256")==request["guard_sha256"] and
            handshake.get("plan_sha256")==request["plan_sha256"] and handshake.get("request_sha256")==object_sha(request),
        "completion_matches_same_wrapper":completion.get("outer_token")==request["outer_token"] and
            completion.get("wrapper_handshake_sha256")==object_sha(handshake) and completion.get("spec")==request["spec"]}


def native_supervision_checks(native,completion):
    native=native if isinstance(native,dict) else {}
    completion=completion if isinstance(completion,dict) else {}
    checks={name:(native.get("checks") or {}).get(name) is True for name in NATIVE_SUPERVISION_CHECKS}
    checks.update({"native_source_unchanged":native.get("source_unchanged") is True,
        "native_report_present_and_valid":native.get("report_present") is True and native.get("report_processing_valid") is True,
        "native_not_timed_out_or_cleanup_unknown":native.get("timed_out") is False and native.get("cleanup_unconfirmed") is False,
        "native_normal_or_reported_task_failure_exit":native.get("returncode") in (0,1),
        "native_R5_annotation_valid":native.get("R5_annotation_valid") is True})
    children=completion.get("owned_children") or []
    child=children[0] if len(children)==1 and isinstance(children[0],dict) else {}
    handshake=native.get("worker_handshake") or {}
    checks["native_launcher_and_token_match_owned_original_handle"]=(len(children)==1 and
        child.get("launcher_pid")==native.get("launcher_pid") and child.get("run_token")==native.get("run_token") and
        child.get("launcher_exited") is True)
    checks["native_final_handshake_matches_owned_worker"]=(bool(native.get("run_token")) and
        handshake.get("run_token")==native.get("run_token") and
        (handshake.get("worker_pid")==native.get("launcher_pid") or handshake.get("worker_parent_pid")==native.get("launcher_pid")) and
        completion.get("native_owned_handshake_bound") is True and completion.get("native_worker_alive_after_launcher_exit") is False)
    return checks


def load_runner():
    # Imports the frozen validation adapter, not any robot main or simulator.
    return importlib.import_module("validation_ub4_r5")


def require_original_complete(protocol_path,runner):
    protocol=read(protocol_path)
    if len(protocol.get("cases",[]))!=24 or len({row["label"] for row in protocol["cases"]})!=24:
        raise ValueError("This supervisor requires the complete original fixed24 protocol")
    directory=protocol_path.parent
    progress=read(directory/"progress.json");summary=read(directory/"summary.json")
    if progress.get("complete") is not True or [row.get("spec") for row in progress.get("rows",[])]!=protocol["cases"]:
        raise RuntimeError("The original 24 cases must finish, in their fixed order, before preparing replay")
    if summary.get("case_count")!=24 or len(summary.get("cases",[]))!=24:
        raise RuntimeError("Original summary must retain every case, including failures")
    identity=runner.verify(protocol_path)
    if identity.get("passed") is not True:
        raise RuntimeError("Original frozen source/protocol verification failed")
    layouts=[]
    for spec,row in zip(protocol["cases"],progress["rows"]):
        path=directory/"cases"/(spec["label"]+".result.json")
        if read(path)!=row:
            raise RuntimeError("Original result/progress mismatch")
        before=runner.engine.layout_input(spec["seed"])
        expected=(row.get("initial_layout_cache") or {}).get("sha256")
        if not expected or before.get("sha256")!=expected or before.get("present") is not True:
            raise RuntimeError("Warm initial layout cache must exist with the original recorded SHA")
        layouts.append({"label":spec["label"],"seed":spec["seed"],"expected_layout_cache_sha256":expected,"layout_before":before})
    return protocol,identity,artifact_graph(directory),layouts


def prepare(protocol_path,output_root,*,ac_confirmed=False,mock_result=None,runtime_audit=None,runner=None):
    if ac_confirmed is not True:
        raise ValueError("Explicit user-attested AC condition is required; it is not a sensor measurement")
    protocol_path=project_path(protocol_path);out=project_path(output_root)
    if out.exists() or out==protocol_path.parent or out.is_relative_to(protocol_path.parent):
        raise FileExistsError("Use a wholly new replay directory outside the original formal artifacts")
    runner=runner or load_runner()
    protocol,identity,graph,layouts=require_original_complete(protocol_path,runner)
    hashes=source_hashes()
    mock_result=project_path(mock_result) if mock_result else None
    if mock_result is None or not mock_result.is_file():
        raise ValueError("A completed matching pure-mock guard validation result is required")
    mock=read(mock_result)
    if mock.get("passed") is not True or mock.get("guard_source_sha256")!=hashes:
        raise RuntimeError("Mock tests must pass on these exact new supervisor/test sources")
    audit=project_path(runtime_audit) if runtime_audit else None
    if audit is not None and not audit.is_file():
        raise FileNotFoundError(audit)
    value={"schema_version":1,"role":ROLE,"prepared_at":now(),"executed":False,
        "reference_protocol":relative(protocol_path),"reference_protocol_sha256":sha(protocol_path),
        "reference_original_formal_artifact_graph_sha256":graph["artifact_graph_sha256"],
        "reference_original_formal_artifact_count":graph["artifact_count"],"reference_original_artifact_sha256":graph["artifact_sha256"],
        "original_native_summary_passed":read(protocol_path.parent/"summary.json").get("passed"),
        "cases":deepcopy(protocol["cases"]),"expected_case_count":24,"original_source_sha256":deepcopy(protocol["source_sha256"]),
        "guard_source_sha256":hashes,"guard_mock_result":relative(mock_result),"guard_mock_result_sha256":sha(mock_result),
        "runtime_audit":relative(audit) if audit else None,"runtime_audit_sha256":sha(audit) if audit else None,
        "wall_budget_s_per_case":BUDGET_S,"native_timeout_s_per_case":protocol["timeout_s_per_case"],"poll_interval_s":POLL_S,
        "power_condition":{"user_attested":True,"recorded_at":now(),
            "power_condition_source":"user confirmation in this conversation; not instrumented",
            "temporary_OS_request_flags":ES_CONTINUOUS|ES_SYSTEM_REQUIRED,"finally_clear_flags":ES_CONTINUOUS,
            "power_plan_or_display_settings_changed":False,"manual_sleep_prevented":False},
        "cache_condition":"same initial layout SHA, warm-cache replay; no cache deleted or rewritten",
        "initial_layout_inputs":layouts,
        "native_results_directory":"cases","outer_results_directory":"outer",
        "qualification_definition":{
            "all24_total_pass":"all native tasks pass AND all outer wall/identity/cleanup/power/source checks pass; retained as a stricter observation",
            "candidate_controlled_qualification_pass":"all fixed24 recorded with valid supervision and strict outer wall, original frozen R5 aggregate accepted, temporary power request+clear acknowledged, sources unchanged",
            "baseline_task_failure_is_not_supervision_failure":True,
            "baseline_missing_identity_report_cleanup_or_wall_is_not_waived":True,
            "native_task_completion_and_physical_outcome_are_not_removed_from_the_original_R5_aggregate":True},
        "interpretation_limits":["Fixed repeated24, not24 new independent samples or fresh holdout",
            "Original native and wall-failing evidence remains unchanged; this does not retroactively pass it",
            "Warm replay versus original generation/restore is not a cold-start or process-wall speed comparison",
            "Wrapper startup/import/cleanup/observed exit is included without subtracting overhead",
            "Temporary OS keep-awake acknowledgement is not resistance to explicit user sleep",
            "A blocked OS process-creation call is not a hard-real-time guarantee; excess elapsed still fails and cleanup uncertainty stops the batch"]}
    if value["native_timeout_s_per_case"]!=BUDGET_S:
        raise ValueError("Original native budget must remain exactly1800 seconds")
    if hashes!=source_hashes():
        raise RuntimeError("Supervisor source changed during preparation")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"replay_plan.json",value)
    return value


def verify_plan(plan_path,runner):
    plan=read(plan_path);protocol_path=project_path(plan["reference_protocol"])
    protocol=read(protocol_path)
    layouts=plan.get("initial_layout_inputs")
    original_layouts=[]
    for spec in protocol.get("cases",[]):
        old=read(protocol_path.parent/"cases"/(spec["label"]+".result.json"))
        original_layouts.append({"label":spec["label"],"seed":spec["seed"],
            "sha256":(old.get("initial_layout_cache") or {}).get("sha256")})
    checks={"fixed_role_and_budget":plan.get("role")==ROLE and plan.get("expected_case_count")==24 and
            plan.get("wall_budget_s_per_case")==BUDGET_S and plan.get("native_timeout_s_per_case")==BUDGET_S,
        "guard_sources":plan.get("guard_source_sha256")==source_hashes(),
        "original_protocol":sha(protocol_path)==plan.get("reference_protocol_sha256"),
        "original_fixed_spec_and_order":len(plan.get("cases",[]))==24 and protocol.get("cases")==plan.get("cases"),
        "original_source_manifest_unchanged":plan.get("original_source_sha256")==protocol.get("source_sha256"),
        "all24_layout_identities_in_spec_order":isinstance(layouts,list) and len(layouts)==24 and all(
            isinstance(layout,dict) and layout.get("label")==spec.get("label") and layout.get("seed")==spec.get("seed") and
            isinstance(layout.get("expected_layout_cache_sha256"),str) and bool(layout["expected_layout_cache_sha256"])
            for layout,spec in zip(layouts or [],plan.get("cases",[]))),
        "layout_SHA_reconnected_to_each_original_result":isinstance(layouts,list) and len(layouts)==len(original_layouts)==24 and all(
            layout.get("expected_layout_cache_sha256")==old["sha256"] and bool(old["sha256"])
            for layout,old in zip(layouts or [],original_layouts)),
        "power_condition_is_user_attested_not_sensor_claim":plan.get("power_condition",{}).get("user_attested") is True and
            plan.get("power_condition",{}).get("power_condition_source")=="user confirmation in this conversation; not instrumented",
        "original_frozen_source_identity":runner.verify(protocol_path).get("passed") is True,
        "original_formal_evidence_unchanged":artifact_graph(protocol_path.parent).get("artifact_graph_sha256")==plan.get("reference_original_formal_artifact_graph_sha256"),
        "mock_result_identity":sha(project_path(plan["guard_mock_result"]))==plan.get("guard_mock_result_sha256")}
    if plan.get("runtime_audit"):
        checks["runtime_audit_identity"]=sha(project_path(plan["runtime_audit"]))==plan.get("runtime_audit_sha256")
    return {"passed":all(checks.values()),"checks":checks}


def wrapper_case(request_path):
    request=read(request_path);out=project_path(request["output_root"])
    spec=request["spec"];label=spec["label"];outer=out/"outer"
    handshake={"schema_version":1,"outer_token":request["outer_token"],"spec":spec,
        "worker_pid":os.getpid(),"worker_parent_pid":os.getppid(),"python_executable":sys.executable,
        "python_prefix":sys.prefix,"guard_sha256":source_hashes(),"plan_sha256":request["plan_sha256"],
        "request_sha256":object_sha(request),"started_at":now()}
    save(outer/(label+".wrapper.handshake.json"),handshake)
    completion={"outer_token":request["outer_token"],"spec":spec,"wrapper_handshake_sha256":object_sha(handshake),
        "native_result_relative_path":"cases/"+label+".result.json","owned_children":[],"exception":None,
        "cleanup_confirmed":False,"native_result_sha256":None}
    runner=None;native=None;real_popen=subprocess.Popen
    tracker=NativeLaunchTracker(real_popen,ROOT/"validation_ub4_r5.py")
    tracked=tracker.owned
    try:
        plan_path=project_path(request["plan_path"])
        if sha(plan_path)!=request["plan_sha256"] or source_hashes()!=request["guard_sha256"]:
            raise RuntimeError("Wrapper plan or supervisor identity changed")
        plan=read(plan_path)
        if (request["spec"] not in plan["cases"] or plan_path.parent!=out or
                request["reference_protocol_sha256"]!=plan["reference_protocol_sha256"] or
                request["guard_sha256"]!=plan["guard_source_sha256"]):
            raise RuntimeError("Wrapper request must match one original fixed spec and this plan's new directory")
        runner=load_runner()
        checked=verify_plan(plan_path,runner)
        if not checked["passed"]:
            raise RuntimeError("Wrapper source/protocol preflight failed")
        subprocess.Popen=tracker
        native=runner.run_case(spec,out/"cases",role=ROLE,
            protocol_digest=request["reference_protocol_sha256"],timeout_s=BUDGET_S)
        completion["native_result_sha256"]=sha(out/"cases"/(label+".result.json"))
    except BaseException as exc:
        completion["exception"]={"type":type(exc).__name__,"message":str(exc)}
    finally:
        # Restore before taskkill/subprocess.run so those cleanup commands can
        # never be mistaken for new native workers.
        subprocess.Popen=real_popen
        confirmed=True
        for process,identity in tracked:
            row={"launcher_pid":process.pid,**identity,"termination":None}
            try:
                if process.poll() is None:
                    row["termination"]=runner.engine.terminate_owned_worker(process)
                    confirmed &= row["termination"].get("tree_termination_confirmed") is True
                row["launcher_exited"]=process.poll() is not None
                confirmed &= row["launcher_exited"]
            except BaseException as exc:
                row["cleanup_error"]={"type":type(exc).__name__,"message":str(exc)};confirmed=False
            completion["owned_children"].append(row)
        native_handshake_path=out/"cases"/(label+".handshake.json")
        handshake_errors=[]
        native_handshake=optional_record(native_handshake_path,handshake_errors,"native_handshake")
        completion["native_handshake_errors"]=handshake_errors
        if tracked:
            child=completion["owned_children"][0]
            bound=isinstance(native_handshake,dict) and len(tracked)==1 and native_handshake.get("run_token")==child["run_token"] and (
                native_handshake.get("worker_pid")==child["launcher_pid"] or native_handshake.get("worker_parent_pid")==child["launcher_pid"])
            alive=process_alive(native_handshake.get("worker_pid")) if bound else None
            completion["native_owned_handshake_bound"]=bound
            completion["native_worker_alive_after_launcher_exit"]=alive
            # A successful owned-tree kill is sufficient when the early
            # interpreter never emitted its handshake. Otherwise require the
            # exact bound worker to be observed exited; unknown fails closed.
            killed=all((row.get("termination") or {}).get("tree_termination_confirmed") is True for row in completion["owned_children"])
            confirmed &= bool((bound and alive is False) or killed)
        else:
            # An attempted Popen may have created an OS process before an
            # exception returned no handle. That state is unknown, not clean.
            confirmed &= tracker.launch_attempt_count==0 and completion["exception"] is not None
        completion["native_launch_attempt_count"]=tracker.launch_attempt_count
        if native is not None:
            confirmed &= native.get("cleanup_unconfirmed") is False
        completion["cleanup_confirmed"]=bool(confirmed)
        completion["finished_at"]=now()
        save(outer/(label+".wrapper.complete.json"),completion)
    return completion


def run_outer_case(spec,out,plan_path,plan,runner,*,watch=watch_process,alive=process_alive):
    label=spec["label"];outer=out/"outer";outer.mkdir(exist_ok=True)
    outer_path=outer/(label+".outer.result.json")
    request_path=outer/(label+".request.json")
    if any(path.exists() for path in (outer_path,request_path,out/"cases"/(label+".result.json"))):
        raise FileExistsError("Never overwrite or silently resume an opened case")
    request={"schema_version":1,"outer_token":secrets.token_hex(24),"spec":deepcopy(spec),
        "output_root":relative(out),"plan_path":relative(plan_path),"plan_sha256":sha(plan_path),
        "guard_sha256":plan["guard_source_sha256"],"reference_protocol_sha256":plan["reference_protocol_sha256"]}
    save(request_path,request)
    env=dict(os.environ);env.pop("PYTHONHOME",None);env.pop("PYTHONPATH",None)
    env.update(PYTHONIOENCODING="utf-8",PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1")
    command=[sys.executable,str(Path(__file__).resolve()),"_case","--request",str(request_path)]
    with (outer/(label+".wrapper.log")).open("x",encoding="utf-8") as stream:
        launcher=OwnedLauncher(lambda:subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT))
        monitor,process=watch(launcher,
                              runner.engine.terminate_owned_worker)
    handshake_path=outer/(label+".wrapper.handshake.json");completion_path=outer/(label+".wrapper.complete.json")
    metadata_errors=[]
    handshake=optional_record(handshake_path,metadata_errors,"wrapper_handshake")
    completion=optional_record(completion_path,metadata_errors,"wrapper_completion")
    binding=wrapper_binding_checks(handshake,completion,request,monitor["launcher_pid"])
    normal_cleanup=bool(completion and completion.get("cleanup_confirmed") is True and
        all(binding.values()) and alive(handshake.get("worker_pid")) is False)
    killed=(monitor.get("termination") or {}).get("tree_termination_confirmed") is True
    # No handle after a creation exception is unknown, not proof of no child.
    cleanup_confirmed=bool(killed or normal_cleanup)
    native_path=out/"cases"/(label+".result.json")
    native=optional_record(native_path,metadata_errors,"native_result")
    native_checks=native_supervision_checks(native,completion)
    native_identity=bool(native and native.get("spec")==spec and native.get("protocol_sha256")==plan["reference_protocol_sha256"] and
        completion and completion.get("native_result_sha256")==sha(native_path))
    source_ok=source_hashes()==plan["guard_source_sha256"] and runner.verify(project_path(plan["reference_protocol"])).get("passed") is True
    row={"schema_version":1,"spec":deepcopy(spec),"role":ROLE,"reference_protocol_sha256":plan["reference_protocol_sha256"],
        "outer_supervision":monitor,"wrapper_binding_checks":binding,"cleanup_confirmed":cleanup_confirmed,
        "cleanup_unconfirmed":not cleanup_confirmed,"native_result_present":native is not None,
        "native_result_relative_path":"cases/"+label+".result.json","native_result_sha256":sha(native_path) if native else None,
        "native_result_identity":native_identity,"native_supervision_checks":native_checks,"native_passed":native.get("passed") if native else None,
        "native_wall_s":native.get("wall_s") if native else None,
        "task_planning_wall_time_s":(native.get("summary") or {}).get("task_planning_wall_time_s") if native else None,
        "strict_wall_passed":monitor["strict_wall_passed"],"source_and_guard_unchanged":source_ok,
        "layout_before":(optional_record(out/"cases"/(label+".started.json"),metadata_errors,"native_started") or {}).get("layout_cache_before"),
        "wrapper_handshake_sha256":sha(handshake_path) if handshake_path.is_file() else None,
        "wrapper_completion_sha256":sha(completion_path) if completion_path.is_file() else None,
        "wrapper_exception":completion.get("exception") if completion else None,
        "metadata_errors":metadata_errors,
        "interpretation":"Native result unchanged; outer elapsed includes startup/observed exit, no overhead deducted"}
    row["supervision_passed"]=bool(native_identity and all(native_checks.values()) and not metadata_errors and
        monitor["launcher_returncode"]==0 and all(binding.values()) and cleanup_confirmed and source_ok)
    row["passed"]=bool(row["native_passed"] is True and row["strict_wall_passed"] and row["supervision_passed"])
    save(outer_path,row)
    return row,native


def run(plan_path,runner=None):
    if os.name!="nt":
        raise RuntimeError("This controlled SystemRequired replay is Windows-only; use mocks elsewhere")
    plan_path=project_path(plan_path);out=plan_path.parent;plan=read(plan_path)
    runner=runner or load_runner()
    if (out/"progress.json").exists() or (out/"summary.json").exists():
        raise FileExistsError("No automatic resume: inspect preserved rows/owned cleanup before a new full replay")
    identity=verify_plan(plan_path,runner)
    if not identity["passed"]:
        raise RuntimeError(identity)
    progress={"schema_version":1,"role":ROLE,"reference_protocol_sha256":plan["reference_protocol_sha256"],
        "replay_plan_sha256":sha(plan_path),"expected_case_count":24,"rows":[],"complete":False,"started_at":now()}
    save(out/"progress.json",progress)
    keep=TemporarySystemRequired();native_rows=[]
    try:
        with keep:
            for spec,layout in zip(plan["cases"],plan["initial_layout_inputs"]):
                if not verify_plan(plan_path,runner)["passed"]:
                    raise RuntimeError("Fixed source/original artifacts changed; no further launch")
                current=runner.engine.layout_input(spec["seed"])
                if current.get("sha256")!=layout["expected_layout_cache_sha256"]:
                    raise RuntimeError("Warm layout changed/missing; no regeneration or further launch")
                print(json.dumps({"starting":spec["label"],"role":ROLE}),flush=True)
                row,native=run_outer_case(spec,out,plan_path,plan,runner)
                progress["rows"].append(row)
                if native is not None:
                    native_rows.append(native)
                save(out/"progress.json",progress,exclusive=False)
                print(json.dumps({"case":spec["label"],"native_passed":row["native_passed"],
                    "strict_wall_passed":row["strict_wall_passed"],"outer_elapsed_s":row["outer_supervision"]["elapsed_s"]}),flush=True)
                if row["cleanup_unconfirmed"] or row["supervision_passed"] is not True or row["source_and_guard_unchanged"] is not True or row["outer_supervision"].get("exception") or row.get("wrapper_exception"):
                    progress["stopped_case"]=spec["label"]
                    progress["stop_reason"]="cleanup_identity_exception_or_interruption_requires_review"
                    break
    except BaseException as exc:
        progress["exception"]={"type":type(exc).__name__,"message":str(exc)}
    progress["keep_awake"]=deepcopy(keep.record)
    progress["complete"]=len(progress["rows"])==len(plan["cases"])==24
    progress["finished_at"]=now();save(out/"progress.json",progress,exclusive=False)
    native_aggregate=None
    if len(native_rows)==24 and [row.get("spec") for row in native_rows]==plan["cases"]:
        native_aggregate=runner.aggregate({**read(project_path(plan["reference_protocol"])),"role":ROLE},native_rows,
            runner.verify(project_path(plan["reference_protocol"])))
    rows=progress["rows"]
    identity=verify_plan(plan_path,runner)
    checks={"all_fixed24_completed_in_original_order":progress["complete"] and [row["spec"] for row in rows]==plan["cases"],
        "all_native_cases_passed":len(native_rows)==24 and all(row.get("passed") is True for row in native_rows),
        "all_strict_outer_wall_cases_passed":len(rows)==24 and all(row.get("strict_wall_passed") is True for row in rows),
        "all_case_identity_and_cleanup_passed":len(rows)==24 and all(row.get("supervision_passed") is True for row in rows),
        "temporary_OS_request_and_clear_acknowledged":keep.record.get("request_succeeded") is True and keep.record.get("clear_succeeded") is True and keep.record.get("same_thread_clear") is True,
        "original_frozen_aggregate_acceptance":bool(native_aggregate and native_aggregate.get("passed") is True),
        "original_evidence_and_supervisor_identity_unchanged":identity["passed"]}
    candidate_rows=[row for row in rows if row["spec"]["implementation"]=="r3"]
    candidate_checks={key:checks[key] for key in ("all_fixed24_completed_in_original_order",
        "all_strict_outer_wall_cases_passed","all_case_identity_and_cleanup_passed",
        "temporary_OS_request_and_clear_acknowledged","original_frozen_aggregate_acceptance",
        "original_evidence_and_supervisor_identity_unchanged")}
    candidate_checks["all_R5_strict_wall_cases_passed"]=(len(candidate_rows)==12 and all(row.get("strict_wall_passed") is True for row in candidate_rows))
    summary={"schema_version":1,"role":ROLE,"created_at":now(),"reference_protocol_sha256":plan["reference_protocol_sha256"],
        "reference_original_formal_artifact_graph_sha256":plan["reference_original_formal_artifact_graph_sha256"],
        "reference_original_formal_artifact_count":plan["reference_original_formal_artifact_count"],
        "replay_plan_sha256":sha(plan_path),"expected_case_count":24,"completed_case_count":len(rows),
        "native_result_count":len(native_rows),"native_passed_count":sum(row.get("passed") is True for row in native_rows),
        "strict_wall_passed_count":sum(row.get("strict_wall_passed") is True for row in rows),
        "R5_strict_wall_expected_case_count":12,"R5_strict_wall_passed_count":sum(row.get("strict_wall_passed") is True for row in candidate_rows),
        "supervision_passed_count":sum(row.get("supervision_passed") is True for row in rows),
        "strict_case_passed_count":sum(row.get("passed") is True for row in rows),"checks":checks,"passed":all(checks.values()),
        "candidate_controlled_qualification_checks":candidate_checks,"candidate_controlled_qualification_passed":all(candidate_checks.values()),
        "keep_awake":deepcopy(keep.record),"cases":rows,"frozen_native_aggregate":native_aggregate,
        "interpretation_limits":plan["interpretation_limits"],"external_independent_reproduction_completed":False}
    save(out/"summary.json",summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare");prep.add_argument("--protocol",type=Path,required=True)
    prep.add_argument("--output-root",type=Path,required=True);prep.add_argument("--mock-result",type=Path,required=True)
    prep.add_argument("--runtime-audit",type=Path);prep.add_argument("--ac-confirmed",action="store_true")
    execute=sub.add_parser("run");execute.add_argument("--plan",type=Path,required=True)
    worker=sub.add_parser("_case");worker.add_argument("--request",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="prepare":
        result=prepare(args.protocol,args.output_root,ac_confirmed=args.ac_confirmed,mock_result=args.mock_result,runtime_audit=args.runtime_audit)
        print(json.dumps({"prepared":True,"executed":False,"expected_case_count":result["expected_case_count"]}))
    elif args.command=="_case":
        result=wrapper_case(project_path(args.request))
        if result.get("exception") or result.get("cleanup_confirmed") is not True:
            raise SystemExit(2)
    else:
        result=run(args.plan)
        print(json.dumps({key:result[key] for key in ("passed","expected_case_count","completed_case_count","native_passed_count","strict_wall_passed_count")}))
        if not result["passed"]:
            raise SystemExit(1)


if __name__=="__main__":
    main()
