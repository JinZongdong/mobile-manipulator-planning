"""Pure mocks for the new outer replay guard; no physics or power API calls."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import controlled_replay_r5 as guard


class Clock:
    def __init__(self):
        self.value=0.
    def __call__(self):
        return self.value
    def sleep(self,value):
        self.value+=value


class Process:
    def __init__(self,clock,finish=0.,pid=700):
        self.clock,self.finish,self.pid=clock,finish,pid
        self.killed=False
    def poll(self):
        return -9 if self.killed else 0 if self.clock.value>=self.finish else None
    def wait(self,*args,**kwargs):
        raise AssertionError("Outer watchdog must not use Windows wait(timeout)")


def specs():
    return [{"label":f"mock_fixed_{index:02d}","implementation":"r2" if index%2 else "r3",
        "seed":1000+index//2,"mode":"truth_assisted" if index<16 else "rgb_physical",
        "single":False,"hash_seed":0,"query_delay_ms":0.} for index in range(24)]


def mocked_batch(plan_path,case_change=None,clear=True,setup=True):
    cases=specs();calls=[];saved={}
    plan={"cases":cases,"initial_layout_inputs":[{"expected_layout_cache_sha256":"layout"} for _ in cases],
        "reference_protocol":"output/mock-original/protocol.json","reference_protocol_sha256":"protocol",
        "reference_original_formal_artifact_graph_sha256":"original-graph",
        "reference_original_formal_artifact_count":125,"interpretation_limits":["pure mock fixture"]}
    class Awake:
        def __init__(self):
            self.record={"request_succeeded":setup,"clear_succeeded":clear,"same_thread_clear":True}
        def __enter__(self):
            if not setup:
                raise RuntimeError("mock setup failure")
            return self
        def __exit__(self,*args):
            return False
    def run_case(spec,*args,**kwargs):
        calls.append(deepcopy(spec))
        row={"spec":deepcopy(spec),"passed":True,"native_passed":True,"strict_wall_passed":True,
            "supervision_passed":True,
            "cleanup_unconfirmed":False,"source_and_guard_unchanged":True,
            "outer_supervision":{"elapsed_s":3.,"exception":None},"wrapper_exception":None}
        native={"spec":deepcopy(spec),"passed":True}
        if case_change:
            case_change(len(calls)-1,row,native)
        return row,native
    runner=SimpleNamespace(engine=SimpleNamespace(layout_input=lambda seed:{"sha256":"layout"}),
        aggregate=lambda *args:{"passed":True},verify=lambda *args:{"passed":True})
    def read(path):
        return deepcopy(plan if Path(path)==plan_path else {"cases":cases})
    def save(path,value,exclusive=True):
        saved[str(path)]=deepcopy(value)
    with patch.object(guard,"read",side_effect=read),patch.object(guard,"save",side_effect=save), \
         patch.object(guard,"sha",return_value="mock-sha"),patch.object(guard,"verify_plan",return_value={"passed":True}), \
         patch.object(guard,"run_outer_case",side_effect=run_case),patch.object(guard,"TemporarySystemRequired",Awake), \
         patch("builtins.print"):
        summary=guard.run(plan_path,runner=runner)
    return summary,calls,saved


def validate():
    checks={};details={}
    modules_before=set(sys.modules)
    clock=Clock();process=Process(clock,finish=3.)
    def launch():
        clock.value+=2.
        return process
    row,_=guard.watch_process(launch,lambda proc:{"tree_termination_confirmed":True},clock=clock,sleeper=clock.sleep,budget_s=10.)
    checks["wrapper_startup_included_in_external_elapsed"]=row["elapsed_s"]>=3. and row["strict_wall_passed"]
    checks["outer_never_uses_process_wait_timeout"]=row["Windows_wait_timeout_used_as_wall_gate"] is False
    clock=Clock();process=Process(clock,finish=0.)
    def late_start():
        clock.value=10.001
        return process
    row,_=guard.watch_process(late_start,lambda proc:{},clock=clock,sleeper=clock.sleep,budget_s=10.)
    checks["native_exit_success_after_wall_budget_still_fails"]=row["launcher_returncode"]==0 and not row["strict_wall_passed"] and row["elapsed_s"]==10.001
    clock=Clock();process=Process(clock,finish=0.)
    def exact_end():
        clock.value=10.
        return process
    row,_=guard.watch_process(exact_end,lambda proc:{},clock=clock,sleeper=clock.sleep,budget_s=10.)
    checks["exact_budget_completed_exit_is_not_arbitrarily_rejected"]=row["strict_wall_passed"]
    clock=Clock();process=Process(clock,finish=9999.);terminated=[]
    def kill(proc):
        terminated.append(proc.pid);proc.killed=True
        return {"tree_termination_confirmed":True}
    def sleep_jump(value):
        clock.value+=3600.
    row,_=guard.watch_process(lambda:process,kill,clock=clock,sleeper=sleep_jump,budget_s=1800.)
    checks["large_wall_jump_detected_without_windows_wait_semantics"]=row["outer_timed_out"] and not row["strict_wall_passed"] and terminated==[700]
    clock=Clock();process=Process(clock,finish=9999.);terminated=[]
    def interrupt(value):
        clock.value+=1.
        raise KeyboardInterrupt("mock user interrupt")
    row,_=guard.watch_process(lambda:process,kill,clock=clock,sleeper=interrupt,budget_s=10.)
    checks["SIGINT_during_wait_cleans_owned_handle_and_marks_interrupt"]=row["interrupted"] and terminated==[700] and row["termination"]["tree_termination_confirmed"]
    clock=Clock();process=Process(clock,finish=9999.);process._controlled_replay_pending_sigint=True;terminated=[]
    row,_=guard.watch_process(lambda:process,kill,clock=clock,sleeper=clock.sleep,budget_s=10.)
    checks["pending_creation_SIGINT_is_honored_after_handle_is_retained"]=row["interrupted"] and terminated==[700]
    clock=Clock();process=Process(clock,finish=9999.)
    def bad_kill(proc):
        raise OSError("mock cleanup denied")
    row,_=guard.watch_process(lambda:process,bad_kill,clock=clock,sleeper=lambda value:setattr(clock,"value",11.),budget_s=10.)
    checks["cleanup_exception_is_recorded_as_unconfirmed"]=row["termination"]["tree_termination_confirmed"] is False
    details["failed_cleanup_example"]=row

    flags=[]
    context=guard.TemporarySystemRequired(api=lambda value:flags.append(value) or 1)
    with context:
        pass
    checks["temporary_system_request_and_same_thread_finally_clear"]=flags==[0x80000001,0x80000000] and context.record["request_succeeded"] and context.record["clear_succeeded"] and context.record["same_thread_clear"]
    checks["no_display_awaymode_or_power_plan_changes"]=context.record["power_plan_changed"] is context.record["display_policy_changed"] is context.record["manual_sleep_prevented"] is False
    flags=[];context=guard.TemporarySystemRequired(api=lambda value:flags.append(value) or 1)
    try:
        with context:
            raise KeyboardInterrupt("mock body")
    except KeyboardInterrupt:
        pass
    checks["awake_clear_runs_on_body_SIGINT"]=flags==[0x80000001,0x80000000] and context.record["clear_succeeded"]
    flags=[]
    def setup_failure(value):
        flags.append(value)
        return 0 if len(flags)==1 else 1
    context=guard.TemporarySystemRequired(api=setup_failure);entered=False
    try:
        with context:
            entered=True
    except RuntimeError:
        pass
    checks["awake_setup_failure_refuses_body_and_still_clears"]=not entered and not context.record["request_succeeded"] and context.record["clear_succeeded"]
    flags=[]
    def clear_failure(value):
        flags.append(value)
        return 1 if len(flags)==1 else 0
    context=guard.TemporarySystemRequired(api=clear_failure)
    with context:
        pass
    checks["awake_clear_failure_not_reported_success"]=not context.record["clear_succeeded"]

    command=[sys.executable,str(guard.ROOT/"validation_ub4_r5.py"),"_worker","--run-token","native-token"]
    checks["tracker_recognizes_only_exact_frozen_worker_command"]=guard.worker_command_identity((command,),{},guard.ROOT/"validation_ub4_r5.py")["run_token"]=="native-token"
    checks["taskkill_and_other_worker_paths_are_not_tracked"]=guard.worker_command_identity((["taskkill.exe","/PID","700"],),{},guard.ROOT/"validation_ub4_r5.py") is None and guard.worker_command_identity(([sys.executable,"other.py","_worker","--run-token","x"],),{},guard.ROOT/"validation_ub4_r5.py") is None
    checks["shell_or_missing_token_is_never_a_trusted_worker"]=guard.worker_command_identity((command,),{"shell":True},guard.ROOT/"validation_ub4_r5.py") is None and guard.worker_command_identity((command[:3],),{},guard.ROOT/"validation_ub4_r5.py") is None
    captured=[];clock=Clock();env={"mock":"same-object"};stream=object();cwd=guard.ROOT
    def original(*args,**kwargs):
        captured.append((args,kwargs));return Process(clock,finish=99.)
    tracker=guard.NativeLaunchTracker(original,guard.ROOT/"validation_ub4_r5.py")
    process=tracker(command,env=env,stdout=stream,cwd=cwd)
    checks["native_launch_arguments_environment_stdout_cwd_unchanged"]=captured[0][0][0] is command and captured[0][1]["env"] is env and captured[0][1]["stdout"] is stream and captured[0][1]["cwd"] is cwd and tracker.owned[0][0] is process
    previous=signal.getsignal(signal.SIGINT)
    def launch_sigint(*args,**kwargs):
        signal.getsignal(signal.SIGINT)(signal.SIGINT,None)
        return Process(clock,finish=99.)
    tracker=guard.NativeLaunchTracker(launch_sigint,guard.ROOT/"validation_ub4_r5.py")
    caught=False
    try:
        tracker(command,env=env)
    except KeyboardInterrupt:
        caught=True
    checks["SIGINT_creation_tracker_owns_handle_before_rethrow"]=caught and len(tracker.owned)==1 and signal.getsignal(signal.SIGINT) is previous
    real_signal=signal.signal;signal_calls=[];clock=Clock();process=Process(clock,finish=99.);terminated=[]
    def signal_restore_interrupt(signum,handler):
        result=real_signal(signum,handler);signal_calls.append(handler)
        if len(signal_calls)==2:
            raise KeyboardInterrupt("mock second SIGINT at handler restoration")
        return result
    launcher=guard.OwnedLauncher(lambda:process)
    with patch.object(guard.signal,"signal",side_effect=signal_restore_interrupt):
        row,retained=guard.watch_process(launcher,kill,clock=clock,sleeper=clock.sleep,budget_s=10.)
    checks["second_SIGINT_restoring_handler_cannot_lose_outer_owned_handle"]=(retained is process and
        row["interrupted"] and terminated==[700] and len(launcher.owned)==1 and signal.getsignal(signal.SIGINT) is previous)
    signal_calls=[];tracker=guard.NativeLaunchTracker(original,guard.ROOT/"validation_ub4_r5.py");caught=False
    with patch.object(guard.signal,"signal",side_effect=signal_restore_interrupt):
        try:
            tracker(command,env=env)
        except KeyboardInterrupt:
            caught=True
    checks["second_SIGINT_cannot_lose_native_tracker_owned_handle"]=caught and len(tracker.owned)==1 and signal.getsignal(signal.SIGINT) is previous

    request={"outer_token":"outer-token","spec":specs()[0],"guard_sha256":{"a":"sha"},"plan_sha256":"plan"}
    handshake={"outer_token":"outer-token","spec":specs()[0],"worker_pid":701,"worker_parent_pid":700,
        "python_executable":sys.executable,"python_prefix":sys.prefix,"guard_sha256":{"a":"sha"},
        "plan_sha256":"plan","request_sha256":guard.object_sha(request)}
    completion={"outer_token":"outer-token","spec":specs()[0],"wrapper_handshake_sha256":guard.object_sha(handshake)}
    checks["windows_one_level_redirector_chain_is_supported"]=all(guard.wrapper_binding_checks(handshake,completion,request,700).values())
    for name,field,value in (("wrong_token","outer_token","other"),("wrong_parent","worker_parent_pid",999),
            ("wrong_python","python_executable","other.exe"),("wrong_plan","plan_sha256","other")):
        bad=deepcopy(handshake);bad[field]=value
        checks["wrapper_binding_rejects_"+name]=not all(guard.wrapper_binding_checks(bad,completion,request,700).values())
    bad=deepcopy(completion);bad["outer_token"]="other"
    checks["completion_from_other_invocation_rejected"]=not all(guard.wrapper_binding_checks(handshake,bad,request,700).values())

    native={"checks":{name:True for name in guard.NATIVE_SUPERVISION_CHECKS},"source_unchanged":True,
        "report_present":True,"report_processing_valid":True,"timed_out":False,"cleanup_unconfirmed":False,
        "returncode":1,"R5_annotation_valid":True,"launcher_pid":800,"run_token":"native-token",
        "worker_handshake":{"run_token":"native-token","worker_pid":801,"worker_parent_pid":800},
        "passed":False,"task_complete":False}
    complete={"owned_children":[{"launcher_pid":800,"run_token":"native-token","launcher_exited":True}],
        "native_owned_handshake_bound":True,"native_worker_alive_after_launcher_exit":False}
    checks["baseline_reported_task_failure_is_not_misclassified_as_supervision_failure"]=all(guard.native_supervision_checks(native,complete).values())
    for name in guard.NATIVE_SUPERVISION_CHECKS:
        bad=deepcopy(native);bad["checks"][name]=False
        checks["native_supervision_rejects_"+name]=not all(guard.native_supervision_checks(bad,complete).values())
    bad=deepcopy(complete);bad["owned_children"][0]["run_token"]="other"
    checks["native_owned_token_cannot_be_replaced_by_spec_only_match"]=not all(guard.native_supervision_checks(native,bad).values())

    root=guard.ROOT/"output/research/ub4_r5/development"
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="controlled_guard_mock_",dir=root) as temporary:
        plan_path=Path(temporary)/"replay_plan.json"
        result,calls,saved=mocked_batch(plan_path)
        checks["all24_original_specs_labels_and_order_run_without_resampling"]=calls==specs() and result["completed_case_count"]==result["expected_case_count"]==24
        checks["native_and_outer_pass_denominators_separately_recorded"]=result["native_passed_count"]==result["strict_wall_passed_count"]==24 and result["passed"]
        def late(index,row,native):
            if index==3:
                row["strict_wall_passed"]=row["passed"]=False
        result,calls,_=mocked_batch(plan_path,late)
        checks["native_pass_but_outer_wall_fail_retained_and_full24_continues"]=len(calls)==24 and result["native_passed_count"]==24 and result["strict_wall_passed_count"]==23 and not result["passed"]
        def native_fail(index,row,native):
            if index==3:
                row["native_passed"]=row["passed"]=native["passed"]=False
        result,calls,_=mocked_batch(plan_path,native_fail)
        checks["native_failure_is_not_replaced_or_dropped"]=len(calls)==24 and result["native_passed_count"]==23 and result["strict_wall_passed_count"]==24 and not result["passed"]
        checks["baseline_task_failure_does_not_defeat_original_candidate_qualification"]=result["candidate_controlled_qualification_passed"] and not result["passed"]
        def unknown_cleanup(index,row,native):
            if index==2:
                row["cleanup_unconfirmed"]=True;row["passed"]=False
        result,calls,_=mocked_batch(plan_path,unknown_cleanup)
        checks["cleanup_unknown_prevents_every_later_launch"]=len(calls)==3 and result["completed_case_count"]==3 and result["expected_case_count"]==24 and not result["passed"]
        def changed(index,row,native):
            if index==2:
                row["source_and_guard_unchanged"]=False;row["passed"]=False
        result,calls,_=mocked_batch(plan_path,changed)
        checks["source_change_stops_following_launches"]=len(calls)==3 and not result["passed"]
        def interrupted(index,row,native):
            if index==2:
                row["outer_supervision"]["exception"]={"type":"KeyboardInterrupt"};row["passed"]=False
        result,calls,_=mocked_batch(plan_path,interrupted)
        checks["batch_SIGINT_cleanup_does_not_continue_next_spec"]=len(calls)==3 and not result["passed"]
        result,calls,_=mocked_batch(plan_path,clear=False)
        checks["all_native_passed_but_awake_clear_failed_does_not_qualify"]=len(calls)==24 and not result["passed"]
        result,calls,_=mocked_batch(plan_path,setup=False)
        checks["awake_setup_failure_starts_zero_physics_workers"]=not calls and not result["passed"]
        refused=False
        try:
            guard.prepare(plan_path,Path(temporary)/"new",ac_confirmed=False)
        except ValueError:
            refused=True
        checks["missing_user_AC_attestation_refuses_prepare"]=refused
        refused=False
        try:
            guard.prepare(plan_path,Path(temporary),ac_confirmed=True)
        except FileExistsError:
            refused=True
        checks["existing_replay_output_cannot_be_overwritten"]=refused
        errors=[];invalid=Path(temporary)/"invalid-metadata.json";guard.save(invalid,"not a metadata object")
        checks["malformed_metadata_becomes_recorded_error_not_silent_success"]=guard.optional_record(invalid,errors,"mock") is None and len(errors)==1

        # Exercise the actual wrapper cleanup branch, not just a monitor stub.
        request_path=Path(temporary)/"request.json"
        request={"output_root":str(Path(temporary)),"spec":specs()[0],"outer_token":"mock-outer",
            "plan_path":str(plan_path),"plan_sha256":"plan-sha","guard_sha256":{"guard":"sha"},
            "reference_protocol_sha256":"protocol"}
        plan={"cases":specs(),"guard_source_sha256":{"guard":"sha"},"reference_protocol_sha256":"protocol"}
        created=[];killed=[]
        def fake_native_run_case(spec,*args,**kwargs):
            cmd=[sys.executable,str(guard.ROOT/"validation_ub4_r5.py"),"_worker","--run-token","mock-native"]
            guard.subprocess.Popen(cmd)
        runner=SimpleNamespace(run_case=fake_native_run_case,engine=SimpleNamespace(terminate_owned_worker=lambda p:
            (killed.append(p.pid),setattr(p,"killed",True),{"tree_termination_confirmed":True})[-1]))
        def wrapper_read(path):
            return deepcopy(request if Path(path)==request_path else plan)
        for exception in (OSError("mock creation failed without returned handle"),KeyboardInterrupt("mock creation interrupted without returned handle")):
            with patch.object(guard,"read",side_effect=wrapper_read),patch.object(guard,"save",side_effect=lambda *a,**k:None), \
                 patch.object(guard,"sha",return_value="plan-sha"),patch.object(guard,"source_hashes",return_value={"guard":"sha"}), \
                 patch.object(guard,"verify_plan",return_value={"passed":True}),patch.object(guard,"load_runner",return_value=runner), \
                 patch.object(guard.subprocess,"Popen",side_effect=exception):
                completion=guard.wrapper_case(request_path)
            checks["wrapper_"+type(exception).__name__+"_after_creation_attempt_without_handle_is_unknown"]=(completion["native_launch_attempt_count"]==1 and not completion["cleanup_confirmed"])
        with patch.object(guard,"read",side_effect=wrapper_read),patch.object(guard,"save",side_effect=lambda *a,**k:None), \
             patch.object(guard,"sha",return_value="plan-sha"),patch.object(guard,"source_hashes",return_value={"guard":"sha"}), \
             patch.object(guard,"verify_plan",return_value={"passed":False}),patch.object(guard,"load_runner",return_value=runner):
            completion=guard.wrapper_case(request_path)
        checks["wrapper_preflight_failure_before_creation_can_confirm_no_native_child"]=(completion["native_launch_attempt_count"]==0 and completion["cleanup_confirmed"])

        protocol_path=Path(temporary)/"original"/"protocol.json"
        protocol={"cases":specs(),"source_sha256":{"robot.py":"frozen"}}
        original_rows=[{"spec":spec,"initial_layout_cache":{"sha256":"layout"}} for spec in specs()]
        progress={"complete":False,"rows":original_rows}
        summary={"case_count":24,"cases":original_rows}
        def original_read(path):
            if Path(path)==protocol_path:return deepcopy(protocol)
            if Path(path).name=="progress.json":return deepcopy(progress)
            if Path(path).name=="summary.json":return deepcopy(summary)
            return deepcopy(next(row for row in original_rows if Path(path).name==row["spec"]["label"]+".result.json"))
        runner=SimpleNamespace(verify=lambda *args:{"passed":True},engine=SimpleNamespace(layout_input=lambda seed:{"sha256":"changed","present":True}))
        with patch.object(guard,"read",side_effect=original_read):
            refused=False
            try:guard.require_original_complete(protocol_path,runner)
            except RuntimeError:refused=True
            checks["original24_still_running_cannot_prepare_replay"]=refused
            progress["complete"]=True;progress["rows"]=list(reversed(original_rows));refused=False
            try:guard.require_original_complete(protocol_path,runner)
            except RuntimeError:refused=True
            checks["original_progress_case_order_mismatch_refused"]=refused
            progress["rows"]=original_rows;refused=False
            try:guard.require_original_complete(protocol_path,runner)
            except RuntimeError:refused=True
            checks["warm_cache_SHA_must_match_original_result_before_prepare"]=refused

        plan={"role":guard.ROLE,"expected_case_count":24,"wall_budget_s_per_case":1800.,"native_timeout_s_per_case":1800.,
            "reference_protocol":str(protocol_path),"reference_protocol_sha256":"sha","guard_source_sha256":{"guard":"sha"},
            "original_source_sha256":protocol["source_sha256"],"cases":specs(),
            "initial_layout_inputs":[{"label":s["label"],"seed":s["seed"],"expected_layout_cache_sha256":"layout"} for s in specs()],
            "power_condition":{"user_attested":True,"power_condition_source":"user confirmation in this conversation; not instrumented"},
            "reference_original_formal_artifact_graph_sha256":"graph","guard_mock_result":"output/mock.json","guard_mock_result_sha256":"sha"}
        def plan_read(path):
            return deepcopy(plan if Path(path)==plan_path else original_read(path))
        with patch.object(guard,"read",side_effect=plan_read),patch.object(guard,"sha",return_value="sha"), \
             patch.object(guard,"source_hashes",return_value={"guard":"sha"}),patch.object(guard,"artifact_graph",return_value={"artifact_graph_sha256":"graph"}):
            checks["valid_fixed_plan_identity_mock_is_accepted"]=guard.verify_plan(plan_path,runner)["passed"]
            plan["initial_layout_inputs"][0]["expected_layout_cache_sha256"]="changed"
            checks["edited_plan_cache_SHA_cannot_detach_from_original_record"]=not guard.verify_plan(plan_path,runner)["passed"]
            plan["initial_layout_inputs"][0]["expected_layout_cache_sha256"]="layout"
            saved_layout=plan["initial_layout_inputs"].pop()
            checks["short_layout_table_cannot_zip_skip_fixed_cases"]=not guard.verify_plan(plan_path,runner)["passed"]
            plan["initial_layout_inputs"].append(saved_layout);plan["initial_layout_inputs"][0]["label"]="other"
            checks["layout_label_order_mismatch_rejected"]=not guard.verify_plan(plan_path,runner)["passed"]
    checks["mock_does_not_import_robot_main_or_simulator"]=not any(name not in modules_before and (name.startswith("main_ub4") or name in {"sim","mujoco"}) for name in sys.modules)
    return {"schema_version":1,"scope":"pure mocked wall clocks, worker handles, power API and batch orchestration; no physics or real power API",
        "passed":all(checks.values()),"checks":checks,"guard_source_sha256":guard.source_hashes(),"details":details,
        "actual_keep_awake_OS_call_performed":False,"simulation_case_executed":False,"replay_plan_prepared":False}


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=guard.ROOT/"output/research/ub4_r5/development/components/controlled_replay_v1.json")
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous mock evidence; choose a new output")
    result=validate();guard.save(args.output,result)
    print(json.dumps({"passed":result["passed"],"checks":result["checks"]},ensure_ascii=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
