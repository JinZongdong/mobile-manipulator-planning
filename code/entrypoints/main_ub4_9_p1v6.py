"""P1-v6 isolated jointwise-arrival candidate. Frozen R6 sources and U-B4.4 gates stay intact."""
from __future__ import annotations

from copy import deepcopy
import argparse
import importlib
import json
import math
import os
import sys
import time

import main_ub4_9_r6 as parent
from execution_boundary_ub4_r2 import _json_finite
from p1v6_exact_cache import (P1V6_POLICY, P1TaskSearchEngine,
                              configure_p1v6_search)
from p1v6_manipulation_geometry import (
    flush_shadow_checks, shadow_snapshot, P1v6ShadowCheckFailed,
)


frozen_main = parent.frozen_main
main_v2 = parent.main_v2
_parent_writer = frozen_main.write_report

selector, _p1v6_choose = configure_p1v6_search(
    frozen_main, main_v2, parent.main_v6_taskfix, parent.main_ub4_7,
    recovery=parent.parent.parent.final_failure_recovery,
    parent_selector=parent.selector,
    r2_entry=parent.r2_entry, r3_entry=parent.r3_entry)
parent.selector = selector
parent._r6_choose = _p1v6_choose
parent.parent.parent._guarded_choose_target = _p1v6_choose


_QUERY_DELAY_STATE = {
    "requested_delay_ms": 0.0,
    "injection_requested": False,
    "query_delay_injected": False,
    "plan_calls_with_delay": 0,
    "measured_injected_s": 0.0,
    "target_injected_s": 0.0,
    "patched_symbol": None,
    "hook_equivalent_to": (
        "validation_ub4_r5.worker / validation_ub4_r3.worker: wrap "
        "task_search_ub4_9_r3.R3TaskSession.plan with time.sleep(query_delay_ms/1000)"
    ),
    "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
}


def install_p1v6_query_delay(delay_ms=0.0):
    """Install the official-equivalent query-delay hook on the P1 entry path only.

    Official R5/R6 auditor workers patch R3TaskSession.plan. P1TaskSession.plan
    delegates to that method via super().plan(), so this is the equivalent hook
    without editing the auditor, R6 default sources, mechanics, or safety gates.
    query_delay_injected becomes true only after the wrapper actually runs.
    """
    if (isinstance(delay_ms, bool) or not isinstance(delay_ms, (int, float))
            or not math.isfinite(delay_ms) or not 0 <= float(delay_ms) < 1000):
        raise ValueError("Query delay must be finite and within [0,1000) ms")
    delay_ms = float(delay_ms)
    _QUERY_DELAY_STATE.update({
        "requested_delay_ms": delay_ms,
        "injection_requested": delay_ms > 0.0,
        "query_delay_injected": False,
        "plan_calls_with_delay": 0,
        "measured_injected_s": 0.0,
        "target_injected_s": 0.0,
        "patched_symbol": None,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
    })
    if delay_ms <= 0.0:
        print(f"[p1v6-query-delay] requested_ms=0.0 injected=false "
              f"hash_seed={_QUERY_DELAY_STATE['python_hash_seed']}", flush=True)
        return _QUERY_DELAY_STATE
    session = importlib.import_module("task_search_ub4_9_r3").R3TaskSession
    if getattr(session.plan, "_p1v6_query_delay_wrapper", False):
        raise RuntimeError("P1v5 query-delay hook already installed")
    original = session.plan
    delay_s = delay_ms / 1000.0

    def delayed(self, *a, **kw):
        started = time.perf_counter()
        time.sleep(delay_s)
        slept = time.perf_counter() - started
        _QUERY_DELAY_STATE["plan_calls_with_delay"] += 1
        _QUERY_DELAY_STATE["measured_injected_s"] += slept
        _QUERY_DELAY_STATE["target_injected_s"] += delay_s
        _QUERY_DELAY_STATE["query_delay_injected"] = True
        return original(self, *a, **kw)

    delayed._p1v6_query_delay_wrapper = True
    session.plan = delayed
    _QUERY_DELAY_STATE["patched_symbol"] = "task_search_ub4_9_r3.R3TaskSession.plan"
    print(f"[p1v6-query-delay] requested_ms={delay_ms} "
          f"patched={_QUERY_DELAY_STATE['patched_symbol']} "
          f"hash_seed={_QUERY_DELAY_STATE['python_hash_seed']}", flush=True)
    return _QUERY_DELAY_STATE


def consume_query_delay_cli(argv=None):
    """Strip the P1v5-only flag so frozen R6/v2 parsers never see it."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--query-delay-ms", type=float, default=0.0)
    opts, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    sys.argv = [sys.argv[0], *rest]
    return opts.query_delay_ms


def _write_p1v6_report(*args, **kwargs):
    flush_shadow_checks()
    path = _parent_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["software_variant"] = "ub4_9_p1v6_jointwise_arrival"
    report["ub4_p1v6_search_cache"] = {
        "version": "U-B4.9-P1v6",
        "parent_release": "U-B4.9-R6",
        "mechanics_core": "U-B4.4-frozen",
        "policy": deepcopy(P1V6_POLICY),
        "engine": type(selector).__name__,
        "task_cache_engine_active": isinstance(selector, P1TaskSearchEngine),
        "choose_target_bound": frozen_main.choose_target is _p1v6_choose,
        "sessions": [
            {
                "index": item.get("session_index"),
                "selected_color": item.get("selected_color"),
                "planning_wall_s": item.get("planning_wall_s"),
                "work": item.get("work"),
                "p1_exact_cache": item.get("p1_exact_cache"),
            }
            for item in getattr(selector, "history", [])
        ],
        "physical_safety_thresholds_changed": False,
        "role": "independent_development_candidate_not_promoted",
    }
    report["python_hash_seed"] = os.environ.get("PYTHONHASHSEED")
    report["query_delay_ms_requested"] = _QUERY_DELAY_STATE["requested_delay_ms"]
    report["query_delay_injected"] = bool(_QUERY_DELAY_STATE["query_delay_injected"])
    report["p1_query_delay"] = deepcopy(_QUERY_DELAY_STATE)
    report["p1v6_jointwise_arrival"] = deepcopy(P1V6_POLICY)
    report["p1v6_shadow_check"] = shadow_snapshot()
    path.write_text(json.dumps(_json_finite(report), ensure_ascii=False, indent=2,
                              allow_nan=False) + "\n", encoding="utf-8")
    print(f"[p1v6-query-delay] report_written injected={report['query_delay_injected']} "
          f"requested_ms={report['query_delay_ms_requested']} "
          f"plan_calls={_QUERY_DELAY_STATE['plan_calls_with_delay']} "
          f"measured_injected_s={_QUERY_DELAY_STATE['measured_injected_s']:.6f} "
          f"target_injected_s={_QUERY_DELAY_STATE['target_injected_s']:.6f} "
          f"hash_seed={report['python_hash_seed']} "
          f"shadow_certified={report['p1v6_shadow_check']['certified_calls']} "
          f"shadow_mismatch={report['p1v6_shadow_check']['mismatch_count']} "
          f"shadow_wall_s={report['p1v6_shadow_check']['shadow_wall_s']!r}", flush=True)
    return path


frozen_main.write_report = _write_p1v6_report


def main():
    delay_ms = consume_query_delay_cli()
    install_p1v6_query_delay(delay_ms)
    main_v2._configure_v2_cli()
    frozen_main.main()


if __name__ == "__main__":
    main()
