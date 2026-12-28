"""Open-loop execution ablation with the complete U-B4.7 task layer."""
from __future__ import annotations

import json

import main_ub4_7 as candidate
from nav import KinematicDriver


_candidate_writer = candidate.frozen_main.write_report


def _write_open_loop_report(*args, **kwargs):
    path = _candidate_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 15
    report["software_variant"] = "ub4_7_open_loop_ablation"
    report["ub4_v7"]["execution_feedback_enabled"] = False
    report["ub4_v7"]["evidence_role"] = (
        "matched open-loop ablation for U-B4.7 closed-loop evaluation")
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


candidate.frozen_main.KinematicDriver = KinematicDriver
candidate.frozen_main.write_report = _write_open_loop_report


if __name__ == "__main__":
    candidate.main_v2._configure_v2_cli()
    candidate.frozen_main.main()
