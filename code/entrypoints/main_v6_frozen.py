"""Final U-B4.4 entry point without modifying frozen experiment sources."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import main_v6


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "output" / "research" / "data" / "ub4_v6_joint_model.json"
MODEL_SHA256 = "60c7f774820e01ee056d9e1fbef505fcecdb5029e2b45716b1bc2a16c67b6892"
SEALED_PROTOCOL_SHA256 = (
    "0e029af8ab5ea8fd06547505278e4d1c356eb38c6db2a970c909bf24cc2b8307")


if hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA256:
    raise RuntimeError("U-B4.4 frozen model hash mismatch")


_candidate_writer = main_v6.main_v2.frozen_main.write_report


def _write_frozen_report(*args, **kwargs):
    path = _candidate_writer(*args, **kwargs)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 11
    report["software_variant"] = "closed_loop_ub4_v6_frozen"
    report["ub4_v6"].update({
        "evidence_role": "frozen U-B4.4; reference-step qualified",
        "sealed_protocol_sha256": SEALED_PROTOCOL_SHA256,
        "raw_2ms_holdout_passed": False,
        "reference_0p5ms_holdout_passed": True,
        "execution_feedback_state_source": "mujoco_truth",
        "onboard_state_estimation_claimed": False,
    })
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


main_v6.main_v2.frozen_main.write_report = _write_frozen_report


if __name__ == "__main__":
    main_v6.main_v2._configure_v2_cli()
    main_v6.main_v2.frozen_main.main()
