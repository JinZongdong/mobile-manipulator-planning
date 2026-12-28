"""Closed-loop task entry point using the frozen U-B4.1 profile."""
from __future__ import annotations

import json

import numpy as np

import main_v2
from config import CARRY_FRONT
from mechanics_v3 import model_metadata, upgrade_profile


class V3SimEnv(main_v2.V2SimEnv):
    """Upgrade only uncertainty-enabled mechanics snapshots to U-B4.1."""

    def mechanics_profile(self, payload_color=None, payload_offset=None,
                          nominal_speed_mps=None, nominal_turn_rate_rps=None,
                          uncertainty_enabled=False):
        profile = super().mechanics_profile(
            payload_color=payload_color,
            payload_offset=payload_offset,
            nominal_speed_mps=nominal_speed_mps,
            nominal_turn_rate_rps=nominal_turn_rate_rps,
            uncertainty_enabled=uncertainty_enabled,
        )
        if not uncertainty_enabled:
            return profile

        if self._carry is not None:
            payload_mass = float(
                self.model.body_mass[self.block_ids[self._carry[0]]])
        elif payload_color is not None:
            payload_mass = float(
                self.model.body_mass[self.block_ids[payload_color]])
        else:
            payload_mass = 0.0

        if payload_offset is not None:
            reach = float(np.linalg.norm(
                np.asarray(payload_offset, dtype=float)[:2]))
        elif self._carry is not None:
            reach = float(CARRY_FRONT)
        else:
            reach = float(np.linalg.norm(
                (self.tool_pos() - self.arm_base_world())[:2]))
        extension = float(np.clip(
            (reach - 0.21) / max(0.52 - 0.21, 1e-9), 0.0, 1.0))
        return upgrade_profile(
            profile,
            arm_extension_ratio=extension,
            payload_mass_kg=payload_mass,
        )


def _write_report_v3(args, target_color, zone_color, records, elapsed_s,
                     dynamics=None, planning=None):
    path = main_v2._write_report_v2(
        args, target_color, zone_color, records, elapsed_s,
        dynamics=dynamics, planning=planning)
    report = json.loads(path.read_text(encoding="utf-8"))
    report["report_schema_version"] = 7
    report["software_variant"] = "closed_loop_ub4_v3"
    report["ub4_v3"] = {
        **model_metadata(),
        "conditional_wheel_load_boundary": True,
        "v2_slip_friction_suspension_constraints_unchanged": True,
        "truth_pose_control": True,
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


main_v2.frozen_main.SimEnv = V3SimEnv
main_v2.frozen_main.write_report = _write_report_v3


if __name__ == "__main__":
    main_v2._configure_v2_cli()
    main_v2.frozen_main.main()
