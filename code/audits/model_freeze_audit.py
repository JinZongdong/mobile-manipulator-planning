"""Export a traceable mechanical-model inventory for the current MuJoCo scene.

The report is a freeze *candidate*.  It records the compiled parameters and the
known validation state without claiming that the turning-contact anomaly has
already been explained.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import mujoco


ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "scene.xml"
OUT_JSON = ROOT / "output" / "research" / "data" / "model_freeze_candidate.json"
OUT_MD = ROOT / "output" / "research" / "model_freeze_candidate.md"
WHEELS = ("fl", "fr", "rl", "rr")


def _name(model, obj_type, index):
    return mujoco.mj_id2name(model, obj_type, int(index)) or f"unnamed_{index}"


def _descendants(model, root_id):
    result = []
    for body_id in range(model.nbody):
        cursor = body_id
        while cursor > 0 and cursor != root_id:
            cursor = int(model.body_parentid[cursor])
        if body_id == root_id or cursor == root_id:
            result.append(body_id)
    return result


def _joint_record(model, name):
    joint_id = model.joint(name).id
    dof_id = int(model.jnt_dofadr[joint_id])
    return {
        "name": name,
        "type": int(model.jnt_type[joint_id]),
        "axis": [float(x) for x in model.jnt_axis[joint_id]],
        "range": [float(x) for x in model.jnt_range[joint_id]],
        "stiffness_n_per_m_or_nm_per_rad": float(model.jnt_stiffness[joint_id]),
        "damping": float(model.dof_damping[dof_id]),
        "armature": float(model.dof_armature[dof_id]),
        "frictionloss": float(model.dof_frictionloss[dof_id]),
    }


def _actuator_records(model):
    rows = []
    for actuator_id in range(model.nu):
        rows.append({
            "name": _name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id),
            "ctrl_limited": bool(model.actuator_ctrllimited[actuator_id]),
            "ctrl_range": [float(x) for x in model.actuator_ctrlrange[actuator_id]],
            "force_limited": bool(model.actuator_forcelimited[actuator_id]),
            "force_range": [float(x) for x in model.actuator_forcerange[actuator_id]],
            "gear": [float(x) for x in model.actuator_gear[actuator_id]],
        })
    return rows


def _load_json(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_report():
    # MuJoCo's Windows C layer cannot open the project's Chinese path.
    model = mujoco.MjModel.from_xml_string(SCENE.read_text(encoding="utf-8"))
    scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
    chassis_id = model.body("chassis").id
    robot_ids = _descendants(model, chassis_id)
    bodies = []
    for body_id in robot_ids:
        bodies.append({
            "name": _name(model, mujoco.mjtObj.mjOBJ_BODY, body_id),
            "mass_kg": float(model.body_mass[body_id]),
            "inertia_diagonal_kg_m2": [float(x) for x in model.body_inertia[body_id]],
            "inertial_position_m": [float(x) for x in model.body_ipos[body_id]],
        })

    susp_fl = model.body("susp_fl")
    wheel_geom = model.geom("wheel_fl_g")
    chassis_geom = model.geom("chassis_g")
    floor_geom = model.geom("floor")
    wheel_xy = {
        wheel: [float(x) for x in model.body(f"susp_{wheel}").pos[:2]]
        for wheel in WHEELS
    }
    wheelbase = abs(wheel_xy["fl"][0] - wheel_xy["rl"][0])
    track = abs(wheel_xy["fl"][1] - wheel_xy["fr"][1])

    pairs = []
    for wheel in WHEELS:
        pair_id = model.pair(f"floor_{wheel}").id
        pairs.append({
            "name": f"floor_{wheel}",
            "condim": int(model.pair_dim[pair_id]),
            "friction": [float(x) for x in model.pair_friction[pair_id]],
            "solref": [float(x) for x in model.pair_solref[pair_id]],
            "solimp": [float(x) for x in model.pair_solimp[pair_id]],
        })

    static = _load_json(ROOT / "output" / "mechanics_acceptance.json") or {}
    turning = _load_json(ROOT / "output" / "research" / "data" / "turning_dynamics.json") or {}
    nominal_turn = turning.get("140", {}).get("summary", {})

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "freeze_candidate_pending_turning_contact_diagnosis",
        "scene": {
            "path": "scene.xml",
            "sha256": scene_hash,
            "mujoco_version": getattr(mujoco, "__version__", "unknown"),
            "compiled_counts": {
                "bodies": int(model.nbody), "joints": int(model.njnt),
                "dofs": int(model.nv), "geoms": int(model.ngeom),
                "actuators": int(model.nu),
            },
        },
        "solver": {
            "timestep_s": float(model.opt.timestep),
            "integrator": int(model.opt.integrator),
            "solver": int(model.opt.solver),
            "iterations": int(model.opt.iterations),
            "tolerance": float(model.opt.tolerance),
            "gravity_mps2": [float(x) for x in model.opt.gravity],
        },
        "geometry": {
            "wheelbase_m": wheelbase,
            "track_m": track,
            "wheel_collision_radius_m": float(wheel_geom.size[0]),
            "wheel_collision_half_width_m": float(wheel_geom.size[1]),
            "chassis_half_size_m": [float(x) for x in chassis_geom.size],
            "wheel_centres_chassis_xy_m": wheel_xy,
            "floor_friction_default": [float(x) for x in floor_geom.friction],
            "arm_link_body_offsets_m": {
                "upper_to_forearm": [float(x) for x in model.body("forearm").pos],
                "forearm_to_wrist": [float(x) for x in model.body("wrist").pos],
            },
        },
        "mass_properties": {
            "robot_total_mass_kg": sum(row["mass_kg"] for row in bodies),
            "compiled_body_properties": bodies,
        },
        "suspension_joints": [_joint_record(model, f"{w}_sus") for w in WHEELS],
        "wheel_joints": [_joint_record(model, w) for w in WHEELS],
        "arm_and_gripper_joints": [
            _joint_record(model, name)
            for name in ("j0", "j1", "j2", "j3", "gripper_l", "gripper_r")
        ],
        "actuators": _actuator_records(model),
        "wheel_floor_contact_pairs": pairs,
        "validation_snapshot": {
            "static_generated_at": static.get("created_at"),
            "static_all_checks_pass": static.get("all_checks_pass"),
            "static_checks": static.get("checks"),
            "nominal_turn_damping_ns_per_m": 140.0,
            "nominal_turn_summary": nominal_turn,
        },
        "open_issue": (
            "The current pivot-turn trace contains 0.08 wheel-seconds of rear-wheel "
            "contact loss. Diagnose physical unloading versus suspension limit, drive "
            "oscillation, and contact-solver sensitivity before final model freeze."
        ),
    }


def write_markdown(report):
    geo = report["geometry"]
    val = report["validation_snapshot"]
    lines = [
        "# 当前MuJoCo机械模型冻结候选报告",
        "",
        f"生成时间：{report['generated_at']}",
        "",
        f"状态：`{report['status']}`",
        "",
        "## 版本与核心参数",
        "",
        f"- `scene.xml` SHA256：`{report['scene']['sha256']}`",
        f"- MuJoCo版本：{report['scene']['mujoco_version']}",
        f"- 整车空载编译质量：{report['mass_properties']['robot_total_mass_kg']:.3f} kg",
        f"- 轴距：{geo['wheelbase_m']:.3f} m；轮距：{geo['track_m']:.3f} m",
        f"- 碰撞轮半径：{geo['wheel_collision_radius_m']:.3f} m；轮半宽：{geo['wheel_collision_half_width_m']:.3f} m",
        f"- 仿真步长：{report['solver']['timestep_s']:.4f} s；求解迭代：{report['solver']['iterations']}",
        "- 四轮悬架：刚度3000 N/m，阻尼140 N·s/m，行程±0.015 m（逐轮编译值见JSON）。",
        "- 轮地显式接触：`condim=6`，两个滑动摩擦系数均为0.55（逐轮参数见JSON）。",
        "",
        "## 当前复核结论",
        "",
        f"- 静态验收生成时间：{val.get('static_generated_at')}；全部检查通过：{val.get('static_all_checks_pass')}。",
        f"- 名义阻尼原地转弯接触丢失：{val.get('nominal_turn_summary', {}).get('total_contact_loss_s', '缺失')} 轮·s。",
        "- 当前文件可以作为参数追溯基线，但还不能标记为最终冻结模型。",
        "",
        "## 冻结前必须解决的问题",
        "",
        "标准转弯与原地旋转应分别复验。需要通过步长、接触参数、悬架行程和轮速输入对照，判断后轮短时失去接触来自真实载荷转移、悬架触限、驱动振荡还是数值接触抖动。原因明确后，再生成最终版本号和论文参数表。",
        "",
        "完整刚体质量、编译后惯性矩、关节、执行器和接触参数见`output/research/data/model_freeze_candidate.json`。",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    report = build_report()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report)
    print(json.dumps({
        "status": report["status"],
        "scene_sha256": report["scene"]["sha256"],
        "robot_total_mass_kg": report["mass_properties"]["robot_total_mass_kg"],
        "wheelbase_m": report["geometry"]["wheelbase_m"],
        "track_m": report["geometry"]["track_m"],
        "outputs": [str(OUT_JSON), str(OUT_MD)],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
