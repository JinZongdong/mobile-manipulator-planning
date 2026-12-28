"""R6 arrival-reader API test with real MJCF and private data, zero steps."""
from __future__ import annotations

import hashlib
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np


HERE=Path(__file__).resolve().parent
ROOT=HERE
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location("_r6_verified_arrival_reader",HERE/"pick_navigation_recovery_r6.py")
p=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=p
spec.loader.exec_module(p)


def run():
    checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:
            raise AssertionError(name)
    model=mujoco.MjModel.from_xml_string((ROOT/"scene.xml").read_text(encoding="utf-8"))
    primary=mujoco.MjData(model)
    private=mujoco.MjData(model)
    arms=[model.joint(f"j{i}").id for i in range(4)]
    fingers=[model.joint(name).id for name in ("gripper_l","gripper_r")]
    wheels=("fl","fr","rl","rr")
    private.qpos[[int(model.jnt_qposadr[j]) for j in arms]]=[.1,-.2,.7,-.5]
    private.qpos[[int(model.jnt_qposadr[j]) for j in fingers]]=[.0001,.0002]
    for i,wheel in enumerate(wheels):
        private.qpos[int(model.jnt_qposadr[model.joint(wheel).id])]=.1*(i+1)
        private.qpos[int(model.jnt_qposadr[model.joint(wheel+"_sus").id])]=.0001*(i+1)
    private.qvel[:]=np.arange(model.nv)*1e-5
    ctrl_arm=[model.actuator(f"a_j{i}").id for i in range(4)]
    ctrl_wheels=[model.actuator("a_"+wheel).id for wheel in wheels]
    private.ctrl[ctrl_arm]=[.1,-.2,.7,-.5]
    env=SimpleNamespace(model=model,data=private,ctrl_arm=ctrl_arm,ctrl_wheels=ctrl_wheels,
        ctrl_grip=model.actuator("a_grip").id)
    env.tool_pos=lambda:private.site_xpos[model.site("grip_site").id].copy()
    env.block_pos=env.render=env.step=lambda *_:(_ for _ in ()).throw(AssertionError("extra query/step"))
    def digest(arrays):
        return hashlib.sha256(b"".join(np.asarray(array).tobytes() for array in arrays)).hexdigest()
    model_before=digest([model.body_pos,model.body_quat,model.geom_pos,model.geom_size,model.geom_contype,
        model.geom_conaffinity,model.body_mass,model.body_inertia,model.actuator_gainprm])
    primary_before=digest([primary.qpos,primary.qvel,primary.ctrl,primary.xpos,primary.site_xpos])
    with patch.object(mujoco,"mj_step",side_effect=AssertionError("physics is forbidden")):
        mujoco.mj_forward(model,private)
        private_before=digest([private.qpos,private.qvel,private.ctrl,private.xpos,private.site_xpos])
        first=p.robot_state(env)
        check("actual_MJCF_controls_fingers_free_base_and_suspensions_are_readable",len(first["arm_commands"])==4 and
            len(first["wheel_commands"])==4 and len(first["gripper_qpos"])==2 and
            len(first["chassis_position_m"])==3 and len(first["chassis_quaternion_wxyz"])==4 and
            set(first["wheel_and_suspension_qpos"])==set(wheels)|{w+"_sus" for w in wheels})
        check("reader_does_not_write_its_supplied_private_data",private_before==digest([
            private.qpos,private.qvel,private.ctrl,private.xpos,private.site_xpos]))
        check("robot_velocity_snapshot_has_only_six_base_plus_four_arm_two_finger_eight_wheel_suspension_dofs",len(first["robot_velocities"])==20)
        chassis_joint=int(model.body_jntadr[model.body("chassis").id])
        dof0=int(model.jnt_dofadr[chassis_joint])
        check("free_base_velocity_indices_are_six_consecutive_real_dofs",first["robot_velocities"][:6]==private.qvel[dof0:dof0+6].tolist())
        private.qpos[int(model.jnt_qposadr[model.joint("fl_sus").id])]+=.0001
        mujoco.mj_forward(model,private)
        changed=p.robot_state(env)
        check("suspension_change_invalidates_arrival_robot_state",changed["wheel_and_suspension_qpos"]!=first["wheel_and_suspension_qpos"])
        reference=p.robot_state(env)
        object_qpos,object_dofs=set(),set()
        for color in ("red","blue","yellow"):
            joint=int(model.body_jntadr[model.body("block_"+color).id])
            qa,da=int(model.jnt_qposadr[joint]),int(model.jnt_dofadr[joint])
            object_qpos.update(range(qa,qa+7));object_dofs.update(range(da,da+6))
            private.qpos[qa:qa+3]+=[.11,-.07,.05]
            private.qvel[da:da+6]+=2.
        mujoco.mj_forward(model,private)
        object_changed=p.robot_state(env)
        check("free_object_qpos_and_qvel_never_enter_robot_signature",reference==object_changed)
        class GuardedArray:
            def __init__(self,values,forbidden):
                self.values,self.forbidden=values,forbidden
            def __getitem__(self,index):
                accessed=np.atleast_1d(np.arange(len(self.values))[index])
                if any(int(item) in self.forbidden for item in accessed):
                    raise AssertionError("free-object state read")
                return self.values[index]
        guarded=SimpleNamespace(time=private.time,qpos=GuardedArray(private.qpos,object_qpos),
            qvel=GuardedArray(private.qvel,object_dofs),ctrl=private.ctrl)
        env.data=guarded
        check("reader_succeeds_when_all_free_object_qpos_and_qvel_access_is_forbidden",p.robot_state(env)==object_changed)
    check("unused_primary_data_is_byte_unchanged",primary_before==digest([primary.qpos,primary.qvel,primary.ctrl,primary.xpos,primary.site_xpos]))
    check("model_geometry_mass_and_actuator_arrays_are_byte_unchanged",model_before==digest([
        model.body_pos,model.body_quat,model.geom_pos,model.geom_size,model.geom_contype,
        model.geom_conaffinity,model.body_mass,model.body_inertia,model.actuator_gainprm]))
    return {"schema_version":1,"role":"real_MJCF_R6_arrival_state_static_API_contract",
        "passed":all(checks.values()),"check_count":len(checks),"checks":checks,
        "physics_steps":0,"robot_trials":0,"used_SimEnv":False,"live_workspace_simulator_accessed":False,
        "model_nq":model.nq,"model_nv":model.nv,"component_root":str(ROOT),"python_executable":sys.executable,"environment_prefix":sys.prefix,"new_venv_created":False,"scene_sha256":hashlib.sha256((ROOT/"scene.xml").read_bytes()).hexdigest(),"scope":"existing_author_environment_isolated_candidate_components_not_clean_reproduction",
        "source_sha256":{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in (
            "pick_navigation_recovery_r6.py","validate_verified_arrival_state_r6.py")}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    value=run()
    target=(ROOT/args.output).resolve()
    if not target.is_relative_to(ROOT) or target.exists():
        raise ValueError("Use a fresh component output inside this isolated candidate")
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2)
        stream.write("\n")
    print(json.dumps({"passed":value["passed"],"checks":value["check_count"]}))
