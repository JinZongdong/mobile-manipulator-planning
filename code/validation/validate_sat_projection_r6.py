"""Actual installed SAT functions versus a byte-fixed original949 reference.

Finite numerical fixtures only: no Env/model/FK/physics or task speed claim.
Adapters are SimpleNamespace objects; no BOX/SPHERE/CAPSULE aliases are added
to the installed geometry module. Its existing BLOCK_HALF is temporarily
varied ONLY in this independent test process and always restored, to verify
that the optimized functions still use their original shared geometry input.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parent
REFERENCE=ROOT/"output/research/ub4_r6/fixtures/geometry_reference_949_r6.py"
REFERENCE_SHA256="949fe08c056acacbc9f29aad9f9e8a255bdc3fe331593a220fa1f351ed0d7bfc"
sys.path.insert(0,str(ROOT))
import manipulation_geometry_r6 as installed
import config


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bits(value):
    return struct.pack(">d",float(value)).hex()


def rotation(rng):
    result,_=np.linalg.qr(rng.normal(size=(3,3)))
    if np.linalg.det(result)<0.:result[:,0]*=-1
    return result


def rz(angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.asarray([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


def load_reference():
    if sha(REFERENCE)!=REFERENCE_SHA256:
        raise ValueError("The original949 reference must retain its exact source bytes")
    spec=importlib.util.spec_from_file_location("_sat_projection_reference_949_r6",REFERENCE)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def run(output):
    if Path(installed.__file__).resolve()!=ROOT/"manipulation_geometry_r6.py":
        raise ValueError("The candidate source must supply the ACTUAL installed geometry module")
    if Path(config.__file__).resolve()!=ROOT/"config.py":
        raise ValueError("The candidate source must supply the shared geometry configuration")
    reference=load_reference()
    sources=[REFERENCE,ROOT/"manipulation_geometry_r6.py",Path(__file__),ROOT/"config.py"]
    before={str(path.relative_to(ROOT)):sha(path) for path in sources}
    module_keys_before=set(vars(installed))
    block_half_before=installed.BLOCK_HALF
    if reference.BLOCK_HALF!=installed.BLOCK_HALF or installed.BLOCK_HALF!=config.BLOCK_HALF:
        raise ValueError("Reference and installed code do not share the declared geometry constant")
    candidate=SimpleNamespace(
        BOX=int(installed.mujoco.mjtGeom.mjGEOM_BOX),
        SPHERE=int(installed.mujoco.mjtGeom.mjGEOM_SPHERE),
        CAPSULE=int(installed.mujoco.mjtGeom.mjGEOM_CAPSULE),
        axes=installed._sat_axes,
        obb=installed._obb_separation_lower_bound,
        yaw=installed._upright_cube_yaw_separation_lower_bound)
    if any(function.__globals__ is not vars(installed)
           for function in (candidate.axes,candidate.obb,candidate.yaw)):
        raise ValueError("A prototype/substitute function was passed instead of installed code")
    reference_enums=tuple(int(getattr(reference.mujoco.mjtGeom,name))
        for name in ("mjGEOM_BOX","mjGEOM_SPHERE","mjGEOM_CAPSULE"))
    if reference_enums!=(candidate.BOX,candidate.SPHERE,candidate.CAPSULE):
        raise ValueError("Actual MuJoCo geometry enum domains differ")
    counts={"exact_cross_axis_arrays_random":0,"exact_cross_axis_arrays_near_parallel":0,
        "base_axis_views_and_strides_preserved":0,"bitwise_OBB_results":0,
        "bitwise_upright_yaw_results":0,"all_gate_comparisons":0,
        "random_fixture_gate_comparisons":0,"constructed_boundary_fixture_gate_comparisons":0,
        "shared_BLOCK_HALF_dependency_cases":0}
    failures=[]

    def compare(name,old,new,detail):
        counts[name]+=1
        if bits(old)!=bits(new):
            failures.append({"test":name,"old":float(old),"new":float(new),
                "old_binary64":bits(old),"new_binary64":bits(new),"fixture":detail})

    def axes_case(axes_a,axes_b,detail,category):
        expected=np.asarray(list(axes_a)+list(axes_b)+[np.cross(a,b) for a in axes_a for b in axes_b])
        raw=candidate.axes(axes_a,axes_b)
        if expected.tobytes()!=np.asarray(raw).tobytes():
            failures.append({"test":"cross_axes_binary64","fixture":detail})
        counts[category]+=1
        for index,base in enumerate(list(axes_a)+list(axes_b)):
            if not np.shares_memory(raw[index],base) or raw[index].strides!=base.strides:
                failures.append({"test":"original_base_axis_view_or_stride_changed","fixture":detail,"axis":index})
            counts["base_axis_views_and_strides_preserved"]+=1

    def gates(old,new,family,detail):
        for gate in (-.004,.002,.012):
            if (old>=gate)!=(new>=gate):
                failures.append({"test":"gate_decision","gate":gate,"old":old,"new":new,"fixture":detail})
            counts["all_gate_comparisons"]+=1
            counts[family+"_gate_comparisons"]+=1

    def obb_case(a,ra,ha,b,rb,hb,detail,family):
        old=reference._obb_separation_lower_bound(a,ra,ha,b,rb,hb)
        new=candidate.obb(a,ra,ha,b,rb,hb)
        compare("bitwise_OBB_results",old,new,detail);gates(old,new,family,detail)

    def yaw_case(a,ra,size,kind,b,detail,family):
        old=reference._upright_cube_yaw_separation_lower_bound(a,ra,size,kind,b)
        new=candidate.yaw(a,ra,size,kind,b)
        compare("bitwise_upright_yaw_results",old,new,detail);gates(old,new,family,detail)

    rng=np.random.default_rng(20261025)  # Same numerical fixtures, not new task/layout seeds.
    for index in range(1500):
        ra,rb=rotation(rng),rotation(rng)
        axes_case(ra.T,rb.T,{"random_index":index},"exact_cross_axis_arrays_random")
        a,b=rng.uniform(-1.,1.,size=(2,3));ha,hb=rng.uniform(.001,.20,size=(2,3))
        detail={"random_index":index}
        obb_case(a,ra,ha,b,rb,hb,detail,"random_fixture")
        for kind in (candidate.BOX,candidate.SPHERE,candidate.CAPSULE):
            yaw_case(a,ra,ha,kind,b,{**detail,"kind":kind},"random_fixture")
    angles=[0.,-0.,np.nextafter(0.,1.),np.nextafter(1e-10,0.),1e-10,
        np.nextafter(1e-10,math.inf),1e-9,math.pi/4,math.pi/2,math.pi]
    for angle in angles:
        axes_case(rz(angle).T,np.eye(3),{"angle":angle},"exact_cross_axis_arrays_near_parallel")
        for gate in (0.,-.004,.002,.012):
            for boundary in (np.nextafter(gate,-math.inf),gate,np.nextafter(gate,math.inf)):
                for sign in (-1.,1.):
                    ra,rb=rz(angle),np.eye(3);half=np.asarray([.008,.024,.03])
                    target=np.asarray([sign*(half[0]+.03+boundary),0.,0.])
                    detail={"angle":angle,"requested_gate":gate,"requested_boundary":boundary,"sign":sign}
                    obb_case(np.zeros(3),ra,half,target,rb,np.full(3,.03),detail,"constructed_boundary_fixture")
                    for kind in (candidate.BOX,candidate.SPHERE,candidate.CAPSULE):
                        yaw_case(np.zeros(3),ra,half,kind,target,{**detail,"kind":kind},"constructed_boundary_fixture")

    # Existing constants are inputs, not copied literals in an imported helper.
    # These variations exist only in this independent numerical-test process.
    for half in (.028,.035):
        changed=False
        for angle in (0.,math.pi/4):
            for kind in (candidate.BOX,candidate.SPHERE,candidate.CAPSULE):
                args=(np.zeros(3),rz(angle),np.asarray([.008,.024,.03]),kind,np.asarray([.10,.02,.01]))
                baseline=reference._upright_cube_yaw_separation_lower_bound(*args)
                with patch.object(reference,"BLOCK_HALF",half),patch.object(installed,"BLOCK_HALF",half):
                    old=reference._upright_cube_yaw_separation_lower_bound(*args)
                    new=candidate.yaw(*args)
                    compare("shared_BLOCK_HALF_dependency_cases",old,new,{"BLOCK_HALF":half,"angle":angle,"kind":kind})
                    changed=changed or bits(old)!=bits(baseline)
        if not changed:failures.append({"test":"BLOCK_HALF_fixture_did_not_probe_constant_dependency","value":half})
    after={str(path.relative_to(ROOT)):sha(path) for path in sources}
    added=sorted(set(vars(installed))-module_keys_before)
    restored=installed.BLOCK_HALF==block_half_before==reference.BLOCK_HALF
    if added:failures.append({"test":"production_geometry_module_attributes_added","names":added})
    if not restored:failures.append({"test":"existing_geometry_constant_not_restored"})
    report={"schema":"installed_sat_projection_exact_differential_v1",
        "passed":not failures and before==after,"counts":counts,"failures":failures[:20],
        "source_before":before,"source_after":after,"source_unchanged":before==after,
        "reference_original949_source_sha256":REFERENCE_SHA256,
        "actual_installed_geometry_path":str(Path(installed.__file__).resolve()),
        "actual_installed_private_function_objects_tested":True,
        "adapter_type":"SimpleNamespace_only_no_production_aliases",
        "production_geometry_module_attributes_added":added,"production_constants_restored":restored,
        "geometry_constant_coupling_checked_by_existing_BLOCK_HALF_variation":True,
        "binary64_difference_tolerance_ULP":0,"near_gate_tolerances_relaxed":False,
        "gate_count_scope":"all20880comparisons;18000random_plus2880constructed_boundary_fixture_comparisons",
        "original_axis_order_filter_predicates_and_scalar_reductions_preserved":True,
        "original_upright_all_yaw_cylinder_and_outer_OBB_preserved":True,
        "robot_or_Env_or_model_created":False,"FK_calls":0,"physics_steps":0,
        "microbenchmark_repeated":False,"task_or_speedup_result_claimed":False,
        "claim_scope":"finite_binary64_fixtures_on_actual_candidate_functions_not_universal_equivalence_or_task_qualification"}
    with output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,allow_nan=False,indent=2);stream.write("\n")
    print(json.dumps({"passed":report["passed"],"counts":counts,"failures":failures[:1],
        "reference949":before[str(REFERENCE.relative_to(ROOT))],
        "actual_candidate_geometry":before["manipulation_geometry_r6.py"]}))
    if not report["passed"]:raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve()
    if not output.is_relative_to(ROOT/"output/research/ub4_r6") or output.exists():
        raise ValueError("Use a fresh candidate research output")
    output.parent.mkdir(parents=True,exist_ok=True)
    run(output)


if __name__=="__main__":main()
