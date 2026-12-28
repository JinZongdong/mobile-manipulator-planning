"""Read-only byte check of named historical sources/archives before adoption."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import zipfile
import audit_final406_fixed16_r6 as s

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"output/research/ub4_r6/diagnostics/pre_D2_adoption_history_readonly_v1.json"
SPECS=(
 ("Root410",ROOT,"final410_fixed16_v1","791a24c7e9d0bc52a7105560422bbd9f0d07d7c303124fa15a7b75a8bfca3d3c","4a6b32e1616ea8c40959d08121e9e429dc7956d30bc2e48c3f70fe9466cbe811",False),
 ("RootC412",ROOT,"finalC412_fixed16_v1","a51b402a55085f7e13fa7ab413ab324a9e13cd3473ed0cfcd9aa4d9fc9497068","38dfbcee693b74e5db16faca266f1425c8a84adcf7002327498ef506c127cb5f",True),
 ("B412",ROOT/"output/r6_departure_next/source","departure_three412_v1","a8f1fc74913e2d3b7267fd883a0f17bcee732804c5e8d9e15620ac1b3aa3a99e","7f88ee9d149bf694f3834b2b43d8b780185acd929c01fd87a39bc252d497a72c",True),
 ("C412",ROOT/"output/r6_departure_observation_next/source","departure_observation175_v1","8887111ea4dbb7641cc7bf56e015c3847e38649067f08e285e9d931f6c2fd838","3c04c96a2c7d91119c6e6f793aee9c19708f7c9e89974cf8cc8abebd38b886fa",True),
 ("D1_414",ROOT/"output/r6_departure_exit_next/source","body_axis_pair414_v1","83eef551668dc76efd0ee08c369fc528527f865f701a00769efe769d5791c4ac","2a1b4257993a29c53c2752aa5d1b2c9ca49a93438291035697d158c47017f7c2",True),
 ("D2_414",ROOT/"output/r6_departure_exit_next_v2/source","dual_sign_pair414_v1","4ac9f5b0daab962fc99e85b856f099c25fdeb6c58cc3d8fb0659fd4082694423","6f62325235877edaa8a2693e5c46b8d2060bc0ce39c0b6d4793525898494e4ea",True))


def main():
    if OUT.exists():raise ValueError("Preserve prior history audit")
    sources=[];archives=[]
    for name,root,run,ppin,zpin,check_current in SPECS:
        base=root/"output/research/ub4_r6/development"/run
        p=s.read(base/"protocol.json");actual_p=s.sha(base/"protocol.json");actual_z=s.sha(base/"source_bundle.zip")
        with zipfile.ZipFile(base/"source_bundle.zip") as z:
            names=z.namelist()
            archive_ok=len(names)==len(set(names))==len(p["source_sha256"]) and set(names)==set(p["source_sha256"]) and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in p["source_sha256"].items())
        current=None if not check_current else all(s.sha(root/k)==v for k,v in p["source_sha256"].items())
        summary=s.read(base/"summary.json")
        sources.append({"name":name,"source_root":str(root),"protocol_path":str(base/"protocol.json"),"protocol_sha256":actual_p,
            "source_bundle_path":str(base/"source_bundle.zip"),"source_bundle_sha256":actual_z,"source_count":len(p["source_sha256"]),
            "checks":{"protocol_pinned":actual_p==ppin,"source_bundle_pinned":actual_z==zpin==p["source_bundle_sha256"],"all_archived_source_members_exact":archive_ok,
                "current_source_check_if_applicable":current is not False},"current_source_bytes_match":current,
            "summary_sha256":s.sha(base/"summary.json"),"original_qualified":summary["passed"],"original_complete":summary["complete"]})
    history=ROOT/"output/research/ub4_r6/development"
    for directory,filename,mapkey in (("isolated_departure412_history_v1","preservation_manifest.json","members"),
        ("isolated_departure_C412_history_v1","archive_manifest.json","metadata_member_map"),
        ("isolated_D414_reverse_failed_history_v1","archive_manifest.json","original_member_map"),
        ("closedC412_audit_support_history_v1","archive_manifest.json","original_files")):
        path=history/directory/filename;m=s.read(path);zpath=ROOT/m["archive"];manifest_sha=s.sha(path);zip_sha=s.sha(zpath)
        mapping=m[mapkey];member_checks=[]
        with zipfile.ZipFile(zpath) as z:
            names=z.namelist();used=set()
            for key,row in mapping.items():
                candidates=[name for name in names if name==key or name.endswith("/"+key)]
                if len(candidates)!=1:raise ValueError("Ambiguous archived identity: "+key)
                selected=candidates[0];used.add(selected);data=z.read(selected)
                member_checks.append(len(data)==row["bytes"] and hashlib.sha256(data).hexdigest()==row["sha256"])
            extra=[name for name in names if name not in used]
            extra_ok=not extra
            manifest_pin=m.get("payload_manifest_sha256",m.get("contents_manifest_sha256"))
            if len(extra)==1 and manifest_pin:extra_ok=hashlib.sha256(z.read(extra[0])).hexdigest()==manifest_pin
        checks={"archive_byte_SHA_matches_manifest":zip_sha==m["archive_sha256"],"declared_archive_size":zpath.stat().st_size==m["archive_bytes"],
            "declared_member_count":len(names)==len(set(names))==m.get("member_count",m.get("archive_member_count")),
            "all_original_declared_member_bytes_rehashed":all(member_checks) and len(member_checks)==len(mapping),"extra_only_pinned_embedded_manifest":extra_ok,
            "manifest_bytes_unchanged_during_audit":s.sha(path)==manifest_sha,"archive_bytes_unchanged_during_audit":s.sha(zpath)==zip_sha}
        archives.append({"manifest_path":str(path),"manifest_sha256":manifest_sha,"archive_path":str(zpath),"archive_sha256":zip_sha,"member_count":len(names),"checked_original_members":len(member_checks),"checks":checks})
    result={"role":"named_pre_D2_adoption_historical_byte_audit_not_requalification","created_at_UTC":datetime.now(timezone.utc).isoformat(),"audit_source_sha256":s.sha(__file__),
        "sources":sources,"archives":archives,"passed":all(all(row["checks"].values()) for row in sources+archives),
        "scope":"Six explicitly named source bundles and four existing historical archives; not every past workspace file or external reproducibility.",
        "Root410_current_source_not_claimed_unchanged_after_C_adoption":True,"all_original_qualification_results_unchanged":True,"physics_or_source_writes":0}
    s.save(OUT,result)
    print(json.dumps({"passed":result["passed"],"audit_sha256":s.sha(OUT),"source_names":[x["name"] for x in sources],"archive_pins":[{"manifest_sha256":x["manifest_sha256"],"archive_sha256":x["archive_sha256"]} for x in archives]},ensure_ascii=False),flush=True)
    return 0 if result["passed"] else 1


if __name__=="__main__":raise SystemExit(main())
