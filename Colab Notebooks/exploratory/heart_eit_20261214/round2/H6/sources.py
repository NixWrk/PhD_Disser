"""Read the pinned H3 handoff, first-stage H6 and local Scorpion files. No writes on import."""
from pathlib import Path
import hashlib
import re
import sys
import csv
import json
import numpy as np
from inverse import check

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"H6"
PRIVATE=HERE.parents[3]/".notebook-runs"/HERE.parents[1].name/"round2"/"H6"
DEPENDENCY="52104c65bff57ab2095c8c0d0ce10b8db04fc93a343a9e42fabc11b0fecba787"
FIRST="26fe02536b11093fea6c1fff8bf769bd1cc1086c43dcc186384ec6fc3f4e7287"
SERIES={"У1":"EIT_JUL_L","У3":"EIT_SEP1_M"}
SCALES={"uniform":np.full(4,.01),"small":np.full(4,.001),
        "narrow":np.array([.001,.001,.001,.01])}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, expected):
    manifest=root/"SHA256SUMS.txt"
    check(digest(manifest)==expected,"manifest "+str(root.name))
    seen=set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        h,name=line.split("  ",1)
        p=root/name
        check(p.resolve().is_relative_to(root.resolve()) and re.fullmatch("[0-9a-f]{64}",h)
              and name not in seen and digest(p)==h,"input digest "+name)
        seen.add(name)
    return seen


check("H6.md" in verify(HERE.parent/"H3",DEPENDENCY),"H3 definition")
check({"run.py","transfer.py","repeat.csv","holdout.csv"}<=verify(OLD,FIRST),"H6 sources")
sys.path.insert(0,str(OLD))
import transfer as tr
import run as first
from transfer import limits

def bounds(rho, D, deep=True):
    status,_=limits.classify(rho,mode="primary",frequency_hz=100000,device="Scorpion")
    check(status=="bound_active","expected a boundary reference")
    # Parameter order S L F H, then optionally sphere volume in ml.
    order=[0,1,4,3]
    b=np.asarray(limits.bounds("primary"))[order]
    if deep:
        b[1,0]=limits.anchor[1]
    box=np.column_stack([-D,D])
    log_bounds=np.log(b/np.asarray(rho)[order,None])
    box[:4,0]=np.maximum(box[:4,0],log_bounds[:,0])
    box[:4,1]=np.minimum(box[:4,1],log_bounds[:,1])
    check(np.all(box[:,0]<=0) and np.all(box[:,1]>=0),"reference outside box")
    return box


def matrix(row):
    # T, B, T sensed during B drive, B sensed during T drive
    J=np.asarray(row["jacobian_logrho"])[[1,3,1,3],[0,2,2,0]][:,[0,1,3,2]]
    np.testing.assert_array_equal(J[:2],tr.pair(row))
    return J


def check_sphere(folder,audit,sec):
    path=folder/"heart_pilot"
    plan=tr.read(path/"plan.local.json")
    geo=plan["geometry"]
    info=geo["sphere"]
    check(geo["unchanged_mesh"] and geo["wholeheart_mask_inhalation"] and
          plan["case_ids"]==[tr.CASES[0]] and info["voxels"]==audit["masks"]["mask_voxels"]["heart"]
          and plan["active_material_indices_one_based"]==[1,2,4,5]
          and plan["material_order"]==list(limits.MATERIALS),"sphere")
    native=tr.read(folder/"electrical/forward.local.json")
    ident=native["identity"]
    check(tr.sha(folder/"materials/mesh.mat")==ident["mesh_sha256"]==plan["mesh_sha256"] and
          tr.sha(Path(plan["cem_mat"]))==ident["cem_sha256"],"mesh or electrodes")
    masks=tr.read(folder/"materials/material_inventory.local.json")["identity"]["inputs"]
    for source,value in masks.items():
        if source.endswith("_within_domain.nii.gz"):
            check(tr.sha(Path(source))==value,"mask hash")
    check(any(k.endswith("heart_within_domain.nii.gz") for k in masks),"heart mask")
    out={}
    for q in (4096,1024):
        volumes={}
        for size in ("095","100","105"):
            key=f"sphere_v{size}_q{q}"
            report=tr.read(path/("solve_"+key)/"report.local.json")
            sig=report["identity"]
            row=report["answers"]
            check(sig["subject_alias"]==report["subject_alias"]==plan["subject_alias"]==folder.name
                  and sig["plan_sha256"]==tr.sha(path/"plan.local.json")
                  and report["frequency_hz"]==100000 and report["FEM_was_run"] and report["fixed_inhale_CT"]
                  and sig["baseline_sha256"]==tr.sha(folder/"electrical/forward.local.json")
                  and all(sig[k]==ident[k] for k in ("mesh_sha256","reference_sha256","cem_sha256",
                                                     "field_kernel_sha256","response_kernel_sha256"))
                  and report["active_material_indices"]==[1,2,4,5] and row["case_id"]==tr.CASES[0]
                  and report["variant"]==key and row["rule"]==q and row["state"]=="inhale","mixed sphere")
            np.testing.assert_array_equal(row["rho_ohm_m"],limits.anchor)
            g,=[v for v in geo["rows"] if v["id"]==key]
            np.testing.assert_allclose(g["target_heart_volume_ml"],info["volume_ml"]*int(size)/100)
            volumes[size]=g["volume_ml_by_material"][3]
            # Confirm the mutual transfer port indices against the reported TT and lateral responses.
            J=matrix(row)
            if size=="100":
                ref=J
            if size=="095":
                bottom=np.asarray(row["transfer_matrix_ohm"])
            if size=="105":
                top=np.asarray(row["transfer_matrix_ohm"])
        v=(top-bottom)/(volumes["105"]-volumes["095"])
        np.testing.assert_allclose(v,sec[q]/1000,atol=1e-11,rtol=0)
        out[q]=np.column_stack([ref,v[[1,3,1,3],[0,2,2,0]]])
    return out, info


def operators():
    models={}
    for uid,folder,audit in tr.subjects():
        sets,sec,inputs=tr.load_model(folder,audit)
        sphere, info=check_sphere(folder,audit,sec)
        models[folder.name]=(SERIES[uid],sets,sphere,inputs,info)
    check(len(models)==2,"subjects")
    return models


def records(models):
    # Re-use the accepted first-stage landmarks and also check the source signals directly.
    with (OLD/"repeat.csv").open(encoding="utf-8-sig") as file:
        summary={(r["uid"],int(r["segment"])):r for r in csv.DictReader(file) if r["method"]=="raw"}
    data=[]
    for subject,key,ann,z,ecg,peaks in first.records():
        series,_,_,inputs,_=models[subject]
        no=int(key.split("-")[-1])
        uid=next(k for k,v in SERIES.items() if v==series)
        channels=first.ROLES[subject]
        rows=[r for r in inputs["observations"] if r["record_id"]==key and r["state"]=="inhale"]
        check(rows and all(r["channel"]==channels[r["role"]] for r in rows),"channels")
        if no in (2,3,8):
            continue
        if no==4:
            ef=first.ecg_filter(ecg,first.FS)[1]
            peaks=first.suppress_close_candidates(first.qrs_candidates(ef,first.FS),ef)
            windows=[(j,1000*a,1000*b) for j,(kind,a,b) in enumerate(ann["switching_windows_s"],1)
                     if kind=="both" and j in (1,3)]
        else:
            check(ann["ecg_reference_channel_candidate"]==channels["ttrkg"] and
                  all(r["case_id"]==tr.CASES[first.MAP[no]] for r in rows),"assignment")
            windows=[(1,*ann["inner_windows_samples_half_open"]["inhale"])]
        for segment,lo,hi in windows:
            pk=peaks[(peaks>=lo)&(peaks<hi)]
            check(len(pk)>=3,"short")
            sig=first.filtered(z[:,lo:hi])
            cyc=first.cycles(sig,pk,lo)
            if no==4:
                ref=summary[uid,segment]
                check(len(cyc)==int(ref["n"]),"beat count")
                for i,channel in enumerate(["T","L"]):
                    np.testing.assert_allclose(first.rms(cyc[:,i]),float(ref["rms_"+channel+"_mohm"]),rtol=1e-9)
            # Original sample validation of linear interpolation at exactly 1/4 of each RR.
            diff=cyc[:,:,first.SAMPLES//4]-cyc[:,:,0]
            direct=np.stack([np.interp(pk[:-1]+np.diff(pk)*.25,np.arange(lo,hi),v)-v[pk[:-1]-lo]
                             for v in sig],axis=1)
            np.testing.assert_allclose(diff,direct,atol=1e-10)
            state="deep" if no==4 else "candidate"
            label=f"SCORPION_20261022_{series}_{no:02}_{state}_{lo}_{hi}"
            data.append(dict(key=label,series=series,file=f"{no:02}",segment=segment,state=state,
                             first_ms=lo,stop_ms=hi,index=first.MAP[no],n=len(diff),qrs_ms=pk,
                             contrasts_mohm=diff,mean_mohm=diff.mean(0),T_channel=channels["ttrkg"]))
    check(len(data)==len({r["key"] for r in data})==12,"coverage")
    return data
