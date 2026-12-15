"""ЭС2.3а. Fixed L0 blocks. Read-only access to the primary releases."""
from pathlib import Path
import csv
import io
import itertools
import math
import sys
import hashlib

import numpy as np
from scipy.io import savemat,loadmat
from scipy.spatial import cKDTree

from queue_ctl import require, read, encode, digest, write

HERE=Path(__file__).resolve().parent
ES=HERE.parent
PAIRED=ES/"paired"
sys.path.insert(0,str(PAIRED))
from report import PARTS,S,load_case,matrix
from run import ROOT,WORK,KERNEL,anchor,PROFILE,SHA
from pads import disk,AREA,ZC
from limits import classify
from shoulders import ARCHIVE

DATA=ES/"placements/private"
FROZEN={"U1":"90df23575eb153a891589fad5a59b126fdabf0a4ef3c186d29712cbc327dcf38",
        "U2":"4d4471a0ce1057bb5dd5f5bb63331658ba57222ca7c7b40bcc5dad1b15ae0257"}
ZONES="4a60ae132ee5bdf3fdd1abfbb0be5b0df72c44313ea1ae2a17461580e46cecee"
OLD_TABLE="4276fda9e66c6244cdb6501089d6de867b14909feb1e8407803cbcee6ffb55c8"
CODES=("A","T3","T4","R100","R200")
ROLES=["I+","V+","V−","I−"]
MODES={"base":{}, "arm_up":{0:1,1:1,2:1}, "arm_down":{0:-1,1:-1,2:-1},
       "heart_down":{7:-1},"both":{0:1,1:1,2:1,7:-1},
       "join_up":{3:1},"soft_up":{4:1},"lung_up":{5:1},"fat_up":{8:1}}
STEP=.001


def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def pinned(path,expected):
    require(sha(path)==expected,"SHA mismatch "+Path(path).name)
    return read(Path(path))


def properties(mode):
    r=[anchor[0]]*5+list(anchor[1:])
    for index,sign in MODES[mode].items():
        r[index]*=math.exp(sign*STEP)
    for i in range(5):
        _,edges=classify([r[i],*r[5:]],mode="primary",frequency_hz=100000,device="Scorpion")
        require(edges==(["heart"] if 7 not in MODES[mode] else []),"unexpected active boundary")
    return r


def tasks(stage):
    if stage=="replay":
        return [dict(id=f"{s}_L{level}_T{k}",subject=s,leads=["A",f"T{k}"],level=level,mode="base",
                     control=True,after=[]) for s in S for k in S[s] for level in range(3)]
    require(stage in {"pilot","base","factors"},"stage")
    result=[]
    for s in ("U2","U1"):
        def key(leads):return "_".join([s,*leads])
        ref=("A","T4")
        combos=[ref,("A","T3")]+[(x,) for x in CODES]
        combos.extend((a,b) for a,b in itertools.combinations(CODES,2)
                      if not (a=="A" and b.startswith("T")) and not a.startswith("R"))
        combos.extend((a,b,r) for a,b in [("A","T3"),("A","T4"),("T3","T4")] for r in CODES[3:])
        for leads in combos:
            control=leads in [ref,("A","T3")]
            if stage=="pilot" and not control:continue
            base=key(leads)
            hold="CT_cut" if s=="U1" and "T3" in leads else ""
            flag="posterior_contour" if s=="U2" and any(l.startswith("R") for l in leads) else ""
            deps=[] if control else [key(("A","T3")) if "T3" in leads else key(ref)]
            if "T3" in leads and "T4" in leads:deps.append(key(ref))
            if len(leads)>1 and not control:
                deps.extend(key((x,)) for x in leads)
            item=dict(id=base,subject=s,leads=list(leads),mode="base",level=0,
                      control=control,hold=hold,flag=flag,after=deps)
            result.append(item)
        if stage=="factors":
            for item in list(result):
                ls=item["leads"]
                if item["subject"]!=s or not (len(ls)==1 or
                        (len(ls)==2 and ls[0].startswith("T") and ls[1].startswith("R"))):continue
                for m in MODES:
                    if m=="base":continue
                    after=[item["id"]]
                    if m=="both":after.extend(item["id"]+"_"+t for t in ("arm_up","heart_down"))
                    result.append(dict(item,id=item["id"]+"_"+m,mode=m,after=after))
    result.sort(key=lambda t: 0 if t["control"] else (1 if t["mode"]=="base" else 2))
    return result


def frozen_controls():
    table=PAIRED/"paired_fields.csv"
    require(sha(table)==OLD_TABLE,"original paired results changed")
    with table.open(encoding="utf-8-sig") as file:
        rows={(q["subject"],q["tepc"],int(q["level"]),q["channel"]):q for q in csv.DictReader(file)}
    require(len(rows)==66,"reference channels")
    return rows


def replay(q):
    s=q["subject"]
    number=int(q["leads"][1][1:])
    record=load_case(s,number,q["level"])
    return dict(subject=s,level=q["level"],leads=q["leads"],mode="base",rho=record["rho"],
                T=record["T"],J=matrix(record).tolist(),qc=record["qc"])


def validate(q,result,old):
    for k in ("subject","level","leads","mode"):
        require(result[k]==q[k],"identity "+k)
    n=len(q["leads"])
    rho=np.array(result["rho"])
    np.testing.assert_allclose(rho,properties(q["mode"]),rtol=1.e-13,atol=0)
    t=np.array(result["T"],dtype=float)
    j=np.array(result["J"],dtype=float)
    require(t.shape==(2*n,2*n) and j.shape==(n,9),"response shape")
    require(np.isfinite(t).all() and np.isfinite(j).all() and np.all(t.diagonal()>0),"response values")
    qc=result["qc"]
    require(qc["factorizations"]==1 and qc["right_hand_sides"]==2*n,"ports")
    require(0<=qc["system_relative_residual"]<1.e-7 and 0<=qc["reciprocity_ohm"]<1.e-7,
            "equation residual or reciprocity")
    require(np.max(np.abs(t-t.T))<1.e-7,"nonreciprocal transfer")
    if q["control"]:
        for i,col in enumerate(("arm","tepc")):
            key=(q["subject"],q["leads"][1][1:],q["level"],col)
            row=old[key]
            require(row["mode"]=="active","reference mode")
            np.testing.assert_allclose([t[2*i+1,2*i], t[2*i+1,2-2*i], *j[i]],
                [float(row[k]) for k in ["Z","Z_cross",*PARTS]],rtol=1.e-8,atol=1.e-8)


def prepare(subject,cache):
    """Build only the geometric P1 support matrices. Do not solve or change the legacy cases."""
    manifest=pinned(DATA/"manifest_CT.json",ARCHIVE)
    name=subject+"_contacts.json"
    ref=pinned(DATA/name,manifest["products"][name])
    original=ref["contacts_source"]
    zones=pinned(WORK/"zones.local.json",ZONES)
    require(zones["registry"]==SHA and zones["profile"]==PROFILE and
            zones["kernel"]==sha(KERNEL),"anchor or solver")
    np.testing.assert_array_equal(anchor,zones["rho"])
    job,=[s for s in zones["jobs"] if s["subject"]==subject]
    d=WORK/(subject+"_L0")
    info=pinned(d/"pads.json",FROZEN[subject])
    require(info["job"]==job and info["placement"]==original["placement_sha256"],"placement")
    require(info["mesh_sha"]==original["mesh.mat"]==job["mesh_sha"],"boundary")
    files={k:dict(path=job[k],sha=job[k+"_sha"]) for k in ("mesh","parts","zones")}
    files["pads"]=dict(path=info["pads"],sha=info["pads_sha"])
    for k,f in files.items():require(sha(f["path"])==f["sha"],k+" changed")
    mesh=loadmat(job["mesh"],variable_names=["nodes_mm","boundary"])
    pd=loadmat(info["pads"])
    x=mesh["nodes_mm"]
    b=mesh["boundary"].astype(int)-1
    bary=x[b].mean(axis=1)
    tree=cKDTree(bary)
    rmax=float(np.linalg.norm(x[b]-bary[:,None,:],axis=2).max())
    matrices={}
    support={}
    checks=[]
    for code in CODES:
        entries=ref["leads"][code]
        require([v["role"] for v in entries]==ROLES,"polarity")
        if subject=="U1" and code=="T3":
            require([v["cut"] for v in entries]==[True,False,False,True],"cut status")
            continue
        for num,v in enumerate(entries,1):
            require(v["status"]=="geometry_ok" and not v["cut"],"unreviewed contact")
            key=f"{code}_{num}"
            if code=="A":
                f=pd[f"face{num}"].astype(int)-1
                tri=x[f]
                a=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
                area=float(a.sum())
                centroid=a@tri.mean(axis=1)/area
                nodes=np.unique(f)
            else:
                nodes,mat,centroid,_=disk(x,b,tree,rmax,np.asarray(v["model"]),radius=v["radius_mm"])
                area=float(mat.sum())
                require(abs(area-AREA)<1.e-4 and v["offset"]<.75,"patch QC")
                require(np.linalg.eigvalsh(mat).min()>=-1.e-10,"indefinite contact mass")
                matrices["nodes"+key]=nodes+1
                matrices["mass"+key]=mat*1.e-6/ZC
                if code.startswith("T"):
                    saved=f"{code[1:]}_{num}"
                    np.testing.assert_array_equal(nodes+1,pd["nodes"+saved].ravel())
                    np.testing.assert_allclose(matrices["mass"+key],pd["mass"+saved],rtol=0,atol=1.e-13)
            np.testing.assert_allclose(centroid,v["centre"],rtol=0,atol=1.e-8)
            require(abs(area-v["area"])<1.e-8 and len(nodes)==v["nodes"],"support")
            support[key]=set(nodes)
            checks.append((key,len(nodes),area))
    for task in tasks("base"):
        if task["subject"]!=subject or task["hold"]:continue
        used=set()
        for code in task["leads"]:
            for index in range(1,5):
                group=support[f"{code}_{index}"]
                require(used.isdisjoint(group),"common nodes in "+task["id"])
                used.update(group)
    buf=io.BytesIO()
    savemat(buf,matrices)
    # A stable descriptive header avoids changing the digest with wall time.
    data=b"MATLAB 5.0 MAT-file, ES2.3a geometric support".ljust(116)+buf.getvalue()[116:]
    out=cache/(subject+"_"+digest(data)+".mat")
    cache.mkdir(parents=True,exist_ok=True)
    write(out,data)
    files["support"]=dict(path=str(out),sha=digest(data))
    return files,checks
