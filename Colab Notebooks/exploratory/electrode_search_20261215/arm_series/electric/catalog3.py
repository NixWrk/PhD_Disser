"""Frozen physical placements and 11-component material inputs for series III."""
from pathlib import Path
import os
import sys
import shutil
import platform

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ARM=HERE.parent
ES=ARM.parent
PRIVATE=HERE/"private"
RUNS=PRIVATE/"runs"
SECOND=ES/"refinement"
sys.path[:0]=[str(ARM),str(SECOND)]
from arm_data import FIXED,MATERIALS,MODES,load_archive,normalized,queue,series
from design import leads,tasks,sessions
from recipes import densities,PARTS
import outcomes
from prepare import version_inputs
import series_two as two
from queue_ctl import read,write,encode,require,digest,validate_plan
from experiment import sha,pinned
from check_first import ORIGIN,first
import numpy as np
import scipy

DRY="2d81c1013e3b15a5b0cf58e9bef1e809ef5a9f22502956507cfb7e6ab35f7b7c"
II="19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36"
II_OUT=SECOND/"private/runs"/II
GEOM=HERE/"geometry/private"
OPER=HERE/"operators/private"
VIEWS=HERE/"views/private"
SHOWN={"U1":"92230cbd3fdb5d6e07504ac44778dbb1b3b9163218aaef349be3c64d37b3f7f3",
       "U2":"116a10a707b4a4dd0325686424c3238eb737f798078b4b976b49a6c54f85bcfa"}
DETAILS={"U1_joint":"34b35742ba4faf85d262928468cb3ea63d1b30c1845a951c3a7c2d4c4f9d2241",
         "U2_joint":"d86a7e3538eda8e4a6e97ce64dd36532ae640a8006a32553778d150e9edd1565",
         "U1_tissues":"3bdb5117e834b71ffd02cdfd04b04d9a7e0f90e55c819458569efbfeb22dd435",
         "U2_tissues":"1f3953a0ed066a781e2961db258b17700a06f8c5821ddccc086fb984bd439ee2"}
VARIANTS=("inherit","fresh")
SUBJECTS=("U1","U2")
MATS=("soft","mixed10","layer10","core","both")
DRIVER=HERE/"arm_field.m"


def programs():
    files=[*first.CODES,*two.CODES,*(ES/p for p in version_inputs())]
    files+=list(HERE.glob("*.py"))+[DRIVER]
    for folder in ("analysis3","geometry","operators","audit","views"):
        files.extend((HERE/folder).glob("*.py"))
    return {p.resolve().relative_to(series.ROOT).as_posix():sha(p) for p in files}


def dry_plan():
    src=ARM/"private/dry"/DRY
    prior=pinned(src/"plan.json",DRY)
    info=read(src/"summary.json")
    require(info["version"]==DRY and info["counts"]==dict(ok=480,excluded=220) and
            info["new_electrical_solutions"]==0 and prior["code"]==version_inputs(),"dry run")
    load_archive()
    for name,h in info["products"].items():
        require(Path(name).name==name and digest(normalized(ARM/"tables"/name))==sha(src/name)==h,"table "+name)
    require(sha(src/"design.csv")=="10859a483d627c0cb6a5b8a955fcca6aae41304155e31a2538da1e314e2ee1a0","task registry")
    basis=leads()
    full=tasks(basis,sessions(basis))
    require(prior["tasks"]==full and prior["materials"]==list(PARTS) and prior["rho"]=={k:densities(k) for k in MODES},
            "different inventory")
    for q in full:
        if q["hold"]:continue
        row=read(src/q["id"]/"accepted.json")
        require(row["version"]==DRY and row["id"]==q["id"] and row["sha256"]==digest(encode(row["payload"])),
                "preparation changed")
    return full


def batch_id(s,l,v,shape,material):
    return f"{s}_L{l}_{shape}_{material}_{v}"


def schedule(full):
    """The first 4 packages are legacy checks. The next 8 establish all 16 fine-grid controls."""
    jobs=[]
    active=[q for q in full if not q["hold"]]
    require(len(active)==480 and set(MATS)==set(MATERIALS),"scope")
    def append(s,l,v,shape,material):
        key=batch_id(s,l,v,shape,material)
        members=[q for q in active if q["subject"]==s and q["shape"]==shape and q["material"]==material
                 and (l or q["leads"]==["A"])]
        require(len(members)==({"U1":6,"U2":10}[s] if l else 1),"sets per batch")
        deps=[]
        if l:
            deps.extend(initial)
            if shape!="reference" or material!="soft":deps.extend(controls)
            if v=="fresh":deps.append(batch_id(s,l,"inherit",shape,material))
            if l==2:deps.append(batch_id(s,1,"fresh",shape,material))
        elif material=="mixed10":
            deps.append(batch_id(s,0,v,"reference","soft"))
        for case in members:
            for prior in case["after"]:
                if not l:continue
                previous=lookup[prior]
                deps.append(batch_id(s,l,v,previous["shape"],previous["material"]))
        jobs.append(dict(id=key,subject=s,level=l,variant=v,shape=shape,material=material,
                         cases=[item["id"] for item in members],after=list(dict.fromkeys(deps))))
    lookup={q["id"]:q for q in active}
    for material in ("soft","mixed10"):
        for s in SUBJECTS:append(s,0,"fresh","reference",material)
    initial=[q["id"] for q in jobs]
    controls=[]
    for shape in FIXED:
        for material in MATS:
            for s in SUBJECTS:
                for l in (1,2):
                    for v in VARIANTS:append(s,l,v,shape,material)
            if shape=="reference" and material=="soft":controls=[q["id"] for q in jobs[4:]]
    require(len(jobs)==244 and len(controls)==8 and sum(len(q["cases"]) for q in jobs)==1924,"batch count")
    require(all(set(controls)<=set(j["after"]) for j in jobs[12:]),"missing controls")
    validate_plan(dict(tasks=jobs))
    return jobs,lookup


def geometry_inputs():
    """Seal all connections from the shown anatomy to the actual numeric files."""
    overview=read(VIEWS/"ready.json")
    checks=read(VIEWS/"audit.json")
    require(checks["ok"] is True and checks["series_ii"]==II and checks["contacts"]==648 and
            checks["surfaces"]==36 and len(checks["proof"])==36,"surface audit incomplete")
    for report in (checks,overview):
        for group in ("tables","programs"):
            for file,stamp in report[group].items():
                require(Path(file).name==file and sha(VIEWS.parent/file)==stamp,"surface verification changed")
    require(overview["ok"] is True and overview["sheets"]==SHOWN and overview["details"]==DETAILS and
            overview["audit_sha"]==sha(VIEWS/"audit.json") and overview["spacing_sha"]==sha(VIEWS/"spacing.json") and
            overview["series_ii"]==II and overview["tests"]["passed"]>0 and overview["tests"]["skipped"]==0 and
            set(SHOWN)==set(SUBJECTS) and len(overview["geometry"])==24,"surface or sheets")
    for s,h in (SHOWN|DETAILS).items():
        require(sha(VIEWS/(s+".png"))==h and sha(VIEWS/(s+".json"))==overview["reports"][s],"shown sheet "+s)
    sources,prior=two.load_inputs()
    geom,metadata={},dict(views=sha(VIEWS/"ready.json"),surfaces=sha(VIEWS/"audit.json"))
    for s in SUBJECTS:
        originals,_=series.prepare(s,ARM/"private/support")
        require({k:v["sha"] for k,v in originals.items()}==pinned(first.RUNS/ORIGIN/"plan.json",ORIGIN)["inputs"][s],
                "L0 hashes")
        anchor=first.description(s,{s:originals})
        sources[s+"_L0_fresh"]=dict(anchor,variant="fresh",nodes=0)
        for l in (0,1,2):
            stem=f"{s}_L{l}"
            for shape in (FIXED if l else ["reference"]):
                g=GEOM/stem/(shape+".json")
                original=sources[stem+"_fresh"]["files"]["mesh"]
                prefix=stem+"_"+shape
                if l:
                    info=read(g)
                    require(info["ok"] is True and info["subject"]==s and info["level"]==l and info["shape"]==shape
                            and info["series_ii"]==II and info["sha"]==overview["geometry"][prefix]
                            and info["sha"]==checks["proof"][prefix]["npz"] and info["nodes_sha"]==checks["proof"][prefix]["nodes"]
                            and info["nodes_sha"]==overview["geometry_mat"][prefix]
                            and info["mesh_sha"]==original["sha"] and info["sha"]==sha(g.with_suffix(".npz")),
                            "geometry "+prefix)
                    nodes=two.verified(g.with_suffix(".mat"),info["nodes_sha"])
                    geom[prefix]=dict(nodes=nodes,geometry_sha=info["sha"])
                    metadata[prefix]=dict(marker=sha(g),nodes=nodes["sha"],geometry=info["sha"])
                else:
                    geom[prefix]=dict(nodes=original,geometry_sha="L0")
                    metadata[prefix]={k:v["sha"] for k,v in originals.items()}
    return sources,geom,metadata,prior


def bind(q,sources,geo):
    s,l,v,shape,m=(q[k] for k in ("subject","level","variant","shape","material"))
    stem=f"{s}_L{l}"
    source=sources[stem+"_"+v]
    item=geo[stem+"_"+shape]
    root=source["files"]
    path=OPER/stem/f"{shape}_{m}_{v}.json"
    marker=read(path)
    require(marker["ok"] is True and marker["subject"]==s and marker["level"]==l and marker["variant"]==v and
            marker["shape"]==shape and marker["material"]==m and marker["geometry_sha"]==item["geometry_sha"] and
            marker["mesh_sha"]==root["mesh"]["sha"],"operator "+q["id"])
    require(marker["units"]=="m" and marker["base_sha"]==root["parts"]["sha"],"base matrix")
    if l:
        require(marker["series_ii"]==II and marker["nodes_sha"]==item["nodes"]["sha"] and
                marker["base_marker_sha"]==sha(Path(root["parts"]["path"]).with_suffix(".json")),"grid link")
    qc=marker["qc"]
    require(all(0<=qc[k]<1.e-10 for k in ("asymmetry","row_sum","delta_asymmetry","delta_row_sum")) and
            len(qc["errors_ml"])==len(qc["nonzeros"])==len(qc["delta_nonzeros"])==11 and
            0<=max(qc["errors_ml"])==qc["moment_error_ml"]<1.e-6,"volumes or symmetry")
    volumes=np.asarray(marker["inventory_ml"])
    require(volumes.shape==(11,) and np.all(np.isfinite(volumes)) and min(volumes[:9])>0 and
            volumes[9]>=0 and volumes[10]>=0 and (volumes[9]>0)==(m in ("both","core")) and
            (volumes[10]>0)==(m in ("layer10","mixed10","both")),"material scope")
    files=dict(root,nodes=item["nodes"],delta=two.verified(path.with_suffix(".mat"),marker["sha"]))
    return dict(source,files=files,driver=sha(DRIVER)),dict(marker=sha(path),files={k:d["sha"] for k,d in files.items()})


def registered():
    full=dry_plan()
    jobs,lookup=schedule(full)
    src,geo,setup,prior=geometry_inputs()
    data,materials={},{}
    for job in jobs:
        data[job["id"]],materials[job["id"]]=bind(job,src,geo)
    require(len(data)==len(materials)==244,"matrix coverage")
    return jobs,lookup,data,dict(geometry=setup,subgrids=prior,materials=materials)


def completed_second(prior):
    plan=pinned(II_OUT/"plan.json",II)
    require(plan["inputs"]==prior and plan["origin"]["origin"]==ORIGIN and plan["origin"]["closed"],"wrong second")
    report=read(II_OUT/"summary.json")
    require(report["version"]==II and report["complete"] is True and report["counts"]=={"ok":268},"incomplete II")
    proof=HERE/"audit/private/checked_II.json"
    rec=read(proof)
    require(rec["version"]==II and rec["ok"] is True and rec["verified"] and rec["complete"] and
            not rec["partial"] and not rec["reasons"] and not rec["blockers"] and rec["n"]==268 and
            rec["rows"]==792 and rec["stage"]=="verified" and rec["exit_code"]==0,"II not accepted")
    evidence=pinned(proof.parent/"evidence_II.json",rec["evidence_file_sha256"])
    require(set(evidence)=={q["id"] for q in plan["tasks"]} and
            sha(II_OUT/"status.json")==rec["checks"]["queue_status_sha256"],"II status")
    for tag,stamp in evidence.items():
        require(sha(II_OUT/tag/"accepted.json")==stamp["accepted"],"accepted II result changed")
    for group,folder in [(rec["audit_code"],HERE/"audit"),(rec["release"],HERE/"audit/tables"),
                         (rec["checks"]["reports"]["files"],II_OUT)]:
        for key,h in group.items():
            require(Path(key).name==key and sha(folder/key)==h,"changed II release")
    # Repeating the same audit at a later clock time must preserve completed work.
    rec.pop("checked_utc",None)
    return dict(version=II,receipt=digest(encode(rec)),summary=sha(II_OUT/"summary.json"),comparison=sha(II_OUT/"comparison.csv"))


def protocol():
    jobs,lookup,data,manifest=registered()
    second=completed_second(manifest["subgrids"])
    exe=shutil.which("matlab")
    require(exe,"MATLAB unavailable")
    plan=dict(kind="arm_scenarios",frequency=100000,device="Scorpion",origin=ORIGIN,second=second,dry=DRY,
              software=dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,matlab=sha(exe)),
              registry=series.SHA,profile=series.PROFILE,programs=programs(),inputs=manifest,shown=SHOWN,details=DETAILS,
              rho={m:densities(m) for m in MODES},parts=PARTS,tasks=jobs,physical=lookup)
    return plan,data
