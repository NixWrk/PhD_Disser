"""An explicit, pinned second series. No submission of other series from this program."""
import argparse
import os
import shutil
import sys
import time
import uuid
import numpy as np
import psutil
from check_first import HERE,PRIVATE,audit,recover,first,base
from contrasts import design,selected,finish
from queue_ctl import (read,write,encode,require,validate_plan,execute,lock,supervised,room)

RUNS=PRIVATE/"runs"
CODES=[HERE/p for p in ("series_two.py","contrasts.py","check_first.py","refined_field.m")]
DRIVER=HERE/"refined_field.m"
SHOWN={"U1":"f0e618618a81bde6f695a8774ad650e9c18bc36a1c5c38bc6f003e090f00fa20",
       "U2":"122bb4760419a398b0fe9bdf2ba16cc0aaa27931204092ef023690e1875c7a33"}


def verified(path,stamp):
    require(base.sha(path)==stamp,"changed "+path.name)
    return dict(path=str(path),sha=stamp)


def load_inputs():
    zones=base.pinned(base.WORK/"zones.local.json",base.ZONES)
    manifest=base.pinned(base.DATA/"manifest_CT.json",base.ARCHIVE)
    data,meta={},{}
    for s in ("U1","U2"):
        job,=[item for item in zones["jobs"] if item["subject"]==s]
        prior=job["mesh_sha"]
        sheet=HERE/"pads/private"/(s+"_L1_L2.json")
        proof=read(sheet)
        require(proof["subject"]==s and proof["levels"]==[1,2] and proof["ct_manifest"]==base.ARCHIVE and
                proof["scale_px_per_mm"]==2 and proof["png"]==base.sha(sheet.with_suffix(".png"))==SHOWN[s] and
                proof["source"]=={f"L{l}":base.sha(sheet.parent/f"{s}_L{l}/ready.json") for l in (0,1,2)},
                "CT sheet differs from computational geometry")
        for level in (1,2):
            key=f"{s}_L{level}"
            grid=HERE/"mesh/private"/key
            pads=HERE/"pads/private"/key
            g,p=(read(d/"ready.json") for d in (grid,pads))
            require(g["subject"]==p["subject"]==s and g["level"]==p["level"]==level and
                    p["mesh_sha"]==g["sha"] and g["parent_sha"]==job["mesh_sha"] and
                    g["previous_sha"]==prior and g["placement"]==job["placement"] and
                    g["contacts_sha"]==manifest["products"][s+"_contacts.json"] and
                    g["leads"]==[c for c in base.CODES if (s,c)!=("U1","T3")],"grid origin "+key)
            require(g["quality"]["passed"] and g["quality"]["all_positive"] and
                    g["surface"]["passed"] and g["root_surface"]["passed"] and
                    min(g["selected"].values())>0 and g["integration"]["points"]==[1024,4096],"grid QC")
            require(p["roles"]==base.ROLES and p["leads"]==g["leads"] and p["placement"]==g["placement"]
                    and p["contacts"]==4*len(g["leads"]) and p["combinations"]=={"U1":11,"U2":20}[s]
                    and p["flags"]==g["flags"] and p["manifest_sha"]==base.ARCHIVE
                    and p["contacts_sha"]==g["contacts_sha"] and p["mesh_marker_sha"]==base.sha(grid/"ready.json")
                    and p["geometry_sha"]==base.sha(pads/"geometry.json"),"contact provenance")
            files=dict(mesh=verified(grid/"mesh.mat",g["sha"]),pads=verified(pads/"pads.mat",p["pads_sha"]),
                       support=verified(pads/"support.mat",p["support_sha"]))
            stamps=dict(grid=base.sha(grid/"ready.json"),pads=base.sha(pads/"ready.json"),sheet=proof["png"])
            for variant in ("inherit","fresh"):
                path=grid/("parts_"+variant+".mat")
                r=read(path.with_suffix(".json"))
                require(r["variant"]==variant and r["mesh"]==g["sha"] and r["previous_sha"]==prior and
                        r["units"]=="m" and r["zone"]==job["zones_sha"] and r["fraction_source"]==job["frac_sha"]
                        and r["n_nodes"]==g["nodes"] and r["n_elements"]==g["elements"] and
                        r["paired_kernel"]==base.sha(base.PAIRED/"operators.py"),"operator origin")
                qc=r["qc"]
                require(qc["row_sum"]<1e-10 and qc["asymmetry"]<1e-10 and qc["moment_error_ml"]<1e-6 and
                        len(qc["nonzeros"])==9 and min(qc["nonzeros"])>0,"operator QC")
                f=dict(files,parts=verified(path,r["sha"]))
                entry=f"{key}_{variant}"
                data[entry]=dict(first.description(s,{s:f}),level=level,variant=variant,nodes=g["nodes"],
                                 driver=base.sha(DRIVER))
                meta[entry]=dict(stamps,operator=base.sha(path.with_suffix(".json")),
                                 files={k:v["sha"] for k,v in f.items()})
            prior=g["sha"]
    return data,meta


def stamps():
    return {str(p.relative_to(HERE.parent) if p.is_relative_to(HERE.parent) else p.name):base.sha(p)
            for p in [*CODES,*first.CODES]}


def protocol():
    receipt,initial=audit()
    require(receipt["closed"],"series I incomplete")
    inputs,meta=load_inputs()
    jobs=design()
    plan=dict(device="Scorpion",frequency=100000,kind="refinement_L1_L2",origin=receipt,
              program=stamps(),matlab=base.sha(shutil.which("matlab")),tasks=jobs,inputs=meta,
              rho={q["mode"]:base.properties(q["mode"]) for q in jobs})
    return plan,inputs,initial


def resource(root):
    return room(root) or ("memory" if psutil.virtual_memory().available<=25*2**30 else "")


def invoke(tmp,info,beat):
    request=tmp/"input.json"
    write(request,encode(info))
    stamp=base.sha(request)
    env=dict(os.environ)
    for k,name in [("MATLAB_PREFDIR","prefs"),("TEMP","temp"),("TMP","temp")]:
        folder=tmp/name
        folder.mkdir(exist_ok=True)
        env[k]=str(folder)
    def quote(path):return "'"+str(path).replace("'","''")+"'"
    line=f"addpath({quote(HERE)});refined_field({quote(request)});"
    log=tmp/"matlab.log"
    command=[shutil.which("matlab"),"-wait","-logfile",str(log),"-batch",line]
    code=supervised(command,base.ROOT,env,1800,beat)
    text=log.read_text(encoding="utf-8",errors="replace") if log.exists() else ""
    if code and (not text or "license checkout failed" in text.lower() or "license manager error" in text.lower()):
        raise OSError("MATLAB startup failed")
    require(code==0 and base.sha(request)==stamp,"MATLAB failure or changed request")
    return stamp,text


def supports(inputs,version):
    with lock(RUNS):
        require(not resource(RUNS) and not (RUNS/"STOP").exists(),"busy or stopped")
        d=PRIVATE/("supports_"+uuid.uuid4().hex[:12])
        d.mkdir()
        entries=[]
        for info in inputs.values():
            cases=[dict(subject=q["subject"],leads=q["leads"]) for q in selected()
                   if q["subject"]==info["subject"] and q["mode"]=="base"]
            entries.append(dict(info,cases=cases))
        require(len(entries)==8 and sum(len(x["cases"]) for x in entries)==44,"coverage")
        stamp,text=invoke(d,entries,lambda:None)
        require("REFINED_SUPPORTS 44" in text.splitlines() and not (d/"response.json").exists(),"geometry check")
        receipt=dict(version=version,folder=d.name,request=stamp,log=base.sha(d/"matlab.log"))
        write(PRIVATE/(version+"_supports.json"),encode(receipt),True)
        print("Verified 44 contact sets without fields",flush=True)


def check_supports(version):
    receipt=read(PRIVATE/(version+"_supports.json"))
    d=PRIVATE/receipt["folder"]
    require(receipt["version"]==version and d.resolve().parent==PRIVATE.resolve() and
            base.sha(d/"input.json")==receipt["request"] and base.sha(d/"matlab.log")==receipt["log"] and
            "REFINED_SUPPORTS 44" in (d/"matlab.log").read_text(encoding="utf8",errors="replace").splitlines(),
            "run supports first")


def solve(plan,inputs,initial):
    version=validate_plan(plan)
    check_supports(version)
    def info(q):
        entry=f"{q['subject']}_L{q['level']}_{q['variant']}"
        return dict(inputs[entry],leads=q["leads"],id=q["id"],rho=plan["rho"][q["mode"]])
    def work(q,tmp,beat):
        require(stamps()==plan["program"] and base.sha(shutil.which("matlab"))==plan["matlab"],"program changed")
        job=info(q)
        stamp,_=invoke(tmp,job,beat)
        raw=read(tmp/"response.json")
        require(raw["id"]==q["id"] and raw["input_sha"]==stamp,"misattributed output")
        return dict(subject=q["subject"],level=q["level"],mode=q["mode"],leads=q["leads"],
                    variant=q["variant"],rho=job["rho"],T=raw["T"],qc=raw["qc"],input_sha=stamp,
                    J=np.asarray(raw["J"]).reshape(len(q["leads"]),9).tolist())
    def validate(q,value):
        base.validate(q,value,{})
        require(q["variant"]==value["variant"] and np.linalg.eigvalsh(value["T"]).min()>0,"variant or passivity")
    with lock(PRIVATE/"report"):
        out,status=execute(RUNS,plan,work,validate,resource=resource,wait_s=1800,limit_s=10*3600)
        data={q["id"]:recover(q,out/q["id"],info(q),version,{}) for q in plan["tasks"] if status[q["id"]]=="ok"}
        return finish(out,status,plan,initial,data)


def unattended(version):
    require(version and len(version)==64 and all(c in "0123456789abcdef" for c in version),"digest required")
    command=[sys.executable,"-B","-u","-X","utf8",str(HERE/"series_two.py"),"run","--version",version]
    with lock(PRIVATE/"supervisor"):
        for restart in range(3):
            if restart:time.sleep(60*restart)
            if (RUNS/"STOP").exists():return 3
            try:
                code=supervised(command,HERE,dict(os.environ),11*3600,lambda:None)
            except TimeoutError:
                code=124
            with (PRIVATE/"supervisor/history.log").open("a",encoding="utf-8") as f:
                f.write(f"{time.time():.0f} {version} {restart+1} {code}\n")
            if code in (0,2):return code
        return code


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",nargs="?",default="ready",choices=["design","ready","supports","run","unattended"])
    parser.add_argument("--version")
    a=parser.parse_args()
    if a.stage=="design":
        jobs=design()
        validate_plan(dict(tasks=jobs))
        print(len(jobs),"jobs",len(selected()),"L0 references")
        return 0
    if a.stage=="unattended":return unattended(a.version)
    plan,inputs,initial=protocol()
    version=validate_plan(plan)
    print("SERIES II",version,flush=True)
    if a.stage=="ready":return 0
    require(version==a.version,"missing or changed plan")
    if a.stage=="supports":
        supports(inputs,version)
        return 0
    return solve(plan,inputs,initial)


if __name__=="__main__":
    sys.exit(main())
