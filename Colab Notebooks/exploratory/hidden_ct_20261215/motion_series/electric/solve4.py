"""Versioned requests, independent full-CEM checks, receipts for series IV."""
from domain4 import (Domain,PRIVATE,HERE,ES,record,read,sha,write,encode,check,placements,
                     digest,II,PREP,RHO,np,two,q,packet,FULL,RR,os)
from pathlib import Path
import shutil
import sys
import time
import subprocess
from collections import Counter
import argparse

PILOTS=("U1_T4_R100","U1_A","U1_A_T4_R200")
STATES=[packet(r,p,FULL) for r in RR for p in RR[r]]
CONTROLS=[STATES[9],STATES[10],STATES[0],STATES[1]]
SOLVER=HERE/"heart4.m"
MATLAB=Path(shutil.which("matlab"))
ROOT=PRIVATE/"runs"
COLUMNS=[1,2,3,4]

def launch(tmp,info,beat,seconds=3600):
    request=tmp/"input.json"
    write(request,encode(info))
    stamp=sha(request)
    env=dict(os.environ)
    for k,name in [("MATLAB_PREFDIR","prefs"),("TEMP","temp"),("TMP","temp")]:
        folder=tmp/name
        folder.mkdir(exist_ok=True)
        env[k]=str(folder)
    def quote(path):return "'"+str(path).replace("'","''")+"'"
    line=f"addpath({quote(HERE)});heart4({quote(request)});"
    log=tmp/"matlab.log"
    command=[str(MATLAB),"-wait","-logfile",str(log),"-batch",line]
    code=q.supervised(command,two.base.ROOT,env,seconds,beat)
    text=log.read_text(encoding="utf-8",errors="replace") if log.exists() else ""
    if code and (not text or "license checkout failed" in text.lower() or "license manager error" in text.lower()):
        raise ConnectionError("MATLAB startup failed")
    check(code==0 and sha(request)==stamp,"MATLAB failure or changed request")
    return stamp

def validate(T,qc,n):
    t=np.asarray(T,dtype=float)
    check(t.shape==(2*n,2*n) and np.isfinite(t).all() and (np.diag(t)>0).all(),"transfer")
    check(0<=qc["residual"]<1.e-7 and 0<=qc["reciprocity"]<1.e-7 and
          abs(t-t.T).max()<1.e-7,"full residual or reciprocity")
    return np.diag(t[1::2,::2])

def limit(z):
    return .02+.005*np.abs(z)

def compare(a,b):
    delta=np.abs(a-b)
    check((delta<=limit(b)).all(),"base Z mismatch")
    return float(delta.max())

def resources(root):
    return two.resource(root) or ("disk" if shutil.disk_usage(root).free<20*2**30 else "")

def design():
    tasks=[]
    for case in PILOTS:
        for l in (1,2):
            tasks.append(dict(id=f"{case}_L{l}",case=case,level=l,names=CONTROLS,after=[x["id"] for x in tasks]))
    return tasks

def pinned_meta(d,pilot):
    path=d.path/("pilot.json" if pilot else "all.json")
    data=read(path)
    check(data["key"]==d.key and data["support"]==sha(d.path/"support.mat") and data["proof"]==d.proof,"geometry changed")
    for s in STATES:check(data["items"][s]["blocked"]==[0,0],"full conflict")
    for name,row in data["items"].items():
        check(name in d.items and row["name"]==name and (("sha" in row)==(row["blocked"]==[0,0])),"packet id")
        if "sha" in row:check(sha(d.path/(name+".mat"))==row["sha"],"packet digest")
    if pilot:check(set(data["items"])==set(STATES),"pilot scope")
    else:check(set(data["items"])==set(d.items) and data["aliases"]==d.aliases,"full scope")
    return data,digest(encode(data))

class Study:
    def __init__(self,d,pilot=True,full=None):
        self.d=d
        self.pilot=pilot
        self.table,self.inputs=pinned_meta(d,pilot)
        self.cases=placements()
        self.plan=dict(study="IV",device="Scorpion",frequency=100000,rho=RHO,subject="U1",pilot=pilot,
                       source=PREP,mesh=II,materials=self.inputs,cases=self.cases,columns=COLUMNS,
                       codes={f.name:sha(f) for f in [SOLVER,Path(__file__),MATLAB]},
                       dependencies=two.stamps(),tasks=design())
        if not pilot:self.plan.update(full)
        self.version=q.validate_plan(self.plan)
        self.out=ROOT/self.version
        self.jobs={j["id"]:j for j in self.plan["tasks"]}

    def request(self,job):
        info=dict(self.d.levels[job["level"]])
        files=dict(info["files"],region=dict(path=str(self.d.path/"support.mat"),sha=self.table["support"]))
        items=[]
        for name in job["names"]:
            entry=self.table["items"][name]
            items.append(dict(name=name,path=str(self.d.path/(name+".mat")),sha=entry["sha"],full=name in STATES))
        return dict(info,files=files,id=job["id"],leads=self.cases[job["case"]]["leads"],items=items,
                    driver=self.plan["codes"][SOLVER.name],rho=RHO,cols=COLUMNS,pilot=self.pilot,version=self.version)

    def verify(self,job,answer):
        req=self.request(job)
        n=len(req["leads"])
        check(answer["id"]==job["id"] and answer["version"]==self.version and
              answer["input_sha"]==digest(encode(req)),"identity")
        z0=validate(answer["T0"],answer["qc0"],n)
        if job["case"] in {"U1_T4_R100","U1_A","U1_T4_R200","U1_A_T4"}:
            ref=record(two.RUNS/II,job["case"]+f'_L{job["level"]}_fresh',II)
            check(req["leads"]==ref["leads"] and req["rho"]==ref["rho"],"control mismatch")
            np.testing.assert_allclose(answer["T0"],ref["T"],atol=1.e-7,rtol=0)
        data=[]
        for j,(spec,row) in enumerate(zip(req["items"],answer["rows"],strict=True)):
            check(row["name"]==spec["name"],"state")
            values=[]
            for col,v in zip(req["cols"],row["values"],strict=True):
                check(v["column"]==col and 0<v["steps"]<=100,"column")
                for k in ("J","from_static"):
                    a=np.atleast_1d(v[k])
                    check(a.shape==(n,) and np.isfinite(a).all(),"derivative")
                if self.pilot and j==0 and col==4:
                    check(len(v["reference_error"])==2 and max(np.abs(v["reference_error"]))<1.e-7,"direct control")
                values.append(validate(v["T"],v["qc"],n))
            data.append(values)
        data=np.asarray(data)
        compare(data[:,:2],data[:,2:])
        return z0,data

    def work(self,job,tmp,tick):
        print("starting",job["id"],flush=True)
        start=time.monotonic()
        check(sha(SOLVER)==self.plan["codes"][SOLVER.name] and sha(MATLAB)==self.plan["codes"][MATLAB.name],"engine")
        req=self.request(job)
        launch(tmp,req,tick,3600 if self.pilot else 14400)
        files={p.name:sha(p) for p in tmp.glob("E*.mat")}
        check(set(files)=={f"E{col}_{name}.mat" for name in job["names"] if name in STATES for col in (3,4)},"local probes")
        return dict(attempt=tmp.name,elapsed=time.monotonic()-start,files=files,sha=sha(tmp/"response.json"))

    def checked(self,job,payload):
        k=payload["attempt"]
        check(k in ("try1","try2"),"attempt")
        tmp=self.out/job["id"]/k
        for name,h in payload["files"].items():
            check(Path(name).name==name and sha(tmp/name)==h,"probe hash")
        check(sha(tmp/"response.json")==payload["sha"] and sha(tmp/"input.json")==digest(encode(self.request(job))),"digest")
        return self.verify(job,read(tmp/"response.json"))

    def accept(self,job,payload):
        z0,z=self.checked(job,payload)
        if job["level"]==2:
            key=job["id"][:-1]+"1"
            a,b=self.checked(self.jobs[key],record(self.out,key,self.version))
            compare(a,z0)
            compare(b,z)

    def run(self):
        print(self.version,flush=True)
        out,state=q.execute(ROOT,self.plan,self.work,self.accept,resource=resources,wait_s=7200,
                            limit_s=6*3600 if self.pilot else 14*86400)
        print(Counter(state.values()),flush=True)
        check(set(state.values())=={"ok"},"incomplete series")
        products={}
        for job in self.plan["tasks"]:
            k=job["id"]
            self.accept(job,record(out,k,self.version))
            products[k]=sha(out/k/"accepted.json")
        write(out/"complete.json",encode(dict(version=self.version,products=products)))
        print("verified",self.version,flush=True)

if __name__=="__main__":
    check(sys.argv[1:]==["pilot"],"only controls")
    Study(Domain()).run()
