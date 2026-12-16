"""One isolated MATLAB per packet. Predictions use only a one-CT tangent."""
import os
import time
import sys
from pathlib import Path
from anchor5 import (HERE, PRIVATE, ROOT, IV, CT, STEPS, POLICIES, sha, read, write, digest,
                     encode, q, check, np, two, II, RHO, verified)
from domain4 import placements, record
from solve4 import MATLAB, resources, compare
import bridge5 as bridge

sys.path.insert(0,str(CT.parent / "scorpion_20261214"))
import limits

WORK = PRIVATE / "runs"
DRIVER = HERE / "one5.m"
II_QC = "9fc353676a83d8afd619334aef00c0a5a6c58626c812c0cf94d4bbcafc069adc"
BASES = {1:"9a27a6aafb28aeafb49ed044bf2de509586857012e30f530fc05ccd9e5acf03e",
         2:"6d747a0e2b49eed8c819e5b168a715a013395418c34d41848b5c8a69bbc94d4e"}
SLOTS = dict(A=[0,1,2], J=[3], S=[4], L=[5], H=[7], F=[8])
PILOTS = (("U1_T4_R100",1,"nearest",1), ("U1_T4_R100",1,"nearest",2),
          ("U1_A_T4_R200",2,"soft",2))
CHECKS = {("U1_T4_R100",1,"nearest",2), ("U1_A_T4_R200",2,"soft",2)}


def conditions():
    path = two.RUNS/II/"summary.json"
    a = read(path)
    check(sha(path)==II_QC and a["complete"] and a["counts"]=={"ok":268} and
          a["version"]==II and a["levels"]["2"]["Z_failed"]==0, "series II")
    check(tuple(RHO[4:])==limits.anchor and RHO[:4]==[RHO[4]]*4, "rho")
    return limits.classify(RHO[4:], mode="primary",frequency_hz=100000,device="Scorpion")


def changes():
    tests = []
    for h in (.001,.01):
        for name in (*SLOTS,"all"):
            v = np.zeros(9)
            for k, ix in SLOTS.items():
                if name in (k,"all"):
                    v[ix] = h if k=="L" else -h
            y = np.array(RHO)*np.exp(v)
            limits.classify(y[4:], mode="primary",frequency_hz=100000,device="Scorpion")
            check(y[5]>=limits.anchor[1] and np.all((y[:4]>=2)&(y[:4]<=3)), "range")
            tests.append(dict(name=name+"_"+str(h), step=v.tolist(),geometry=0))
    return tests + [dict(name="V_"+str(k),step=[0.]*9,geometry=k) for k in range(2,6)]


def spec():
    controls = changes()
    rows = []
    cases = placements()
    all_ids = [(case,r,p,l) for r in (1,2) for l in (2,1) for p in ("nearest","soft") for case in cases]
    for key in dict.fromkeys([*PILOTS,*all_ids]):
        case,r,p,l = key
        rows.append(dict(id=f"{case}_r{r}_{p}_L{l}", case=case, rr=r, policy=p, level=l,
                         tests=controls if key in CHECKS else [],
                         after=[rows[-1]["id"]] if rows else []))
    check(len(rows)==88 and sum(len(r["tests"]) for r in rows)==36, "design")
    return rows


def launch(tmp, args, tick):
    req = tmp / "input.json"
    write(req,encode(args))
    signature = sha(req)
    env = dict(os.environ)
    for k,name in [("MATLAB_PREFDIR","prefs"),("TEMP","temp"),("TMP","temp")]:
        d = tmp/name
        d.mkdir(exist_ok=True)
        env[k]=str(d)
    def quote(path):
        return "'"+str(path).replace("'","''")+"'"
    line = f"addpath({quote(HERE)});one5({quote(req)});"
    log = tmp/"matlab.log"
    command = [str(MATLAB), "-wait", "-logfile", str(log), "-batch", line]
    code = q.supervised(command,two.base.ROOT,env,7200,tick)
    report = log.read_text(encoding="utf-8",errors="replace") if log.exists() else ""
    if code and (not report or "license checkout failed" in report.lower() or "license manager error" in report.lower()):
        raise ConnectionError("MATLAB unavailable")
    check(code==0 and sha(req)==signature,"MATLAB failure or changed request")


def transfers(row,n):
    t = np.asarray(row["T"],float)
    qc = row["qc"]
    check(t.shape==(2*n,2*n) and np.isfinite(t).all() and (np.diag(t)>0).all() and
          0 <= qc["system_relative_residual"] < 1.e-7 and 0 <= qc["reciprocity_ohm"] < 1.e-7 and
          abs(t-t.T).max() < 1.e-7 and qc["right_hand_sides"]==2*n and qc["factorizations"]==1,
          "CEM control")
    return np.diag(t[1::2,::2])


def decode(answer,n):
    z = transfers(answer,n)
    raw = np.asarray(answer["J"],float)
    check(raw.shape==(2*n,2*n,25) and np.isfinite(raw).all() and
          np.max(abs(raw-raw.transpose(1,0,2)))<1.e-7, "J matrix")
    j = np.stack([raw[2*i+1,2*i] for i in range(n)])
    columns = {k:1000*j[:,idx].sum(1) for k,idx in SLOTS.items()}
    for i,(k,h) in enumerate(STEPS.items()):
        columns[k] = -1000*j[:,9+2*i]/(2*h)
        columns[k+"2"] = -1000*j[:,10+2*i]/(4*h)
    return z,columns,j[:,:9]


def verify_data(req,answer,ref):
    n = len(req["leads"])
    check(answer["id"]==req["id"] and answer["version"]==req["version"] and
          answer["input_sha"]==digest(encode(req)), "response origin")
    z,cols,j = decode(answer,n)
    check(req["leads"]==ref["leads"], "leads")
    np.testing.assert_allclose(z,ref["anchor_z"],rtol=0,atol=1.e-7)
    np.testing.assert_allclose(j[:,7],ref["anchor_j"],rtol=0,atol=1.e-7)
    for item,expected in zip(answer["rows"],req["tests"],strict=True):
        check(item["name"]==expected["name"], "step")
        transfers(item,n)
    return z,cols,j


def signatures():
    files = [Path(__file__),DRIVER,HERE/"bridge5.py",MATLAB,IV/"solve4.py",IV/"results4.py",
             IV/"autonomous4.py",Path(limits.__file__),HERE/"anchor5.py"]
    return {f.name:sha(f) for f in files}


class Fields:
    def __init__(self):
        edges = conditions()
        src, meta = two.load_inputs()
        prev = two.base.pinned(two.RUNS/II/"plan.json",II)
        check(prev["inputs"]==meta and prev["rho"]["base"]==RHO, "grid changed")
        self.grid = {l:src[f"U1_L{l}_fresh"] for l in (1,2)}
        self.geometry = {r:verified(ROOT/key) for r,key in BASES.items()}
        for rr, model in self.geometry.items():
            check(model["settings"]["rr"]==rr and model["usable"]==list(STEPS), "basis incomplete")
        self.cases = placements()
        self.plan = dict(study="V",subject="U1",frequency=100000,device="Scorpion",
                         iv=bridge.V4,mesh=II,base_check=II_QC,rho=RHO,edges=edges,
                         bases={str(r):sha(ROOT/key/"ready.json") for r,key in BASES.items()},
                         programs=signatures(),dependencies=two.stamps(),cases=self.cases,tasks=spec())
        self.version = q.validate_plan(self.plan)
        self.out = WORK / self.version
        self.jobs = {j["id"]:j for j in self.plan["tasks"]}

    def unlock(self):
        stamp = bridge.audit()
        file = PRIVATE/"iv/electrical.json"
        check(sha(file)==stamp["tables"][file.name], "post-audit change")
        # Only the two anchor scalars are consulted for field acceptance.
        self.reference = {k:{name:v[name] for name in ("anchor_z","anchor_j","leads")}
                          for k,v in read(file).items()}

    def request(self,job):
        r = job["rr"]
        args = dict(self.grid[job["level"]])
        files = dict(args["files"])
        for name,f in (("region","support.mat"),("basis","basis.mat")):
            files[name] = dict(path=str(ROOT/BASES[r]/f),sha=self.geometry[r]["files"][f])
        return dict(args,id=job["id"],leads=self.cases[job["case"]]["leads"],files=files,
                    rho=RHO,version=self.version,driver=self.plan["programs"][DRIVER.name],
                    column=1+POLICIES.index(job["policy"]),tests=job["tests"])

    def work(self,job,tmp,tick):
        check(hasattr(self,"reference") and signatures()==self.plan["programs"], "locked")
        print("starting",job["id"],flush=True)
        start = time.monotonic()
        launch(tmp,self.request(job),tick)
        return dict(attempt=tmp.name,elapsed=time.monotonic()-start,sha=sha(tmp/"response.json"))

    def checked(self,job,payload):
        check(payload["attempt"] in ("try1","try2"), "attempt")
        folder = self.out / job["id"] / payload["attempt"]
        req = self.request(job)
        check(sha(folder/"input.json")==digest(encode(req)) and
              sha(folder/"response.json")==payload["sha"], "changed response")
        ans = read(folder/"response.json")
        key = "_".join(str(job[k]) for k in ("case","rr","level","policy"))
        z,cols,j = verify_data(req,ans,self.reference[key])
        return ans,z,cols,j

    def accept(self,job,payload):
        self.checked(job,payload)

    def verify(self,partial=False):
        data = {}
        for k, j in self.jobs.items():
            if partial and not (self.out/k/"accepted.json").exists():
                continue
            data[k]=self.checked(j,record(self.out,k,self.version))
        for k in data:
            if k.endswith("_L1") and k[:-1]+"2" in data:
                compare(data[k][1],data[k[:-1]+"2"][1])
        return data

    def run(self):
        self.unlock()
        for select in (list(self.jobs)[:len(PILOTS)],None):
            out, state = q.execute(WORK,self.plan,self.work,self.accept,resource=resources,
                                   select=select,wait_s=24*3600,limit_s=7*86400)
            check(set(state.values())=={"ok"}, "incomplete V, inspect status")
            if select:
                self.verify(partial=True)
                write(out/"gate.json",encode({k:sha(out/k/"accepted.json") for k in select}))
            else:
                data = self.verify()
                check(len(data)==88, "incomplete field operator")
                write(out/"complete.json",encode(dict(version=self.version,fields=124,
                    products={k:sha(out/k/"accepted.json") for k in data})))
                return data


if __name__ == "__main__":
    check(sys.argv[1:]==["plan"], "use orchestrator for execution")
    f = Fields()
    print(f.version,len(f.jobs),"packets",sum(1+len(j["tests"]) for j in f.jobs.values()),"solves")
