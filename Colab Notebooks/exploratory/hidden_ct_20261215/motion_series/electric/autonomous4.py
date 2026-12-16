"""The complete IV design. Only data with a passed pilot and valid geometry can enter."""
from solve4 import (Study,ROOT,PRIVATE,HERE,STATES,CONTROLS,Domain,PILOTS,RR,FULL,packet,RHO,Path,
                    check,read,sha,write,encode,digest,np,record,q,compare,resources,sys)
from domain4 import mat,loadmat,m
import argparse
import time
from collections import Counter

PILOT="99cc266ed8d5ae573dbe6146a7c31d9d60fff3b49c64309746c860521fc14b84"
VOLUME="native_V1D0TfixedR0"
SHAPE="native_V0D1TfixedR0"
SHIFT="native_V0D0TxyzR0"
ROTATE="native_V0D0TfixedR1"
MOVE="native_V1D0TxyzR0"
SIMPLE=(VOLUME,SHAPE,SHIFT,ROTATE,MOVE,"ellipsoid_V1D1TxyzR1","sphere_V1D0TxyzR0")
SPECIAL=("half16","half32","rho1","rho2")

def reviewed(d):
    study=Study(d)
    check(study.version==PILOT and sha(study.out/"plan.json")==PILOT,"wrong control version")
    closed=read(study.out/"complete.json")
    check(closed["version"]==PILOT and set(closed["products"])==set(study.jobs),"control certificate")
    for key,job in study.jobs.items():
        check(closed["products"][key]==sha(study.out/key/"accepted.json"),"receipt")
        study.accept(job,record(study.out,key,PILOT))
    return study

def passed_derivatives(z,z0,j,lin):
    # z and z0 in ohms. Test approaches to the static tangent and to phase J.
    z16,z32,r1,r2=z[-4:]
    err1=np.abs((z16-z0)*16-lin)
    err2=np.abs((z32-z0)*32-lin)
    e1=np.abs((z[0]-r1)*1000-j)
    e2=np.abs((z[0]-r2)*2000-j)
    check((err2<=err1+1e-6).all() and (e2<=e1+1e-6).all(),"step halving")
    check((err2<=.1*np.abs(lin)+.001).all() and (e2<=.002*np.abs(j)+1e-5).all(),"derivative mismatch")
    return [float(v.max()) for v in (err1,err2,e1,e2)]

def supplement(d,table):
    path=d.path/"steps"
    path.mkdir(exist_ok=True)
    s=loadmat(d.path/"support.mat")
    a=loadmat(d.path/(CONTROLS[0]+".mat"))
    info={}
    for i,k in enumerate(SPECIAL):
        if i<2:
            step=1/(16*2**i)
            x=a["dsigma"]*step
            h=a["heart"]*step+(1-step)*s["original"][:,3:4]
        else:
            eps=-.001/(i-1)
            h=a["heart"]
            x=a["dsigma"]+np.repeat(h,2,axis=1)*np.expm1(-eps)/RHO[7]
        info[k]=dict(sha=mat(path/(k+".mat"),dsigma=x,heart=h))
    return info

def make_jobs(study):
    tab=study.table
    eligible={s for s,v in tab["items"].items() if "sha" in v and s not in SPECIAL}
    valid=list(dict.fromkeys(tab["aliases"][packet(rr,p,k)] for k in SIMPLE for rr in RR for p in RR[rr]
                             if tab["aliases"][packet(rr,p,k)] in eligible))
    first=CONTROLS+[packet(rr,RR[rr][1],k) for k in (VOLUME,SHIFT,ROTATE,SHAPE) for rr in RR]
    check(set(first)<=eligible and len(first)==12,"required control shapes")
    priority=list(dict.fromkeys(first+STATES+valid))
    remaining=[s for s in study.d.items if s in eligible and s not in priority]
    blocks=[priority]+[remaining[i:i+80] for i in range(0,len(remaining),80)]
    order=list(dict.fromkeys([PILOTS[0],"U1_A_T4_R100","U1_T4_R200","U1_A_T4_R200",
                              "U1_A_T4","U1_A_R100","U1_A_R200",*study.cases]))
    check(set(order)==set(study.cases) and len(order)==11,"placement coverage")
    tasks=[]
    def pair(case,tag,names):
        for l in (1,2):
            tasks.append(dict(id=f"{case}_{tag}_L{l}",level=l,case=case,names=names,
                              after=[tasks[-1]["id"]] if tasks else []))
    pair(PILOTS[0],"check",first+list(SPECIAL))
    for i,block in enumerate(blocks):
        for case in order:
            names=[s for s in block if i or case!=PILOTS[0] or s not in first]
            pair(case,f"b{i:02d}",names)
    for case in order:
        for l in (1,2):
            names=[s for t in tasks if t["case"]==case and t["level"]==l for s in t["names"]]
            expected=eligible | (set(SPECIAL) if case==PILOTS[0] else set())
            check(len(names)==len(expected) and set(names)==expected,"duplicate, excluded or missing state")
    return tasks

class Series(Study):
    def __init__(self):
        d=Domain()
        pilot=reviewed(d)
        super().__init__(d,False,{})
        info=supplement(d,self.table)
        self.table["items"].update(info)
        tasks=make_jobs(self)
        self.plan.update(tasks=tasks,supplement=info,checked=pilot.version,certificate=sha(pilot.out/"complete.json"),
                         domain=d.key,index=sha(d.path/"all.json"),program=sha(Path(__file__)),
                         analysis=sha(HERE/"results4.py"),pilot_program=pilot.plan["codes"],blocked={s:v["blocked"] for s,v in self.table["items"].items()
                                                                  if "sha" not in v})
        self.version=q.validate_plan(self.plan)
        self.out=ROOT/self.version
        self.jobs={j["id"]:j for j in tasks}
        self.fields=4*sum(len(j["names"]) for j in tasks)

    def request(self,job):
        r=super().request(job)
        for ent in r["items"]:
            if ent["name"] in SPECIAL:
                ent["path"]=str(self.d.path/"steps"/(ent["name"]+".mat"))
        return r

    def verify(self,job,answer):
        a,b=super().verify(job,answer)
        if "_check_" in job["id"]:
            pilot=ROOT/PILOT
            key=f'{job["case"]}_L{job["level"]}'
            receipt=record(pilot,key,PILOT)
            orig=read(pilot/key/receipt["attempt"]/"response.json")
            for x,y in zip(answer["rows"][:4],orig["rows"],strict=True):
                check(x["name"]==y["name"],"repeat order")
                for u,v in zip(x["values"],y["values"],strict=True):
                    for k in ("T","J","from_static"):np.testing.assert_allclose(u[k],v[k],atol=1.e-7,rtol=0)
            rows=answer["rows"][0]["values"]
            J=np.array([v["J"] for v in rows])
            lin=np.array([v["from_static"] for v in rows])
            passed_derivatives(b,a,J,lin)
        return a,b

    def audit(self):
        check(sha(self.out/"plan.json")==self.version,"stale plan")
        checked={}
        for key,job in self.jobs.items():
            f=self.out/key/"accepted.json"
            if f.exists():
                self.accept(job,record(self.out,key,self.version))
                checked[key]=sha(f)
        return checked

    def gate(self):
        selected=list(self.jobs)[:2]
        out,state=q.execute(ROOT,self.plan,self.work,self.accept,resource=resources,wait_s=7200,
                            limit_s=10800,select=selected)
        check(set(state.values())=={"ok"},"isolated controls failed")
        stamps=self.audit()
        check(all(k in stamps for k in selected),"incomplete control")
        write(out/"gate.json",encode({k:stamps[k] for k in selected}))
        print("isolated controls passed",flush=True)

    def unattended(self):
        check(sha(HERE/"results4.py")==self.plan["analysis"],"analysis changed")
        gate=read(self.out/"gate.json")
        check(list(sorted(gate))==sorted(list(self.jobs)[:2]),"gate scope")
        for key,h in gate.items():
            check(sha(self.out/key/"accepted.json")==h,"gate changed")
            self.accept(self.jobs[key],record(self.out,key,self.version))
        self.run()
        from results4 import analyse
        analyse(self)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("plan","gate","autonomous","audit","analyse"))
    cli.add_argument("--version")
    a=cli.parse_args()
    study=Series()
    print(study.version,len(study.jobs),"packages",study.fields,"solutions",len(study.plan["blocked"]),"exclusions",flush=True)
    if a.mode!="plan":check(a.version==study.version,"stale version")
    if a.mode=="gate":study.gate()
    if a.mode=="autonomous":study.unattended()
    if a.mode=="audit":print(len(study.audit()),"verified packages")
    if a.mode=="analyse":
        from results4 import analyse
        analyse(study)
