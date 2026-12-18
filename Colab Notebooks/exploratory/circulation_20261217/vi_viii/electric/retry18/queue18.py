"""Пересчёт 400 пакетов. Каждый уровень решается отдельно, в VII передаются только выдержавшие контроль."""
from bridge import *
from remesh7 import adapter7 as rem
import traceback,shutil,psutil
from group7 import BLOCKS
from itertools import product
from copy import deepcopy
from functools import lru_cache

HOME=ROOT/"six"
SEVEN=ROOT/"seven"
JOBS=ROOT/"jobs"
D7,reference=group7.code7(ORIG,GRANT)
FILES=[HERE/f for f in ("queue18.py","mesh.py","bridge.py")]+[Path(rem.__file__),p.CORE,p.EXE,D6,D7]
def version():
    return dict(VI=VI,VII=VII,files={q.name:sha(q) for q in FILES},groups={key:ks for (_,key),ks in GROUPS.items()})
def checksource():
    for path in (A,B):
        plan=read(path/"plan.json")
        check(all(sha(p.HERE/f)==h for f,h in plan["programs"].items()),"programs")
    once(ROOT/"plan.json",version())

def nodes(book):
    return rem.loadmat(book["files"]["mesh"]["path"],variable_names=["nodes_mm"])["nodes_mm"]

def orient(src,new):
    x,y=nodes(src),nodes(new)
    old,after=(rem.loadmat(t["files"]["region"]["path"]) for t in (src,new))
    order=rem._mapping(old,after,x,y)
    same=rem._state_files_match(src,new,order)
    t0,a0,c0=rem._positions(src,x)
    t1,a1,c1=rem._positions(new,y)
    da=float(np.max(abs(a0-a1)));dc=float(np.max(np.linalg.norm(c0-c1,axis=1)))
    check(np.array_equal(t0,t1) and da<1.e-4 and dc<1.e-5,"contact identity")
    return (None if same else order),dict(area_error=da,centre_error=dc,region=len(order))

def control(name,key,ks):
    check(len(ks)==len(set(ks)),"keys")
    for level in (1,2):
        subset=[k for k in ks if f"_L{level}_" in k]
        ds=[]
        for k in subset:
            src=original(k)
            req,steps=grid.corrected(src,name)
            check(src.keys()==req.keys() and all(src[t]==req[t] for t in src.keys()-{"files","id","nodes"}),"geometry")
            d=HOME/k
            put(d,req,steps)
            _,proof=orient(src,req)
            once(d/"transfer.json",proof)
            ds.append(d)
        launch(ds)
        for d in ds:result(d)
    diffs=auto6.pairs(HOME,ks)
    check(len(diffs)==len(ks) and {d["kind"] for d in diffs}=={"mesh","quadrature"},"incomplete comparison")
    held={k for x in diffs if not x["within"] or x["sign_disagreements"] for k in (x["first"],x["second"])}
    def family(k):return (original(k)["anchor"],original(k)["policy"])
    bad={family(k) for k in held}
    stop=[k for k in ks if family(k) in bad]
    prior={k:accept6.compare(validate(SRC/k,original(k))["rows"],read(HOME/k/"accepted.json")["rows"]) for k in ks}
    return dict(held=stop,checks=diffs,prior=prior,answers={k:sha(HOME/k/"accepted.json") for k in ks})

def build7(k,src,new,block,order,proof):
    geo=group7.geometry(src["anchor"],src["level"],GRANT["permits"][k]["group"],src["points"],block)
    spec="_".join(map(str,(src["anchor"],src["level"],GRANT["permits"][k]["group"],src["points"],block)))
    check(digest(geo)==read(B/"plan.json")["geometry"][spec],"geometry VII")
    def scope(s,d):
        check(s==src and d==new,"origin")
        return "retry",Path(d["files"]["mesh"]["path"]).parent
    def binding(a,b,sig):
        check(a==p.encode(src) and b==p.encode(new),"transfer")
        return order,dict(proof,verified=sha(HOME/k/"transfer.json"),stage="ЭС3.9",code=sha(__file__))
    fn=grid.bind(rem.make7,_scope=scope,_bind=binding,_fingerprint=lambda *args:None)
    r=fn(src,new,geo)
    check(r["parent_id"]==new["id"] and r["batch_id"]==k and r["block"]==block,"link")
    return r

def next7(name,key,ks,level):
    rec=read(JOBS/(key+".json"))
    todo=[k for k in ks if k not in rec["held"] and f"_L{level}_" in k]
    ds=[]
    for k in todo:
        d=HOME/k;src=original(k);req=read(d/"request.json")
        check(sha(d/"accepted.json")==rec["answers"][k],"answer VI")
        result(d)
        order,proof=orient(src,req)
        check(proof==read(d/"transfer.json"),"transfer")
        for block in BLOCKS:
            inp=build7(k,src,req,block,order,proof)
            dest=SEVEN/k/block
            dest.mkdir(exist_ok=True,parents=True)
            once(dest/"request.json",inp);ds.append(dest)
    launch(ds,D7,True)
    accepted={}
    for d in ds:
        k=d.parent.name
        v=group7.receive(HOME,k,d,D7)
        check(v["max_common"]<1.e-7 and v["residual"]<1.e-7 and v["reciprocity"]<1.e-7,"common")
        accepted.setdefault(k,{})[d.name]=sha(d/"accepted.json")
    return dict(answers=accepted)

def pending():
    items=sorted(GROUPS.items(),key=lambda x:("_S_" not in x[0][1],not x[0][0].startswith("p"),x[0][1]))
    for stage in (0,2,1):
        for (name,key),ks in items:
            label=key+("_v7_"+str(stage) if stage else "")
            if any((JOBS/(label+t)).exists() for t in [".json",".err"]):continue
            f=ROOT/name/"state.json"
            if not f.exists() or read(f)["stage"]!="ready":continue
            if stage and not (JOBS/(key+".json")).exists():continue
            yield label,(name,key,ks,stage)

def main(slot):
    JOBS.mkdir(exist_ok=True,parents=True)
    state=ROOT/("worker"+slot+".json")
    def mark(stage,**kw):atomic(state,dict(pid=os.getpid(),stage=stage,at=now(),**kw))
    with auto6.lock(ROOT/("worker"+slot+".lock")):
        checksource()
        count=0
        while not (ROOT/"STOP").exists():
            acquired=False
            for label,args in pending():
                if p.memory()<15 or shutil.disk_usage(ROOT).free<20*2**30:break
                try:
                    lock=auto6.lock(JOBS/(label+".lock"));lock.__enter__()
                except OSError:continue
                try:
                    path=JOBS/(label+".json")
                    if path.exists() or path.with_suffix(".err").exists():continue
                    acquired=True
                    name,key,ks,stage=args
                    mark("running",job=label)
                    print(now(),label,flush=True)
                    checksource()
                    data=next7(*args) if stage else control(name,key,ks)
                    once(path,dict(key=key,name=name,stage=stage,finished=now(),**data))
                    print(now(),label,"checked",len(data["answers"]),len(data.get("held",[])),flush=True)
                    count=0
                except Exception as x:
                    traceback.print_exc()
                    if (ROOT/"STOP").exists():mark("paused");return
                    atomic(path.with_suffix(".err"),dict(error=str(x),at=now()))
                    count+=1
                finally:lock.__exit__(None,None,None)
                if count>=2:mark("failed",job=label);return
                break
            if not acquired:
                if len(list(JOBS.glob("*.json")))==3*len(GROUPS):mark("finished");return
                if all((ROOT/name/"state.json").exists() and read(ROOT/name/"state.json")["stage"] in ("failed","ready") for name in grid.FAM) and not list(pending()):
                    mark("finished_with_holds");return
                mark("waiting");time.sleep(15)
        mark("paused")
if __name__=="__main__":
    if sys.argv[1]=="check":checksource();print("ok",len(HELD),len(GROUPS))
    else:main(sys.argv[1])
