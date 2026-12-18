"""Опорные пакеты VI для сопоставления с фактическими фазами 4D-КТ."""
from pathlib import Path
import collections
import csv
import json
import sys
import hashlib

HERE=Path(__file__).resolve().parent
N=HERE.parent
Z=N/"electric"/"retry18"/"private"
OUT=HERE/"private"
VI="a8ec09c886ccc654e2a72d25fedb1b2982f14ea24a305e5b32b473eff970d550"
SUMMARY="ce2d5d4f7efd3b82d11df1526d24d75d945ecb771fc34a14753ebd1470e59b42"
RETRY="50436dc48ea06a1cb022cbb9496024dddc987c79154624573a03528e97b31b8a"
BASE=next((N/"electric/private/verified6").glob("*/full/"+VI))
HOME=BASE.parents[1]


def require(cond,why):
    if not cond:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def emit(path,value,locked=False):
    data=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if path.exists() and path.read_bytes()==data:
        return
    if locked:
        with path.open("xb") as f:
            f.write(data)
    else:
        tmp=path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)


def coverage(data):
    groups=collections.defaultdict(list)
    for row in data:
        groups[row["set_id"],row["anchor"],row["policy"]].append(row)
    for key,group in groups.items():
        require(len(group)==4 and {(x["level"],x["points"]) for x in group}==
                {(1,1024),(1,4096),(2,1024),(2,4096)},"incomplete repeats")
        require(len({x["source"] for x in group})==1 and
                all((x["role"]=="main")==((x["level"],x["points"])==(2,4096)) for x in group),"role")
    return len(groups)


def verify_retry(name,ks,report):
    require(report["stage"]==0 and report["key"]==name and set(report["answers"])==set(ks),"retry scope")
    expected=set()
    for k in ks:
        if "_L1_" in k:
            expected.add((k,k.replace("_L1_","_L2_"),"mesh"))
        if k.endswith("_Q1024"):
            expected.add((k,k.replace("_Q1024","_Q4096"),"quadrature"))
    bad=set()
    for q in report["checks"]:
        first,second,kind=q["first"],q["second"],q["kind"]
        require((first,second,kind) in expected and second in ks,"unknown check")
        expected.remove((first,second,kind))
        require(q["within"]==(q["ratio"]<=1) and q["ratio"]>=0,"threshold")
        if not q["within"] or q["sign_disagreements"]:
            bad.update((first,second))
    require(not expected,"missing checks")
    def family(k):
        a,b=k.rsplit("_L",1)
        return a,b.split("_")[1]
    excluded={family(k) for k in bad}
    held={k for k in ks if family(k) in excluded}
    require(held==set(report["held"]),"held")
    return set(ks)-held


def select(include_retry=True):
    require(sha(BASE/"plan.json")==VI and sha(BASE/"summary.json")==SUMMARY and
            sha(Z/"plan.json")==RETRY,"version")
    plan=read(BASE/"plan.json")
    sm=read(BASE/"summary.json")
    require(sm["version"]==VI and sha(BASE/"index.csv")==sm["tables"]["index.csv"] and
            sha(HOME/"scope.json")==sm["scope"] and sha(HOME/"verified.json")==plan["inventory"],"index")
    grant=read(HOME/"scope.json")
    permits=grant["permits"]
    for f,h in grant["inputs"].items():
        require(sha(N/f)==h,"input "+f)
    proof=read(HOME/"verified.json")["packets"]
    table=rows(BASE/"index.csv")
    idx={x["batch_id"]:x for x in table}
    require(len(idx)==len(table)==1728 and {k for k,x in idx.items() if x["held"]=="1"}==set(sm["held"]),"count")
    changed={}
    pending=blocked=0
    if include_retry:
        for name,ks in read(Z/"plan.json")["groups"].items():
            if not name.startswith("U1_"):
                continue
            path=Z/"jobs"/(name+".json")
            require(set(ks)<=set(sm["held"]),"replacement")
            if not path.exists():
                pending+=len(ks)
                continue
            doc=read(path)
            valid=verify_retry(name,ks,doc)
            blocked+=len(ks)-len(valid)
            for k in valid:
                require(k not in changed,"duplicate")
                changed[k]=doc["answers"][k]
        require(pending+blocked+len(changed)==304,"U1 retry")
    data=[]
    for k,x in sorted(idx.items()):
        if x["role"] not in ("main","numerical_control") or k[:2] not in ("U1","U2"):
            continue
        if x["held"]=="1" and k not in changed:
            continue
        folder=(Z/"six" if k in changed else HOME)/k
        req=read(folder/"request.json")
        permit=permits[k]
        require(all(permit[f] for f in ("approved","shown","release")) and permit["scope"]=="VI" and
                permit["batch_id"]==k and permit["record"]==req["record_id"] and permit["leads"]==req["leads"] and
                req["confirmed"] and req["device"]=="Scorpion" and req["frequency"]==100000 and
                req["study"]=="VI" and req["subject"]==k[:2] and
                (req["anchor"],req["policy"],req["points"],req["level"])==
                (x["anchor"],x["policy"],int(x["points"]),int(x["level"])),"eligibility")
        receipt=read(folder/"accepted.json")
        ah=sha(folder/"accepted.json")
        for field in ("input","response","steps"):
            require(receipt[field]==sha(folder/(("request" if field=="input" else field)+".json")),"binding")
        require(receipt["residual"]<1.e-7 and receipt["reciprocity"]<1.e-7,"solution")
        if k in changed:
            orig=read(HOME/k/"request.json")
            require(ah==changed[k] and sha(HOME/k/"request.json")==proof[k]["input"] and
                    all(req[h]==orig[h] for h in orig.keys()-{"files","nodes","id"}),"retry receipt")
        else:
            require(receipt["input"]==x["request"]==proof[k]["input"] and receipt["response"]==x["response"]
                    and receipt["steps"]==proof[k]["steps"],"original receipt")
        data.append(dict(batch_id=k,folder=str(folder),subject=k[:2],anchor=x["anchor"],policy=x["policy"],
                         level=int(x["level"]),points=int(x["points"]),set_id=x["set_id"],role=x["role"],
                         source="retry" if k in changed else "original",request_sha=receipt["input"],accepted_sha=ah))
    total=coverage(data)
    require(total*4==1136+len(changed),"unexpected scope")
    return data,dict(base=1136,recovered=len(changed),pending=pending,blocked=blocked,main=total)


def prepare(mode):
    require(mode in ("base","preview","final"),"mode")
    data,detail=select(mode!="base")
    if mode=="final":
        require(not detail["pending"],"U1 still running")
    OUT.mkdir(exist_ok=True)
    name="parents" if mode=="base" else mode
    dest=OUT/(name+".json")
    emit(dest,data,locked=mode!="preview")
    print(mode,detail,sha(dest))


if __name__=="__main__":
    prepare(sys.argv[1])
