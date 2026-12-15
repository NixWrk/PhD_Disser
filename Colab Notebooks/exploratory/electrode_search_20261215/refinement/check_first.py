"""Audit the sealed series I against its raw solver output before opening series II."""
from collections import Counter
import csv
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"series"))
import batch as first
import experiment as base
from queue_ctl import read,write,encode,digest,require,validate_plan

ORIGIN="33a951b3ebe19fbf22df80770667cddccecdfbc709595c185d6eeca083b997bc"
PRIVATE=HERE/"private"


def recover(q,d,info,version,controls):
    """Accepted record, durable staging, exact input and original response must agree."""
    key=q["id"]
    row=read(d/"accepted.json")
    v=row["payload"]
    require(row["version"]==version and row["id"]==key and row["sha256"]==digest(encode(v)),key)
    require(not (d/"rejected.json").exists(),key+" rejected")
    files=[f for f in d.glob("try*/checked.json") if read(f)==row]
    require(len(files)==1,key+" checked copy")
    tmp=files[0].parent
    request=tmp/"input.json"
    require(request.read_bytes()==encode(info) and v["input_sha"]==base.sha(request),key+" request")
    data=read(tmp/"response.json")
    require(data["input_sha"]==v["input_sha"] and data["id"]==key and v["rho"]==info["rho"],key+" source")
    require(data["qc"]==v["qc"] and data["T"]==v["T"] and
            np.asarray(data["J"]).reshape(len(q["leads"]),9).tolist()==v["J"],key+" response")
    base.validate(q,v,controls)
    require(np.min(np.linalg.eigvalsh(np.asarray(v["T"])))>0,key+" passivity")
    return v


def compare_csv(path,expected,columns):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==len(expected),path.name+" rows")
    unseen=set(expected)
    for row in rows:
        k=tuple(row[c] for c in columns)
        require(k in unseen,path.name+" missing or duplicate")
        unseen.remove(k)
        wanted=expected[k]
        require(set(row)==set(wanted),path.name+" columns")
        for field,val in wanted.items():
            if isinstance(val,float):
                require(np.isfinite(val) and abs(float(row[field])-val)<1e-10,path.name+" "+str(k)+" "+field)
            else:
                require(row[field]==str(val),path.name+" "+str(k)+" "+field)


def reconstruct(tasks,answers):
    fields,changes,groups={},{},{}
    for q in tasks:
        if q["id"] not in answers:continue
        v=answers[q["id"]]
        for i,channel in enumerate(q["leads"]):
            s=q["subject"]
            keys=(s,"+".join(q["leads"]),channel)
            meta=dict(subject=s,level=0,leads=keys[1],channel=channel,
                      contour="review" if q["flag"] else "",status="model_L0")
            mode=q["mode"]
            z=v["T"][2*i+1][2*i]
            fields[keys+(mode,)]=dict(meta,mode=mode,Z_ohm=z,**dict(zip(base.PARTS,v["J"][i])),
                                      edge="" if mode in ("heart_down","both") else "heart")
            groups.setdefault(keys,{})[mode]=(z,v["J"][i],meta)
    for keys,g in groups.items():
        z0,j,meta=g["base"]
        dz={m:1000*(x[0]-z0) for m,x in g.items() if m!="base"}
        if "both" in dz:dz["both"]-=dz["arm_up"]+dz["heart_down"]
        if "arm_down" in dz:dz["central"]=(dz["arm_up"]-dz["arm_down"])/2-1000*base.STEP*sum(j[:3])
        for m,val in dz.items():
            changes[keys+(m,)]=dict(meta,effect=m,value_mohm=val)
    return fields,changes


def audit(partial=False):
    plan,files=first.protocol(True)
    root=first.RUNS/ORIGIN
    require(validate_plan(plan)==ORIGIN and (root/"plan.json").read_bytes()==encode(plan),"L0 provenance")
    state=read(root/"status.json")
    require(state["version"]==ORIGIN,"different plan")
    tasks=plan["tasks"]
    require(set(state["jobs"])=={q["id"] for q in tasks},"scope")
    controls=base.frozen_controls()
    answers,records={},{}
    for q in tasks:
        key,s=q["id"],q["subject"]
        if partial and state["jobs"][key] not in ("ok","excluded"):continue
        cut=s=="U1" and "T3" in q["leads"]
        expected="excluded" if cut else "ok"
        require(state["jobs"][key]==expected and q["hold"]==("CT_cut" if cut else ""),key+" incomplete")
        records[key,]=dict(id=key,state=expected,reason=q["hold"],caution=q["flag"])
        if cut:
            require(not any((root/key).iterdir()),key+" excluded but populated")
            continue
        info=dict(first.description(s,files),id=key,leads=q["leads"],rho=plan["rho"][q["mode"]])
        answers[key]=recover(q,root/key,info,ORIGIN,controls)
    fields,changes=reconstruct(tasks,answers)
    maxima={k:max(v["qc"][k] for v in answers.values()) for k in ("system_relative_residual","reciprocity_ohm")}
    maxima["central_mohm"]=max(abs(v["value_mohm"]) for v in changes.values() if v["effect"]=="central")
    receipt=dict(origin=ORIGIN,closed=not partial,n=len(answers),fields=len(fields),changes=len(changes),
                 maxima=maxima,answers=digest(encode(answers)))
    if partial:return receipt,answers
    expected=dict(counts=dict(ok=151,excluded=33),stage="factors",source="model_L0",
                  rows=229,changes=189,version=ORIGIN,result="complete_with_exclusions")
    require(read(root/"factors_summary.json")==expected and len(fields)==229 and len(changes)==189,"summary")
    require(Counter(v["subject"] for v in answers.values())=={"U1":59,"U2":92} and
            sum(v["mode"]=="base" for v in answers.values())==31 and
            sum(bool(q["flag"]) for q in tasks if q["id"] in answers)==62,"groups")
    require({p.parent.name for p in root.glob("*/accepted.json")}==set(answers),"accepted set")
    key=("subject","leads","channel")
    compare_csv(root/"factors_status.csv",records,("id",))
    compare_csv(root/"factors_fields.csv",fields,key+("mode",))
    compare_csv(root/"factors_changes.csv",changes,key+("effect",))
    receipt["tables"]={p.name:base.sha(p) for p in sorted(root.glob("factors_*.csv"))}
    PRIVATE.mkdir(exist_ok=True)
    write(PRIVATE/"checked_I.json",encode(receipt))
    return receipt,answers


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true",help="diagnostic only, no receipt")
    print(audit(parser.parse_args().partial)[0])
