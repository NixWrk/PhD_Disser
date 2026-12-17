"""Контроль 11 пакетов до выдачи заданий полной серии."""
from pilot6 import (PILOTS, ROOT, N, PR, read, sha, check, digest, validate, once, q, kernel)
import numpy as np


def data(rows):
    return {(r["lead"],r["step_ml"]):r for r in rows}


def compare(a,b):
    # Прежняя граница сравнения между сетками по абсолютному Z.
    x,y=data(a),data(b)
    check(x.keys()==y.keys(),"comparison channels")
    dz=np.array([abs(x[k]["dz_mohm"]-y[k]["dz_mohm"]) for k in x])
    z=np.array([abs(x[k]["z_ohm"]-y[k]["z_ohm"]) for k in x])
    bound=np.array([.02+.005*abs(y[k]["z_ohm"]) for k in x])
    disagree=[k for k in x if k[1]!=0 and x[k]["dz_mohm"]*y[k]["dz_mohm"]<=0]
    return dict(max_z_ohm=float(z.max()),max_dz_mohm=float(dz.max()),ratio=float(max(z/bound)),
                sign_disagreements=len(disagree))


def reference(i,rows):
    setup,rr,policy=(("U1_T4_R100",1,"nearest"),("U1_A_T4_R200",2,"soft"))[i]
    ref=[v for v in q.rows(N/"channels_V.csv") if v["setup"]==setup and int(v["rr"])==rr and v["policy"]==policy]
    x=data(rows)
    out=[]
    for h in (6,12):
        rrh=[v for v in ref if int(v["step_ml"])==h]
        check(len(rrh)==i+2 and {v["lead"] for v in rrh}=={k[0] for k in x},"V channels")
        y=np.array([[float(v["minus_mohm"]),float(v["plus_mohm"])] for v in rrh])
        z=np.array([[x[(v["lead"],s*h)]["dz_mohm"] for s in (-1,1)] for v in rrh])
        diff=np.abs(z-y)
        u,w=(float(np.max(np.abs(np.diff(t,axis=1)))) for t in (y,z))
        out.append(dict(setup=setup,rr=rr,policy=policy,step=h,v_gap=u,vi_gap=w,
                   max_error=float(diff.max()),same=(u<=2)==(w<=2) and (u<=1)==(w<=1)))
    return out


def evaluate(home,grant):
    check(home.name==digest(grant) and read(home/"scope.json")==grant,"pilot version")
    status=read(home/"pilot_status.json")
    check(status["stage"]=="ready_for_review" and status["done"]==len(PILOTS),"incomplete pilots")
    m=[];ref=[]; receipts={}
    for i,k in enumerate(PILOTS):
        f=home/k
        req=read(f/"request.json")
        perm=grant["permits"][k]
        check(req["leads"]==perm["leads"] and req["record_id"]==perm["record"],"source")
        check(sha(f/"accepted.json")==digest(read(f/"accepted.json")),"receipt")
        d=validate(f,req)
        receipts[k]=sha(f/"accepted.json")
        m.append(d)
        if i<2:ref.extend(reference(i,d["rows"]))
    pairs=[("U1_T4_mesh",6,0),("U1_T4_quad",7,0),("U1_three_mesh",8,1),
           ("U2_A_groups",3,2),("U3_pair_mesh",10,4),("U3_passive",5,4)]
    checks={k:compare(m[a]["rows"],m[b]["rows"]) for k,a,b in pairs}
    rules=[x["max_error"]<=1 and x["same"] for x in ref]
    rules += [x["ratio"]<=1 for k,x in checks.items() if k!="U3_passive"]
    return dict(id=home.name,passed=all(rules),references=ref,checks=checks,receipts=receipts,
           residual=max(v["residual"] for v in m),reciprocity=max(v["reciprocity"] for v in m),
           total=len(m)*9,seconds=sum(read(home/k/"time.json")["seconds"] for k in PILOTS))


def require(home,grant):
    result=evaluate(home,grant)
    once(home/"direct.json",result)
    check(result["passed"],"direct control failed")
    return result


if __name__=="__main__":
    from pilot6 import locate
    import json
    home,grant=locate()
    x=require(home,grant)
    print(json.dumps({k:v for k,v in x.items() if k!="receipts"},indent=2))
