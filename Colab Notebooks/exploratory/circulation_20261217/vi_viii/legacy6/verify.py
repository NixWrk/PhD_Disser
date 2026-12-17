"""Восемь проверок входа и повторное чтение двух исходных ответов VI. Без запуска поля."""
import json
from .history import HERE, comparison, save
from .replay import request6, k, p, check

PAIRS=(("T4_R100","nearest"),("A_T4_R200","soft"))


def incoming(batch):
    root=HERE.parent/"electric/private/runs"
    files=[f for f in root.glob("*/"+batch+"/request.json")
           if p.read(f.parents[1]/"verified.json")["packets"][batch]["input"]==p.sha(f)]
    check(files and len({p.sha(f) for f in files})==1,"missing_or_conflicting_input")
    return p.read(files[0])


def verify():
    rows=[]
    for setup,policy in PAIRS:
        for rr in (1,2):
            for level in (1,2):
                batch=f"U1_M_{setup}_R{rr}_L{level}_{policy}_Q4096"
                r=incoming(batch)
                original=p.digest(r)
                q=request6(r)
                m=q["legacy6"]
                check(m["batch_id"]==batch and m["input_sha"]==original==p.digest(r)
                      and json.loads(p.encode(q))==q and len(q["steps"])==9
                      and q["id"]==p.digest({k:v for k,v in q.items() if k!="id"}),"roundtrip")
                rows.append(dict(batch=batch,nodes=q["nodes"],states=len(q["steps"]),
                      **{key:m[key] for key in ("common_cells","volumes","max_volume_error_ml",
                                                "max_area_error_mm2","max_centre_error_mm")}))
                print(batch,"ok",flush=True)
    save("geometry.csv",rows)


def control():
    data={}
    for level in (1,2):
        batch=f"U1_M_T4_R100_R1_L{level}_nearest_Q4096"
        values=[]
        for f in (HERE.parent/"electric/private/runs").glob("*/"+batch+"/accepted.json"):
            check(p.sha(f.parents[1]/"scope.json")==f.parents[1].name,"VI_scope")
            d=f.parent
            rc=p.read(f)
            r=p.read(d/"request.json")
            check(p.digest(r)==p.sha(d/"request.json")==rc["input"] and
                  p.sha(d/"response.json")==rc["response"],"VI_origin")
            raw=k.decode(r,p.read(d/"response.json"))
            check(raw==rc["rows"],"VI_readback")
            values.append({i["lead"]:i["z_ohm"] for i in raw if i["step_ml"]==0})
        check(values and all(max(abs(u[k]-values[0][k]) for k in u)<1.e-7 for u in values),
              "VI_repeats")
        check(len(values)==1,"VI_scope_ambiguous")
        data[level]=values[0]
    rows=[comparison("VI","U1_T4_R100",lead,1,"nearest",data[1][lead],data[2][lead])
          for lead in ("T4","R100")]
    save("control.csv",rows)


if __name__=="__main__":
    control()
    verify()
