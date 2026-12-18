"""Причины расхождений на одиночных отведениях У1 и У3."""
from pathlib import Path
import pandas as pd
import json
import numpy as np


def audit(z):
    rows=[]
    for f in sorted(z.glob("inherit/*/difference.json")):
        x=json.loads(f.read_bytes())
        assert len(x)==9 and x[0]["step"]==0 and f.parent.name.endswith("L2_nearest_Q4096")
        t=x[0]
        u={k:t[k] for k in ("lead","z1","z2","z3","mesh","material","total")}
        assert abs(u["mesh"]+u["material"]-u["total"])<1.e-10
        u.update(person=f.parent.name[:2],relative=u["material"]/u["total"],
                 mesh_alone_fails=abs(u["mesh"])>.02+.005*abs(u["z2"]),
                 max_dz=max(abs(r["delta_mesh"]+r["delta_material"]) for r in x))
        rows.append(u)
    d=pd.DataFrame(rows)
    assert len(d)==18 and not d.duplicated(["person","lead"]).any()
    assert (d.total.abs()>.02+.005*d.z3.abs()).all()
    print(d[["person","lead","mesh","material","relative","mesh_alone_fails"]].round(5).to_string(index=False))
    print(d.relative.median(),d.max_dz.max())
    d.to_csv(z/"causes.csv",index=False)
    t=pd.concat([pd.read_csv(z/("surface_"+k+".csv")) for k in ("U1","U3")])
    t=t[~((t.person=="U1")&(t.lead=="R100")|(t.person=="U3")&(t.lead=="B60"))]
    key=["person","lead","patch","pole"]
    assert t.groupby(key)["level"].nunique().eq(2).all() and len(t)==216
    t=t.merge(d[["person","lead","total"]],how="left",validate="many_to_one")
    t["held"]=t.total.notna()
    assert t.held.sum()==144
    print(t.groupby(["person","level","held"])[["faces","h_all_mm","h_under_mm","quality_min","target_to_centre_mm"]].median().round(4).to_string())
    print(t.groupby("held")[["area_mm2","target_to_centre_mm","condition_max"]].max())
    print("drift",t.groupby(key)[["area_mm2","target_to_centre_mm"]].agg(np.ptp).max())
    print(t[t.held & (t.level==2)].sort_values("faces").head(3).to_string(index=False))


if __name__=="__main__":
    assert __debug__
    audit(Path(__file__).parent/"private")
