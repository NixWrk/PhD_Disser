"""Post hoc controls. Same accepted single-CT operator, no target information in fitting."""
from source import (reference, inverse_root, read, verify, check, np, pd, save)
from projection_check import Facets
from test_review import lp

ADD = {
    "size": [],
    "size_translation": ["x","y","z"],
    "size_rotation": ["rx","ry","rz"],
    "size_rigid": ["x","y","z","rx","ry","rz"],
    "size_deformation": ["D"],
    "size_all_geometry": ["x","y","z","rx","ry","rz","D"],
    "size_soft": ["S"],
    "size_fat": ["F"],
    "size_soft_fat": ["S","F"],
    "size_tissues": ["S","F","A","J","L"],
    "combined": ["S","F","A","J","L","x","y","z","rx","ry","rz","D"],
}


def solve(doc):
    for setup,value in doc["setups"].items():
        channels=list(value["channels"].values())
        for stage,extra in ADD.items():
            terms=["V"]+extra
            mat=np.array([[ch["J"][k] for k in terms] for ch in channels])
            limits=np.array([doc["box"][k] for k in terms])
            check(all(ch["tau"]==1 for ch in channels),"tolerance")
            op=Facets(mat,limits)
            for batch in zip(*(ch["observations"] for ch in channels),strict=True):
                key=batch[0]
                check(all((r["rr"],r["start"],r["stop"])==(doc["rr"],key["start"],key["stop"])
                          for r in batch),"timestamps")
                y=np.array([r["y"] for r in batch])
                exact=op.project(y,1.)
                direct=lp(mat,limits,y,1.)
                check((exact is None)==(direct is None),"infeasible")
                lo,hi,error=None,None,None
                if exact is not None:
                    lo,hi=exact
                    error=max(abs(exact-np.asarray(direct)))
                    check(error<1.e-6,"endpoints")
                yield dict(setup=setup,rr=doc["rr"],start=key["start"],stop=key["stop"],
                           stage=stage,ok=exact is not None,lo=lo,hi=hi,delta=error)


def main():
    inv=inverse_root()
    groups=read(inv/"complete.json")["groups"]
    data=[]
    for rr in (1,2):
        name=f"{rr}_2_nearest_archive"
        doc=read(verify(inv/name/"protocol.json",groups[name]["protocol.json"]))
        data.extend(solve(doc))
    df=pd.DataFrame(data)
    check(len(df)==len(ADD)*110,"coverage")
    z=df.merge(reference()[["rr","start","stop","external_ml"]],on=["rr","start","stop"],validate="m:1")
    z["hit"]=(z.lo<=z.external_ml+1.e-7)&(z.hi>=z.external_ml-1.e-7)
    z["width"]=z.hi-z.lo
    z["zero"]=(z.lo<=0)&(z.hi>=0)
    rows=[]
    for (rr,setup,stage),g in z.groupby(["rr","setup","stage"]):
        rows.append(dict(rr=rr,setup=setup,stage=stage,n=len(g),ok=g.ok.sum(),
                    hit=g.hit.sum(),zero=g.zero.sum(),hit_sign=(g.hit&~g.zero).sum(),
                    width=g.width.mean(),unchanged=(g.width>=120-1.e-6).sum(),
                    max_delta=g.delta.max()))
    save("factors.csv",rows)
    print("extra",len(z),"max discrepancy",z.delta.max())
    print(z.groupby(["stage","rr"]).agg(ok=("ok","sum"),hit=("hit","sum"),zero=("zero","sum"),
          width=("width","mean")).round(2).to_string())


if __name__=="__main__":
    main()
