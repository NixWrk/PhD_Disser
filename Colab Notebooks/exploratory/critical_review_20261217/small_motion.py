"""Audit small motions for h=0 and the legacy chamber rule separately."""
from endpoints import witness
from projection_check import Facets
from source import (read, check, inverse_root, save, reference, np, pd)
from test_review import lp
from backward import full_rows, load_group, flag

MOTION = ["x","y","z","rx","ry","rz","D"]


def motion_rows(doc):
    for setup,value in doc["setups"].items():
        channels=list(value["channels"].values())
        a=np.array([ch["J"]["V"] for ch in channels])
        b=np.array([[ch["J"][k] for k in MOTION] for ch in channels])
        base=np.array([doc["box"][k] for k in MOTION])
        step=np.array([.5]*3+[.01]*4)
        check(np.allclose(base,6*np.outer(step,[-1.,1.]),atol=1.e-12,rtol=0),"step")
        for mult in [1,2,6]:
            box=base*(mult/6)
            f=Facets(np.column_stack([a,b]),np.vstack([doc["box"]["V"],box]))
            for batch in zip(*(ch["observations"] for ch in channels),strict=True):
                y=np.array([row["y"] for row in batch])
                sol,gap=witness(a,b,box,y,0.)
                err=abs(f.need(y,0.)-gap)
                check(err<1.e-7 and max(abs(b@sol-y))<=gap+1.e-8,"motion")
                limits=f.project(y,1.)
                dual=lp(np.column_stack([a,b]),np.vstack([doc["box"]["V"],box]),y,1.)
                check((limits is None)==(dual is None),"status")
                if limits is not None:
                    check(max(abs(np.asarray(limits)-dual))<1.e-6,"endpoints")
                low,high=limits if limits is not None else (np.nan,np.nan)
                check((low<=0<=high)==(gap<=1+1.e-9),"gap")
                yield dict(rr=doc["rr"],setup=setup,leads=len(channels),steps=mult,
                           start=batch[0]["start"],stop=batch[0]["stop"],gap=gap,check=err,
                           low=low,high=high,
                           exact=int(gap<=1.e-7),within=int(gap<=1+1.e-9))


def halves(rows):
    # Scoring only. Do not select or refit parameters using the chamber measurements.
    table=full_rows(rows).merge(reference(),on=["rr","start","stop"],validate="many_to_one")
    check(len(table)==26*11*10,"all visible")
    for (rr,stage),g in table.groupby(["rr","stage"]):
        ok=g[g.status=="ok"]
        check(np.allclose(ok.low_LV,ok.low_H/2) and np.allclose(ok.high_LV,ok.high_H/2),"half")
        def inside(target):
            return (ok.low_LV-1.e-6<=target)&(target<=ok.high_LV+1.e-6)
        both=inside(ok.LV_ml)&inside(ok.alternate_LV_ml)
        check((both==flag(ok.both)).all(),"paired scoring")
        yield dict(rr=rr,stage=stage,n=len(g),ok=len(ok),both=both.sum(),
                   also_H=(both&flag(ok.hit_H)).sum(),candidate=flag(ok.candidate).sum(),
                   H_pass=flag(ok.H_candidate).sum(),width=ok.width_LV.mean())


def main():
    inv=inverse_root()
    groups=read(inv/"complete.json")["groups"]
    out,nominal=[],[]
    for rr in (1,2):
        label=f"{rr}_2_nearest_archive"
        rows,doc=load_group(inv,label,groups[label])
        nominal.append(rows)
        out.extend(motion_rows(doc))
    df=pd.DataFrame(out)
    check(len(df)==330 and df.query("steps==6").exact.sum()==110,"motion count")
    ref=reference()[["rr","start","stop","external_ml"]]
    h=df.merge(ref,on=["rr","start","stop"],validate="many_to_one",how="left").external_ml
    check(h.notna().all(),"complete reference after fitting")
    df["hit"]=((df.low-1.e-6<=h)&(h<=df.high+1.e-6)).astype(int)
    df["hit_sign"]=df.hit*(1-df.within)
    df["empty"]=df.low.isna().astype(int)
    save("small_motion.csv",df)
    print(df.groupby(["rr","steps","leads"]).agg(n=("gap","size"),exact=("exact","sum"),
          within=("within","sum"),empty=("empty","sum"),hit=("hit","sum"),sign=("hit_sign","sum")))
    print("error",df.check.max())
    chamber=pd.DataFrame(halves(pd.concat(nominal,ignore_index=True)))
    save("half.csv",chamber)
    print(chamber.loc[chamber.stage.isin(["volume","join","deform","free_heart"])].to_string(index=False))


if __name__=="__main__":
    main()
