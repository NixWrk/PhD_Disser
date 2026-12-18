"""СКТ3.4а. Сопоставление завершённых VI и VII до замены сеток."""
from pathlib import Path
import json, hashlib, sys
import pandas as pd
import numpy as np


def gap(x):
    # Оси массива соответствуют каналам, объёмам и смещениям.
    assert x.shape[1:]==(3,5) and np.isfinite(x).all()
    d=np.abs(x[:,0,:,None]-x[:,2,None,:])
    worst=d.max(axis=0)
    fixed=worst[2,2]
    single=d.min(axis=(1,2)).max()
    i,j=np.unravel_index(worst.argmin(),worst.shape)
    free=worst[i,j]
    assert single<=free<=fixed
    return dict(fixed=fixed,free=free,single=single,z_minus=(i-2)/4,z_plus=(j-2)/4,
                gain=single<=2<free,lost=free<=2<fixed,common=worst.diagonal().min())


def verify(folder,field):
    s=json.loads((folder/"summary.json").read_bytes())
    for name,h in s[field].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==h
    return s


def study(a,b):
    six=verify(a,"tables")
    seven=verify(b,"hashes")
    assert set(six["held"])==set(seven["blocked"]) and len(six["held"])==400
    v=pd.read_csv(a/"responses.csv")
    v=v[(v.held==0)&v.role.isin(["main","numerical_control"])]
    c=pd.read_csv(b/"contrasts.csv")
    c=c[c.role.isin(["main","numerical_control"])]
    assert set(c.batch_id)==set(v.batch_id) and v.batch_id.nunique()==1312
    axes=["batch_id","lead"]
    ref=v.pivot(index=axes,columns="step_ml",values="dz_mohm").sort_index()
    shared=c[c.z_mm==0].pivot(index=axes,columns="dh_ml",values="direct_mohm").sort_index()
    assert ref.index.equals(shared.index) and (ref[shared.columns]-shared).abs().max().max()<1.e-7
    rows=[]
    for key,u in c.sort_values(axes+["dh_ml","z_mm"]).groupby("batch_id",sort=False):
        leads=u.lead.unique()
        assert len(u)==15*len(leads)
        assert np.array_equal(u.dh_ml.values.reshape(-1,15),np.tile(np.repeat([-6,0,6],5),(len(leads),1)))
        assert np.array_equal(u.z_mm.values.reshape(-1,5),np.tile(np.arange(-2,3)/4,(3*len(leads),1)))
        rec=u.iloc[0][["set_id","anchor","policy","role","level","points"]].to_dict()
        rec.update(batch_id=key,person=key[:2],leads=" ".join(leads),channels=len(leads))
        for h in (3,6,12,24):
            rec["v"+str(h)]=abs(ref.loc[key,h]-ref.loc[key,-h]).max()
        x=u.direct_mohm.values.reshape(-1,3,5)
        rec.update(gap(x))
        assert abs(rec["v6"]-rec["fixed"])<2.e-7
        rows.append(rec)
    df=pd.DataFrame(rows)
    out=Path(__file__).parent/"private"
    out.mkdir(exist_ok=True)
    df.to_csv(out/"study.csv",index=False)
    variant=["set_id","anchor","policy"]
    assert df.groupby(variant).size().eq(4).all()
    t=df[df.role=="main"]
    assert len(t)==328 and not t.duplicated(variant).any()
    for _,q in t.groupby("person"):
        print(q.person.iloc[0],len(q),q.set_id.nunique(),[(col,int((q[col]>2).sum())) for col in
              ("v3","v6","v12","v24","common","free","single")],q.gain.sum())
    print(t.groupby("channels")[["gain","lost"]].agg(["size","sum"]))
    for col in ("fixed","free"):
        for fields,tab in [(variant,df),(["set_id","anchor"],t),(["set_id","policy"],t[t.person!="U3"]),(["set_id"],df)]:
            k=tab.groupby(fields)[col].agg(["min","max"])
            print(col,fields,len(k),int((k["min"]>2).sum()),int((k["max"]<=2).sum()),int(((k["min"]<=2)&(k["max"]>2)).sum()))
    print("uncertainty",abs(v.actual_ml-v.step_ml).max(),abs(c.actual_ml-c.dh_ml).max())
    g=pd.read_csv(b/"gaps.csv")
    g=g[(g.role=="main")&(g.dh_ml!=0)&(g.z_mm!=0)]
    print("joint",len(g),g.changed_overlap.sum(),g.changed_additive.sum(),g.tolerance_mohm.unique())
    q=c[(c.role=="main")&(c.dh_ml!=0)&(c.z_mm!=0)]
    print("joint by lead",len(q),q.sign_flip.sum(),q[["interaction_mohm","error_mohm"]].abs().quantile([.5,.95,1]))
    f=pd.read_csv(b/"curvature.csv")
    f=f[(f.role=="main")&((f.step==.5)|(f.step==.02))]
    single=c[(c.role=="main")&c.set_id.str.contains("_S_")]
    s=single[(single.dh_ml==6)&(single.z_mm==0)].set_index(axes).direct_mohm
    z=single[(single.dh_ml==0)&(single.z_mm==.5)].set_index(axes).direct_mohm
    fc=f[f.set_id.str.contains("_S_")].copy()
    fc["plus"]=fc.even_mohm+fc.slope*fc.step
    w=fc.pivot(index=axes,columns="axis",values="plus").assign(z_mm=z,size_ml=s)
    assert w.notna().all().all() and len(w)==len(s)
    print("single",len(w),w.abs().gt(w.size_ml.abs(),axis=0).sum().to_dict())
    w.to_csv(out/"movement.csv")
    multi=t[t.channels>1]
    print("added channels",len(multi),sum(multi.free-multi.single>1.e-8),max(multi.free-multi.single))
    w=c[(c.role=="main")&c.dh_ml.eq(6)].pivot(index=axes,columns="z_mm",values="direct_mohm")
    for threshold in (0,1):
        print("reversal",threshold,len(w),sum((w.min(axis=1)<-threshold)&(w.max(axis=1)>threshold)))
    both=c[c.dh_ml.ne(0)&c.z_mm.ne(0)]
    span=both.groupby(variant+["dh_ml","z_mm","lead"]).direct_mohm.agg(np.ptp)
    print("span",span.quantile([.50,.95,1.]))
    print("solos",t[t.leads.isin(["T3","R100","R200"])].groupby(["person","leads"])[["fixed","free"]].agg(["min","max"]).round(3))
    checks=pd.read_csv(a/"checks.csv")
    print(checks.groupby(["kind","within"]).agg(dict(ratio=["size","max"],sign_disagreements="sum",
                                               max_dz_mohm="max",max_z_ohm="max")))
    for _,pair in checks[checks.sign_disagreements>0].iterrows():
        x,y=(ref.loc[pair[k]] for k in ("first","second"))
        sign=(x*y<0)
        assert sign.to_numpy().sum()==pair.sign_disagreements
        assert np.max(np.where(sign,np.maximum(abs(x),abs(y)),0))<.00038
    print(t[t.leads.isin(["A","T4","B140"])].groupby(["person","leads"])[["fixed","free"]].agg(["min","max"]).round(3))


if __name__=="__main__":
    assert __debug__
    study(*map(Path,sys.argv[1:]))
