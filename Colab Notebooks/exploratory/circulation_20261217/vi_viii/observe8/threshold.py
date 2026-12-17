"""КО3.7. Порог для второго наблюдения после отбора по первому."""
from pathlib import Path
import numpy as np
import pandas as pd
if __package__:
    from . import observe as o
else:
    import observe as o


def mismatch(y, x, free):
    if not free:
        return np.max(np.abs(x-y),axis=(1,2))
    # Нижняя граница допуска для совместимости при a>0, включая предел a→0.
    lo=np.zeros(len(x))
    hi=np.full(len(x),np.max(np.abs(y))+1.)
    for _ in range(44):
        mid=(lo+hi)*.5
        a=x[:,0,:]
        b=y[0]
        zero=np.abs(a)<1.e-12
        safe=np.where(zero,1.,a)
        u,v=(b-mid[:,None])/safe,(b+mid[:,None])/safe
        low=np.max(np.where(zero,-np.inf,np.minimum(u,v)),axis=1)
        high=np.min(np.where(zero,np.inf,np.maximum(u,v)),axis=1)
        ok=np.all(~zero | (np.abs(b)<=mid[:,None]),axis=1) & (high>0) & (low<=high)
        hi=np.where(ok,mid,hi)
        lo=np.where(ok,lo,mid)
    return hi


def evaluate(bank):
    rows=[]
    for law in ("main","both"):
        tags,signals=o.dictionary(o.candidates(bank,law))
        for (profile,edv,sv),raw in bank.items():
            observation=o.view(raw,0)
            for free in (False,True):
                iv=o.match(observation[:1],(tags,signals[:,:1]),1,True,3.,free)
                costs=mismatch(observation[1:2],signals[:,1:2],free)
                for independent in (False,True):
                    for e,v in o.PARAMS:
                        keys={tags[i][0] for i in iv if tags[i][0][1:]==(e,v)}
                        eligible=[i for i in (range(len(tags)) if independent else iv) if tags[i][0] in keys]
                        best=min(eligible,key=lambda j:costs[j],default=None)
                        rows.append(dict(test=profile,edv=edv,sv=sv,model=law,gain_free=int(free),
                            independent=int(independent),candidate_edv=e,candidate_sv=v,correct=int((e,v)==(edv,sv)),
                            eligible=int(bool(keys)),bound_ml=costs[best] if best is not None else np.nan,
                            lag_aorta_ms=tags[best][1]*.5 if best is not None else np.nan))
    return pd.DataFrame(rows)


if __name__=="__main__":
    d=evaluate(o.load())
    d.to_csv(o.HERE/"threshold.csv",index=False,float_format="%.10g",lineterminator="\n")
    print(d.query("eligible==1 and test=='main' and model=='main' and gain_free==0 and correct==0")
          [["edv","sv","candidate_edv","candidate_sv","independent","bound_ml","lag_aorta_ms"]].to_string(index=False))
