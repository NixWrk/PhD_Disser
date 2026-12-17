"""VIII. Что можно различить по форме известных изменений объёма.
Содержит только синтетические данные. Электрического перевода мл в Ом нет.
"""
from pathlib import Path
import hashlib
from itertools import product
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"dynamics8"
PARAMS=tuple(product((140,175),(56,70)))
EPS=(.1,1.,3.,6.)
# Время в единицах 0,5 мс. Исключаем повтор первого момента на границе периода.
CLOCK=np.arange(0,1600,20)
OFF=np.arange(-80,81,10)
FIELDS=["B_LV_ml","B_aorta_ml","B_lung_ml"]
DIGESTS={"states":"7ca8403a4fdf6d4010e1ce59f05971279d20cb826d9d731dea683c00f2a11d55",
         "curves":"437c8620aa0febb60c6751aa6bfe9136dfec69a879f11403e36b622aa5b1c6f0"}


def load():
    for name,h in DIGESTS.items():
        b=(DATA/(name+".csv")).read_bytes().replace(b"\r\n",b"\n")
        if hashlib.sha256(b).hexdigest()!=h:raise ValueError(name)
    lookup=pd.read_csv(DATA/"states.csv")
    inputs=pd.read_csv(DATA/"curves.csv",usecols=["case","time_s",*FIELDS])
    bank={}
    for rec in lookup.itertuples():
        data=inputs[inputs.case==rec.case]
        if len(data)!=1601 or not np.allclose(data.time_s,np.arange(1601)*.0005,rtol=0,atol=1.e-12):
            raise ValueError("time")
        if max(abs(rec.target_EDV_ml-rec.EDV_ml),abs(rec.target_SV_ml-rec.SV_ml))>.001:
            raise ValueError("targets")
        arr=data[FIELDS].values[:-1].T.copy()
        if not np.isfinite(arr).all() or np.min(arr)<=0:raise ValueError("stock")
        bank[(rec.profile,int(rec.target_EDV_ml),int(rec.target_SV_ml))]=arr
    if set(bank)!={(p,e,v) for p in ("main","altered") for e,v in PARAMS}:raise ValueError("grid")
    return bank


def center(x):
    return x-x.mean(axis=-1,keepdims=True)


def view(x,shift):
    return center(x[:,(CLOCK-shift)%1600])


def candidates(bank,law):
    # В «fixed» одну форму всех трёх запасов умножаем на один и тот же масштаб УО.
    # Это искусственное линейное ограничение, без повторного решения баланса.
    if law=="fixed":
        return {("fixed",e,v):bank["main",140,70]*(v/70.) for e,v in PARAMS}
    return {k:x for k,x in bank.items() if law=="both" or k[0]==law}


def compatible(y,x,eps,free_gain):
    """Форма x: (кандидаты, каналы, моменты). Погрешность задана после центрирования."""
    if eps<=0 or y.shape!=x.shape[1:] or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("observations")
    if not free_gain:
        return np.max(np.abs(x-y),axis=(1,2))<=eps+1.e-10
    # Для каждого кандидата и канала независимо пересекаем отрезки для a>0.
    zero=np.abs(x)<1.e-12
    safe=np.where(zero,1.,x)
    u,v=(y-eps)/safe,(y+eps)/safe
    low=np.max(np.where(zero,-np.inf,np.minimum(u,v)),axis=-1)
    high=np.min(np.where(zero,np.inf,np.maximum(u,v)),axis=-1)
    ok=np.all(~zero | (np.abs(y)<=eps+1.e-10),axis=-1)
    return np.all(ok & (high>0) & (low<=high+1.e-10),axis=1)


def match(y,models,channels,lag,eps,gain):
    # Доступны только центрированные открытые ряды. Скрытого ряда в подборе нет.
    if channels not in (0,1,2) or y.shape!=(channels,80):raise ValueError("channels")
    tags,signals=models
    ix=np.array([i for i,(_,delta) in enumerate(tags) if lag or delta==0])
    if not channels:return ix
    return ix[compatible(y,signals[ix,:channels],eps,gain)]


def dictionary(models):
    tags=[];x=[]
    for key,raw in models.items():
        for dt in OFF:
            tags.append((key,int(dt)))
            x.append(view(raw,int(dt)))
    return tags,np.array(x)


def evaluate(bank):
    rows=[]
    for law in ("fixed","main","both"):
        tags,signals=dictionary(candidates(bank,law))
        models=(tags,signals[:,:2])
        for (profile,edv,sv),raw in bank.items():
            observation=view(raw,0)
            for channels,gain,lag,eps in product(range(3),(False,True),(False,True),EPS):
                if not channels and (gain or lag):continue
                indices=match(observation[:channels],models,channels,lag,eps,gain)
                pairs={tags[i][0][1:] for i in indices}
                ef={round(100*v/e,5) for e,v in pairs}
                hidden=np.max(np.abs(signals[indices,2]-observation[2]),axis=-1)
                row=dict(test=profile,edv=edv,sv=sv,model=law,channels=channels,gain_free=int(gain),
                         shift_free=int(lag),tol_ml=eps,count=len(pairs),curves=len(indices),
                         edv_count=len({e for e,v in pairs}),sv_count=len({v for e,v in pairs}),
                         ef_count=len(ef),covered=int((edv,sv) in pairs),
                         unique_correct=int(pairs=={(edv,sv)}),
                         false_single=int(len(pairs)==1 and (edv,sv) not in pairs),
                         refused=int(not pairs),answers="|".join(f"{e}/{v}" for e,v in sorted(pairs)),
                         hidden_best_ml=min(hidden,default=np.nan),hidden_worst_ml=max(hidden,default=np.nan))
                rows.append(row)
    data=pd.DataFrame(rows)
    if len(data)!=864:raise ValueError("inventory")
    return data


def summarize(data):
    keys=["test","model","channels","gain_free","shift_free","tol_ml"]
    group=data.groupby(keys,sort=True)
    if not (group.size()==4).all():raise ValueError("coverage")
    return group.agg(included=("covered","sum"),unique=("unique_correct","sum"),
             false_single=("false_single","sum"),empty=("refused","sum"),
             n_candidates=("count","sum"),worst_hidden_ml=("hidden_worst_ml","max")).reset_index()


if __name__=="__main__":
    d=evaluate(load())
    summary=summarize(d)
    d.to_csv(HERE/"trials.csv",index=False,float_format="%.10g",lineterminator="\n")
    summary.to_csv(HERE/"summary.csv",index=False,float_format="%.10g",lineterminator="\n")
    print(summary.query("test=='altered' and model=='main' and gain_free==0 and tol_ml==3").to_string(index=False))
