"""VIII, КО3.3–4. Связь между запасом крови и свойствами однородной области."""
import sys
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "physiology_20261216"))
import mixing as laws

limits = laws.limits
BLOOD = limits.ref["Blood"]
# Условные объёмы для проверки размерности. Участники и их КТ здесь не используются.
PARTS = {"soft": (0, 3000.), "fat": (4, 2000.), "arm": (0, 4000.), "lung": (1, 5000.)}
STATUS = "synthetic_only"

def effective(host, blood, f, law):
    """Модель двух составляющих для одной смеси при заданной абсолютной доле."""
    return host * math.exp(laws.value(host, blood, f, law)[0])

def matrix_rho(base, blood, fraction, law):
    """Определить свойство матрицы при заданных, независимо известных base, f, rho_b."""
    if not 0 <= fraction < 1 or min(blood, base) <= 0 or not np.isfinite([base,blood]).all():
        raise ValueError("invalid initial mixture")
    if law not in laws.LAWS:
        raise ValueError('law')
    if fraction == 0 or base == blood:
        return base
    if law == "parallel":
        inv = 1/base-fraction/blood
        if inv <= 0:
            raise ValueError("no finite positive matrix")
        result = (1-fraction)/inv
    elif law == "series":
        result = (base-fraction*blood)/(1-fraction)
    elif law == "fricke":
        # Положительный корень квадратного уравнения для ρ матрицы.
        A = (1-fraction)
        B = (2+fraction)*blood-(1+2*fraction)*base
        C = -2*(1-fraction)*base*blood
        root = math.hypot(B, math.sqrt(-4*A*C))
        result = (-2*C/(B+root)) if B >= 0 else ((root-B)/(2*A))
    else:
        raise ValueError("law")
    if result <= 0 or not math.isfinite(result):
        raise ValueError("no finite positive matrix")
    if not math.isclose(effective(result,blood,fraction,law),base,rel_tol=1.e-11):
        raise ArithmeticError("reference mismatch")
    return result

def region(B, W, rho0, law, *, index, reference=0, blood=BLOOD, deep=False):
    """Объём крови B входит в полный объём области W. Обе величины в мл."""
    b = np.asarray(B,dtype=float)
    w = np.broadcast_to(np.asarray(W,dtype=float),b.shape)
    if (b.ndim!=1 or not b.size or not isinstance(reference,(int,np.integer)) or not 0<=reference<len(b) or
        not np.isfinite([b,w]).all() or np.any((b<0)|(b>=w))):
        raise ValueError("invalid blood or tissue volume")
    if index not in (0,1,4) or (deep and index!=1):
        raise ValueError("unsupported region")
    f = b / w
    host = matrix_rho(rho0,blood,f[reference],law)
    rho = np.array([effective(host,blood,v,law) for v in f])
    lo, hi = limits.bounds("primary")[index]
    if deep:
        lo = max(lo,limits.anchor[index])
    bad = (rho<lo-1.e-12)|(rho>hi+1.e-12)
    return dict(f=f,host=host,rho=rho,dln=np.log(rho/rho0),bad=bad)

def couple(data):
    cols = {"B_"+n+"_ml" for n in (*PARTS,"aorta","LV","RV","LA","RA","sys_vein","sys_art","rest")}
    if set(data.columns)!=cols|{"time_s"} or len(data)<4:
        raise ValueError("compartments")
    t=data.time_s.to_numpy()
    values=data[sorted(cols)].to_numpy()
    if (not np.isfinite(data.to_numpy()).all() or np.min(values)<0 or
        np.ptp(values.sum(axis=1))>1.e-6 or
        not np.allclose(values[0],values[-1],rtol=0,atol=1.e-6) or
        t[0]!=0 or np.min(np.diff(t))<=0):
        raise ValueError("clock, conservation or periodicity")
    rows=[]
    series={"time_s":t}
    for reg,(idx,W) in PARTS.items():
        b=data["B_"+reg+"_ml"].to_numpy()
        for case,base in ([("reference",limits.anchor[idx]),("interior_test",11.)]
                          if reg=="lung" else [("reference",limits.anchor[idx])]):
            # Одна опора на все законы. Контроль худшего направления на нижней границе.
            r=int(np.argmin(b[:-1]))
            for law in laws.LAWS:
                ans=region(b,W,base,law,index=idx,reference=r,deep=reg=="lung")
                rho=ans["rho"]
                mask=ans["bad"][:-1]
                # Проверка вторым способом. Переменную матрицу здесь не подбираем.
                h=brentq(lambda x:effective(x,BLOOD,b[r]/W,law)-base, .01, 1.e4)
                if not math.isclose(h,ans["host"],rel_tol=1.e-10):
                    raise ArithmeticError("independent matrix root")
                rows.append(dict(region=reg,case=case,law=law,reference_index=r,
                    region_ml=W,base_blood_ml=b[r],pulse_ml=np.ptp(b[:-1]),
                    peak_ms=1000*t[int(np.argmax(b[:-1]))],base_rho=base,matrix_rho=h,
                    min_rho=min(rho[:-1]),max_rho=max(rho[:-1]),
                    range_percent=100*np.ptp(rho[:-1])/base,outside=int(mask.sum()),
                    samples=len(mask),status="outside_deep" if mask.any() else STATUS))
                if not mask.any():
                    # Не передавать функцию, нарушившую хотя бы одну границу.
                    series[reg+"_"+law+"_dln_R"]=np.log(rho/rho[0])
    return pd.DataFrame(rows),pd.DataFrame(series)

def main():
    data=pd.read_csv(HERE/"flow/demo.csv")
    out,waves=couple(data)
    for name,q in [("mixture",out),("pulse",waves)]:
        q.to_csv(HERE/(name+".csv"),index=False,float_format="%.10g",lineterminator="\n")
    print(out[["region","case","law","pulse_ml","peak_ms","range_percent","outside"]].to_string(index=False))
if __name__=="__main__":
    main()
