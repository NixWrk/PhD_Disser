"""СКТ3.2. Двусторонний отклик и различимость двух заданных состояний."""
import hashlib
from collections import defaultdict
import numpy as np
from design import save, rows, EX
from size.protocol6 import check

PRIOR="605d96a09da396a0a268032a80c4b5c3a0a17f8e46880a465a62b2c284920e09"

def compare(y_minus,y_plus,left,right,h,tolerance=1.):
    """ΔZ в мОм относительно нулевой пробы. Знаки полюсов одинаковы в обоих состояниях."""
    a,b=np.asarray(y_minus,dtype=float),np.asarray(y_plus,dtype=float)
    check(a.ndim==1 and a.shape==b.shape and a.size>0 and np.isfinite([a,b]).all(),"incomplete")
    check(np.isfinite([h,left,right,tolerance]).all() and left<0<right and h>0 and tolerance>=0,"volume")
    span=b-a
    gap=float(np.max(abs(span)))
    nominal=span/(2*h)
    realized=span/(right-left)
    left_slope=a/left
    right_slope=b/right
    # Значение прямой между двумя фактическими шагами в нуле. Для линейного отклика равно 0.
    zero=(right*a-left*b)/(right-left)
    channels=[]
    for j in range(len(a)):
        channels.append(dict(minus_mohm=a[j],plus_mohm=b[j],even_mohm=(b[j]+a[j])/2,
              odd_mohm=span[j]/2,nominal_per_ml=nominal[j],actual_per_ml=realized[j],
              negative_per_ml=left_slope[j],positive_per_ml=right_slope[j],
              zero_offset_mohm=zero[j],local_turn=int(left_slope[j]*right_slope[j]<0)))
    summary=dict(minus_ml=left,plus_ml=right,step_ml=h,tolerance_mohm=tolerance,
                 max_gap_mohm=gap,other_fits_exact=int(gap<=tolerance),
                 boxes_intersect=int(gap<=2*tolerance),positive_margin_mohm=max(gap-2*tolerance,0.))
    return channels,summary

def review():
    filename=EX/"critical_review_20261217/two_sided.csv"
    check(hashlib.sha256(filename.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==PRIOR,"previous results")
    packets=defaultdict(dict)
    for r in rows(filename):
        x=int(r["step"])
        key=(r["setup"],r["rr"],r["policy"],abs(x))
        check((x,r["lead"]) not in packets[key],"duplicate")
        packets[key][x,r["lead"]]=r
    pairs=[]
    channels=[]
    for (setup,rr,policy,h),states in packets.items():
        labels=setup.split("_")[1:]
        check(set(states)=={(x,k) for k in labels for x in (-h,h)},"paired comparison")
        def vector(x,key):
            return np.array([float(states[x,k][key]) for k in labels])
        a,b=[vector(x,"direct") for x in (-h,h)]
        for x in [-h,h]:
            check(np.array_equal(vector(x,"opposite"),vector(-x,"direct")),"counterpart")
        low,high=[vector(x,"actual_step") for x in (-h,h)]
        check(np.ptp(low)==np.ptp(high)==0,"shared volume")
        vals,summary=compare(a,b,low[0],high[0],h)
        tag=dict(source="V",setup=setup,rr=rr,policy=policy)
        for k,r in zip(labels,vals,strict=True):
            for name in ("odd","even"):
                check(abs(float(states[h,k][name])-r[name+"_mohm"])<1.e-8,"symmetry")
            channels.append(dict(**tag,lead=k,step_ml=h,**r))
        pairs.append(dict(**tag,**summary))
    return pairs,channels

if __name__=="__main__":
    pairs,channels=review()
    save("pairs_V.csv",pairs)
    save("channels_V.csv",channels)
