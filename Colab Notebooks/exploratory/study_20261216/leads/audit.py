"""Check directional order and signed regional contributions separately from total soft tissue."""
from collections import Counter
import numpy as np
from inputs import ES, PARTS, REF, RUNS, require, table


def order_counts(groups):
    counts = Counter()
    for g in groups:
        if len(g.names)!=2:
            continue
        for obs in g.data:
            ratio = obs[1,1:5] / obs[0,1:5]
            require(np.all(ratio>0) and len(set(ratio))==4, "ambiguous slope")
            relative = (obs[1,1:5]/obs[1,0]) / (obs[0,1:5]/obs[0,0])
            require(np.array_equal(np.argsort(relative),np.argsort(ratio)), "slope order")
            order = "".join("SFLH"[i] for i in np.argsort(ratio))
            counts[g.source,g.base,order] += 1
    return [dict(series=series,setup=setup,increasing_second_over_first=order,states=n)
            for (series,setup,order),n in sorted(counts.items())]


def regions(one,three,chest):
    archive = {(x["subject"],"A_T"+x["tepc"],x["channel"]): x for x in
               table(ES/"paired/paired_fields.csv") if x["mode"]=="active" and x["level"]=="2"}
    raw = {(x["subject"],x["leads"],x["channel"]): x for x in
           table(RUNS[0]/"factors_fields.csv","I/factors_fields.csv") if x["mode"]=="base"}
    for g in one+three+chest:
        if g.case!=REF:
            continue
        for j,k in enumerate(g.names):
            if g.source=="III":
                vec = g.details[-1,j,:5]
            else:
                q = (raw[g.subject,"+".join(g.names),k] if g.source=="I" else
                     archive[g.subject,"_".join(g.names),"arm" if k=="A" else "tepc"])
                vec = np.array([float(q[t]) for t in PARTS[:5]])
            np.testing.assert_allclose(sum(vec),g.last[j,1],rtol=1e-10,atol=1e-10)
            yield dict(g.key, channel=k, **{k+"_ohm":x for k,x in zip(PARTS[:5],vec,strict=True)},
                       arms_ohm=sum(vec[:3]),sum_soft_ohm=sum(vec))
