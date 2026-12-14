"""Check finite optimal ratios from cycle.csv in a more restrictive problem."""
import argparse
import numpy as np
from checks import HERE, rows, save, require
from cycle import windows, fixed_floor


def run(write):
    known = {(r["series"],r["method"],r["limits"]):r for r in rows(HERE/"cycle.csv")
             if r["window_s"]=="both" and r["sample"]=="mean"}
    acc = {}
    for k, _, A, box, method, c in windows():
        acc.setdefault((k,method),[]).append((A,box,c.mean(0)))
    table = []
    for (k,m),group in sorted(acc.items()):
        A, box = group[0][:2]
        means = np.vstack([v for _,_,v in group])
        for tag in ("H6","sym1","sym2","sym5"):
            prev = known[k,m,tag]
            b = prev["one_minimizing_b"]
            original = float(prev["fixed_floor_max_mohm"])
            allowed = box if tag=="H6" else np.tile([-.01,.01],(4,1))*int(tag[-1])
            relaxed = float(prev["free_b_floor_mohm"])
            if b=="vertical":
                # Cannot be obtained by changing the second entry alone.
                val = ""
            else:
                test = A.copy()
                test[1,0] = float(b)*A[0,0]
                val = max(fixed_floor(means, test, allowed))
                require(val+1e-5>=relaxed, "nested")
            table.append(dict(series=k,method=m,limits=tag,original_mohm=original,b=b,
                              relaxed_mohm=relaxed,returned_soft_bound_mohm=val))
    save("finite.csv",table,write)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    run(parser.parse_args().write)
