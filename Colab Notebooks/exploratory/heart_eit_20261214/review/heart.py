"""Recheck sign diagnostic with all available Q4096 Scorpion 3-D matrices."""
import argparse
import numpy as np
from checks import save, require
from cycle import windows, fixed_floor
from signs import choose, slope


def endpoints(v,A,box):
    # At phase zero delta=0 by definition. Never use free endpoint states there.
    y = np.vstack([w[1:] for w in v])
    errors = fixed_floor(y,A,box)
    ends = np.stack([fixed_floor(y-h*A[:,3], A[:,:3], box[:3]) for h in box[3]])
    require(np.all(ends>=errors-1e-6),"nested sets")
    return dict(n=len(y), error_max_mohm=errors.max(),
                possible_exact=np.sum(errors<1.e-7), possible_at5=np.sum(errors<=5.0000001),
                both_ends_exact=np.sum(ends.max(axis=0)<1.e-7),
                both_ends_at5=np.sum(ends.max(axis=0)<=5.0000001),
                heart_range_mohm=abs(A[0,3])*(box[3,1]-box[3,0]))


def tests(k,op,v,A,box,rho):
    nominal=A[1,0]/A[0,0]
    info = dict(series=k,operator=op,rho_S=rho[0],rho_L=rho[1],rho_H=rho[3],b_3D=nominal)
    joint=np.vstack(v)
    b,B,zeros,lower = choose(joint,A,box)
    variants=[("original",A),("joint",B)]
    if len(zeros)==1 and all(slope(x) is not None for x in zeros[0]):
        mid=A.copy()
        mid[1,0]=A[0,0]*np.mean([slope(x) for x in zeros[0]])
        variants.append(("mid",mid))
    for j in (0,1):
        a,test,_,floor=choose(v[j],A,box)
        other=max(fixed_floor(v[1-j],test,box))
        variants.append((f"window_{j+1}",test))
        info[f"fit_{j+1}"]=max(fixed_floor(v[j],test,box))
        info[f"transfer_from_{j+1}"]=other
    for name,C in variants:
        yield dict(**info, variant=name, b_test=C[1,0]/C[0,0],
                   minimum_relaxed_mohm=lower, **endpoints(v,C,box))


def run(write):
    waves, table = {}, []
    for k,label,A,box,method,c in windows():
        if method=="H6":
            waves.setdefault(k,[]).append(c.mean(axis=0))
    import sources as src
    for k,sets,_,_,_ in src.operators().values():
        picked = [(name, g) for (name,q),g in sets.items() if q==4096]
        require(len(picked)==7,"Q4096 matrices")
        for name,group in sorted(picked,key=lambda z:z[0]):
            ref=group[src.tr.CASES[0]]
            rho=ref["rho_ohm_m"]
            A=1000*src.matrix(ref)[:2]
            box=src.bounds(rho,src.SCALES["uniform"])
            table.extend(tests(k,name,waves[k],A,box,rho))
        ref=sets["inhale",4096][src.tr.CASES[0]]
        A=1000*src.matrix(ref)[:2]
        rho=ref["rho_ohm_m"]
        box=src.bounds(rho,src.SCALES["uniform"])
        box[1]=(-.01,.01)
        table.extend(tests(k,"diagnostic_free_lung",waves[k],A,box,rho))
    save("heart.csv",sorted(table,key=lambda r:(r["series"],r["operator"],r["variant"])),write)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    run(parser.parse_args().write)
