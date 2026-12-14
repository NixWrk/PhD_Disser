"""Two explicit solutions of the same sampled 004 waves, per participant and hold."""
import argparse
import numpy as np
from checks import HERE, require, rows, save
from cycle import windows


def decompose(y,A,box,heart):
    M = A[:,:3]
    rhs = y-heart[:,None]*A[:,3]
    require(np.linalg.matrix_rank(M)==2,"rank")
    action = np.linalg.lstsq(M, rhs.T, rcond=None)[0].T
    # The remaining degree of freedom is an affine line along n. Intersect
    # the three coordinate bounds and take the point closest to the origin.
    n = np.cross(M[0],M[1])
    n /= np.linalg.norm(n)
    lo, hi = np.full(len(y),-np.inf), np.full(len(y),np.inf)
    for i,ni in enumerate(n):
        if abs(ni)<1e-14:
            continue
        uv = (box[i]-action[:,i,None])/ni
        lo=np.maximum(lo,uv.min(1))
        hi=np.minimum(hi,uv.max(1))
    require(np.all(lo<=hi+1e-10),"intersection empty")
    values = np.c_[action+np.clip(0.,lo,hi)[:,None]*n,heart]
    require(np.all(values>=box[:,0]-1e-10) and np.all(values<=box[:,1]+1e-10),"bounds")
    np.testing.assert_allclose(values@A.T,y,atol=1.e-8,rtol=0.)
    return values


def run(write):
    seen, report = {}, []
    for k,label,A,limits,method,beats in windows():
        if method=="H6":
            seen.setdefault(k,[]).append((label,beats.mean(axis=0)))
    import sources as src
    ref = rows(HERE/"heart.csv")
    cases = {"EIT_JUL_L":("m2p5_l10","original"),"EIT_SEP1_M":("m3_l10","mid")}
    for k,groups,_,_,_ in src.operators().values():
        tag, variant=cases[k]
        row, = [r for r in ref if (r["series"],r["operator"],r["variant"])==(k,tag,variant)]
        m=groups[tag,4096][src.tr.CASES[0]]
        A=1000.*src.matrix(m)[:2]
        bounds=src.bounds(m["rho_ohm_m"],src.SCALES["uniform"])
        if variant=="mid":
            A[1,0]=A[0,0]*float(row["b_test"])
        np.testing.assert_allclose(A[1,0]/A[0,0],float(row["b_test"]),atol=1e-9)
        for label,y in seen[k]:
            np.testing.assert_allclose(y[0],0.,atol=1.e-12)
            h=.01*np.sin(np.pi*np.arange(len(y))/len(y))**2
            x0=decompose(y,A,bounds,np.zeros_like(h))
            x1=decompose(y,A,bounds,h)
            np.testing.assert_allclose(x1[0],0.,atol=1e-12)
            np.testing.assert_allclose(x0[0],0.,atol=1e-12)
            x=np.stack((x0,x1))
            report.append(dict(series=k,window_s=label,operator=tag,ratio=variant,n=len(y),
                               max_abs_error_mohm=np.max(np.abs(x@A.T-y)),
                               max_pair_disagreement_mohm=np.max(np.abs((x1-x0)@A.T)),
                               min_bound_margin=min((x-bounds[:,0]).min(),(bounds[:,1]-x).min()),
                               max_change_T_heart_mohm=np.max(np.abs(A[0,3]*h)),
                               **{f"max_abs_{s}":abs(x[:,:,i]).max() for i,s in enumerate("SLFH")}))
    save("witness.csv",sorted(report,key=lambda r:(r["series"],int(r["window_s"].split("-")[0]))),write)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    run(parser.parse_args().write)
