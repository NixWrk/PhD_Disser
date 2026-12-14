"""Small linear systems. Physical matrix in ohm, LP measurement constraints in mOhm."""
import numpy as np
from scipy.optimize import linprog


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def projection(A, D, ell):
    # No normalisation of channels. D contains the physical scales (logs, optionally ml).
    B = np.asarray(A)*D
    f = D*ell
    check(np.all(D>0) and np.isfinite(B).all(), "bad scales or operator")
    _, s, vt = np.linalg.svd(B, full_matrices=True)
    rank = int(np.sum(s > np.finfo(float).eps*max(B.shape)*s[0]))
    null = vt[rank:].T @ (vt[rank:] @ f)
    row = f-null
    q = np.linalg.lstsq(B.T, f, rcond=None)[0]
    np.testing.assert_allclose(q@B, row, rtol=0, atol=2e-10*max(1.,np.linalg.norm(f)))
    np.testing.assert_allclose(B@null, 0., atol=1e-12*max(1.,np.linalg.norm(B)*np.linalg.norm(f)))
    norm = np.linalg.norm(f)
    return dict(rank=rank, nullity=len(f)-rank, cond=s[0]/s[rank-1] if rank else None,
                singular=s, q=q, f=f, row=row, null=null, ell_measured=row/D,
                row_ratio=np.linalg.norm(row)/norm if norm else None,
                null_ratio=np.linalg.norm(null)/norm if norm else None,
                gain_l2=np.linalg.norm(q), gain_l1=np.abs(q).sum())


def solve(c, A, y, error, bounds):
    """Minimise c*z over the given box and a set of exact or bounded observations."""
    exact = np.all(error == 0)
    args = (dict(A_eq=A, b_eq=y) if exact else
            dict(A_ub=np.vstack([A,-A]), b_ub=np.r_[y+error,-y+error]))
    res=linprog(c, bounds=bounds, method="highs", **args,
                options={"dual_feasibility_tolerance":1e-9, "primal_feasibility_tolerance":1e-9})
    if res.status == 2:
        return None
    check(res.success,res.message)
    check(np.max(abs(A@res.x-y)-error)<1e-7, "failed substitution")
    check(np.all(res.x >= bounds[:,0]-1e-9) and np.all(res.x <= bounds[:,1]+1e-9), "box violation")
    return res.x


def noise_floor(A, D, box, y, weights):
    """Smallest input infinity tolerance for a measured contrast, in mOhm."""
    M=1000*A*D
    b=box/D[:,None]
    res=linprog(np.r_[np.zeros(len(D)),1.], A_ub=np.c_[np.vstack([M,-M]),-np.tile(weights,2)],
                b_ub=np.r_[y,-y],bounds=np.vstack([b,[0,None]]),method="highs")
    check(res.success,res.message)
    np.testing.assert_allclose(np.max(abs(M@res.x[:-1]-y)/weights),res.fun,atol=1e-7)
    return float(res.fun)


def interval(A, D, box, ell, y, eps, weights):
    """Conditional extrema and actual feasible states. y and eps in mOhm."""
    M=1000*A*D
    f=ell*D
    cost=f/(np.linalg.norm(f) or 1.)
    z1=solve(cost,M,y,eps*weights,box/D[:,None])
    if z1 is None:
        return None
    z2=solve(-cost,M,y,eps*weights,box/D[:,None])
    return certificate(A,ell,z1*D,z2*D,y,eps,weights)


def diameter(A, D, box, ell, eps, weights):
    """Largest target separation with some common datum, not a fit to a record."""
    M=1000*A*D
    f=ell*D
    spans=(box[:,1]-box[:,0])/D
    d=solve(-f/(np.linalg.norm(f) or 1.),M,np.zeros(len(A)),2*eps*weights,np.c_[-spans,spans])
    middle=box.mean(1)
    return certificate(A,ell,middle-D*d/2,middle+D*d/2,1000*A@middle,eps,weights)


def certificate(A,ell,x1,x2,y,eps,weights):
    p1,p2=(1000*(A@x) for x in (x1,x2))
    error=max(np.max(abs(p1-y)/weights),np.max(abs(p2-y)/weights))
    check(error <= eps+1e-7 and ell@(x2-x1)>=-1e-11, "bad pair")
    return dict(low=ell@x1,high=ell@x2,width=ell@(x2-x1),x_low=x1,x_high=x2,
                y_mohm=y,p_low_mohm=p1,p_high_mohm=p2,max_error_mohm=error,
                separation_mohm=np.max(abs(p2-p1)))


def serial(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def necessary_scale(A, y, physical_box):
    """Lower bound on max |log change|. No pulse-scale assumption here."""
    n=A.shape[1]
    c=np.r_[np.zeros(n),1.]
    res=linprog(c,A_eq=np.c_[A*1000,np.zeros(len(y))],b_eq=y,
                A_ub=np.c_[np.vstack([np.eye(n),-np.eye(n)]),-np.ones(n*2)],
                b_ub=np.zeros(2*n),bounds=np.vstack([physical_box,[0,None]]),method="highs")
    if res.status==2:
        return None
    check(res.success,res.message)
    np.testing.assert_allclose(1000*A@res.x[:n],y,atol=1e-7,rtol=0)
    return res.fun


def support(A, y, box, col=0):
    # A two-row contrast chosen to cancel column col. Its support gives a
    # dual lower bound on error, independent of the primal LP solver.
    b=A[1,col]/A[0,col]
    u=np.array([-b,1.])
    d=1000*(u@A)
    v=u@y
    endpoints=d[:,None]*box
    low,high=endpoints.min(1).sum(),endpoints.max(1).sum()
    bound=max(low-v,v-high,0)/(1+abs(b))
    return dict(b=b,value=v,minimum=low,maximum=high,needed=bound)
