"""Factorial sign control and exchange of the two holds at fixed physical operators."""
import argparse
import numpy as np
from checks import save, require
from cycle import projections, normal, windows, free_ratio, fixed_floor


def slope(t):
    if abs(t) >= 1.-1.e-12:
        return None
    return t/(1.-abs(t))


def feasible(samples, A, bounds, tolerance):
    """Intervals of t=b/(1+abs(b)) with unrestricted soft amplitude."""
    Z, box = A[:,1:], bounds[1:]
    knots = {-1., 0., 1.}
    for x,y in Z.T:
        if x != 0:
            knots.add(np.sign(x)*y/(abs(x)+abs(y)))
    intervals=[]
    for a,b in zip(sorted(knots),sorted(knots)[1:]):
        left = projections(samples,Z,box,normal(a))-tolerance
        right = projections(samples,Z,box,normal(b))-tolerance
        if np.any(np.minimum(left,right)>1.e-10):
            continue
        up, down = right-left>1.e-12, left-right>1.e-12
        lower = max(0.,np.max(left[down]/(left[down]-right[down]), initial=0.))
        upper = min(1.,np.min(left[up]/(left[up]-right[up]), initial=1.))
        if lower <= upper+1.e-10:
            x,y = a+(b-a)*lower,a+(b-a)*upper
            if intervals and abs(x-intervals[-1][1])<1.e-9:
                intervals[-1] = (intervals[-1][0],y)
            else:
                intervals.append((x,y))
    return intervals


def choose(v,A,box):
    val,t = free_ratio(v,A,box)
    zero = feasible(v,A,box,0.)
    if zero:
        require(val < 1.e-7,"zero feasible")
        nominal=A[1,0]/A[0,0]
        u=nominal/(1+abs(nominal))
        t=min([np.clip(u,x,y) for x,y in zero],key=lambda s:abs(s-u))
    b=slope(t)
    require(b is not None, "vertical")
    B=A.copy()
    B[1,0]=A[0,0]*b
    return b, B, zero, val


def describe(intervals):
    def fmt(t):
        b=slope(t)
        return ("-inf" if t<0 else "inf") if b is None else f"{b:.9g}"
    return " ".join(f"[{fmt(i)},{fmt(j)}]" for i,j in intervals)


def run(write):
    grouped,table={},[]
    for k,label,A,box,method,c in windows():
        if method=="H6":
            grouped.setdefault(k,[]).append((label,A,box,c.mean(0)))
    for k,pair in sorted(grouped.items()):
        A, box = pair[0][1:3]
        for tag,freed in [("H6",[]),("allow_heart",[3]),("allow_lung",[1]),("allow_both",[1,3])]:
            allowed = box.copy()
            for col in freed:
                allowed[col,:]=(-.01,.01)
            means=[x[3] for x in pair]
            for i,label in enumerate([x[0] for x in pair]+["both"]):
                v = means[i] if i<2 else np.vstack(means)
                b,B,zero,opt=choose(v,A,allowed)
                err=max(fixed_floor(v,B,allowed))
                require(abs(opt-err)<1.e-6, "soft limit binds, distinguish the lower bound")
                table.append(dict(series=k,limits=tag,fit_window_s=label,original_b=A[1,0]/A[0,0],
                                  original_error=max(fixed_floor(v,A,allowed)),relaxed_zero_b=describe(zero),
                                  relaxed_5mohm_b=describe(feasible(v,A,allowed,5.)),selected_b=b,
                                  optimized_mohm=err,other_mean_mohm=max(fixed_floor(means[1-i],B,allowed))
                                  if i<2 else ""))
    save("signs.csv",table,write)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    run(parser.parse_args().write)
