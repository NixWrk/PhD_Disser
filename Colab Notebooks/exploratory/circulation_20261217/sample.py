"""Participant-level exact one-sided operating characteristics. No pilot SD or patient data."""
from fractions import Fraction as F
from math import ceil, comb, log
from pathlib import Path
import csv
from scipy.stats import binom, beta
HERE=Path(__file__).resolve().parent
def boundary(n,p0,alpha):
    # Largest permitted count of failures. ppf is only a starting point at the discrete boundary.
    k=int(binom.ppf(alpha,n,1-p0))
    if binom.cdf(k,n,1-p0)>alpha:
        k-=1
    return k

def exact(n,k,p):
    p=F(str(p))
    return sum(comb(n,j)*(1-p)**j*p**(n-j) for j in range(k+1))

def minimum(p0,p1,power=.8,alpha=.05,limit=5000):
    if not (0<p0<p1<1 and 0<power<1 and 0<alpha<1):raise ValueError("probabilities")
    for n in range(1,limit+1):
        k=boundary(n,p0,alpha)
        if k<0 or binom.cdf(k,n,1-p1)<power:continue
        # Independently reject smaller n by exact rational arithmetic.
        a,b=F(str(alpha)),F(str(power))
        best=-1
        for i in range(1,n+1):
            while best+1<i and exact(i,best+1,p0)<=a:
                best+=1
            if (i<n and exact(i,best,p1)>=b) or exact(i,best,p0)>a:
                raise ArithmeticError("smaller design or size error")
        if best!=k or exact(n,k,p1)<b or exact(n,k+1,p0)<=a:
            raise ArithmeticError("threshold")
        lower=beta.ppf(alpha,n-k,k+1)
        if lower+1e-12<p0:raise ArithmeticError("coverage")
        return dict(null=p0,alternative=p1,alpha=alpha,target_power=power,
                    n=n,failures_at_most=k,success_at_least=n-k,
                    lower_if_boundary=lower,size=float(exact(n,k,p0)),power=float(exact(n,k,p1)),
                    zero_failure_n=ceil(log(alpha)/log(p0)),zero_failure_power=p1**ceil(log(alpha)/log(p0)))
    raise ValueError("outside search")
def main():
    rows=[minimum(p0,p1,pw) for p0,p1 in [(.8,.95),(.9,.95),(.9,.97),(.95,.99)]
          for pw in [.8,.9]]
    with (HERE/"sample.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:print(*[round(r[k],5) for k in ("null","alternative","target_power","n","failures_at_most","power","size","zero_failure_n","zero_failure_power")])
if __name__=="__main__":
    main()
