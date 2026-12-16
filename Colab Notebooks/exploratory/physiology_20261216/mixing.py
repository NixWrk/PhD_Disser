"""Audit published mixture equations. No coupling to a subject or electric solver."""
import csv
import io
import math
from pathlib import Path
import sys
from itertools import product

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"scorpion_20261214"))
import limits

PAPERS = [
    # Key, page, host and blood in ohm m, added and total volume in ml, reported result.
    ("RWJBGX2U",998,12.,1.5,40.,3200.,11.68),
    ("WJSNE5ZQ",1394,15.,1.54,63.,2700.,14.24),
]
TISSUES = {"S":0,"L":1,"F":4}
LAWS = ("parallel","fricke","series")


def ratio(host, blood):
    if not all(math.isfinite(x) and x>0 for x in (host,blood)):
        raise ValueError("positive resistivities required")
    return host/blood


def value(host,blood,x,law="fricke"):
    """Host means the original effective region. x replaces a fraction of that region."""
    if not math.isfinite(x) or not 0<=x<=1:
        raise ValueError("replacement outside [0,1]")
    r=ratio(host,blood)
    if law=="parallel":
        return -math.log1p(x*(r-1)),1-r
    if law=="series":
        return math.log1p(x*(1/r-1)),1/r-1
    if law!="fricke":
        raise ValueError("law")
    q=(r-1)/(r+2)
    return math.log1p(-q*x)-math.log1p(2*q*x),-3*q


def fricke_fraction(host,blood,target):
    r=ratio(host,blood)
    if r==1 or not min(host,blood)<=target<=max(host,blood):
        raise ValueError("no unique admissible amount")
    return (host-target)/(host+2*target)*(r+2)/(r-1)


def reproduce():
    for key,page,host,blood,added,total,reported in PAPERS:
        x=added/total
        change,slope=value(host,blood,x)
        computed=host*math.exp(change)
        # Re-evaluate the equation in conductivity form to check units and direction.
        a=1/computed
        b=1/host
        c=1/blood
        residual=(a-b)/(a+2*b)-x*(c-b)/(c+2*b)
        if abs(residual)>1.e-14 or abs(fricke_fraction(host,blood,computed)*total-added)>1.e-9:
            raise ValueError("algebra")
        yield dict(key=key,page=page,rho0=host,rho_b=blood,added_ml=added,total_ml=total,x=x,
                   target=reported,computed=computed,error_ohm_m=computed-reported,
                   equivalent_ml=fricke_fraction(host,blood,reported)*total,equation_residual=residual)


def contrast():
    """Only math benchmarks. A positive x outside the profile never becomes a field input."""
    blood=limits.ref["Blood"]
    for k,law,x in product(TISSUES, LAWS, (0.,.0001,.001,.01)):
        i=TISSUES[k]
        host=limits.anchor[i]
        change,slope=value(host,blood,x,law)
        actual=host*math.exp(change)
        lower,upper=limits.bounds()[i]
        if k=="L":
            lower=max(lower,host)
        yield dict(region=k,law=law,replaced_ml_L=1000*x,base_ohm_m=host,blood_ohm_m=blood,
                   derivative=slope,log_change=change,linear=slope*x,residual=change-slope*x,
                   delta_percent=100*math.expm1(change),rho1_ohm_m=actual,
                   inside_reference=int(lower<=actual<=upper),role="mathematical_control")


def equivalent():
    blood=limits.ref["Blood"]
    for k,i in TISSUES.items():
        host=limits.anchor[i]
        h=-.001
        goal=host*math.exp(h)
        x=fricke_fraction(host,blood,goal)
        yield dict(region=k,dlogrho=h,delta_ohm_m=goal-host,
                   fricke_replaced_ml_L=x*1000,lower_bound_violation=k=="L")


def tables():
    for name,fn in [("papers",reproduce),("contrast",contrast),("equivalent",equivalent)]:
        rows=list(fn())
        buf=io.StringIO()
        out=csv.DictWriter(buf,fieldnames=rows[0],lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k:f"{v:.12g}" if isinstance(v,float) else v for k,v in row.items()})
        yield HERE/(name+".csv"),buf.getvalue()


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise SystemExit("use --write or no arguments")
    for path,text in tables():
        if sys.argv[1:]:
            path.write_text(text,encoding="utf-8",newline="")
        if path.read_text(encoding="utf-8")!=text:
            raise ValueError(path.name)
        print(path.name,len(text.splitlines())-1)
