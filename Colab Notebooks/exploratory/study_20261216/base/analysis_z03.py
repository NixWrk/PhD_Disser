"""Z03. Algebraic checks only, no field or inverse solver."""
from itertools import product
import numpy as np
from readings import check, index
from reference import ANCHOR


def circle(m, x):
    """For observed arm modulus x find all possible second moduli, both own-normalized."""
    a,b,c,d = m
    check(a>x>0 and b>0 and c*d!=0, "circle requires x in (0,A), nonzero cross responses")
    h = b-a*c*d/(a*a-x*x)
    r = abs(c*d)*x/(a*a-x*x)
    lo, hi = abs(abs(h)-r), abs(h)+r
    # The real endpoints give the same extrema, checked without the centre formula.
    ends = sorted([abs(b+c*d/(v-a)) for v in (x,-x)])
    check(np.allclose(ends,[lo,hi],rtol=1e-12,atol=1e-12),"circle endpoints")
    return lo,hi


def gap(m, x, y):
    lo,hi = circle(m,x)
    return max(0.,lo-y,y-hi)


def phase_defect(m, arm, other):
    """Conditional hypothesis of reported complex impedance relative to each drive."""
    a,b,c,d = m
    v = [r["BEI"]*np.exp(1j*np.deg2rad(r["BPH_deg"])) for r in (arm,other)]
    return min(abs((v[0]-a)*(w-b)-c*d) for w in (v[1],v[1].conjugate()))


def cross_checks(data, bank):
    out = []
    for trial,(ref,variants) in bank.items():
        family = list(variants.values())
        arm, other = sorted([r for r in data if r["trial"]==trial],key=lambda r:r["lead"]!="A")
        check(arm["lead"]=="A" and other["lead"]!="A" and arm["ch"]!=other["ch"],"port labels")
        a,b,c,d = ref
        x,y = arm["BEI"],other["BEI"]
        lo,hi = circle(ref,x)
        groups = [[v for key,v in variants.items() if key[:2]==tag]
                  for tag in product((1,2),("fresh","inherit"))] if len(family)>1 else [family]
        check(variants[ANCHOR]==ref and (len(family)==1 or
              (len(family)==120 and all(len(g)==30 for g in groups))),"variants")
        def minimum(items):
            return min(gap(m,x,y) for m in items)
        def number(items):
            return sum(gap(m,x,y)<=1e-9 for m in items)
        direct_gap = gap(ref,x,y)
        # For arbitrary phases, the magnitude identity alone is necessary.
        prod = abs((a-x)*(b-y)/(c*d))
        check(prod<=1+1e-10 or direct_gap>0, "triangle bound")
        out.append(dict(trial=trial,other=other["lead"],n=len(family),
                        A=a,B=b,C_A=c,C_B=d,x=x,y=y,ratio_distortion=a*y/(b*x),
                        e_common=100*(x*b/a/y-1),e_swap_A=a-y,e_swap_B=b-x,
                        min_current_ratio=(a-x)/abs(c),max_current_ratio=(a+x)/abs(c),
                        product_ratio=prod,lo=lo,hi=hi,gap=direct_gap,
                        complex_defect_ohm2=phase_defect(ref,arm,other),
                        min_gap_all=minimum(family),
                        min_gap_L2_fresh=minimum(groups[2]) if len(groups)>1 else "",
                        hits_L1_fresh=number(groups[0]) if len(groups)>1 else "",
                        hits_L1_inherit=number(groups[1]) if len(groups)>1 else "",
                        hits_L2_fresh=number(groups[2]) if len(groups)>1 else "",
                        hits_L2_inherit=number(groups[3]) if len(groups)>1 else ""))
    return out


def contrasts(data):
    tab = index(data,"subject","pose","record","lead")
    out = []
    for u in ("U1","U2"):
        for size in ("60","100","140","200"):
            lead,rec = "R"+size,"back_arm_"+size
            line = dict(subject=u,mm=size)
            for k,ch in [("A","A"),("R",lead)]:
                s,l = [tab[u,pose,rec,ch] for pose in ("seated","lying")]
                for field in ("BEI","BPH_deg","CE"):
                    line[k+"_"+field] = l[field]-s[field]
                line[k+"_pct"] = 100*(l["BEI"]/s["BEI"]-1)
            repeat = tab.get((u,"seated","bilateral_"+size,lead))
            check(bool(repeat)==((u,size)!=("U2","60")), "right comparison")
            for field in ("BEI","BPH_deg","CE"):
                line["bilateral_"+field] = repeat[field]-s[field] if repeat else ""
            out.append(line)
    return out


def transfer(rows):
    """Use whole trials, never split cycles. Only a diagnostic gain is transferred."""
    keys = index(rows,"trial","ch")
    core = [r for r in rows if r["model"]=="III"]
    train = [r for r in rows if r["trial"].startswith("U2_unspecified")]
    cases = []
    for test in core:
        name, ch = test["trial"], test["ch"]
        if "unspecified" in name:
            continue
        same_lead = test["lead"]
        other = [r for r in core if r["trial"][:2]!=name[:2] and
                 "unspecified" not in r["trial"] and r["lead"]==same_lead]
        candidate = [r for r in train if r["ch"]==ch]
        check(len(other)==(4 if ch==2 else 2) and len(candidate)==6 and
              all(r["trial"]!=name for r in other+candidate), "split")
        y = test["BEI"]
        entry = dict(trial=name,lead=same_lead,ch=ch,BEI=y)
        # A fair within-November comparison uses the identical held-out person in both methods.
        pooled = [r for r in core if r["trial"][:2]!=name[:2] and
                  "unspecified" not in r["trial"] and r["ch"]==ch]
        check(len(pooled)==4, "peer channel")
        for group,source in (("ch",candidate),("lead",other),("peer_ch",pooled)):
            gain = np.median([r["gain"] for r in source])
            prediction = gain*test["Z"]
            entry[group+"_scale"] = gain
            entry[group+"_prediction"] = prediction
            entry[group+"_error"] = prediction-y
            entry[group+"_pct"] = 100*(prediction/y-1)
        cases.append(entry)
    check(len(cases)==16 and len(keys)==58, "transfer coverage")
    return cases


def ce_fit(train):
    """Empirical affine predictor for the recorded arm level, never a correction to Z."""
    x,y = np.array([(r["CE"],r["BEI"]) for r in train]).T
    dx = x-x.mean()
    check(len(x)>=3 and dx@dx>0,"CE rank")
    slope = (dx@(y-y.mean()))/(dx@dx)
    return x.mean(),y.mean(),slope


def ce_checks(data, aux):
    arms = [q for q in data if q["lead"]=="A"]
    train = [q for q in arms if q["pose"]=="unspecified"]
    check(len(train)==6,"CE input")
    out = []
    def evaluate(group,key,q,fit):
        xc,yc,slope = fit
        pred = yc+slope*(q["CE"]-xc)
        out.append(dict(set=group,trial=key,CE=q["CE"],BEI=q["BEI"],slope=slope,
                        constant=yc,prediction=pred,error=pred-q["BEI"],constant_error=yc-q["BEI"]))
    for q in train:
        rest = [r for r in train if r["trial"]!=q["trial"]]
        check(len(rest)==5,"whole-record split")
        evaluate("05_LOO",q["trial"],q,ce_fit(rest))
    fit = ce_fit(train)
    for r in aux:
        if r["state"]!="inhale" or r["lead"] not in ("A1","A1_reverse"):
            continue
        key = r["subject"]+"_"+r["date"]+"_"+r["record"]
        group = ("22_U1" if r["subject"]=="U1" else
                 ("05_same_ch" if r["ch"]==1 else "05_other_ch"))
        evaluate(group,key,r,fit)
    for u in ("U1","U2"):
        group = [r for r in arms if r["subject"]==u and r["pose"]!="unspecified"]
        first = group[0]
        check(first["pose"]=="seated" and len(group)==8,"November anchor")
        for r in group[1:]:
            evaluate("19_"+u,r["trial"],r,(first["CE"],first["BEI"],fit[2]))
    check(len(out)==27,"CE controls")
    return out


def errors(values):
    e = np.array(values)
    return np.mean(abs(e)),np.sqrt(np.mean(e**2)),np.max(abs(e))


def scores(ce,hold):
    rows = []
    def add(group,method,values):
        mae,rmse,peak = errors(values)
        rows.append(dict(group=group,method=method,n=len(values),MAE=mae,RMSE=rmse,maximum=peak))
    for group in sorted({s["set"] for s in ce}):
        for method,k in [("constant","constant_error"),("CE","error")]:
            add(group,method,[r[k] for r in ce if r["set"]==group])
    for name in ("ch","lead","peer_ch"):
        for k in ("A","R"):
            add("transfer_"+k,name,[r[name+"_error"] for r in hold if r["lead"].startswith(k)])
    return rows
