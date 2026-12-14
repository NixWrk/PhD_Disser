"""HEIT-R2-H3. Signed volume differences and interval balances. python -B balance.py"""
import sys
sys.dont_write_bytecode = True
from itertools import combinations
from masks import HERE, OLD, WORK, J, S, C4, SCHEDULE, PINS, sha, table, dump, require, np

TARGETS = ("LV","RV","V","A","B","BAo","BPA","BU","LVin","Vin","Bin","BUin","H","LV1","V1","B1","f")
COMPARATORS = ("LV","V","B","LV1","V1","LVin","Vin")
UNITS = {k:"pp" if k=="f" else "mL" for k in TARGETS}


def readframes():
    require(sha(WORK/"masks.csv")=="ecf549dfc5b370ad93c94391d17beb623b05294d61e95144f2313008867b9c6b",
            "Check the contour measurements against the archived inputs")
    for path, digest in PINS.items():
        require(sha(path)==digest, "Source drift: "+path.name)
    groups = {r:[] for r in SCHEDULE}
    static = []
    for row in table(WORK/"masks.csv"):
        frame = {k:(int(x) if k.endswith(("_n","_edge")) or k in ("rr","pct") else float(x))
                 for k,x in row.items() if k!="series" and x!=""}
        if row["series"] == J:
            groups[frame["rr"]].append(frame)
        else:
            require(row["series"]==S and not row["pct"] and not row["rr"], "Static key")
            static.append(frame)
    require(len(static)==1, "Static CT")
    for r, rows in groups.items():
        require([x["pct"] for x in rows]==SCHEDULE[r], "Phase grid")
        require(len({(x["rr_ms"],x["voxel_ml"]) for x in rows})==1, "Scale")
        for a in rows:
            require(abs(a["t_ms"]-a["pct"]*a["rr_ms"]/100)<1e-6, "Time origin")
    return groups,static[0]


def ml(a,k):
    return a[k+"_n"] * a["voxel_ml"]


def diff(a,b,k):
    require(a["rr"]==b["rr"] and a["t_ms"] < b["t_ms"], "Invalid time pair")
    if k=="f":
        return 100*(b["Bin_n"]*a["H_n"]-a["Bin_n"]*b["H_n"])/(a["H_n"]*b["H_n"])
    return (b[k+"_n"]-a[k+"_n"])*a["voxel_ml"]


def sign(v):
    return int(v>0)-int(v<0)


def pairs(rows, drop=None):
    idx = [i for i,x in enumerate(rows) if x["pct"]!=drop]
    return [(rows[i], rows[j], int(j-i>1)) for i,j in zip(idx,idx[1:])]


def limits(a,b,k):
    # For f the only altered quantity is the numerator. Each endpoint allows its own mL error.
    d = diff(a,b,k)
    n = k if k!="f" else "Bin"
    hi,lo = (b,a) if d>=0 else (a,b)
    if k=="f":
        numerator = hi["Bin_n"]*lo["H_n"] - lo["Bin_n"]*hi["H_n"]
        denom = lo["H_n"]
        per = numerator/(lo["H_n"]+hi["H_n"])
    else:
        numerator = hi[k+"_n"]-lo[k+"_n"]
        denom = 1
        per = numerator/2
    vox = a["voxel_ml"]
    strict = numerator//denom+1
    skin = hi[n+"_skin_n"]
    loss = numerator/denom*vox
    def ratio(key):
        ref = abs(diff(a,b,key))
        return loss/ref if ref else ""
    give = dict(hi_pct=hi["pct"], one_tie_ml=loss, each_tie_ml=per*vox,
                one_over_abs_dLV=ratio("LV"), one_over_abs_dV=ratio("V"), one_over_abs_dB=ratio("B"),
                strict_remove_n=strict, strict_remove_ml=strict*vox, skin_ml=skin*vox,
                skin_fraction=strict/skin if skin else "", fits_skin=int(strict<=skin))
    if k=="LV":
        avail = hi["LV_to_LA_n"] + lo["LA_to_LV_n"]
        give.update(transfer_ml=avail*vox, fits_transfer=int(strict<=avail))
    else:
        give.update(transfer_ml="", fits_transfer="")
    return give


def interval(a,b):
    return dict(rr=a["rr"],start_pct=a["pct"],end_pct=b["pct"],dt_ms=b["t_ms"]-a["t_ms"])


def contrasts(groups):
    steps, excluded, boundaries, summaries, switches = [], [], [], [], []
    check1 = {(int(r["rr"]),int(r["start_pct"]),int(r["end_pct"])):r
              for r in table(OLD/"ct_changes.csv")}
    for r,rows in groups.items():
        sets = {}
        for drop in [None]+SCHEDULE[r]:
            pairs_now = pairs(rows,drop)
            for a,b,bridge in pairs_now:
                if drop is not None and not bridge:
                    continue
                tag = interval(a,b)
                values = {k:diff(a,b,k) for k in TARGETS}
                if not bridge:
                    old = check1[(r,a["pct"],b["pct"])]
                    for new,prev in {"LV":"dLV_ml","RV":"dRV_ml","A":"dA_ml","V":"dV_ml","B":"dB_ml",
                                     "BU":"dBv_ml","Bin":"dinside_ml","H":"dexterior_ml","B1":"v1_dB_ml",
                                     "f":"d_fraction_pp"}.items():
                        require(abs(values[new]-float(old[prev]))<1e-6,"First stage: "+new)
                    require(abs(tag["dt_ms"]-float(old["dt_ms"]))<1e-6, "Nominal time")
                steps.append(dict(**tag,bridge=bridge,dropped_pct=drop or "",
                                  **{"d"+k+"_"+UNITS[k]:v for k,v in values.items()},
                                  dAo_ml=diff(a,b,"Ao"),dPA_ml=diff(a,b,"PA")))
                # Dimensionless sensitivity to the counted increment, never an anatomical cut.
                for fixed,full in [("V","B"),("B","BU"),("Bin","BUin")]:
                    increment=values[full]-values[fixed]
                    tie=-values[fixed]/increment if increment else None
                    switches.append(dict(**tag,bridge=bridge,fixed=fixed,full=full,
                                         delta_fixed_ml=values[fixed],extra_ml=increment,
                                         delta_full_ml=values[full],tie_share=tie if tie is not None else "",
                                         crossing=int(tie is not None and 0<tie<1),
                                         margin_over_extra=abs(1-tie) if tie is not None else ""))
                for key in TARGETS:
                    boundaries.append(dict(**tag,bridge=bridge,target=key,unit=UNITS[key],
                                           delta=values[key],**limits(a,b,key)))
            for ref in COMPARATORS:
                for k in TARGETS:
                    if ref not in ("LV","V","B") and k!=("B1" if ref.endswith("1") else "Bin"):
                        continue
                    products = [(sign(diff(a,b,ref))*sign(diff(a,b,k)),br) for a,b,br in pairs_now]
                    item = dict(rr=r,omit_pct=drop or "",ref=ref,target=k,n=len(products),
                                same=sum(i>0 for i,_ in products),zero=sum(i==0 for i,_ in products),
                                opposite=sum(i<0 for i,_ in products),
                                retained_opposite=sum(i<0 and not br for i,br in products),
                                new_pairs=sum(br for _,br in products),
                                new_opposite=sum(i<0 and br for i,br in products))
                    sets.setdefault((ref,k),[]).append(item)
                    excluded.append(item)
        for (ref,k),out in sets.items():
            row,loo = out[0],out[1:]
            z = [v for v in boundaries if v["rr"]==r and not v["bridge"] and v["target"]==k]
            summary = dict(series=J,source="4D_CT",rr=r,ref=ref,target=k,unit=UNITS[k],
                           frames=len(rows),pairs=row["n"],same=row["same"],opposite=row["opposite"],
                           zero=row["zero"],loo_min=min(x["opposite"] for x in loo),
                           loo_max=max(x["opposite"] for x in loo),loo_pairs=row["n"]-1,
                           loo_original_min=min(x["retained_opposite"] for x in loo),
                           bridges=sum(x["new_pairs"] for x in loo),opposite_bridges=sum(x["new_opposite"] for x in loo),
                           min_delta=min(x["delta"] for x in z),max_delta=max(x["delta"] for x in z),
                           min_each_tie_ml=min(x["each_tie_ml"] for x in z),
                           max_each_tie_ml=max(x["each_tie_ml"] for x in z),
                           min_one_over_abs_dLV=min(x["one_over_abs_dLV"] for x in z),
                           max_one_over_abs_dLV=max(x["one_over_abs_dLV"] for x in z),
                           min_one_over_abs_dB=min(x["one_over_abs_dB"] for x in z),
                           max_one_over_abs_dB=max(x["one_over_abs_dB"] for x in z),
                           skin_fits=sum(x["fits_skin"] for x in z),private_key="omission.csv|limits.csv")
            summaries.append(summary)
    static = {k:"" for k in summaries[0]}
    static.update(series=S,source="static_CT",frames=1,pairs=0,private_key="static.csv")
    summaries.append(static)
    return dict(steps=steps,omission=excluded,limits=boundaries,switches=switches), summaries


def line(t,y):
    # For fixed slope the midrange of y-slope*t is the minimax intercept.
    # Convex piecewise-linear error on slope>=0 changes pieces only at intersections.
    t,y = np.array(t,dtype=float),np.array(y,dtype=float)
    t = t-t[0]
    slopes = [0.] + [(y[j]-y[i])/(t[j]-t[i]) for i,j in combinations(range(len(t)),2) if y[j]>=y[i]]
    error,m = min((np.ptp(y-s*t)/2,s) for s in slopes)
    intercept = (min(y-m*t)+max(y-m*t))/2
    require(abs(max(abs(y-intercept-m*t))-error)<1e-8, "Affine fit")
    return float(error),float(m),float(intercept)


def affine(groups):
    reports = []
    for rr,rows in groups.items():
        active = [diff(a,b,"LV")<0 and diff(a,b,"RV")<0 and diff(a,b,"LA")>0 and diff(a,b,"RA")>0
                  for a,b,_ in pairs(rows)]
        require(active==[True]*sum(active)+[False]*(len(active)-sum(active)), "Subset was not contiguous")
        subset = rows[:sum(active)+1]
        for k in ("A","LA","RA","Ain","A1"):
            for drop in [None]+[x["pct"] for x in subset]:
                selected = [x for x in subset if x["pct"]!=drop]
                t = np.array([x["t_ms"]/1000 for x in selected])
                y = np.array([ml(x,k) for x in selected])
                rates = np.diff(y)/np.diff(t)
                e,s,c = line(t,y)
                reports.append(dict(rr=rr,variable=k,omit_pct=drop or "",n=len(t),
                                    start_pct=selected[0]["pct"],end_pct=selected[-1]["pct"],
                                    elapsed_ms=(t[-1]-t[0])*1000,change_ml=y[-1]-y[0],
                                    min_rate_ml_s=min(rates),max_rate_ml_s=max(rates),
                                    sup_ml=e if len(t)>2 else "",minimax_rate_ml_s=s,intercept_ml=c,
                                    resolved_curvature=int(len(t)>2)))
    return reports


def side(da,dv,du,inlet=None):
    """Integral volumes in mL. Paths are inlet -> A -> V -> U -> outlet."""
    bound = max(0., da, da+dv, da+dv+du)
    i = bound if inlet is None else inlet
    m = i-da
    e = m-dv
    o = e-du
    require(min(i,m,e,o)>=-1e-8, "Negative directed transport")
    np.testing.assert_allclose([i-m,m-e,e-o],[da,dv,du],atol=1e-8,rtol=0.)
    return np.array([i,m,e,o])


def flow_row(a,b,method,left,right,dl,dr):
    la,ra,ao,pa = (diff(a,b,k) for k in ("LA","RA","Ao","PA"))
    for v,z,q in ((dl,ml(a,"LV"),left),(dr,ml(a,"RV"),right)):
        require(z+v>0 and min(q)>=-1e-8,"Infeasible state")
    np.testing.assert_allclose(-np.diff(left),[la,dl,ao],rtol=0,atol=1e-8)
    np.testing.assert_allclose(-np.diff(right),[ra,dr,pa],rtol=0,atol=1e-8)
    np.testing.assert_allclose([dl+dr,left[0]+right[0]-left[2]-right[2],
                                left[0]+right[0]-left[3]-right[3]],
                               [diff(a,b,k) for k in ("V","B","BU")],rtol=0,atol=1e-8)
    duration = (b["t_ms"]-a["t_ms"])/1000
    return dict(**interval(a,b),method=method,dLV_ml=dl,dRV_ml=dr,dLA_ml=la,dRA_ml=ra,
                dAo_ml=ao,dPA_ml=pa,dV_ml=dl+dr,dB_ml=diff(a,b,"B"),dBU_ml=diff(a,b,"BU"),
                LV0_ml=ml(a,"LV"),LVend_ml=ml(a,"LV")+dl,RV0_ml=ml(a,"RV"),RVend_ml=ml(a,"RV")+dr,
                **{name+"_ml":x for name,x in zip(("IL","M","Eao","Oao","IR","T","Epa","Opa"),
                                                   [*left,*right])},
                IL_rate_ml_s=left[0]/duration,IR_rate_ml_s=right[0]/duration,
                closed_AV=int(abs(left[1])+abs(right[1])<1e-8))


def flows(groups):
    output,example,laws = [],[],[]
    for rr,rows in groups.items():
        subset = []
        for a,b,_ in pairs(rows):
            la,lv,ra,rv,ao,pa = (diff(a,b,k) for k in C4+["Ao","PA"])
            l,r = side(la,lv,ao),side(ra,rv,pa)
            orig = flow_row(a,b,"minimum_forward",l,r,lv,rv)
            output.append(orig)
            if min(la,ra,-lv,-rv)>0:
                require(orig["closed_AV"]==1, "Closed valves require reverse flow")
                subset.append((a,b,orig))
            if rr==1 and (a["pct"],b["pct"])==(33,43):
                example.append(orig)
                for tag,dl in [("swap_losses",rv),("reverse_LV",-lv)]:
                    dr=lv+rv-dl
                    example.append(flow_row(a,b,tag,side(la,dl,ao),side(ra,dr,pa),dl,dr))
        # Least constant nonnegative inlet rates compatible with all the directed interval balances.
        ql,qr = [max(u[key+"_rate_ml_s"] for _,_,u in subset) for key in ("IL","IR")]
        for a,b,_ in subset:
            la,lv,ra,rv,ao,pa = (diff(a,b,k) for k in C4+["Ao","PA"])
            dt = (b["t_ms"]-a["t_ms"])/1000
            l,r = side(la,lv,ao,ql*dt),side(ra,rv,pa,qr*dt)
            output.append(flow_row(a,b,"constant_inlets_AV_free",l,r,lv,rv))
        for a,b,scope in [(a,b,"step") for a,b,_ in subset]+[(subset[0][0],subset[-1][1],"segment")]:
            gain = diff(a,b,"A")
            loss = -diff(a,b,"V")
            alpha = gain/loss
            # Interval for the left ejection with the two AV valves closed,
            # finite initial stocks and nonnegative peripheral outflow.
            low = max(0.,diff(a,b,"Ao"),loss-ml(a,"RV"))
            high = min(ml(a,"LV"),loss-max(0.,diff(a,b,"PA")))
            require(low<=-diff(a,b,"LV")<=high, "Left loss is infeasible")
            laws.append(dict(**interval(a,b),scope=scope,gain_ml=gain,loss_ml=loss,
                             L_ml=-diff(a,b,"B"),observed_ratio=alpha,
                             left_loss_min_ml=low,left_loss_max_ml=high,
                             sign_condition_0_to_1=int(0<=alpha<1),
                             gain_rate_ml_s=1000*gain/(b["t_ms"]-a["t_ms"]),
                             arterial_outlet_ml=loss-diff(a,b,"Ao")-diff(a,b,"PA")))
    return dict(flows=output,example=example,law=laws)


def static_test(a):
    rows = []
    for key in ("LV","LVin","A","V","B","Bin","Ao","PA","BU","BUin","H"):
        rows.append(dict(target=key,volume_ml=ml(a,key),inner_skin_ml=ml(a,key+"_skin"),
                         LV_to_LA_ml=ml(a,"LV_to_LA") if key=="LV" else "",
                         LA_to_LV_ml=ml(a,"LA_to_LV") if key=="LV" else ""))
    return rows


def compute():
    groups,static=readframes()
    details,summary=contrasts(groups)
    details.update(flows(groups),affine=affine(groups),static=static_test(static))
    return details,summary


if __name__=="__main__":
    details,summary=compute()
    for name,rows in details.items():
        dump(WORK/(name+".csv"),rows)
    dump(HERE/"balance.csv",summary)
    print("balance",len(summary),{k:len(rows) for k,rows in details.items()})
