"""Matched controls. A different partner is not an isolated change in pads."""
from audit import (np, ES, I, PARTS, BASE, SHAPES, GRIDS, JH, H, check, source, read,
                   protocol, identity, frozen)
from effects import assess
from linearity import log_mix, errors

II = ES/"refinement/private/runs/19e5e2004db3dc5699ba857f61cc6a4f28ca1febcc852b1f9f7c2605e9283d36"


def match_ii(channels,rho):
    p = protocol(II,"II")
    check(np.array_equal(p["rho"]["base"],rho[:9]),"II profile")
    ii = {}
    for x in frozen(II,"II","comparison.csv"):
        if not x["channel"].startswith("T"):
            continue
        key = x["subject"]+"_"+x["leads"].replace("+","_"),x["channel"]
        i = 2*int(x["level"])-2
        k = key,x["metric"],x["parameter"]
        a = ii.setdefault(k,np.full(4,np.nan))
        check(i in (0,2) and np.isnan(a[i]),"II repeated row")
        a[i:i+2] = [float(x["inherit"]),float(x["fresh"])]
    result = []
    for key,states in channels.items():
        if key not in {i[0] for i in ii}:
            check(key[0]=="U2_T3_T4","unknown omission")
            continue
        a = states[BASE]
        check(np.array_equal(ii[key,"Z_ohm","base"],a[0]),"Z mismatch")
        for i,k in enumerate(PARTS[:9]):
            check(np.array_equal(ii[key,"J_ohm",k],a[3+i]),"J mismatch")
        for mode,vector in p["rho"].items():
            if mode=="base":
                continue
            if (key,"delta_mohm",mode) not in ii:
                check(identity(key)["A_present"]==1,"missing II step")
                continue
            h = np.log(vector/rho[:9])
            check(np.allclose(h,np.round(h,3),rtol=0,atol=1e-14)
                  and max(abs(h))<.001000001, "II perturbation")
            pred = 1000*np.round(h,3) @ a[3:12]
            actual = 1000*(ii[key,"Z_ohm",mode]-a[0])
            # II archives only the interaction as delta_mohm for the joint mode.
            reported = ii[key,"delta_mohm",mode]
            if mode=="both":
                reported = reported+ii[key,"delta_mohm","arm_up"]+ii[key,"delta_mohm","heart_down"]
            check(np.allclose(actual,reported,rtol=0,atol=2e-11),"II subtraction")
            if mode=="heart_down":
                check(np.array_equal(actual,a[H]),"II vs III heart")
            err,pct = errors(actual,pred)
            check(np.isfinite(pct).all(),"zero denominator")
            result.append(dict(**identity(key),mode=mode,actual_mohm=actual[-1],linear_mohm=pred[-1],
                 interaction_mohm=ii[key,"delta_mohm",mode][-1] if mode=="both" else "",
                 error_mohm=err[-1],pct_F2=pct[-1],max_abs_error_all=abs(err).max(),
                 max_pct_all=pct.max(),exact_pass=assess(actual)["pass_L2"],
                 error_pass=assess(err)["pass_L2"],flip_count=int((np.sign(pred)!=np.sign(actual)).sum())))
    check(len(result)==42 and all(np.isfinite(t).all() for t in ii.values()),"II coverage")
    return result


def pad_controls(rho):
    p = protocol(I,"I")
    check(np.array_equal(p["rho"]["base"],rho[:9]),"I profile")
    data = {}
    for row in frozen(I,"I","factors_fields.csv"):
        if not row["channel"].startswith("T") or row["mode"]!="base":
            continue
        check(row["level"]=="0","I level")
        k = row["subject"],row["leads"],row["channel"]
        check(k not in data, "duplicate I")
        data[k] = np.array([float(row[name]) for name in ("Z_ohm",*PARTS[:9])])
    pads = []
    for (s,leads,t),a in data.items():
        if not leads.startswith("A+"):
            continue
        b = data[s,leads[2:],t]
        pads.append(pad_row(s,leads,t,"I_L0",a,b))
    check(len(pads)==9, "isolated control")
    return pads


def pad_row(s,leads,t,origin,a,b):
    # Hold the physical T installation fixed. Hiding simply selects the same row.
    x = (b-a)*1000
    check(np.isfinite(x).all(),"pad effect")
    c = identity((s+"_"+leads.replace("+","_"),t))
    del c["A_present"]
    return dict(**c,series=origin,remaining=leads[2:],hidden_Z_mohm=0,hidden_J_change=0,
                removal_Z_mohm=x[0],removal_Jext_mohm=x[1:4].sum(),
                removal_Jjoin_mohm=x[4],removal_Jheart_mohm=x[8])


def prior(rho):
    sessions = frozen(ES,"electrode_search_20261215","sessions/pairs.csv")
    trials = {x["bei2"][-1]:x["record"] for x in sessions if x["participant"]=="U2"
              and x["date"]=="2026-10-05" and x["bei1"]=="arms" and x["bei2"].startswith("teps")}
    check(trials=={str(n):f"{n+10:03d}" for n in range(2,8)},"records")
    source(ES/"paired/solve_pairs.m","paired/definition")
    data = {}
    for file in ("paired_fields.csv","other_fields.csv"):
        for x in read(source(ES/"paired"/file,"paired/"+file)):
            if x["channel"]!="tepc" or x["level"]!="2":
                continue
            k = x["subject"],x["tepc"],x["mode"]
            check(k not in data and abs(float(x["residual"]))<1e-7 and
                  abs(float(x["reciprocity"]))<1e-7,"paired QC")
            data[k] = np.array([float(x[m]) for m in ("Z",*PARTS[:9])])
            check(abs(data[k][1:4].sum()-float(x["J_ext"]))<1e-10,"Jext")
    pads, extra = [],[]
    for s,k,mode in sorted(data):
        if mode!="active":
            continue
        t = "T"+k
        a,b = data[s,k,"active"],data[s,k,"mix"]
        more = data[s,k,"floating"]
        if s=="U2":
            pads.append(pad_row(s,"A+"+t,t,"ES1.5_L2",a,data[s,k,"chest"]))
        else:
            check((s,k,"chest") not in data and k!="3","prior coverage")
        diff = 1000*(b[0]-a[0])
        predicted = 1000*log_mix(rho)*a[1:4].sum()
        extra.append(dict(subject=s,channel=t,record=trials[k] if s=="U2" else "",
            Z_ohm=a[0],Jext_ohm=a[1:4].sum(),Jjoin_ohm=a[4],Jheart_ohm=a[8],
            mix_mohm=diff,pred_mohm=predicted,abs_error_pct=100*abs(predicted/diff-1),
            mix_dJext_mohm=1000*(b[1:4]-a[1:4]).sum(),mix_dJheart_mohm=1000*(b[8]-a[8]),
            extra_pads_mohm=1000*(more[0]-a[0])))
    check(len(extra)==11 and len(pads)==6,"historical channels")
    return pads,extra


def swap(channels):
    result = []
    for key,b in channels.items():
        s,t = key[0][:2],key[1]
        if identity(key)["A_present"]:
            continue
        a = channels[s+"_A_"+t,t]
        diff = b[BASE]-a[BASE]
        dz = {i:1000*((b[i]-b[BASE])-(a[i]-a[BASE]))[0] for i in a if i!=BASE}
        worst = max(dz,key=lambda i:abs(dz[i][-1]))
        result.append(dict(**identity(key),minus="A+"+t,dZ_base_mohm=1000*diff[0,-1],
            dJheart_base_mohm=1000*diff[JH,-1],dH_base_mohm=diff[H,-1],
            dZ_pass=assess(diff[0])["pass_L2"],largest_interaction=worst,
            interaction_mohm=dz[worst][-1],interaction_pass=assess(dz[worst])["pass_L2"],
            pass_count=sum(assess(a)["pass_L2"] for a in dz.values())))
    check(len(result)==8,"partner controls")
    return result

def isolated_i(rho):
    p = protocol(I,"I")
    check(np.array_equal(p["rho"]["base"],rho[:9]),"I baseline")
    for mode,sign in [("arm_up",1),("arm_down",-1)]:
        np.testing.assert_allclose(np.log(p["rho"][mode]/rho[:9]),
                                   [sign*.001]*3+[0]*6,atol=1e-14,rtol=0)
    cases = {}
    for x in frozen(I,"I","factors_fields.csv"):
        if x["channel"].startswith("T") and x["leads"]==x["channel"]:
            check(x["level"]=="0","I level")
            modes = cases.setdefault((x["subject"],x["channel"]),{})
            check(x["mode"] not in modes, "I duplicate")
            modes[x["mode"]] = x
    result = []
    for (s,t),modes in sorted(cases.items()):
        a = modes["base"]
        dz = {mode:1000*(float(x["Z_ohm"])-float(a["Z_ohm"])) for mode,x in modes.items()}
        j = sum(float(a[k]) for k in PARTS[:3])
        central = (dz["arm_up"]-dz["arm_down"])/2
        result.append(dict(subject=s,only=t,level=0,A_present=0,Z_ohm=float(a["Z_ohm"]),
            arm_up_mohm=dz["arm_up"],arm_down_mohm=dz["arm_down"],Jext_ohm=j,
            central_Jext_ohm=central,central_minus_Jext_ohm=central-j,
            join_up_mohm=dz["join_up"],H_mohm=dz["heart_down"]))
    check(len(result)==3,"single T")
    return result
