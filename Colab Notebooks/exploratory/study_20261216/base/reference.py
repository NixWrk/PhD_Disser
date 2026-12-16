"""Z03. Recover signed ports and geometric distances from existing files only."""
from collections import defaultdict
import hashlib
import itertools
import json
import numpy as np
from readings import ES, KR, NB, SC, SYS, check, index, read, rows, sha

VERSION = "b811bed3d7a3c024d6b0cb9e490fb55dd83bcfd5c83e420720426171cdad2fd8"
RHO = [2.763585998155971]*5 + [9.315252924705511,48.09767352557847,
        4.648809057547718,23.040605218284004,48.09767352557847,23.040605218284004]
ROLES = ["I+","V+","V−","I−"]
SHAPES = ("reference","junction","longer","oval","radius","taper")
MATERIALS = ("soft","mixed10","core","layer10","both")
ANCHOR = (2,"fresh","reference","soft")


def flagged(subject, lead):
    return "posterior_contour" if subject == "U2" and lead in {"R100","R200"} else ""


def geometry(data):
    needed = sorted(set((r["subject"], r["lead"]) for r in data))
    p = ES / "placements/private"
    hashes = read(p/"manifest_CT.json")["products"]
    summary = index(rows(ES/"placements/geometry.csv"),"participant","lead")
    pads = index(rows(ES/"refinement/pads/contacts.csv"),"subject","level","lead","role")
    arms = index(rows(ES/"refinement/pads/arms.csv"),"subject","level","role")
    by_subject, out = {}, []
    for u in ("U1","U2"):
        path = p / f"{u}_contacts.json"
        check(sha(path) == hashes[path.name], "geometry hash")
        a = read(path)
        check(a["participant"] == u and a["units"] == "LPS mm, mm2", "geometry units")
        by_subject[u] = a["leads"]
    for u,lead in needed:
        r = by_subject[u][lead]
        check([q["role"] for q in r] == ROLES and not any(q["cut"] for q in r), "roles or cut")
        x = np.array([q["centre"] for q in r])
        y = np.array([q["raw"] for q in r])
        area = np.array([q["area"] for q in r])
        check(x.shape == y.shape == (4,3) and np.min(area)>0, "contact data")
        transfer = max(np.linalg.norm(x-y,axis=1))
        old = summary[u,lead]
        check(abs(transfer-float(old["max_transfer_mm"])) < 1e-6 and old["passed"]=="4", "transfer")
        arm_input = centre_shift = ""
        if (u,"2",lead,"I+") in pads:
            pp = [pads[u,"2",lead,k] for k in ROLES]
            check(all(q["flag"] == flagged(u,lead) for q in pp), "contour")
            check(max(abs(float(q["area_mm2"])-z) for q,z in zip(pp,area))<1e-7, "area L2")
            centre_shift = max(abs(float(q["centre_change_mm"])) for q in pp)
        if lead=="A":
            arm_input = max(float(arms[u,"2",k]["input_to_centroid_mm"]) for k in ROLES)
            check(x[:2,0].max() < x[2:,0].min(), "arms LPS")
            check(all(abs(np.linalg.norm(y[i]-y[j])-100)<1e-5 for i,j in [(0,1),(2,3)]), "arm step")
        elif lead.startswith(("R","L")):
            check(np.all(np.diff(y[:,2])>0), "back order")
        def dist(i,j):
            return np.linalg.norm(x[i]-x[j])
        iv = [(i,j) for i in [0,3] for j in [1,2]]
        start = np.array([np.linalg.norm(y[i]-y[j]) for i,j in iv])
        end = np.array([dist(i,j) for i,j in iv])
        check(start.min()>0 and end.min()>0, "I/V separation")
        out.append(dict(subject=u,lead=lead,flag=flagged(u,lead),I_I=dist(0,3),V_V=dist(1,2),
                        Ip_Vp=dist(0,1),Im_Vm=dist(2,3),
                        min_IV=end.min(),min_IV_raw=start.min(),max_abs_dIV=max(abs(end-start)),
                        max_pct_dIV=100*max(abs(end/start-1)),
                        raw_to_area_max=transfer,arm_input_to_area_max=arm_input,
                        area_min=area.min(),area_max=area.max(),L2_dcentre_max=centre_shift))
    return out


def accepted(folder, subject, level, variant, shape, material):
    name = f"{subject}_L{level}_{shape}_{material}_{variant}"
    directory = folder/name
    r = read(directory/"accepted.json")
    payload = r["payload"]
    packed = (json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",",":"))+"\n").encode()
    check(r["version"] == VERSION and r["id"] == name and not (directory/"rejected.json").exists()
          and r["sha256"] == hashlib.sha256(packed).hexdigest(), "acceptance")
    attempt, = [f.parent for f in directory.glob("try*/checked.json") if read(f)==r]
    req, resp = read(attempt/"input.json"), read(attempt/"response.json")
    check(resp["input_sha"] == payload["input_sha"] == sha(attempt/"input.json") and
          req["device"]=="Scorpion" and req["frequency"]==100000 and not req["check_only"]
          and req["version"]==resp["version"]==VERSION and resp["id"]==name, "response")
    check(req["contact_code"]==sha(ES/"series/contact_set.m") and
          req["driver"]==sha(SYS/"arm_field.m") and
          req["kernel"]==sha(NB.parent/"MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m"),
          "ports or kernel version")
    q, = req["batches"]
    check((q["id"],q["subject"],q["level"],q["variant"],q["shape"],q["material"]) ==
          (name,subject,level,variant,shape,material), "batch")
    for other in (["T3","T4"] if subject=="U2" else []) + ["R100","R200"]:
        key = f"{subject}_A_{other}_{shape}_{material}"
        source = resp["answers"][key]["base"]
        saved = payload["answers"][key]["modes"]["base"]
        check(all(saved[k]==v for k,v in source.items()) and saved["leads"]==["A",other] and
              saved["rho"] == RHO and saved["subject"]==subject and saved["level"]==level, "reference")
        t = np.array(saved["T"])
        qc = saved["qc"]
        check(t.shape==(4,4) and np.isfinite(t).all() and np.max(abs(t-t.T))<1e-7 and
              qc["system_relative_residual"]<1e-7 and qc["reciprocity_ohm"]<1e-7, "port QC")
        yield other, (t[1,0],t[3,2],t[1,2],t[3,0])


def fields():
    bank = defaultdict(dict)
    folder = SYS / "private/runs" / VERSION
    for u,level,variant,shape,material in itertools.product(
            ("U1","U2"),(1,2),("fresh","inherit"),SHAPES,MATERIALS):
        for other, values in accepted(folder,u,level,variant,shape,material):
            bank[u,other][level,variant,shape,material] = values
    check(len(bank)==6 and all(len(d)==120 for d in bank.values()), "III completeness")
    return bank


def paired():
    tab = index(rows(ES/"paired/paired_fields.csv"),"subject","tepc","level","mode","channel")
    ctrl = index(rows(ES/"paired/other_fields.csv"),"subject","tepc","level","mode","channel")
    out = {}
    for lead in range(2,8):
        def get(table, mode, ch, level="2"):
            r = table["U2",str(lead),level,mode,ch]
            check(float(r["residual"])<1e-7 and float(r["reciprocity"])<1e-7, "paired QC")
            return float(r["Z"]),float(r["Z_cross"])
        a,b = [get(tab,"active",ch) for ch in ("arm","tepc")]
        passive = [get(ctrl,"floating",ch)[0] for ch in ("arm","tepc")]
        chest = get(ctrl,"chest","tepc")[0]
        out["T"+str(lead)] = (a[0],b[0],a[1],b[1]),passive,chest
    return out


def model(data):
    """One named reference per row. Keep legacy comparisons in separate columns."""
    bank, chest = fields(),paired()
    old = index(rows(SC/"levels.csv"),"person","pose","pair","posterior_mm","channel")
    kr = index(rows(KR/"observed.csv"),"setup","position")
    single = index(rows(KR/"channels.csv"),"setup","lead")
    by_trial = defaultdict(list)
    for r in data:
        by_trial[r["trial"]].append(r)
    out, cross = [], {}
    for trial, two in by_trial.items():
        check([r["ch"] for r in two] == [1,2], "channel order")
        u,pose,name = [two[0][k] for k in ("subject","pose","record")]
        octo = pose=="unspecified"
        other = two[1 if octo else 0]["lead"]
        has_arm = any(r["lead"]=="A" for r in two)
        core = has_arm and (u,other) in bank
        if core:
            ref = bank[u,other][ANCHOR]
            pub = kr.pop((f"{u}_A_{other}",pose))
            check(pub["trial"]==name and [float(pub[k]) for k in ("A_ref","other_ref")]==list(ref[:2]),
                  "KR3 geometry")
            cross[trial] = (ref, bank[u,other])
        if octo:
            pair,passive,no_arm = chest[other]
            if not core:
                cross[trial]=(pair,{ANCHOR:pair})
        for r in two:
            lead, x = r["lead"],r["BEI"]
            k = int(lead!="A")
            if octo:
                earlier = pair[k]
            else:
                q = old.pop((u,pose,*name.rsplit("_",1),str(r["ch"])))
                check(q["lead"]==("arm" if lead=="A" else lead) and
                      abs(float(q["observed_ohm"])-x)<1e-6, "single reference")
                earlier = float(q["reference_ohm"])
            base = ref[k] if core else earlier
            check(np.isfinite(base) and base>0, "signed Z")
            if core:
                check(abs(float(pub["other_observed" if k else "A_observed"])-x)<1e-6,"KR3 BEI")
            independent = (float(single[f"{u}_{lead}",lead]["Z_ohm"])
                           if core and (f"{u}_{lead}",lead) in single else None)
            out.append(dict(trial=trial,ch=r["ch"],lead=lead,flag=flagged(u,lead),
                            model="III" if core else ("paired" if octo else "single"),
                            BEI=x,Z=base,e=base-x,e_pct=100*(base/x-1),gain=x/base,
                            e_half=base/2-x,e_rms=base/np.sqrt(2)-x,
                            required_deg=np.degrees(np.arccos(x/base)) if x<=base else "",
                            e_real=base-r["as_real"],e_abs=base-r["as_abs"],
                            gap_raw=max(0,base-r["raw_max"],r["raw_min"]-base),
                            gap_grid=max(0,base-r["grid_max"],r["grid_min"]-base),
                            old_Z=earlier,d_version=base-earlier,
                            d_passive_III=base-independent if independent is not None else "",
                            d_floating=passive[k]-earlier if octo else "",
                            d_chest_only=no_arm-earlier if octo and k else ""))
    check(not old and not kr and len(cross)==14, "model coverage")
    return out,cross
