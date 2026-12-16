"""Сверка с принятыми ответами серии III. Новые поля не вычисляются."""
from signals import (ES, KR, OUT, HERE, SUBJECTS, POSITIONS, DATE, read, check, sha, near, indexed,
                     np, table, write, dump, sys)
sys.path.insert(0,str(KR))
import recover

III = ES/"arm_series/electric"
VER = "b811bed3d7a3c024d6b0cb9e490fb55dd83bcfd5c83e420720426171cdad2fd8"
RUN = III/"private/runs"/VER
STATES = ((1,"fresh"),(2,"inherit"),(2,"fresh"))
PARTS = ("soft","lung","bone","heart","fat")


def at(values,lead):
    parts = values[lead]
    return np.array([parts[:5].sum(),parts[5],parts[6],parts[7],parts[8]])


def state(s,level,method,plan,stamps):
    key = f"{s}_L{level}_reference_soft_{method}"
    job, = [v for v in plan["tasks"] if v["id"]==key]
    data,reply,req,digest = recover.decoded(RUN,job,VER)
    stamps[key] = digest
    batch, = req["batches"]
    check(req["version"]==reply["version"]==VER and not req["check_only"] and
          batch["subject"]==s and batch["level"]==level and batch["variant"]==method and
          batch["material"]=="soft" and batch["shape"]=="reference" and
          req["rho"]==plan["rho"],"batch identity")
    results = {}
    for mm in (100,200):
        setup = f"{s}_A_R{mm}"
        code = setup+"_reference_soft"
        exp = plan["physical"][code]
        case, = [v for v in batch["cases"] if v["id"]==code]
        check(code in job["cases"] and not exp["hold"] and exp["base"]==setup and
              exp["matched_trials"]==2 and exp["leads"]==case["leads"]==["A","R"+str(mm)]
              and exp["flag"]=="posterior_contour" and exp["disputed_U2"]==(s=="U2"),"lead mapping")
        z = {}
        for mode in ("base","heart_down"):
            record = data["answers"][code]["modes"][mode]
            raw = reply["answers"][code][mode]
            check(raw["leads"]==exp["leads"] and raw["rho"]==plan["rho"][mode],"profile")
            z[mode],j,_,_ = recover.fields(exp,raw,record,mode,plan["rho"])
            if mode=="base":
                check(np.all(j[:,-2:]==0),"uniform arm reference")
                derivatives = j
        for i,lead in enumerate(exp["leads"]):
            full = derivatives[i]
            row = dict(z_ohm=z["base"][i],heart_step_mohm=1000*(z["heart_down"][i]-z["base"][i]),
                       J_arm_ohm=sum(full[:3]),J_joint_ohm=full[3],J_other_soft_ohm=full[4])
            row.update({"J_"+name+"_ohm":v for name,v in zip(PARTS,at(derivatives,i),strict=True)})
            results[setup,lead] = row
    return results


def grid(a,b,c):
    return dict(previous=a,inherit=b,fresh=c,mesh=b-a,remap=c-b,total=c-a,
                largest_change=max(abs(b-a),abs(c-b),abs(c-a)))


def models():
    check(RUN==recover.SRC[2] and sha(RUN/"plan.json")==VER,"series version")
    plan = read(RUN/"plan.json")
    check(plan["frequency"]==100000 and plan["device"]=="Scorpion" and
          plan["parts"]==recover.MATERIALS and plan["second"]["version"]==recover.SRC[1].name,
          "device, tissue indices or previous series")
    ratio = np.log(np.array(plan["rho"]["heart_down"])/plan["rho"]["base"])
    check(np.allclose(ratio,-.001*(np.arange(len(ratio))==7),rtol=0,atol=1e-14),"heart perturbation")
    controls = indexed(table(III/"findings/controls.csv"),
                       lambda r:(r["setup"],r["channel"],r["metric"],r["parameter"]))
    published = indexed(table(KR/"channels.csv"),lambda r:(r["setup"],r["lead"]))
    stamps,out,levels,metrics = {},{},[],[]
    for s in SUBJECTS:
        sets = [state(s,l,m,plan,stamps) for l,m in STATES]
        for (setup,lead),last in sets[-1].items():
            ref = published[setup,lead]
            for (level,method),rows in zip(STATES,sets,strict=True):
                levels.append(dict(setup=setup,lead=lead,level=level,method=method,**rows[setup,lead]))
            for name,col in [("z_ohm","Z_ohm"),("heart_step_mohm","heart_mohm"),("J_heart_ohm","J_heart"),
                             ("J_other_soft_ohm","J_rest_soft"),("J_arm_ohm","J_arms"),("J_joint_ohm","J_joint"),
                             ("J_lung_ohm","J_lung"),("J_fat_ohm","J_fat")]:
                near(last[name],ref[col],1e-11)
            control_map = {"z_ohm":("Z_ohm","base"),"heart_step_mohm":("delta_mohm","heart_down"),
                           "J_heart_ohm":("J_ohm","heart")}
            for metric in last:
                g = grid(*(r[setup,lead][metric] for r in sets))
                if metric in control_map:
                    compare = controls[setup,lead,*control_map[metric]]
                    check(compare["passed"]=="1","model QC")
                    for col in ("previous","inherit","fresh","mesh","remap","total"):
                        near(g[col],compare[col],1e-10)
                metrics.append(dict(setup=setup,lead=lead,metric=metric,**g))
            zg = grid(*(r[setup,lead]["z_ohm"] for r in sets))
            out[setup,lead] = dict(**last,mesh_ohm=zg["mesh"],remap_ohm=zg["remap"],
                                   grid_total_ohm=zg["total"],grid_max_ohm=zg["largest_change"],
                                   flag="posterior_contour",disputed_U2=int(s=="U2"))
    check(len(stamps)==6 and len(out)==8,"model coverage")
    write(OUT/"levels.csv",levels)
    write(OUT/"grid.csv",metrics)
    dump(OUT/"model.json",dict(version=VER,accepted=stamps,rho=plan["rho"],parts=plan["parts"]))
    return out


def attach(stats,states):
    refs = indexed([r for r in table(KR/"observed.csv") if r["date"]==DATE],
                   lambda r:(r["setup"],r["position"]))
    result = []
    for row in stats:
        if int(row["matched"])==0:
            continue
        lead,size = row["lead"],row["mm"]
        setup = row["subject"]+"_A_R"+size
        check(row["pair"]=="back_arm" and size in ("100","200") and
              lead==("A" if row["channel"]=="2" else "R"+size),"unmodelled channel")
        state = states[setup,lead]
        ref = refs[setup,row["posture"]]
        check(ref["pulse"]==row["pulse"] and ref["cycles"]==row["common"] and ref["flags"]==row["flags"]
              and float(ref["start_s"])==float(row["start_s"]) and float(ref["stop_s"])==float(row["end_s"]),
              "mismatched trial")
        z = float(row["median_ohm"])
        prefix = "A" if lead=="A" else "other"
        near(z,ref[prefix+"_observed"],1e-10)
        near(state["z_ohm"],ref[prefix+"_ref"],1e-10)
        residual = state["z_ohm"]-z
        result.append(dict(**row,setup=setup,**state,residual_ohm=residual,
                           relative_pct=100*residual/z,arm_variants_min_ohm=ref[prefix+"_min"],
                           arm_variants_max_ohm=ref[prefix+"_max"]))
    index = indexed(result,lambda r:(r["setup"],r["posture"],r["lead"]))
    check(len(index)==16 and len(refs)==8,"paired coverage")
    for setup,pos in refs:
        a,r = index[setup,pos,"A"],index[setup,pos,setup.split("_")[-1]]
        check(a["trial"]==r["trial"] and a["channel"]=="2" and r["channel"]=="1","different records")
    return result


def compare():
    records = attach(table(OUT/"signals.csv"),models())
    write(OUT/"paired.csv",records)
    print("III",len(records)//2,"paired windows",len(records),"channel comparisons")


if __name__=="__main__":
    compare()
