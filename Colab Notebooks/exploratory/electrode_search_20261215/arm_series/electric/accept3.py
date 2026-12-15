"""Shared validation of raw data, staged records, cached records and release inputs."""
from catalog3 import (II,II_OUT,ORIGIN,first,queue,outcomes,MODES,PARTS,sha,
                      np,read,require,encode,digest,validate_plan)
from recipes import fold


def header(plan,entries,version,inputs,*,check_only=False):
    batches=[]
    for q in entries:
        given=inputs[q["id"]]
        cases=[{k:plan["physical"][cid][k] for k in ("id","subject","leads")} for cid in q["cases"]]
        batches.append(dict(cases=cases,**{k:q[k] for k in ("id","subject","level","shape","variant","material")},
                            nodes=given["nodes"],files=given["files"]))
    common={k:given[k] for k in ("root","kernel","contact_code","arm_code","boundary_code","driver","device","frequency")}
    require(check_only or len(batches)==1,"one solve group")
    return dict(common,batches=batches,version=version,rho=plan["rho"],check_only=check_only)


def normalize(q,raw,plan,version,stamp):
    require(set(raw)=={"id","input_sha","version","answers"} and raw["id"]==q["id"]
            and raw["input_sha"]==stamp and raw["version"]==version and set(raw["answers"])==set(q["cases"]),
            "wrong raw response")
    replies={}
    for key in q["cases"]:
        item=plan["physical"][key]
        modes=raw["answers"][key]
        require(set(modes)==set(MODES),"missing step")
        result={}
        for name,value in modes.items():
            n=len(item["leads"])
            require(value["leads"]==item["leads"] and set(value)=={"leads","rho","T","J","qc"},"physical channel")
            j=np.asarray(value["J"],dtype=float)
            require(j.shape==((11,) if n==1 else (n,11)),"raw derivative shape")
            result[name]=dict(value,J=j.reshape(n,11).tolist(),level=q["level"],mode=name,subject=q["subject"])
        replies[key]=dict(id=key,version=version,level=q["level"],integration=q["variant"],modes=result)
    return dict(input_sha=stamp,answers=replies)


def reference(root,version,key):
    path=root/key/"accepted.json"
    if not path.exists():return None
    r=read(path)
    require(r["version"]==version and r["id"]==key and r["sha256"]==digest(encode(r["payload"])),key)
    return r["payload"]


def compare_prior(case,q,mode,row):
    if (q["shape"],q["material"])!=("reference","soft"):return
    key=case["base"]+("" if mode=="base" else "_"+mode)
    if q["level"]==0:
        ref=reference(first.RUNS/ORIGIN,ORIGIN,key)
        require(ref is not None,"missing series I baseline")
    else:
        source=key+f"_L{q['level']}_{q['variant']}"
        ref=reference(II_OUT,II,source)
        if ref is None:
            # Series II includes only the base for A+T, omits A+R and T3+T4.
            codes=set(case["leads"])
            require((mode=="heart_down" and "A" in codes and len(codes)==2)
                    or codes=={"T3","T4"} or ("A" in codes and any(k.startswith("R") for k in codes)),
                    "missing series II reference")
            return
        require(ref["variant"]==q["variant"],"wrong integration")
    require(ref["leads"]==row["leads"] and ref["subject"]==row["subject"] and
            ref["level"]==q["level"] and ref["mode"]==mode,"source mismatch")
    np.testing.assert_allclose(row["T"],ref["T"],rtol=1.e-8,atol=1.e-8)
    np.testing.assert_allclose(fold(row["J"]),ref["J"],rtol=1.e-8,atol=1.e-8)


def validate(q,value,plan,version,*,prior=True):
    require(set(value["answers"])==set(q["cases"]) and len(value["input_sha"])==64,"incomplete batch")
    values={}
    for key,reply in value["answers"].items():
        case=plan["physical"][key]
        require((case["subject"],case["shape"],case["material"])==(q["subject"],q["shape"],q["material"])
                and case["id"]==key and not case["hold"] and case["shape"]!="shift","case identity")
        values[key]=outcomes.response(case,reply,version,q["level"],q["variant"])
        for name,row in reply["modes"].items():
            require(np.linalg.eigvalsh(np.asarray(row["T"])).min()>0,"non-passive ports")
            if prior:compare_prior(case,q,name,row)
    return values


def committed(out,q,plan,inputs):
    version=out.name
    folder=out/q["id"]
    row=read(folder/"accepted.json")
    value=row["payload"]
    require(row["version"]==version and row["id"]==q["id"] and row["sha256"]==digest(encode(value)) and
            not (folder/"rejected.json").exists(),"changed result")
    checked=[f for f in folder.glob("try*/checked.json") if read(f)==row]
    require(len(checked)==1,"uncertain attempt")
    attempt=checked[0].parent
    request=encode(header(plan,[q],version,inputs))
    require((attempt/"input.json").read_bytes()==request,"input changed")
    raw=normalize(q,read(attempt/"response.json"),plan,version,digest(request))
    require(raw==value,"response changed")
    return validate(q,value,plan,version)


def collect(out,plan,inputs,jobs,states):
    require(validate_plan(plan)==out.name and (out/"plan.json").read_bytes()==encode(plan),"plan mismatch")
    records,old={},{}
    for q in jobs:
        if states[q["id"]]!="ok":continue
        rows=committed(out,q,plan,inputs)
        if q["level"]==0:
            old.update(rows)
        else:
            for k,val in rows.items():
                dest=(q["level"],q["variant"],k)
                require(dest not in records,"duplicate")
                records[dest]=val
    return records,old


def control_rows(records,physical):
    """Include the five extra sets and both modes, check mesh and tissue terms separately."""
    from contrasts import comparison
    rows=[]
    for key,q in physical.items():
        if (q["shape"],q["material"])!=("reference","soft"):continue
        for i,channel in enumerate(q["leads"]):
            def values(name):
                return [float(records[l,v,key][name][i]) for l,v in ((1,"fresh"),(2,"inherit"),(2,"fresh"))]
            base=values("Z_ohm")
            step=values("heart_step_mohm")
            heart=[float(records[l,v,key]["J_ohm"][i,7]) for l,v in ((1,"fresh"),(2,"inherit"),(2,"fresh"))]
            for metric,parameter,triple in [("Z_ohm","base",base),
                    ("Z_ohm","heart_down",[z+dz/1000 for z,dz in zip(base,step,strict=True)]),
                    ("delta_mohm","heart_down",step),("J_ohm","heart",heart)]:
                control=comparison(metric,*triple)
                good=control["limit_pass"]==1 if metric=="Z_ohm" else control["unresolved"]==0
                rows.append(dict(subject=q["subject"],setup=q["base"],channel=channel,metric=metric,
                                 parameter=parameter,passed=int(good),disputed_U2=int(q["disputed_U2"]),**control))
    require(len(rows)==120,"expected 30 physical channels")
    return rows


def gate(out,records,physical):
    require(len(records)==64,"incomplete reference set")
    rows=control_rows(records,physical)
    queue.write(out/"controls.csv",first.table(rows))
    return all(r["passed"]==1 for r in rows)
