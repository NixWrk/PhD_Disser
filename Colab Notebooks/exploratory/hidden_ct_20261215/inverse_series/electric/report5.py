"""Report technical sensitivities separately from the ΔH comparison."""
from collections import defaultdict
from statistics import mean
from inverse5 import (table, OUT, HERE, sha, read, write, encode, digest, check, np, SLOTS,
                      STEPS, TRIALS, group_id, protocol_stages, bridge, catalog)
from field5 import transfers


def diagnostics(fields,data,ref):
    steps, change, quality = [], [], []
    for key, job in fields.jobs.items():
        ans,z,cols,j = data[key]
        n = len(z)
        trial = {}
        for r in ans["rows"]:
            trial[r["name"]] = (transfers(r,n)-z)*1000
        src = group_id(tuple(job[k] for k in ("case","rr","level","policy")))
        for i,lead in enumerate(fields.cases[job["case"]]["leads"]):
            base = dict(setup=job["case"],rr=job["rr"],level=job["level"],policy=job["policy"],lead=lead)
            quality.append(dict(**base,anchor_error_ohm=z[i]-ref[src]["anchor_z"][i],
                                heart_J_error_ohm=j[i,7]-ref[src]["anchor_j"][i],
                                residual=ans["qc"]["system_relative_residual"],
                                reciprocity_ohm=ans["qc"]["reciprocity_ohm"]))
            for k,step in STEPS.items():
                a = cols[k][i]
                b = cols[k+"2"][i]
                steps.append(dict(**base,column=k,step=step,small=a,large=b,difference=b-a,
                                  opposite=a*b<0,unstable=abs(a-b)>=abs(a)))
            if not trial:
                continue
            for test in job["tests"]:
                label = test["name"]
                column,step = label.split("_")
                if column=="V":
                    h = [-12.,-6.,6.,12.][test["geometry"]-2]
                    linear = cols["V"][i]*h
                else:
                    h = max(test["step"],key=abs) if column!="all" else float(step)
                    linear = 1000*j[i]@np.asarray(test["step"])
                actual = trial[label][i]
                interaction = actual-sum(trial[k+"_"+step][i] for k in SLOTS) if column=="all" else None
                change.append(dict(**base,column=column,step=h,actual_mohm=actual,linear_mohm=linear,
                                   error_mohm=actual-linear,interaction_mohm=interaction))
    check((len(steps),len(change),len(quality))==(1280,90,160), "field metrics")
    return {"stencils.csv":steps,"finite.csv":change,"quality.csv":quality}


def reduce_groups(path,receipt):
    summary, channel, short = [], [], []
    check(receipt["rows"]==107360 and len(receipt["groups"])==28,"cohort count")
    for group in TRIALS:
        rr,l,pol,mode=group
        name=group_id(group)
        dest=path/name
        for f,stamp in receipt["groups"][name].items():
            check(sha(dest/f)==stamp,"result integrity")
        context=dict(level=l,policy=pol,scenario=mode)
        counts=defaultdict(list)
        for r in catalog.read(dest/"summary.csv"):
            if r["target"]!="H" or r["keep"]!=r["setup"][3:].replace("_","+"):
                continue
            summary.append(dict(**context,**r))
        for r in catalog.read(dest/"analysis.csv"):
            if r["keep"]!=r["setup"][3:].replace("_","+"):
                continue
            counts[r["stage"]].append(r)
            if mode=="archive" and l==2 and pol=="nearest" and r["stage"] in (
                    "volume","common","join","xyz","deform","free_heart"):
                channel.append(r)
        check(set(counts)==set(protocol_stages(name)), "all stages")
        for stage, rows in counts.items():
            n=len(rows)
            check(n==(88 if rr==1 else 22), "transition count")
            ok=[r for r in rows if r["status"]=="ok"]
            short.append(dict(**context,rr=rr,stage=stage,attempts=n,ok=len(ok),
                empty=sum(r["status"]=="empty" for r in rows),
                numerical=sum(r["status"]=="numerical" for r in rows),
                hit=sum(r["hit_H"]=="True" for r in ok),
                narrower=sum(r["narrower"]=="True" for r in ok),
                edge=sum(r["edge"]=="True" for r in ok),
                H_pass=sum(r["H_candidate"]=="True" for r in ok),
                width_ml=mean(float(r["width_H"]) for r in ok) if ok else None,
                mae_ml=mean(abs(float(r["error_H"])) for r in ok) if ok else None))
    check(len(channel)==660 and len(summary)==11*len(short),"aggregation")
    return {"all_leads.csv":summary,"target.csv":channel,"controls.csv":short}


def complete(fields,solutions,inv):
    path=OUT/inv["sha"]
    check(read(path/"complete.json")==inv, "inverse receipt")
    results = {**diagnostics(fields,solutions,fields.reference),**reduce_groups(path,inv)}
    for f,rows in results.items():
        write(path/f,table(rows))
    end=dict(iv=bridge.V4,fields=fields.version,inverse=inv["sha"],count=inv["rows"],
             numerical=inv["numerical"],summary=sha(path/"complete.json"),
             diagnostics={f:sha(path/f) for f in results},script=sha(HERE/"report5.py"))
    write(path/"verified.json",encode(end))
    print("verified",end,flush=True)
    return end
