"""Audit IV own-channel transitions without using one RR to fill the other."""
from pathlib import Path
import csv
import io
from collections import Counter
import numpy as np
from autonomous4 import (read,sha,write,encode,record,RR,FULL,STATES,CONTROLS,SPECIAL,
                         VOLUME,SHIFT,SHAPE,ROTATE,MOVE,packet,check,passed_derivatives)

def get(study,key):
    src=study.out/key
    saved=record(study.out,key,study.version)
    answer=read(src/saved["attempt"]/"response.json")
    check(sha(src/saved["attempt"]/"response.json")==saved["sha"],"response")
    t0,z=study.verify(study.jobs[key],answer)
    return t0,z,answer

def layers(a):
    # level, state, rule, policy, channel
    return a.reshape(2,len(a[0]),2,2,-1)

def metric(x):
    a=x[-1,-1]
    uncertainty=float(np.max(abs(x-a)))
    valid=bool(np.all(x*a>0) and uncertainty<abs(a) and abs(a)>1e-6)
    return [float(a),uncertainty,int(valid)]

def save(file,header,rows):
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator="\n")
    w.writerow(header)
    for row in rows:
        check(len(row)==len(header),"CSV fields")
        w.writerow([f"{v:.12g}" if isinstance(v,(float,np.floating)) else v for v in row])
    write(file,buf.getvalue().encode())

def pair_differences(data,leads,rr,p1,p2,kind):
    rows=[]
    for i,channel in enumerate(leads):
        for j,policy in enumerate(("soft","nearest")):
            values=data[:,:,j,i]*1000
            rows.append([rr,p1,p2,kind,channel,policy,*metric(values),float(values[0,1]),float(values[1,0])])
    return rows

def pilot_report(study):
    from solve4 import PILOTS
    rows=[]
    stats=dict(transfer=0.,sensitivity=0.,residual=0.,reciprocity=0.,mesh=0.,integration=0.,elapsed_s=0.)
    for case in PILOTS:
        zz=[]
        for l in (1,2):
            key=f"{case}_L{l}"
            t0,z,answer=get(study,key)
            stats["elapsed_s"]+=record(study.out,key,study.version)["elapsed"]
            stats["integration"]=max(stats["integration"],float(abs(z[:,:2]-z[:,2:]).max()))
            zz.append(z)
            for x in answer["rows"]:
                for v in x["values"]:
                    for k in ("residual","reciprocity"):stats[k]=max(stats[k],v["qc"][k])
                    if v["reference_error"]:
                        for key,err in zip(("transfer","sensitivity"),v["reference_error"]):stats[key]=max(stats[key],err)
        data=layers(np.array(zz))
        stats["mesh"]=max(stats["mesh"],float(abs(data[1]-data[0]).max()))
        for i,rr in enumerate((2,1)):
            a,b=RR[rr][:2]
            rows.extend(pair_differences(data[:,2*i+1]-data[:,2*i],study.cases[case]["leads"],rr,a,b,case))
    return stats,rows

def gate_report(study):
    key=list(study.jobs)[0]
    jobs=[study.jobs[key],study.jobs[key[:-1]+"2"]]
    zz=[]
    checks=[]
    for task in jobs:
        t0,z,ans=get(study,task["id"])
        first=ans["rows"][0]["values"]
        checks.append(passed_derivatives(z,t0,np.array([v["J"] for v in first]),np.array([v["from_static"] for v in first])))
        zz.append(z)
    data=layers(np.array(zz))
    lookup={name:data[:,i] for i,name in enumerate(jobs[0]["names"])}
    rows=[]
    for rr in RR:
        a,b=RR[rr][:2]
        ref=lookup[packet(rr,a,FULL)]
        effects={k:lookup[packet(rr,b,k)]-ref for k in (FULL,VOLUME,SHAPE,SHIFT,ROTATE)}
        effects["interaction"]=effects[FULL]-sum(effects[k] for k in (VOLUME,SHAPE,SHIFT,ROTATE))
        effects["missing"]=effects[FULL]-effects[VOLUME]
        for k,delta in effects.items():
            rows.extend(pair_differences(delta,["T4","R100"],rr,a,b,k))
    return checks,rows

def audit_tables(study):
    from autonomous4 import reviewed
    pilot=reviewed(study.d)
    base,original=pilot_report(pilot)
    diff,rows=gate_report(study)
    keys=["rr","start","stop","case","lead","policy","change_mohm","max_drift_mohm","resolved","L1_4096","L2_1024"]
    save(study.out/"pilot.csv",keys,original)
    save(study.out/"isolated.csv",keys,rows)
    write(study.out/"controls.json",encode(dict(pilot=base,steps=diff)))
    return base,diff

def gather(study,case):
    states={}
    for job in study.jobs.values():
        if job["case"]!=case:continue
        l=job["level"]-1
        z0,z,ans=get(study,job["id"])
        for i,row in enumerate(ans["rows"]):
            s=row["name"]
            if s in SPECIAL:continue
            entries=states.setdefault(s,[None,None])
            check(entries[l] is None,"duplicate response")
            fields=[z[i]]
            for f in ("from_static","J"):
                fields.append(np.array([np.atleast_1d(v[f]) for v in row["values"]]))
            entries[l]=np.stack(fields,axis=0)
    return {s:np.array(a).reshape(2,3,2,2,-1) for s,a in states.items()}

def analyse(study):
    check(sha(study.out/"plan.json")==study.version and
          len(study.audit())==len(study.jobs),"not complete")
    audit_tables(study)
    keys=["case","lead","rr","start","stop","policy","form","status"]
    measures=["A","B","C","A_B","B_C","A_C","interaction"]
    header=keys+[k+s for k in measures for s in ("_mohm","_drift_mohm","_resolved")]+["J_initial_ohm","false_dlnrho"]
    rows=[]
    counts=Counter()
    for case,info in study.cases.items():
        data=gather(study,case)
        for rr in RR:
            for a,b in zip(RR[rr],RR[rr][1:]):
                def state(p,k):
                    return data.get(study.table["aliases"][packet(rr,p,k)])
                def delta(k):
                    x,y=state(a,k),state(b,k)
                    return None if x is None or y is None else 1000*(y-x)
                A=delta(FULL)[:,0]
                terms=[delta(k) for k in (VOLUME,SHIFT,SHAPE,ROTATE)]
                cross=None if any(v is None for v in terms) else A-sum(v[:,0] for v in terms)
                for k in study.d.prep.plan["models"]:
                    changes=delta(k)
                    for i,lead in enumerate(info["leads"]):
                        for j,policy in enumerate(("soft","nearest")):
                            key=[case,lead,rr,a,b,policy,k]
                            if changes is None:
                                rows.append(key+["conflict"]+[""]*(len(header)-len(keys)))
                                counts["conflict"]+=1
                                continue
                            B,C=changes[:,0],changes[:,1]
                            diffs=[A,B,C,A-B,B-C,A-C,cross if k==FULL else None]
                            check(np.max(abs((A-B)+(B-C)-(A-C)))<1.e-8,"closure")
                            vals=[]
                            for v in diffs:vals+=(metric(v[:,:,j,i]) if v is not None else [""]*3)
                            J=state(a,k)[1,2,1,j,i]
                            # Linear equivalent of the A-B discrepancy if all of it were attributed to rho_H.
                            false=vals[9]/(1000*J) if abs(J)>1.e-9 and vals[11] else ""
                            counts["calculated"]+=1
                            rows.append(key+["calculated"]+vals+[J,false])
    expected=10*90*2*sum(len(v["leads"]) for v in study.cases.values())
    check(len(rows)==expected,"comparison count")
    table=study.out/"comparisons.csv"
    save(table,header,rows)
    summary=dict(version=study.version,packages=len(study.jobs),fields=study.fields,rows=len(rows),
                 counts=dict(counts),sha=sha(table),scope="hidden_reference_only")
    write(study.out/"summary.json",encode(summary))
    print(summary,flush=True)
