"""Report only the first complete, paired-grid block of IV. No queue writes."""
from autonomous4 import Series,FULL,SIMPLE,RR,PILOTS,packet,record,read,sha,check,HERE,np
from results4 import get,save,metric
import csv

def snapshot():
    study=Series()
    check(study.version=="3f913269fcf41f5cebe67b79f947c5beafd50283e7f3b13e09acfab99b6b7e03","release")
    case=PILOTS[0]
    values={}
    for task in list(study.jobs.values())[:4]:
        check(task["case"]==case,"first pair")
        key=task["id"]
        payload=record(study.out,key,study.version)
        study.accept(task,payload)
        _,z,res=get(study,key)
        for i,row in enumerate(res["rows"]):
            s=row["name"]
            v=values.setdefault(s,np.full((2,2,2,2,2),np.nan))
            y=np.array([a["from_static"] for a in row["values"]])
            v[task["level"]-1]=np.stack((z[i],y)).reshape(2,2,2,2)
    header=["rr","start","stop","ms","dH_ml","lead","policy","model","status"]
    coeffs=("A","B","C","A_B","B_C","A_C")
    for x in coeffs:header.extend([x+"_mohm",x+"_drift_mohm",x+"_pass"])
    rows=[]
    for rr in RR:
        for a,b in zip(RR[rr],RR[rr][1:]):
            def data(p,k):
                s=study.table["aliases"][packet(rr,p,k)]
                if s in study.plan["blocked"]:return None
                check(np.isfinite(values[s]).all(),"incomplete")
                return values[s]
            v=study.d.cycles[rr]["steps"][str(a)]
            A=1000*(data(b,FULL)-data(a,FULL))[:,0]
            for k in (FULL,*SIMPLE):
                x,y=data(a,k),data(b,k)
                for i,channel in enumerate(study.cases[case]["leads"]):
                    for j,policy in enumerate(("soft","nearest")):
                        row=[rr,a,b,v["dt_ms"],v["dH_ml"],channel,policy,k]
                        if x is None or y is None:
                            rows.append(row+["conflict"]+[""]*18)
                            continue
                        delta=(y-x)*1000
                        B,C=delta[:,0],delta[:,1]
                        check(np.max(abs((A-B)+(B-C)-(A-C)))<1.e-8,"closure")
                        row.append("calculated")
                        for u in (A,B,C,A-B,B-C,A-C):row+=metric(u[:,:,j,i])
                        rows.append(row)
    check(len(rows)==320,"scope")
    save(HERE/"first_pair.csv",header,rows)
    return list(csv.DictReader((HERE/"first_pair.csv").read_text(encoding="utf-8").splitlines()))

if __name__=="__main__":
    rows=snapshot()
    for c in ("T4","R100"):
        for p in ("nearest","soft"):
            for k in SIMPLE:
                r=[v for v in rows if v["lead"]==c and v["policy"]==p and v["model"]==k and v["status"]=="calculated"]
                valid=[v for v in r if v["A_pass"]==v["B_pass"]=="1"]
                flips=sum(float(v["A_mohm"])*float(v["B_mohm"])<0 for v in valid)
                errors=[abs(float(v["A_B_mohm"])) for v in r]
                print(c,p,k,"open",len(r),"stable",len(valid),"opposite",flips,"max",round(max(errors,default=0),3))
