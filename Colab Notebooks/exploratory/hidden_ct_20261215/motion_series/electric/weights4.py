"""Signed contributions in the heart and the first variation at the prior phase."""
from domain4 import Domain,RR,PREP,read,sha,loadmat,record,check,m,np,RHO,HERE
from solve4 import PILOTS
from autonomous4 import reviewed,Series
from results4 import get,save,audit_tables

def report(d,study):
    rows=[]
    for case in PILOTS:
        for l in (1,2):
            key=f"{case}_L{l}"
            ans=record(study.out,key,study.version)
            tmp=study.out/key/ans["attempt"]
            _,z,raw=get(study,key)
            for i,rec in enumerate(raw["rows"]):
                name=rec["name"]
                rr,p,_=d.items[name]
                x=loadmat(d.path/(name+".mat"))
                h=x["heart"][:,1]
                for k,policy in ((3,"soft"),(4,"nearest")):
                    fn=f"E{k}_{name}.mat"
                    check(sha(tmp/fn)==ans["files"][fn],"changed field")
                    E=loadmat(tmp/fn)["E"]
                    effects=h[:,None]*E/RHO[7]
                    v=rec["values"][k-1]
                    m.close(effects.sum(0),np.atleast_1d(v["J"]),1.e-9)
                    if i%2:continue
                    other=raw["rows"][i+1]["name"]
                    check(d.items[other][:2]==(rr,RR[rr][1]) and p==RR[rr][0],"transition")
                    y=loadmat(d.path/(other+".mat"))
                    dh=y["heart"][:,1]-h
                    diff=(y["dsigma"]-x["dsigma"])[:,k-1]
                    terms=-1000*diff[:,None]*E
                    real=1000*(z[i+1,k-1]-z[i,k-1])
                    released=terms[dh<0].sum(0)
                    entered=terms[dh>0].sum(0)
                    same=terms[dh==0].sum(0)
                    m.close(terms.sum(0),released+entered+same,1.e-8)
                    for j,lead in enumerate(study.cases[case]["leads"]):
                        c=effects[:,j]
                        s=c.sum()
                        total=np.abs(c).sum()
                        rows.append([case,lead,l,rr,p,RR[rr][1],policy,s,total,abs(s)/total,
                                     released[j],entered[j],same[j],terms[:,j].sum(),real[j],
                                     real[j]-terms[:,j].sum()])
    return rows

if __name__=="__main__":
    d=Domain()
    p=reviewed(d)
    rows=report(d,p)
    check(len(rows)==48,"row count")
    save(HERE/"weights.csv",["case","lead","level","rr","start","stop","policy","J_ohm","abs_sum_ohm",
         "signed_abs_ratio","released_mohm","entered_mohm","constant_mohm","linear_mohm","full_mohm","difference_mohm"],rows)
    if (HERE/"private"/"runs"/"3f913269fcf41f5cebe67b79f947c5beafd50283e7f3b13e09acfab99b6b7e03"/"gate.json").exists():
        s=Series()
        print(audit_tables(s))
        for filename in ("pilot.csv","isolated.csv"):
            (HERE/filename).write_bytes((s.out/filename).read_bytes())
    print("verified",len(rows))
