"""What the added arm channel changes in the first accepted three-lead set."""
from autonomous4 import Series,FULL,RR,packet,record,read,sha,check,HERE,np
from results4 import get,save,metric
from itertools import pairwise

def compare():
    study=Series()
    pair="U1_T4_R100"
    triple="U1_A_T4_R100"
    states={}
    for task in list(study.jobs.values())[:6]:
        key=task["id"]
        check(task["case"] in (pair,triple),"unexpected task")
        study.accept(task,record(study.out,key,study.version))
        _,z,res=get(study,key)
        for i,row in enumerate(res["rows"]):
            s=row["name"]
            v=states.setdefault((task["case"],s),np.full((2,2,2,z.shape[-1]),np.nan))
            v[task["level"]-1]=z[i].reshape(2,2,-1)
    rows=[]
    fields=["rr","start","stop","policy"]
    for k in ("A","T4","R100","T4_added","R100_added"):
        fields+=[k+"_mohm",k+"_drift",k+"_stable"]
    for rr in RR:
        for a,b in pairwise(RR[rr]):
            def delta(case):
                x,y=[states[case,packet(rr,p,FULL)] for p in (a,b)]
                check(np.isfinite(x+y).all(),"incomplete")
                return 1000*(y-x)
            two=delta(pair)
            three=delta(triple)
            for i,policy in enumerate(("soft","nearest")):
                joint=three[:,:,i]
                diff=joint[:,:,1:]-two[:,:,i]
                row=[rr,a,b,policy]
                for x in (*joint.transpose(2,0,1),*diff.transpose(2,0,1)):row+=metric(x)
                rows.append(row)
    check(len(rows)==20,"count")
    save(HERE/"triple.csv",fields,rows)
    for p in ("nearest","soft"):
        part=np.array([v[4:] for v in rows if v[3]==p])
        print(p, "stable",part[:,2::3].sum(0),"max",np.abs(part[:,::3]).max(0))
        for i,j in ((0,3),(3,6),(0,6)):
            valid=(part[:,i+2]>0)&(part[:,j+2]>0)
            s=part[valid,i]*part[valid,j]
            print(fields[4+i],fields[4+j],"same",int(sum(s>0)),"opposite",int(sum(s<0)))
if __name__=="__main__":compare()
