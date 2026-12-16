"""Descriptive comparison of geometry changes versus the fixed fat sensitivity."""
from itertools import pairwise
import csv
from autonomous4 import Series,FULL,RR,packet,record,read,sha,check,HERE,np
from results4 import get,save,metric
from domain4 import ES

prior=ES.parent/"critical_review_20261216/channels.csv"

def angle(a,b):
    # Acute angle between lines. The sign of a fat change is free.
    x,y=a[...,0],a[...,1]
    check((np.hypot(x,y)>1e-6).all() and np.linalg.norm(b)>1e-8,"tiny vector")
    return np.degrees(np.arctan2(np.abs(x*b[1]-y*b[0]),np.abs(x*b[0]+y*b[1])))

def compare():
    study=Series()
    states={}
    rows=list(csv.DictReader(prior.read_text(encoding="utf-8-sig").splitlines()))
    refs={}
    for mm in (100,200):
        case=f"U1_T4_R{mm}"
        leads=study.cases[case]["leads"]
        check(leads==["T4",f"R{mm}"],"order")
        match=[next(x for x in rows if x["setup"]==case and x["lead"]==k) for k in leads]
        heart,fat=[np.array([float(x[key]) for x in match]) for key in ("J_heart","J_fat")]
        refs[case]=fat
        print(mm,"static",angle(heart,fat))
        for task in list(study.jobs.values())[:8]:
            if task["case"]!=case:continue
            key=task["id"]
            study.accept(task,record(study.out,key,study.version))
            _,z,res=get(study,key)
            for i,row in enumerate(res["rows"]):
                name=row["name"]
                arr=states.setdefault((case,name),np.full((2,2,2,2),np.nan))
                arr[task["level"]-1]=z[i].reshape(2,2,2)
    cols=["rr","start","stop","policy"]
    for size in (100,200):
        for name in ("chest_mohm","back_mohm","angle_deg"):
            cols.extend([name+str(size),name+str(size)+"_drift"])
    cols+=["abs_back_200_minus_100","abs_back_difference_drift","angle_100_minus_200","angle_difference_drift",
           "larger_abs_back","larger_angle"]
    out=[]
    for rr in RR:
        for a,b in pairwise(RR[rr]):
            for j,policy in enumerate(("soft","nearest")):
                row=[rr,a,b,policy]
                angles,backs=[],[]
                for case,fat in refs.items():
                    x,y=[states[case,packet(rr,p,FULL)][:,:,j] for p in (a,b)]
                    delta=1000*(y-x)
                    check(np.isfinite(delta).all(),"incomplete")
                    theta=angle(delta,fat)
                    for w in (delta[:,:,0],delta[:,:,1],theta):row+=metric(w)[:2]
                    backs.append(abs(delta[:,:,1]))
                    angles.append(theta)
                for w in (backs[1]-backs[0],angles[0]-angles[1]):row+=metric(w)[:2]
                for w in (backs,angles):
                    t,drift,ok=metric(w[0]-w[1])
                    row.append((100 if t>0 else 200) if ok else 0)
                out.append(row)
    check(len(out)==20,"count")
    save(HERE/"posterior.csv",cols,out)
    for p in ("nearest","soft"):
        a=[dict(zip(cols,y,strict=True)) for y in out if y[3]==p]
        for k in ("larger_abs_back","larger_angle"):
            print(p,k,[sum(x[k]==v for x in a) for v in (100,200,0)])
        for k in ("back_mohm100","back_mohm200","angle_deg100","angle_deg200"):
            x=np.abs([y[k] for y in a])
            print(k,*np.round([min(x),np.median(x),max(x)],4))
if __name__=="__main__":
    np.testing.assert_allclose(angle(np.array([[1.,0.],[-1.,0.],[1.,1.],[0.,1.]]),np.array([1.,0.])),[0,0,45,90])
    compare()
