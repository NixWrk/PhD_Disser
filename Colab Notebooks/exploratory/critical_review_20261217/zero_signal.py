"""An algebraic ambiguity witness on the stored local operator, with no measured inputs."""
from scipy.optimize import linprog
from source import (FIELD, FIELDS, check, verify, read, save, pd, np)
from projection_check import normals


def counterweight(volume,tissue):
    a=volume*60
    g=tissue*.001
    matrix=np.column_stack((a,g))
    answer=linprog([-1,0,0,0,0],A_eq=matrix,b_eq=np.zeros(len(a)),
                   bounds=[(0,1)]+[(-1,1)]*4,method="highs",
                   options={"primal_feasibility_tolerance":1.e-10,"dual_feasibility_tolerance":1.e-10})
    check(answer.success,"zero-signal LP")
    h=60*answer.x[0]
    shifts=.001*answer.x[1:]
    check(0<=h<=60 and max(abs(shifts))<=.00100000001,"bounds")
    residual=max(max(abs((sign*h)*volume+tissue@(sign*shifts))) for sign in (-1,1))
    check(residual<1.e-8,"zero-signal substitution")
    # Cross-check optimum against the supporting planes of the bounded tissue response.
    n=normals(g)
    weight=abs(n@volume)
    nonzero=weight>0
    limit=min(60.,np.min(abs(n@g).sum(1)[nonzero]/weight[nonzero],initial=np.inf))
    check(abs(limit-h)<1.e-6,"supporting planes")
    return h,shifts,residual


def main():
    plan=read(verify(FIELDS/"plan.json",FIELD))
    cert=read(FIELDS/"complete.json")
    check(cert["version"]==FIELD and cert["fields"]==124,"field certificate")
    rows=[]
    for job in plan["tasks"]:
        case=job["case"]
        if job["level"]!=2 or job["policy"]!="nearest" or "T4_R" not in case:
            continue
        key=job["id"]
        root=FIELDS/key
        rec=read(verify(root/"accepted.json",cert["products"][key]))
        p=rec["payload"]
        answer=read(verify(root/p["attempt"]/"response.json",p["sha"]))
        check(answer["id"]==key and answer["version"]==FIELD,"identity")
        n=len(plan["cases"][case]["leads"])
        x=np.array([answer["J"][2*i][2*i+1] for i in range(n)])
        v=-1000*x[:,9]/12
        tissues=1000*np.column_stack((x[:,4],x[:,8],x[:,:3].sum(1),x[:,3]))
        h,z,r=counterweight(v,tissues)
        rows.append(dict(setup=case,rr=job["rr"],leads=n,rank=np.linalg.matrix_rank(tissues),
            half_width_ml=h,dln_soft=z[0],dln_fat=z[1],dln_arms=z[2],dln_join=z[3],residual_mohm=r))
    check(len(rows)==8,"two pairs and two triples for each anchor")
    save("zero_signal.csv",rows)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=="__main__":
    main()
