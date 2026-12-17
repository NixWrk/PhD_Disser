"""Evaluate prescribed volume changes, independently retain feasible nuisance vectors."""
from scipy.optimize import linprog
from source import (read, verify, check, inverse_root, save, np, pd)
from projection_check import Facets


def witness(a,b,box,y,h):
    cost=np.zeros(len(box)+1)
    cost[-1]=1.
    mat=np.vstack([b,-b])
    rhs=y-a*h
    result=linprog(cost,A_ub=np.column_stack([mat,-np.ones(len(mat))]),
                   b_ub=np.r_[rhs,-rhs],bounds=[*box,(0.,None)],method="highs",
                   options={"primal_feasibility_tolerance":1.e-10,"dual_feasibility_tolerance":1.e-10})
    check(result.success,"minimax")
    sol=np.clip(result.x[:-1],*box.T)
    gap=float(max(abs(b@sol-rhs)))
    check(abs(gap-result.fun)<1.e-7,"direct substitution")
    return sol,gap


def main():
    inv=inverse_root()
    groups=read(inv/"complete.json")["groups"]
    rows=[]
    for rr in (1,2):
        name=f"{rr}_2_nearest_archive"
        doc=read(verify(inv/name/"protocol.json",groups[name]["protocol.json"]))
        for setup,params in doc["setups"].items():
            channels=list(params["channels"].values())
            for stage,terms in (("motion",["x","y","z","rx","ry","rz","D"]),
                                ("combined",["x","y","z","rx","ry","rz","D","S","F","A","J","L"])):
                a=np.array([row["J"]["V"] for row in channels])
                b=np.array([[row["J"][k] for k in terms] for row in channels])
                box=np.array([doc["box"][k] for k in terms])
                f=Facets(np.column_stack([a,b]),np.vstack([doc["box"]["V"],box]))
                for batch in zip(*(row["observations"] for row in channels),strict=True):
                    y=np.array([row["y"] for row in batch])
                    for h in (-60.,0.,60.):
                        sol,gap=witness(a,b,box,y,h)
                        delta=abs(f.need(y,h)-gap)
                        check(delta<1.e-7,"independent check")
                        rows.append(dict(setup=setup,rr=rr,start=batch[0]["start"],stop=batch[0]["stop"],
                                  stage=stage,h=h,gap_mohm=gap,check_mohm=delta,
                                  **dict(zip(terms,sol,strict=True))))
    check(len(rows)==660,"trial count")
    save("endpoints.csv",rows)
    g=pd.DataFrame(rows)
    print(g.groupby(["stage","rr","h"]).gap_mohm.agg(["max",lambda r:sum(r<1.e-7),lambda r:sum(r<=1)]))
    print("discrepancy",g.check_mohm.max())


if __name__=="__main__":
    main()
