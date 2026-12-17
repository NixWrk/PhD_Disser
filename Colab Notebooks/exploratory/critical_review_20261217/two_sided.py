"""Audit only the two completed finite-volume controls. Do not solve new fields."""
import sys
import tempfile
from pathlib import Path
from scipy.io import loadmat

from source import (CT, IV, FIELD, DIRECT, PRIVATE, FIELDS, read, verify, check, pd, np, save)
sys.path.insert(0,str(CT/"inverse_series/electric"))
from anchor5 import One, ROOT, verified, d, RR


def mesh_key(source):
    mat=loadmat(source)
    G=mat["G"].tocsr()
    check(np.all(np.diff(G.indptr)==4),"node count")
    ids=mat["nodes"].ravel()[G.indices].reshape(-1,3,4)
    check((ids==ids[:,0:1]).all(),"inconsistent gradient nodes")
    out=[tuple(row) for row in ids[:,0]]
    check(len(set(out))==len(out),"mesh uniqueness")
    return out,G.data.reshape(-1,3,4)


def basis(rr,overall,previous,task):
    anchor=One(rr)
    root=anchor.path
    proof=verified(root)
    verify(root/"ready.json",overall["bases"][str(rr)])
    stored=loadmat(root/"basis.mat")
    ids,deriv=mesh_key(root/"support.mat")
    index,original=previous
    loc=np.array([index.get(k,-1) for k in ids])
    shared=loc>=0
    np.testing.assert_array_equal(deriv[shared],original[loc[shared]])
    with tempfile.TemporaryDirectory() as td:
        anchor.path=Path(td)
        anchor.build()
        check(anchor.support==proof["files"]["support.mat"],"support")
    anchor.path=root
    samples=[]
    for i,step in enumerate((0.,-12.,-6.,6.,12.)):
        check(anchor.probes[i]==(("V" if i else "anchor"),step),"step order")
        regions,info=anchor.changes(anchor.items[str(i)][2])
        check(abs(info["ml"]-proof["qc"][i]["ml"])<1.e-7,"actual volume")
        if not i:
            base=regions
            v=info["ml"]
            np.testing.assert_array_equal(base,stored["delta"])
            continue
        entry=-(regions-base)[:,:,d.DYNAMIC]
        check(not np.any(entry[~shared]),"changed tetrahedron outside stored fields")
        np.testing.assert_allclose(entry@d.COEFF,stored["probes"][:,i],atol=1.e-13,rtol=0)
        policy=task["policy"]
        ix=("soft","nearest").index(policy)
        x=entry[shared,ix]
        volumes=anchor.vol[shared]@x
        check(abs(volumes.sum()-(info["ml"]-v))<1.e-7,"composition")
        samples.append((step,volumes,x,ix))
    return samples,loc[shared]


def main():
    before=read(verify(DIRECT/"plan.json",IV))
    plan=read(verify(FIELDS/"plan.json",FIELD))
    domain=CT/"motion_series/electric/private/domain"/before["domain"]
    meta=read(verify(domain/"all.json",before["index"]))
    ids,deriv=mesh_key(verify(domain/"support.mat",meta["support"]))
    prev={k:i for i,k in enumerate(ids)},deriv
    report=[]
    for task in plan["tasks"]:
        if not task["tests"]:
            continue
        rr=task["rr"]
        name=d.packet(rr,RR[rr][0],d.FULL)
        samples,ix=basis(rr,plan,prev,task)
        controller=FIELDS/task["id"]
        rec=d.record(FIELDS,task["id"],FIELD)
        q=read(verify(controller/rec["attempt"]/"response.json",rec["sha"]))
        def transfer(obj):
            return np.diag(np.array(obj["T"])[1::2,::2])
        target=transfer(q)
        current=task["case"]
        key,=[j["id"] for j in before["tasks"] if j["level"]==2 and j["case"]==current and name in j["names"]]
        record=d.record(DIRECT,key,IV)
        f=f"E{samples[0][3]+3}_{name}.mat"
        E=loadmat(verify(DIRECT/key/record["attempt"]/f,record["files"][f]))["E"][ix]
        values={r["name"]:1000*(transfer(r)-target) for r in q["rows"]}
        cols=np.array(q["J"])[1::2,::2,9:11]
        parts=[-1000*(x*d.COEFF).T@E for _,vol,x,_ in samples]
        slopes=np.stack([(parts[2]-parts[1]).sum(0)/12,(parts[3]-parts[0]).sum(0)/24],axis=1)
        for i,lead in enumerate(plan["cases"][current]["leads"]):
            np.testing.assert_allclose(slopes[i],-1000*cols[i,i]/[12,24],rtol=0,atol=1.e-7)
            for k,(step,vol,_,_) in enumerate(samples):
                obs=values[f"V_{k+2}"][i]
                opposite=values[f"V_{5-k}"][i]
                approx=slopes[i,0]*step
                a=parts[k][:,i]
                report.append(dict(setup=current,rr=rr,policy=task["policy"],lead=lead,
                    step=step,actual_step=vol.sum(),direct=obs,opposite=opposite,even=(obs+opposite)/2,
                    odd=(obs-opposite)/2,tangent=approx,step_error=obs-approx,first_variation=a.sum(),
                    nonlinear=obs-a.sum(),soft=a[0],lung=a[1],fat=a[2],
                    soft_ml=vol[0],lung_ml=vol[1],fat_ml=vol[2]))
    check(len(report)==20,"control coverage")
    save("two_sided.csv",report)
    t=pd.DataFrame(report)
    print(t[t.lead=="T4"].round(3).to_string(index=False))


if __name__=="__main__":
    main()
