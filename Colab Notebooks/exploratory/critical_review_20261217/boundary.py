"""Post hoc first variations on the moving heart boundary from archived fields only."""
from pathlib import Path
import sys
import tempfile
from scipy.io import loadmat

from source import (HERE, CT, IV, PRIVATE, DIRECT, KEY, check, read, verify, reference,
                    np, pd, write, save)
from forward import FULL, INDEX
sys.path.insert(0,str(CT/"motion_series/electric"))
from domain4 import Domain, array, invoke, nib, COEFF, RHO, RR, packet, record


def occupancy(d, name):
    rr,p,item=d.items[name]
    mask=d.mask(item["source"])
    x=nib.affines.apply_affine(np.linalg.inv(d.transform(rr,item)),d.xyz)
    out=np.zeros((len(x),2,11))
    invoke(d.lib.sample,array(x),d.weights,mask,array(mask.shape,np.int32),d.lookup,d.xyz,out)
    counts=out.sum(axis=1)
    check(not counts[:,6:8].any(),"unexpected collision")
    return counts[:,:6].reshape(len(x),2,3)/4096


def contributions(x0,x1,e0,e1):
    """E includes element volume. First variation with forward and reciprocal fields."""
    change=(x1-x0)*COEFF
    return -1000*change.T@e0, -1000*change.T@e1


def diagnose():
    plan=read(verify(DIRECT/"plan.json",IV))
    d=Domain()
    check(d.key==plan["domain"] and np.array_equal(plan["rho"],RHO),"domain")
    original=d.path
    table=read(verify(original/"all.json",plan["index"]))
    with tempfile.TemporaryDirectory() as td:
        d.path=Path(td)
        d.build()
        check(d.support==table["support"],"support")
    d.path=original
    states={}
    for rr,points in RR.items():
        for p in points:
            name=packet(rr,p,FULL)
            m=d.path/(name+".mat")
            info=loadmat(verify(m,table["items"][name]["sha"]))
            counts=occupancy(d,name)
            h=info["heart"][:,1]
            for i in range(2):
                np.testing.assert_array_equal(counts[:,i].sum(1),h)
            states[name]=counts,info["dsigma"][:,2:]
    for rr,points in RR.items():
        for a,b in zip(points,points[1:]):
            x=states[packet(rr,a,FULL)]
            y=states[packet(rr,b,FULL)]
            np.testing.assert_allclose((y[0]-x[0])@COEFF,y[1]-x[1],atol=1.e-13,rtol=0)
    # Verify both the stored response and the sign of the volume-integrated field.
    source={}
    for task in plan["tasks"]:
        if task["level"]!=2 or set(states).isdisjoint(task["names"]):
            continue
        key=task["id"]
        rec=record(DIRECT,key,IV)
        tmp=DIRECT/key/rec["attempt"]
        result=read(verify(tmp/"response.json",rec["sha"]))
        for row in result["rows"]:
            if row["name"] not in states:
                continue
            for index in (0,1):
                name=row["name"]
                fname=f"E{index+3}_{name}.mat"
                link=task["case"],name,index
                check(link not in source,"duplicate")
                source[link]=(verify(tmp/fname,rec["files"][fname]),row["values"][index+2])
    check(len(source)==264,"field coverage")
    native=pd.read_csv(HERE/"transitions.csv").set_index(INDEX)
    rows=[]
    for case,setup in plan["cases"].items():
        for rr,points in RR.items():
            for ix,policy in enumerate(("soft","nearest")):
                cache={}
                for p in points:
                    name=packet(rr,p,FULL)
                    path,value=source[case,name,ix]
                    E=loadmat(path)["E"]
                    x=states[name][0][:,ix,:]
                    field=E*x.sum(1)[:,None]/RHO[7]
                    np.testing.assert_allclose(field.sum(0),np.atleast_1d(value["J"]),rtol=0,atol=1.e-9)
                    cache[p]=x,E
                for a,b in zip(points,points[1:]):
                    x,e=cache[a]
                    y,f=cache[b]
                    begin,end=contributions(x,y,e,f)
                    average=(begin+end)/2
                    volume=d.vol@(y-x)
                    for i,lead in enumerate(setup["leads"]):
                        z=native.loc[(case,lead,rr,a,b,policy),"A_mohm"]
                        obj=dict(case=case,lead=lead,rr=rr,start=a,stop=b,policy=policy,full=z,
                                 linear_a=begin[:,i].sum(),linear_b=end[:,i].sum(),
                                 mean=average[:,i].sum(),remainder=z-average[:,i].sum())
                        for j,tissue in enumerate(("soft","lung","fat")):
                            obj[tissue+"_ml"]=volume[j]
                            obj[tissue+"_a"]=begin[j,i]
                            obj[tissue+"_b"]=end[j,i]
                            obj[tissue+"_mean"]=average[j,i]
                        obj["unweighted_S_ml_per_m"]=volume@COEFF
                        rows.append(obj)
    check(len(rows)==400,"transitions")
    df=pd.DataFrame(rows)
    write("boundary.csv",df)
    print("full vs mean",df.remainder.abs().max(),"sign changes",int((df.full*df["mean"]<0).sum()))
    print("full vs endpoints",int((df.full*df.linear_a<0).sum()),int((df.full*df.linear_b<0).sum()))


if __name__=="__main__":
    diagnose()
