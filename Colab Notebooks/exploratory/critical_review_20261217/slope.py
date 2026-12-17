"""Known-volume diagnostic, executed outside the inverse estimator."""
from source import (FIELDS, IV, FIELD, DIRECT, KEY, read, verify, check, pd, np, HERE, write, save)


def slopes():
    plan=read(verify(FIELDS/"plan.json",FIELD))
    check(plan["iv"]==IV and len(plan["tasks"])==88,"V schedule")
    setup=read(verify(DIRECT/"plan.json",IV))["cases"]
    rows=[]
    for job in plan["tasks"]:
        if job["level"]!=2:
            continue
        folder=FIELDS/job["id"]
        rec=read(folder/"accepted.json")
        check(rec["id"]==job["id"] and rec["version"]==FIELD,"task identity")
        payload=rec["payload"]
        src=folder/payload["attempt"]/"response.json"
        ans=read(verify(src,payload["sha"]))
        check(ans["id"]==job["id"] and ans["version"]==FIELD,"answer identity")
        lead=setup[job["case"]]["leads"]
        values=np.asarray(ans["J"])
        check(values.shape==(2*len(lead),2*len(lead),25),"columns")
        for i,name in enumerate(lead):
            # One derivative is the central difference for -6 and +6 ml.
            # The second uses -12 and +12 ml.
            a=values[2*i,2*i+1]
            rows.append(dict(case=job["case"],rr=job["rr"],policy=job["policy"],lead=name,
                             slope=-1000*a[9]/12,large=-1000*a[10]/24))
    check(len(rows)==80,"L2 coverage")
    return pd.DataFrame(rows)


def main():
    x=pd.read_csv(HERE/"transitions.csv").merge(slopes(),on=["case","lead","rr","policy"],validate="m:1")
    check(len(x)==400,"all phases")
    x["prediction"]=x.external_ml*x.slope
    x["geometry"]=x.A_mohm-x["size"]
    x["linearization"]=x["size"]-x.prediction
    x["total_error"]=x.A_mohm-x.prediction
    x["step_effect"]=x.external_ml*(x.slope-x.large)
    np.testing.assert_allclose(x.total_error,x.geometry+x.linearization,atol=1.e-9,rtol=0)
    cols=["case","lead","policy",*KEY,"external_ml","A_mohm","size","slope","large","prediction",
          "geometry","linearization","total_error","step_effect"]
    write("error_path.csv",x[cols])
    rows=[]
    for keys,g in x.groupby(["case","lead","policy","rr"]):
        rows.append(dict(zip(["case","lead","policy","rr"],keys),n=len(g),slope=g.slope.iloc[0],
                         double_step=g.large.iloc[0],mean_signal=g.A_mohm.abs().mean(),
                         geometry=g.geometry.abs().mean(),linearization=g.linearization.abs().mean(),
                         total=g.total_error.abs().mean(),geometry_larger=(g.geometry.abs()>g.linearization.abs()).sum(),
                         offset=(g.geometry*g.linearization<0).sum(),max_step=g.step_effect.abs().max()))
    save("error_by_lead.csv",rows)


if __name__=="__main__":
    main()
