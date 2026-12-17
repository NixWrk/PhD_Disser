"""Audit IV. Keep each physical lead, RR fragment, replacement rule and denominator."""
from source import (HERE, IV, PRIVATE, DIRECT, KEY, check, read, verify, reference, np,
                    pd, write, save)

FULL = "native_V1D1TxyzR1"
SIZE = "native_V1D0TfixedR0"
SHAPE = "native_V0D1TfixedR0"
MOVE = "native_V0D0TxyzR0"
TURN = "native_V0D0TfixedR1"
INDEX = ["case","lead",*KEY,"policy"]
METHODS = {"size":SIZE,"deform":SHAPE,"translation":MOVE,"rotation":TURN,
           "size_move":"native_V1D0TxyzR0","fixed_shape":"native_V1D0TxyzR1",
           "fixed_volume":"native_V0D1TxyzR1","fixed_centre":"native_V1D1TfixedR1",
           "fixed_angle":"native_V1D1TxyzR0","ellipsoid":"ellipsoid_V1D1TxyzR1",
           "sphere":"sphere_V1D0TxyzR0"}
COMPARISONS = "d56d10c99bcc0539d185c58be0bf97407fdc9d9bc51b90099e3c7351d534f51e"


def audit():
    plan = read(verify(DIRECT/"plan.json",IV))
    status = read(DIRECT/"status.json")
    cert = read(DIRECT/"complete.json")
    check(status["version"]==cert["version"]==IV and len(cert["products"])==222
          and set(status["jobs"].values())=={"ok"} and set(status["jobs"])==set(cert["products"]),"IV receipt")
    check(sum(4*len(j["names"]) for j in plan["tasks"])==70256,"field totals")
    check(len(plan["blocked"])==79 and "r2_21_"+SHAPE in plan["blocked"],"exclusions")
    for k,h in cert["products"].items():
        verify(DIRECT/k/"accepted.json",h)
    df = pd.read_csv(verify(DIRECT/"comparisons.csv",COMPARISONS))
    check(not df.duplicated(INDEX+["form"]).any() and df.groupby(INDEX).size().eq(90).all(),"keys")
    ok = df.status=="calculated"
    check(ok.sum()==32040 and sum(~ok)==3960 and df.loc[~ok].iloc[:,8:].isna().all().all(),"missing rows")
    core = df[ok]
    for col in ("A_B","A_C","B_C"):
        i,j = col.split("_")
        np.testing.assert_allclose(core[i+"_mohm"]-core[j+"_mohm"],core[col+"_mohm"],atol=1.e-7,rtol=0)
    origin = df[df.form==FULL].copy()
    check(len(origin)==400 and origin.status.eq("calculated").all(),"native controls")
    expected = (origin.rr==2)&(origin.start==11)&(origin.stop==21)
    check(origin.interaction_mohm.isna().equals(expected) and expected.sum()==40,"interaction mask")
    out = origin.set_index(INDEX)[["A_mohm","A_drift_mohm","A_resolved","interaction_mohm",
                                   "interaction_resolved","A_C_mohm"]].copy()
    for col,method in METHODS.items():
        block = df[df.form==method].set_index(INDEX)
        out[col] = block.B_mohm
        out[col+"_ok"] = block.B_resolved
    total = out[["size","deform","translation","rotation"]].sum(axis=1,min_count=4)
    np.testing.assert_allclose(out.A_mohm-total,out.interaction_mohm,atol=1.e-7,rtol=0,equal_nan=True)
    file = PRIVATE/"iv/native.csv"
    meta = read(PRIVATE/"iv/verified.json")
    check(meta["iv"]["version"]==IV and meta["iv"]["sha"]==COMPARISONS,"bridge IV")
    control = pd.read_csv(verify(file,meta["tables"][file.name])).rename(columns={"setup":"case"})
    check(not control.duplicated(INDEX).any() and len(control)==400,"transfer")
    ctl = control.set_index(INDEX).loc[out.index]
    for left,right in (("A_mohm","change_mohm"),("interaction_mohm","interaction_mohm"),
                       ("A_C_mohm","native_linear_error_mohm")):
        np.testing.assert_allclose(out[left],ctl[right],atol=1.e-7,rtol=0,equal_nan=True)
    return df,out.reset_index().merge(reference()[KEY+["external_ml"]],on=KEY,validate="m:1")


def effects(df):
    result=[]
    for group,g in df.groupby(["case","lead","rr","policy","form"]):
        case,lead,rr,policy,form = group
        valid = g[g.status=="calculated"]
        a,b = valid.A_mohm,valid.B_mohm
        stable = (valid.A_resolved==1)&(valid.B_resolved==1)
        err = (a-b).abs()
        result.append(dict(case=case,lead=lead,rr=rr,policy=policy,form=form,total=len(g),valid=len(a),
                           mean_abs_A=a.abs().mean(),mae=err.mean(),maximum=err.max(),
                           beats_zero=(err<a.abs()-1.e-7).sum(),sign_flip=(a*b<0).sum(),
                           stable=stable.sum(),stable_flip=((a*b<0)&stable).sum(),
                           resolved_gap=(valid.A_B_resolved==1).sum(),
                           linear_mae=valid.B_C_mohm.abs().mean()))
    return pd.DataFrame(result)


def main():
    df, native = audit()
    write("transitions.csv",native)
    # No implied pooling over configurations carrying the same channel.
    summary = effects(df)
    write("models.csv",summary[summary.form.isin([*METHODS.values(),FULL])])
    data = native.set_index(INDEX[:-1]+["policy"])
    x,y = [data.xs(k,level="policy").sort_index() for k in ("soft","nearest")]
    check(x.index.equals(y.index),"replacement keys")
    diff = (x.A_mohm-y.A_mohm).abs()
    opposite = (x.A_mohm*y.A_mohm<0)
    print("full",len(native),"resolved",int(native.A_resolved.sum()),"max drift",native.A_drift_mohm.max(),
          "policy pairs",len(x),"max delta",diff.max(),"opposite",int(opposite.sum()))
    rows=[]
    for (setup,lead,rr),g in x.groupby(level=["case","lead","rr"]):
        keys = g.index
        h = y.loc[keys]
        rows.append(dict(case=setup,lead=lead,rr=rr,n=len(g),max_change=diff.loc[keys].max(),
            opposite=opposite.loc[keys].sum(),resolved_soft=g.A_resolved.sum(),
            resolved_nearest=h.A_resolved.sum(),max_drift=max(g.A_drift_mohm.max(),h.A_drift_mohm.max())))
    save("replacement.csv",rows)
    print("unique incompatible geometries by transition",
          df[df.status=="conflict"].drop_duplicates(KEY+["form"]).groupby("rr").size().to_dict())


if __name__=="__main__":
    main()
