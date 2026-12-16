"""Offline ES2.5. Consume previously released numerical responses without any solve."""
from itertools import combinations
import argparse
import math
from inputs import (COLUMNS, KR, HERE, LOG, REF, RUNS, SUBJECTS, csv, digest, geometry,
                    inputs, io, np, posterior, require, series_one, series_three, spatial, table, teps)
from directions import H, L, F, S, angle, detailed, diagnostics, families, pad_controls, screen, stability
from observed import measured
from figures import proximity_chart, angle_chart
from audit import regions, order_counts


def signed(groups):
    finite = {(x["subject"],x["leads"],x["channel"]):float(x["value_mohm"])
              for x in table(RUNS[0]/"factors_changes.csv","I/factors_changes.csv") if x["effect"]=="heart_down"}
    require(len(finite)==21,"missing finite step in I")
    for g in groups:
        for i,k in enumerate(g.names):
            q = g.last[i]
            rel = np.ptp(g.data[:,i,H])/abs(q[H]) if len(g.data)>1 else None
            step = None
            if g.source=="III":
                step = g.details[-1,i,-1]
            elif g.source=="I":
                step = finite.get((g.subject,"+".join(g.names),k))
            yield dict(g.key, channel=k, **{c+"_ohm":v for c,v in zip(COLUMNS,q,strict=True)},
                       H_over_Z_pct=100*q[H]/q[0],linear_step_mOhm=-q[H],finite_step_mOhm=step,
                       finite_minus_linear_mOhm=step+q[H] if step is not None else None,
                       H_grid_span_pct=100*rel if rel is not None else None)


def directions_rows(groups):
    for g in groups:
        for i,j in combinations(range(len(g.names)),2):
            a,b = g.last[[i,j]]
            yield dict(g.key,first=g.names[i],second=g.names[j],
                       row_SFL_deg=angle(a[1:4],b[1:4]),row_SFLH_deg=angle(a[1:5],b[1:5]),
                       row_without_H_deg=angle(a[[1,2,3,5]],b[[1,2,3,5]]),
                       ratio_S=b[S]/a[S],ratio_F=b[F]/a[F],ratio_L=b[L]/a[L],ratio_H=b[H]/a[H])


def older_back(singles,bridge):
    """No joint eight-electrode geometry. Only compare single-array fingerprints."""
    d = {(g.subject,g.names[0]):g.last[0] for g in singles}
    check = {(g.subject,g.names[0]):g.last[0] for g in bridge}
    for owner in SUBJECTS:
        for name in ("R","L"):
            for size in ("60","100","140","200"):
                key = owner,name+size
                a,b = d[owner,"A"],d[key]
                alt = check.get(key)
                yield dict(subject=owner,channel=key[1],role="separate_CEM",
                           angle_SFL_to_A_deg=angle(a[1:4],b[1:4]),
                           angle_SFLH_to_A_deg=angle(a[1:5],b[1:5]),
                           ratio_H_to_A=b[H]/a[H],ratio_L_to_A=b[L]/a[L],
                           ratio_H_to_L=b[H]/b[L],ratio_H_to_F=b[H]/b[F],
                           bridge_Z_minus_primary_ohm=None if alt is None else alt[0]-b[0],
                           bridge_H_minus_primary_ohm=None if alt is None else alt[H]-b[H])


def proximity(singles, chest):
    selection = {(g.subject,g.names[0]):g.last[0] for g in singles}
    selection.update({(g.subject,g.names[1]):g.last[1] for g in chest})
    for r in geometry():
        x = selection[r["subject"],r["channel"]]
        yield dict(r,H_ohm=x[H],H_over_Z_pct=100*x[H]/x[0],
                   origin="TEPS" if r["channel"].startswith("T") else "single")


def scenarios(groups):
    """Range across the approved family, including uncertainty in the same tissue column."""
    for name in sorted({g.base for g in groups if len(g.names)==2}):
        rows = [g for g in groups if g.base==name]
        for j,k in enumerate(rows[0].names):
            a = np.array([g.data[:,j,1:5] for g in rows])
            values = np.ptp(a,axis=1)/abs(a[:,-1])
            delta = -np.stack([g.details[:,j,-1] for g in rows])
            yield dict(setup=name,lead=k,scenarios=len(rows),
                       max_S_span_pct=100*max(values[:,0]),max_F_span_pct=100*max(values[:,1]),
                       max_L_span_pct=100*max(values[:,2]),max_H_span_pct=100*max(values[:,3]),
                       min_H_ohm=np.min(a[:,:,3]),max_H_ohm=np.max(a[:,:,3]),
                       max_finite_minus_linear_mOhm=np.max(abs(a[:,:,3]-delta)))


def compute():
    profile = inputs()
    one = series_one()
    three = series_three()
    singles,bridge = posterior(profile)
    chest,fd = teps(profile)
    main = [g for g in three if g.case==REF]
    require(len(main)==16 and all(all(screen(g.data)) for g in chest+three), "mesh screen")
    groups = singles+chest+one+main
    multi = [g for g in groups if len(g.names)>1]
    require(len(multi)==47, "comparison registry")
    angle_table = [r for g in multi for r in diagnostics(g)]
    cond = {q["setup"]:float(q["ref_dist_mohm"]) for q in table(KR/"conditions.csv")}
    replay = [abs(r["cone_L2"]-cond[r["subject"]+"_"+r["leads"].replace("+","_")])
              for r in angle_table if r["series"]=="III" and r["unit"]=="mOhm"]
    require(len(replay)==14 and max(replay)<1e-8, "KR3 geometry check")
    compare = stability(three)+stability(chest)
    n = sum(q["pass_count"] for q in compare if q["series"]=="III"
            and q["columns"]=="SF" and q["unit"]=="mOhm")
    require(n==396,"KR3 SF perturbation")
    trials,pulse = measured(chest,singles,three)
    metadata = [dict(paired_derivative_controls=110,max_abs_FD2_minus_J_ohm=fd,
                     cone_controls=len(replay),max_abs_cone_difference_mOhm=max(replay),
                     SF_check_pass=n,mesh_pairs=420,accepted_CT=2,
                     frequency_Hz=100000,status="exploratory_hypothesis_not_validated")]
    return {"signed":list(signed(groups)), "proximity":list(proximity(singles,chest)),
            "spatial":spatial(singles),"posterior":list(older_back(singles,bridge)),
            "rows":list(directions_rows(multi)), "angles":angle_table,
            "stability":compare, "common":families(three)+families(chest),
            "partition":detailed(three), "pad_effect":pad_controls(one),
            "ranges":list(scenarios(three)), "trials":trials, "pulse":pulse,
            "regional":list(regions(one,three,chest)),"order":order_counts(one+three+chest),
            "checks":metadata}


def render_csv(rows):
    buf = io.StringIO(newline="")
    cols = list(rows[0])
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(cols)
    for row in rows:
        require(list(row)==cols,"schema")
        line = []
        for v in row.values():
            if isinstance(v,(float,np.floating)):
                require(math.isfinite(v),"nonfinite")
                v = format(v,".11g")
            line.append(v)
        writer.writerow(line)
    return buf.getvalue().encode("utf-8")


def products():
    LOG.clear()
    tables = compute()
    data = {k+".csv":render_csv(v) for k,v in tables.items()}
    data["distance.svg"] = proximity_chart(tables["proximity"])
    data["angles.svg"] = angle_chart(tables["angles"])
    for script in ("run.py","inputs.py","directions.py","observed.py","figures.py","audit.py","test_leads.py"):
        f = HERE/script
        if f.is_file():
            LOG[script] = digest(f.read_bytes().replace(b"\r\n",b"\n"))
    data["sources.csv"] = render_csv([dict(source=k,sha256=v) for k,v in sorted(LOG.items())])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="create previously absent products")
    args = parser.parse_args()
    data = products()
    files = {HERE/k:v for k,v in data.items()}
    for f,v in files.items():
        if f.exists():
            require(f.read_bytes().replace(b"\r\n",b"\n")==v,"mismatch "+f.name)
        else:
            require(args.write,"missing "+f.name)
    for f,v in files.items():
        if not f.exists():
            with f.open("xb") as stream:
                stream.write(v)
    print(f"OK: {len(data)} products, {len(LOG)} sources.")


if __name__=="__main__":
    main()
