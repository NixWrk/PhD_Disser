"""Validate the full CEM probes against the registered candidates and export small tables."""
import argparse
import csv
import io
import itertools
import numpy as np
from absolute import (inputs, candidates, make_plan, sha, OUT, HERE, PEOPLE, POSES,
                      FITS, read, require, anchor, MATERIALS, classify)

EDGES = [0,5,10,20,30,40,60,80,120,160,240,float("inf")]
LEADS = FITS + ("L60","L100","L140","L200")


def export(name, data, check):
    target = HERE / name
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    for r in data:
        writer.writerow({k:format(v,".11g") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    text = f.getvalue()
    if check:
        require(target.read_text(encoding="utf-8-sig")==text, f"Recalculation mismatch for {name}")
    else:
        target.write_text(text, encoding="utf-8",newline="")
    print(name,len(data))


def validate():
    path = OUT / "plan.local.json"
    manifest = read(path)
    require(manifest == make_plan(), "Local plans or pinned data changed")
    identity = sha(path)
    data = {}
    for job in manifest["jobs"]:
        participant = job["participant"]
        for c in job["contacts"]:
            lead = c["lead"]
            for name in ("reference", "seated","lying"):
                if lead.startswith("L") and name=="lying":
                    continue
                key = participant,lead,name
                row = read(OUT/("_".join(key)+".local.json"))
                require(key not in data and row["plan_sha"]==identity and
                        tuple(row[k] for k in ("participant","lead","scenario"))==key,"wrong case")
                expected = anchor if name=="reference" else job[name]
                np.testing.assert_allclose(row["rho"],expected,rtol=0,atol=1.e-10)
                classify(row["rho"],mode="primary",frequency_hz=100000,device="Scorpion")
                qc=row["qc"]
                require(qc["factorizations"]==1 and qc["right_hand_sides"]==2 and
                        qc["system_relative_residual"]<1e-7 and qc["reciprocity_ohm"]<1e-7,"solver check")
                require(np.isfinite([row["Z"],*row["J"]]).all(),"nonfinite response")
                if name=="reference":
                    np.testing.assert_allclose([row["Z"], *row["J"]],[c["expected_z"], *c["expected_j"]],rtol=0,atol=1e-7)
                    rings=np.array(row["rings"])
                    project=np.array(row["projection"])[:,2:]
                    require(rings.shape==(11,10) and np.all(rings[:,5:] >= abs(rings[:,:5])-1.e-8),"spatial sums")
                    np.testing.assert_allclose(project.sum(axis=0),rings.sum(axis=0),rtol=0,atol=1e-7)
                    np.testing.assert_allclose(row["J"],rings[:,:5].sum(axis=0),rtol=0,atol=1e-7)
                data[key]=row
    require(len(data)==46, "expected 18 spatial and 28 candidate probes")
    return data


def spatial(data):
    shells, summaries = [],[]
    for person, lead in itertools.product(PEOPLE, LEADS):
        field = data[person,lead,"reference"]
        rings = np.array(field["rings"])
        for j,tissue in enumerate(MATERIALS):
            signed, mass = rings[:,j],rings[:,5+j]
            require(mass.sum()>0,"empty tissue")
            total = mass.sum()
            share = total / rings[:,5:].sum()
            summaries.append(dict(person=person,lead=lead,tissue=tissue,J_ohm=signed.sum(),
                            absolute_element_sum_ohm=total, signed_over_absolute=signed.sum()/total,
                            element_magnitude_share_pct=100*share,
                            within_20mm_pct=100*mass[:3].sum()/total,within_40mm_pct=100*mass[:5].sum()/total,
                            within_80mm_pct=100*mass[:7].sum()/total))
            for i,(l,r) in enumerate(zip(EDGES,EDGES[1:])):
                shells.append(dict(person=person,lead=lead,tissue=tissue,d_min_mm=l,
                        d_max_mm=r if np.isfinite(r) else "unbounded",signed_J_ohm=signed[i],
                        sum_abs_element_J_ohm=mass[i],fraction_of_tissue_abs_pct=100*mass[i]/total))
    return shells,summaries


def levels(data):
    obs,fields=inputs()
    cases=candidates(obs,fields)
    rows,results,ratios,volume=[],[],[],[]
    for person,pose in itertools.product(PEOPLE,POSES):
        fit=cases[person,pose,"primary"]
        trend=cases[person,pose,"trend"]
        for mode,sol in (("primary",fit),("trend",trend)):
            volume.append(dict(person=person,pose=pose,mode=mode,status=sol["status"],
                active="|".join(sol["active"]),linear_max_abs_error_pct=100*sol["relative"],
                **{f"rho_{t}_ohm_m":x for t,x in zip(MATERIALS,sol["rho"])}))
        selected = []
        for (u,p,pair,size),measured in obs.items():
            if (u,p)!=(person,pose):
                continue
            leads = ("R"+size,"arm" if pair=="back_arm" else "L"+size)
            for channel,(lead,actual) in enumerate(zip(leads,measured),1):
                row=data[u,lead,p]
                ref,j=fields[u,lead]
                approx=ref + j@np.log(np.array(fit["rho"])/anchor)
                got=row["Z"]
                record=dict(person=u,pose=p,pair=pair,posterior_mm=int(size),channel=channel,lead=lead,
                        use="fit" if pair=="back_arm" else "other_record",
                        observed_ohm=actual,reference_ohm=ref,linear_ohm=approx,FEM_ohm=got,
                        FEM_minus_linear_ohm=got-approx,residual_ohm=got-actual,relative_pct=100*(got/actual-1))
                rows.append(record)
                if pair=="back_arm":
                    selected.append(record)
            ratios.append(dict(person=u,pose=p,pair=pair,size_mm=int(size),
                        channel2_over_1=measured[1]/measured[0],
                        FEM_channel2_over_1=data[u,leads[1],p]["Z"]/data[u,leads[0],p]["Z"]))
        require(len(selected)==8,"missing matched records")
        arms=np.array([r["observed_ohm"] for r in selected if r["lead"]=="arm"])
        diff=np.array([r["residual_ohm"] for r in selected])
        rel=np.array([r["relative_pct"] for r in selected])
        lower=(arms.max()-arms.min())/(arms.max()+arms.min())
        require(fit["relative"]+1e-8 >= lower,"arm lower bound violated")
        results.append(dict(person=person,pose=pose,arm_min_ohm=arms.min(),arm_max_ohm=arms.max(),
                    arm_constant_minimax_pct=100*lower,FEM_arm_ohm=data[person,"arm",pose]["Z"],
                    linear_minimax_pct=100*fit["relative"],FEM_max_pct=np.max(abs(rel)),
                    FEM_rmse_ohm=np.sqrt(np.mean(diff**2)),FEM_abs_mean_pct=np.mean(abs(rel)),
                    worst_lead=selected[np.abs(rel).argmax()]["lead"]))
    require(len(rows)==46 and len(ratios)==23,"coverage check")
    return rows,ratios,results,volume


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    data=validate()
    met,ratio,summary,volume=levels(data)
    sh,t=spatial(data)
    for name,rows in [("levels",met),("ratios",ratio),("fit",summary),("rho",volume),("shells",sh),("spatial",t)]:
        export(name+".csv",rows,args.check)
    print("Maximum errors",max(v["qc"]["system_relative_residual"] for v in data.values()),
          max(v["qc"]["reciprocity_ohm"] for v in data.values()),
          max(v.get("replay_error",0.) for v in data.values()))
    for r in summary:
        print(r["person"],r["pose"],*(round(float(r[k]),3) for k in
            ("arm_constant_minimax_pct","FEM_arm_ohm","linear_minimax_pct","FEM_max_pct","FEM_rmse_ohm")))
    hold=np.array([r["relative_pct"] for r in met if r["use"]=="other_record"])
    print("Excluded records, channels",len(hold),"MARE",np.mean(np.abs(hold)),"max",np.max(abs(hold)))


if __name__=="__main__":
    main()
