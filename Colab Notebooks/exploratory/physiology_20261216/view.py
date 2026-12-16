"""Generate a private, local, offline view. No recordings embedded in the repository."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from mixing import contrast

HERE=Path(__file__).resolve().parent
DEST=HERE/"private"
TRIALS=["U1_lying_back_arm_100","U1_lying_back_arm_200","U2_013","U2_014",
        "U2_seated_back_arm_100","U2_seated_back_arm_200"]
INPUTS={}


def require(test):
    if not test:
        raise ValueError("input consistency")


def source(file):
    f=HERE/file
    INPUTS[file]=hashlib.sha256(f.read_bytes()).hexdigest()
    return f


def rows(file):
    with source(file).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def labels(lead):
    if lead=="arms":return "ТТРКГ с рук"
    if lead.startswith("right"):return "Спина справа, "+lead[5:]+" мм"
    if lead.startswith("teps"):return "ТЕПС‑"+lead[4:]
    raise ValueError(lead)


def waves():
    table=rows("timing/summary.csv")
    pairs=rows("timing/paired.csv")
    coverage=rows("timing/coverage.csv")
    other=rows("timing/tolerance.csv")
    for trial in TRIALS:
        c,=[r for r in coverage if r["trial"]==trial]
        p,=[r for r in pairs if r["trial"]==trial]
        t,=[r for r in other if r["trial"]==trial]
        n=int(c["used"])
        subject=c["subject"].replace("U","У")
        posture={"lying":" лёжа","seated":" сидя","unspecified":""}[c["posture"]]
        desc=labels(c["bei1"] if c["bei2"]=="arms" else c["bei2"])
        sign=1 if c["bei1"]=="arms" else -1
        series=[]
        with np.load(source("timing/private/"+trial+".npz")) as w:
            x=w["ms"]
            window=(x<=650)&(x>=-100)
            require(n==int(p["n"]) and x[window].min()==-100 and x[window].max()==650)
            for i,k in enumerate(("ecg","bei1","bei2")):
                y=w[k][:,window]
                require(y.shape==(n,int(window.sum())) and np.isfinite(y).all())
                item=dict(label="ЭКГ" if not i else labels(c[k]),unit="мВ" if not i else "мОм",
                          bands=np.round(np.percentile(y,[25,50,75],axis=0),5).tolist())
                if i:
                    row,=[r for r in table if r["trial"]==trial and r["bei"]==str(i)]
                    require(c[k]==row["lead"])
                    item.update(amp=float(row["ptp_mohm_med"]),t=float(row["tmin_ms_med"]))
                series.append(item)
            yield dict(name=subject+posture+" · "+desc,day=c["day"],n=n,
                       series=series,x=x[window].tolist(),dt=sign*float(p["dtmin_ms_med"]),
                       test=[int(t["within_"+str(q)]) for q in (1,5,10,20,40)],total=int(t["comparisons"]))


def arms():
    tab=rows("arms/effects.csv")
    groups=["radius_shape_at_soft","reference_add_core","reference_add_mixed10",
            "reference_add_layer10","reference_add_both","radius_x_both_joint"]
    for s,k in (("U1","T4"),("U2","T4"),("U2","T3")):
        values=[]
        for key in groups:
            row,=[r for r in tab if r["subject"]==s and r["channel"]==k and
                  r["leads"]==k+"+R100" and r["effect"]==key]
            require(row["Z_pass"]=="1" and row["H_pass"]=="1" and row["A_present"]=="0")
            values.append([float(row["Z_F2"]),float(row["H_F2"])])
        yield dict(name=s.replace("U","У")+" · ТЕПС‑"+k[1],values=values)


def create():
    lung=rows("lung/curve_ms.csv")
    require(len(lung)==35)
    time={k:[float(r[k]) for r in lung] for k in ("G_time_ms","A_ml_s","C_ml_s","G_ml")}
    require(np.all(np.diff(time["G_time_ms"])>0))
    obj=dict(signals=list(waves()),hands=list(arms()),lung=time,
             mixes=[r for r in contrast() if r["replaced_ml_L"]==1.])
    text=source("template.html").read_text(encoding="utf-8")
    require(text.count("__DATA__")==1)
    body=json.dumps(obj,allow_nan=False,ensure_ascii=False,separators=(",",":"))
    require("<" not in body)
    DEST.mkdir(exist_ok=True)
    file=DEST/"pulse.html"
    file.write_text(text.replace("__DATA__",body),encoding="utf-8",newline="")
    INPUTS["private/pulse.html"]=hashlib.sha256(file.read_bytes()).hexdigest()
    (DEST/"view.json").write_text(json.dumps(INPUTS,indent=2,sort_keys=True),encoding="utf-8")
    print(len(obj["signals"]),len(lung),len(obj["hands"]),file.stat().st_size)


if __name__=="__main__":
    create()
