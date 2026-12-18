"""Подготовка VIII и контроль передачи в IX. Электрический решатель не вызывается."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from pulse8 import prepare as pulse

RUN = "4de91dbb1ed3f7859a07"
QUEUE = "943108b022efbe7eeb7efefe611713c8d56cd24c8b8a1d6c3df4c021d20a1241"
W = BASE/"weekend"/"private"
FACTORS = (*pulse.TISSUES, "geometry")
OUT = Path(__file__).parent/"private"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(raw).hexdigest() == expected, "sha " + path.name)
    return json.loads(raw)


def effects_mohm(ohm):
    """Один канал, один момент, одна опора. Бит j переключает фактор j."""
    v = np.asarray(ohm, dtype=float)
    require(v.ndim >= 1 and v.shape[0] in (16,32) and np.isfinite(v).all(), "full design")
    e = 1000*(v-v[0])
    for bit in (1,2,4,8,16):
        for mask in range(len(v)):
            if mask & bit:
                e[mask] -= e[mask ^ bit]
    require(np.allclose(e.sum(axis=0),1000*(v[-1]-v[0]),rtol=1e-10,atol=1e-9), "closure")
    return e


def check_cells(records):
    """Не допускаются подмена контекста, дубли или пропущенные сочетания."""
    keys = ("subject","rr","frame","set_id","record_id","lead","level","points",
            "policy","case","law","device","frequency_hz","origin","reference_sha")
    values = {}
    anchor = None
    for row in records:
        context = tuple(row[k] for k in keys)
        if anchor is None:
            anchor = context
        require(context == anchor and row["device"] == "Scorpion" and
                row["frequency_hz"] == 100000 and row["origin"] == "simulation", "context")
        idx = row["mask"]
        require(type(idx) is int and idx not in values, "duplicate")
        values[idx] = row["z_ohm"]
    require(set(values)==set(range(32)), "missing")
    return effects_mohm([values[i] for i in range(32)])


def inventory():
    data = pulse.prepare(verify=True)
    require(data["series"]=="synthetic_only" and data["transfer_approved"] is False,
            "physiology source")
    rows=[]
    for case in pulse.CASES:
        for law in pulse.LAWS:
            x=pulse.forward(case,law)
            require(len(x.time_s)==1600 and np.isfinite(x.rho_ohm_m).all() and
                    np.all((x.f>=0)&(x.f<=1)), "tissue inputs")
            for j,name in enumerate(pulse.TISSUES):
                rho=x.rho_ohm_m[:,j]
                signal=x.delta_ln_rho[:,j]
                # Ошибка линейного восстановления по узлам с шагом 10 мс.
                t=np.arange(len(signal))
                approx=np.interp(t,t[::20],signal[::20],period=len(t))
                rows.append(dict(case=case,law=law,tissue=name,
                    peak_blood_ms=float(x.time_s[np.argmax(x.f[:,j])]*1000),
                    blood_ptp_ml=float(np.ptp(x.f[:,j])*pulse.W[j]),
                    rho_ptp_ohm_m=float(np.ptp(rho)),
                    log_ptp=float(np.ptp(signal)),
                    peak_abs_ms=float(x.time_s[np.argmax(abs(signal))]*1000),
                    coarse_error=float(abs(approx-signal).max()),
                    source_sha=x.info["sha256"]))
    return rows


def audit(final=False):
    ledger=W/RUN
    q=read(ledger/"queue.json",QUEUE)
    require(q["run"]==RUN and q["mode"]=="final" and q["domain"]=="expanded"
            and not q["blocked"], "not final queue")
    root=BASE/"field7/private"/RUN
    plan=read(root/"plan.json",q["plan"])
    require(not plan["failed"] and not plan["preview"], "plan")
    parents=read(W/"final.json",q["parents"])
    source={p["batch_id"]:p for p in parents}
    require(len(source)==len(parents)==1440,"parents")
    out=[]
    seen=set()
    for i,unit in enumerate(q["units"]):
        ids=unit["ids"]
        p=[source[k] for k in ids]
        for x in p:
            if "leads" not in x:
                req=read(Path(x["folder"])/"request.json",x["request_sha"])
                require(req["device"]=="Scorpion" and req["frequency"]==100000 and
                        req["confirmed"] is True and Path(x["folder"]).name==x["batch_id"] and
                        all(req[k]==x[k] for k in ("subject","level","points","policy","anchor")),"parent")
                x.update(record_id=req["record_id"],leads=req["leads"])
            require((x["set_id"],x["anchor"])==(unit["set_id"],unit["anchor"]),"mismatch")
        tag=unit["set_id"],unit["anchor"],unit["group"]
        require(tag not in seen and len(set(ids))==len(ids)==8 and
                len({(x["policy"],x["points"],x["level"]) for x in p})==8 and
                len({(x["record_id"],tuple(x["leads"]),x["source"]) for x in p})==1,
                "mixed conditions")
        seen.add(tag)
        f=ledger/f"case{i:04}.json"
        status="pending"
        if f.exists():
            c=read(f)
            if c.get("skip")=="real":
                require(tag[2]=="approx","skip")
                status="skip"
            else:
                require(type(c.get("passed")) is bool and set(c["answers"])==set(ids),"case")
                status="passed" if c["passed"] else "failed"
                for k,sha in c["answers"].items():
                    read(root/k/tag[2]/"accepted.json",sha)
        out.append(dict(unit=i,stage=tag[2],anchor=tag[1],set_id=tag[0],
                        source=p[0]["source"],status=status))
    require(len(out)==360 and all((s,a,"real") in seen and (s,a,"approx") in seen
                                 for s,a,_ in seen), "coverage")
    if final:
        require(all(r["status"]!="pending" for r in out),"incomplete")
        done=read(ledger/"finished.json")
        for key in ("verified","analysis"):
            item=done[key]
            require(item["stored"] is True and item["sha256"]==item["storage_sha"],"archive")
        analysis=read(ledger/"analysis.json")
        inv=BASE/"inverse9/private"/analysis["inverse"]
        receipt=read(inv/"receipt.json")
        ext=receipt["detail"]["external"]
        require(ext["queue"]==QUEUE and ext["run"]==RUN and not ext["units"].get("pending")
                and not any(k.startswith("invalid") and v for k,v in ext["units"].items()),"IX")
        for name,h in receipt["outputs"].items():
            require(Path(name).name==name and hashlib.sha256((inv/name).read_bytes()).hexdigest()==h,"IX file")
    return out


if __name__=="__main__":
    from collections import Counter
    require(sys.argv[1:] in ([],["--final"]), "arguments")
    rows=inventory()
    units=audit("--final" in sys.argv)
    OUT.mkdir(exist_ok=True)
    for name,table in (("tissue",rows),("units",units)):
        with (OUT/(name+".csv")).open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    print(len(rows),Counter((x["stage"],x["source"],x["status"]) for x in units))
