"""Verify the frozen III run and export only anonymous comparisons."""
import csv
from pathlib import Path
import hashlib
import json
import math

HERE=Path(__file__).resolve().parent
VERSION="b811bed3d7a3c024d6b0cb9e490fb55dd83bcfd5c83e420720426171cdad2fd8"
SRC=HERE.parent/"private/runs"/VERSION
def check(ok):
    if not ok: raise ValueError("series III mismatch")
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(p):return list(csv.DictReader(p.read_text(encoding="utf-8-sig").splitlines()))
def verify():
    check(sha(SRC/"plan.json")==VERSION)
    plan=load(SRC/"plan.json")
    out=load(SRC/"summary.json")
    check(out["version"]==VERSION and out["complete"] and out["batches"]=={"ok":244})
    a=out["analysis"]
    check(a["accepted"]==1920 and a["complete"] and a["cases"]==480)
    for n,item in a["files"].items():
        check(n==Path(n).name and sha(SRC/"analysis"/n)==item["sha256"])
    residual=[]
    reciprocity=[]
    for q in plan["tasks"]:
        r=load(SRC/q["id"]/"accepted.json")
        data=r["payload"]
        check(r["version"]==VERSION and r["id"]==q["id"] and set(data["answers"])==set(q["cases"]))
        serial=json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
        check(hashlib.sha256(serial.encode()).hexdigest()==r["sha256"])
        for ans in data["answers"].values():
            for m in ("base","heart_down"):
                qc=ans["modes"][m]["qc"]
                residual.append(qc["system_relative_residual"])
                reciprocity.append(qc["reciprocity_ohm"])
    check(len(residual)==3848 and all(0<=v<1e-7 for v in residual+reciprocity))
    print("solves, max residual, max reciprocity",len(residual),max(residual),max(reciprocity))
    refs=rows(SRC/"controls.csv")
    check(len(refs)==120 and all(x['passed']=='1' for x in refs))
    shifts=rows(SRC/"analysis/shifts.csv")
    heart=rows(SRC/"analysis/heart.csv")
    for base in ("U1_A_T4","U2_A_T4","U2_T3_T4"):
        for channel in base.split("_")[1:]:
            keep=[r for r in heart if r["base"]==base and r["channel"]==channel and
                  r["level"]=="2" and r["integration"]=="fresh"]
            check(len({x["id"] for x in keep})==len(keep)==30)
            ref,=[float(x["heart_step_mohm"]) for x in keep if x["id"]==base+"_reference_soft"]
            change=[float(r["heart_step_mohm"])-ref for r in keep if r["id"]!=base+"_reference_soft"]
            z,d=[next(r for r in shifts if r["base"]==base and r["channel"]==channel and r["metric"]==key)
                 for key in ("Z_ohm","heart_step_mohm")]
            check(d["eligible"]==z["eligible"]=="29" and math.isclose(min(change),float(d["min_eligible"])) and
                  math.isclose(max(change),float(d["max_eligible"])))
            print(base,channel,max(abs(float(z[k])) for k in ("min_eligible","max_eligible")),
                  ref,max(map(abs,change))*100/abs(ref))
    for key in ("controls","legacy","analysis/shifts","analysis/within","analysis/heart","analysis/review"):
        p=SRC/(key+".csv")
        out=HERE/p.name
        data=p.read_bytes().replace(b"\r\n",b"\n")
        if not out.exists():
            with out.open("xb") as f:f.write(data)
        check(out.read_bytes().replace(b"\r\n",b"\n")==data)
if __name__=="__main__":verify()
