"""Повторное чтение back100 и проверка восьми входов VII, без решения поля."""
import csv
import json
import sys
from pathlib import Path
from size import kernel
from .adapter7 import HERE, VI, check, make7, p


def inputs():
    root = VI / "electric/private"
    for level, number in ((1,"6"), (2,"0")):
        name = f"U1_M_T4_R100_R1_L{level}_nearest_Q4096"
        files = list((root/"runs").glob("*/"+name+"/request.json"))
        valid = [f for f in files if (f.parents[1]/"verified.json").is_file() and
                 p.sha(f.parents[1]/"scope.json")==f.parents[1].name and
                 p.read(f.parents[1]/"verified.json")["packets"][name]["input"]==p.sha(f)]
        check(valid and len({p.sha(f) for f in valid})==1, "original_VI")
        src = p.read(valid[0])
        folder = root/"confirm/back100"/number
        receipt = p.read(folder/"accepted.json")
        dst = p.pinned(folder/"request.json", receipt["input"])
        answer = p.pinned(folder/"response.json", receipt["response"])
        check(dst["level"]==level and p.digest(dst)==receipt["input"] and
              receipt["rows"]==kernel.decode(dst,answer), "readback_VI")
        yield src,dst,answer


def verify():
    sys.path.insert(0,str(VI/"electric"))
    try:
        import group7
    finally:
        sys.path.pop(0)
    check(Path(group7.__file__).resolve()==VI/"electric/group7.py","group7_source")
    records=[]
    for src,dst,_ in inputs():
        for block in group7.BLOCKS:
            geo=group7.geometry(src["anchor"],src["level"],"all",src["points"],block)
            request=make7(src,dst,geo)
            proof=request["remesh7"]
            check(json.loads(p.encode(request))==request and p.digest(dst)==request["input6_sha"]
                  and request["files"]["mesh"]==dst["files"]["mesh"], "request_roundtrip")
            shared=[s["dh_ml"] for s in request["steps"] if s["shared6"]]
            check(shared==([0,-6,6] if block=="z6" else [0]), "shared")
            check(all(request["files"][f"step{j}"]["sha"]==s["sha"]
                      for j,s in enumerate(geo["steps"])), "unexpected_reordering")
            records.append(dict(level=src["level"],anchor=src["anchor"],points=src["points"],
                          nodes=dst["nodes"],block=block,states=len(request["steps"]),
                          shared6=len(shared),**{key:proof[key] for key in ("cells","reordered",
                          "contacts","area_error_mm2","centre_error_mm","verified_steps")}))
    check(len(records)==8 and sum(r["states"] for r in records)==84, "coverage")
    return records


if __name__=="__main__":
    rows=verify()
    with (HERE/"back100.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("back100",len(rows),sum(r["states"] for r in rows),sum(r["shared6"] for r in rows))
