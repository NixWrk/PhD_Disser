"""Verify the speed test from immutable receipts and the worker's timing log."""
from pathlib import Path
import math
import json
import sys
import dual4 as d

PAIR = ("U1_A_R200_b07_L1", "U1_A_R200_b07_L2")


def review(path):
    study = d.Dual()
    rows = [json.loads(line) for line in (path/"pairs.jsonl").read_bytes().splitlines()]
    stats = next(row for row in rows if row["stage"]=="accepted")
    d.check(tuple(stats["ids"]) == PAIR and stats["version"] == study.version and
            stats["driver"] == study.driver, "wrong measurement")
    serial = d.median(study.controls[study.jobs[PAIR[0]]["case"]])
    d.check(math.isclose(serial,stats["serial"]) and stats["elapsed"]>0 and
            math.isclose(stats["elapsed"]/serial,stats["ratio"]) and
            d.faster([stats["ratio"]], stats["min_gib"]) == stats["continue_dual"], "timing")
    quality, values, runtime = [], [], []
    for key in PAIR:
        rec = d.record(study.out,key,study.version)
        job = study.jobs[key]
        study.accept(job,rec)
        runtime.append(rec["elapsed"])
        folder = study.out/key/rec["attempt"]
        if job["level"] == 2:
            for name in ("input.json","response.json"):
                d.check(d.sha(folder/name)==d.sha(path/key/"try1"/name), "copy")
        doc = d.read(folder/"response.json")
        vals = [v for r in doc["rows"] for v in r["values"]]
        quality.extend([doc["qc0"]] + [v["qc"] for v in vals])
        values.append([entry["T"][i+1][i] for entry in vals for i in range(0,len(entry["T"]),2)])
    delta=max(abs(x-y) for x,y in zip(*values,strict=True))
    d.check(max(runtime)<=stats["elapsed"]<sum(runtime), "no overlap")
    print("seconds",runtime, "pair", stats["elapsed"], "median", serial,
          "fraction saved",1-stats["ratio"],"min sampled GiB",stats["min_gib"])
    print("QC including anchors",len(quality),"residual", max(v["residual"] for v in quality),
          "reciprocity",max(v["reciprocity"] for v in quality), "max grid deviation (ohm)",delta)


if __name__=="__main__":
    review(Path(sys.argv[1]))
