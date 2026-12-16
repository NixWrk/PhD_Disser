"""Reproduce the de-identified Z03 tables from immutable source data."""
import argparse
import csv
import io
import math
import numpy as np
from readings import HERE, SOURCES, audit, check
from controls import controls
from reference import geometry, model
from analysis_z03 import ce_checks, contrasts, cross_checks, scores, transfer


def csv_string(table):
    def field(v):
        if isinstance(v,(float,np.floating)):
            check(math.isfinite(v),"nonfinite statistic")
            return format(v,".12g")
        return str(v)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator="\n")
    writer.writeheader()
    for r in table:
        check(set(r)==set(table[0]) and all(v is not None for v in r.values()),"table fields")
        writer.writerow({k:field(v) for k,v in r.items()})
    return stream.getvalue()


def results():
    SOURCES.clear()
    verified,signals = audit()
    extra,switches = controls()
    geo = geometry(signals)
    residuals,bank = model(signals)
    cross = cross_checks(signals,bank)
    held = transfer(residuals)
    ce = ce_checks(signals,extra)
    tables = {"exports":verified, "signals":signals, "residuals":residuals, "ports":cross,
              "geometry":geo, "posture":contrasts(signals), "controls":extra, "switch":switches,
              "transfer":held, "contact_test":ce, "scores":scores(ce,held)}
    values = {k+".csv":csv_string(t) for k,t in tables.items()}
    values["sources.sha256"] = "".join(f"{h}  {p}\n" for p,h in sorted(SOURCES.items()))
    return values


def compare(values, create=False):
    for name,value in values.items():
        p = HERE/name
        if p.exists():
            check(value==p.read_text(encoding="utf-8"),"different result: "+name)
        else:
            check(create,"missing table: "+name)
    if create:
        for name,value in values.items():
            p = HERE/name
            if not p.exists():
                with p.open("x",encoding="utf-8",newline="") as f:
                    f.write(value)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create",action="store_true",help="write only missing tables")
    args = cli.parse_args()
    output = results()
    compare(output,args.create)
    print("Z03 OK | 31 + 8 exports | 58 levels | 14 port pairs |",len(output)-1,"tables")
