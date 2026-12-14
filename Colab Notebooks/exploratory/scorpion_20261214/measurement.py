"""Audit the recorded level, independently of the FEM or assumed channel assignment."""
import argparse
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
from absolute import BACK, KEY, require, source, sha
from evaluate import export
sys.path.insert(0,str(BACK))
from verify_exports_20261119 import HEADER, identify, ARCHIVE_SHA256, read_intervals, verify


def audit(archive):
    require(sha(archive)==ARCHIVE_SHA256,"Unknown Scorpion archive")
    bins=source("bin_intervals_20261119.csv")
    intervals={tuple(r[k] for k in KEY):int(r["samples"]) for r in bins}
    rows={tuple(r[k] for k in KEY):r for r in source("pulse_levels_20261119.csv")
          if r["window"]=="inspiration_candidate"}
    require(len(intervals)==25 and len(rows)==23,"missing cases")
    seen=set()
    out=[]
    with ZipFile(archive) as z:
        for f in z.infolist():
            if not f.filename.lower().endswith(".txt"):
                continue
            key=tuple(map(str,identify(f.filename)))
            require(key in intervals and key not in seen,"wrong record")
            seen.add(key)
            head,_,body=z.read(f).partition(b"\n")
            require(tuple(head.decode("ascii").split())==HEADER,"header")
            q=np.loadtxt(BytesIO(body.replace(b",",b".")),usecols=(0,3,4,5,6))
            require(len(q)==intervals[key] and np.isfinite(q).all() and
                    np.all(np.diff(q[:,0])%256==1),"count/length")
            if key not in rows:
                continue
            row=rows[key]
            a,b=(round(1000*float(row[name])) for name in ("start_s","stop_s"))
            require(b-a==8000 and a>=1000 and b+1000<=len(q),"window")
            for ch in (1,2):
                v=q[a:b,ch]
                angle=q[a:b,ch+2]
                z0=np.median(v)
                shift=max(abs(np.median(q[a+d:b+d,ch])-z0) for d in (-1000,1000))
                fields=[f"ch{ch}_median_Z_ohm",f"ch{ch}_max_abs_median_shift_1s_ohm"]
                np.testing.assert_allclose([z0,shift],[float(row[k]) for k in fields],rtol=0,atol=5.1e-7)
                pair_mean=np.median(v.reshape(-1,2).mean(axis=1))
                out.append(dict(zip(KEY,key),channel=ch,z_ohm=z0,max_shift_one_s_ohm=shift,
                          half_even_odd_difference_ohm=abs(np.median(v[::2])-np.median(v[1::2]))/2,
                          paired_mean_minus_median_ohm=pair_mean-z0,median_angle_deg=np.median(angle),
                          conditional_in_phase_minus_median_ohm=np.median(v*np.cos(np.deg2rad(angle)))-z0))
    require(len(seen)==25 and len(out)==46,"Incomplete")
    return sorted(out,key=lambda r:tuple(r[k] for k in (*KEY,"channel")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--verify-bin",action="store_true")
    args=p.parse_args()
    if args.verify_bin:
        print(verify(args.archive,read_intervals(BACK/"bin_intervals_20261119.csv")))
    rows=audit(args.archive)
    export("measurement.csv",rows,args.check)
    for name,group in [("arm",[r for r in rows if r["channel"]==2 and r["pair"]=="back_arm"]),
                       ("all",rows)]:
        print(name,len(group))
        for k in list(rows[0])[6:]:
            m=max(group,key=lambda r:abs(r[k]))
            print(k,*[m[x] for x in (*KEY,"channel",k)])
