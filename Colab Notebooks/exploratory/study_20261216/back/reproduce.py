"""Исходные версии, краткая сводка и локальная выдача графиков. Никаких внешних отправок."""
import argparse
import hashlib
import unittest
import zipfile
from signals import (ROOT,BACK,OUT,X,ES,SC,KR,HERE,read,sha,check,table,write,dump,process)
from paired_results import compare


def sources():
    protocol = ROOT/"Experiments/posterior_20261119"
    paths = [protocol/v for v in ("PROTOCOL.md","RECORDINGS.md")]
    paths += [BACK/(v+"_20261119"+ext) for v,ext in [
        ("analyze_recordings",".py"),("verify_exports",".py"),("summarize_pulse",".py"),
        ("pulse",".py"),("ecg_assignment",".csv"),("bin_intervals",".csv"),
        ("inspiration_windows",".csv"),("pulse_levels",".csv")]]
    paths += [X.parent/"scorpion_v2/inspect_scorpion_bin.py",ES/"sessions/pairs.csv",SC/"measurement.csv",
              KR/"channels.csv",KR/"recover.py",KR/"observed.csv",ES/"arm_series/electric/findings/controls.csv"]
    return "".join(hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()+
                   "  "+p.relative_to(ROOT).as_posix()+"\n" for p in paths)


def verify_inputs():
    check((HERE/"sources.sha256").read_text(encoding="utf-8")==sources(),"source version")


def counts():
    records = table(OUT/"registry.csv")
    out = []
    for group in ("back_arm","bilateral"):
        for mm in ("60","100","140","200"):
            rows = [r for r in records if r["pair"]==group and r["mm"]==mm]
            out.append(dict(pair=group,size_mm=mm,records=len(rows),
                            windows=sum(r["start_s"]!="" for r in rows),
                            pulse_accepted=sum(r["pulse"]=="candidate" for r in rows),
                            insufficient=sum(r["pulse"]=="insufficient" for r in rows),
                            missing=sum(r["pulse"]=="missing_window" for r in rows),
                            linked_to_III=sum(int(r["matched"]) for r in rows)))
    return out


def prepare():
    verify_inputs()
    process(full=True)
    compare()
    check(counts()==[{k:v if k in ("pair","size_mm") else int(v) for k,v in r.items()}
                     for r in table(HERE/"counts.csv")],"sample size changed")
    from charts import render
    render()


def release():
    verify_inputs()
    import test_back
    tests = unittest.defaultTestLoader.loadTestsFromModule(test_back)
    count=tests.countTestCases()
    result=unittest.TextTestRunner(verbosity=1,failfast=True).run(tests)
    check(count>0 and result.wasSuccessful() and not result.skipped and result.testsRun==count,"tests")
    verify_inputs()
    pack = OUT/"figures_16x9.zip"
    pages = read(OUT/"figures.json")["images"]
    with zipfile.ZipFile(pack,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for v in pages:
            z.write(OUT/"figures"/v["figure"],v["figure"])
    with zipfile.ZipFile(pack) as z:
        check(all(hashlib.sha256(z.read(p["figure"])).hexdigest()==p["sha256"] for p in pages),"PNG ZIP")
    paths = [OUT/v for v in ("back_19_11.pdf","back_19_11.xlsx","figures_16x9.zip","binary.json",
             "registry.csv","signals.csv","cycles.csv","levels.csv","grid.csv","paired.csv","figures.json","model.json")]
    paths.extend(sorted((OUT/"curves").glob("*.csv")))
    paths.extend(sorted((OUT/"figures").glob("*.png")))
    data=dict(tests=count,verified=True,device="Scorpion",frequency_hz=100000,electrical_runs=0,
              archive_sha=read(OUT/"binary.json")["archive"],series_iii=read(OUT/"model.json")["version"],
              files={p.relative_to(OUT).as_posix():sha(p) for p in paths},
              programs={p.name:sha(p) for p in sorted(HERE.iterdir())
                        if p.suffix in (".py",".mjs",".sha256",".csv")})
    dump(OUT/"verified.json",data)
    check(read(OUT/"verified.json")==data,"verification index")
    print("verified",count,"tests",len(data["files"]),"local files")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("prepare","release"))
    args=cli.parse_args()
    (prepare if args.stage=="prepare" else release)()
