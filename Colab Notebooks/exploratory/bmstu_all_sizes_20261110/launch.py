"""Run the missing FEM montages in two independent MATLAB processes."""
import argparse
import json
from pathlib import Path
from subprocess import CREATE_NO_WINDOW, Popen
import shutil
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT = ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory"
PILOT = OUTPUT / "bmstu_five_tissue_pilot_20261110"
WORK = OUTPUT / HERE.name


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--nonlinear",action="store_true")
    mode.add_argument("--merged-fat",action="store_true")
    args=parser.parse_args()
    matlab = shutil.which("matlab")
    if not matlab:
        raise RuntimeError("MATLAB not found")
    WORK.mkdir(exist_ok=True)
    def quote(value):
        return "'" + str(value).replace("'", "''") + "'"
    plan = None
    if args.nonlinear:
        tag, run_tag, groups = "nonlinear", "run_nonlinear", ([90], [110])
        plan = WORK / "nonlinear_plan.local.json"
    elif args.merged_fat:
        tag, run_tag, groups = "merged_fat", "run_merged_fat", ([50,70,90,120,140], [60,80,110,130])
        plan = WORK / "merged_fat_plan.local.json"
        source = json.loads((PILOT / "plan.local.json").read_text(encoding="utf-8-sig"))
        assert source["material_order"] == ["soft_background", "lung", "bone", "heart", "fat"]
        scenario = next(s for s in source["scenarios"]
                        if s["frequency_hz"] == 50000 and s["heart_scenario"] == "blood_proxy")
        scenario["rho"][4] = scenario["rho"][0]
        payload = json.dumps(dict(scenarios=[scenario]), indent=2) + "\n"
        if not plan.exists():
            plan.write_text(payload, encoding="utf-8")
        assert plan.read_text(encoding="utf-8-sig") == payload
    else:
        tag, run_tag, groups = "worker", "run", ([60,90,130], [70,80,120])
    attempt = 1
    while (WORK / f"{run_tag}_{attempt}.local.json").exists():
        attempt += 1
    start = perf_counter()
    workers = []
    for i, sizes in enumerate(groups, 1):
        result = WORK / f"{tag}_{i}.local.json"
        assert not result.exists()
        extra=","+quote(plan) if plan is not None else ""
        command = (f"addpath({quote(HERE)}); bmstu_all_sizes({quote(PILOT)},{quote(result)},"
                   f"[{','.join(map(str,sizes))}]{extra});")
        logfile = WORK / f"{tag}_{i}_attempt_{attempt}.log"
        assert not logfile.exists()
        proc = Popen([matlab, "-wait", "-logfile", str(logfile), "-batch", command],
                     cwd=ROOT, creationflags=CREATE_NO_WINDOW)
        workers.append((i, sizes, proc, result))
        print("Started", i, sizes, flush=True)
    stats = []
    for i, sizes, proc, result in workers:
        rc = proc.wait()
        stats.append(dict(worker=i, sizes=sizes, exit_code=rc, result_present=result.exists()))
    data = dict(wall_s=perf_counter()-start, workers=stats)
    (WORK / f"{run_tag}_{attempt}.local.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(data, flush=True)
    assert all(x["exit_code"] == 0 and x["result_present"] for x in stats)


if __name__ == "__main__":
    main()
