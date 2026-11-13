"""Calculate five-tissue sensitivities for all ten BMSTU sizes of U2."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PILOT = HERE.parent / "bmstu_five_tissue_pilot_20261110"
ALL_SIZES = HERE.parent / "bmstu_all_sizes_20261110"
SOURCE = ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory/bmstu_apparent_20261107"
WORK = ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory" / HERE.name


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def matlab_job(name, expression):
    matlab = shutil.which("matlab")
    if matlab is None:
        raise RuntimeError("MATLAB executable not found")
    result = WORK / f"{name}.local.json"
    if result.exists():
        raise FileExistsError(f"Existing calculation output for {name}")
    attempt = 1
    while (WORK / f"{name}_attempt_{attempt}_process.local.json").exists():
        attempt += 1
    log = WORK / f"{name}_attempt_{attempt}.log"
    launcher_log = WORK / f"{name}_attempt_{attempt}_launcher.log"
    status_path = WORK / f"{name}_attempt_{attempt}_process.local.json"
    preferences = WORK / f"{name}.preferences"
    temporary = WORK / f"{name}.temp"
    preferences.mkdir(exist_ok=True)
    temporary.mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment.update(MATLAB_PREFDIR=str(preferences), TEMP=str(temporary), TMP=str(temporary))
    command = f"addpath({quote(PILOT)},{quote(ALL_SIZES)}); " + expression(result)
    started = perf_counter()
    with launcher_log.open("w", encoding="utf-8") as output_stream:
        process = subprocess.Popen(
            [matlab, "-wait", "-logfile", str(log), "-batch", command],
            cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW, env=environment,
            stdout=output_stream, stderr=subprocess.STDOUT,
        )
        print(f"Started {name}, PID {process.pid}", flush=True)
        exit_code = process.wait()
    status = dict(exit_code=exit_code, elapsed_s=perf_counter()-started,
                  result_present=result.is_file())
    status_path.write_text(json.dumps(status, indent=2)+"\n", encoding="utf-8")
    print(name, status, flush=True)
    if exit_code != 0 or not result.is_file():
        diagnostic = log if log.exists() else launcher_log
        raise RuntimeError(diagnostic.read_text(encoding="utf-8", errors="replace")[-6000:])


def run_stage(stage):
    if stage == "materials":
        sys.path.insert(0, str(PILOT))
        import prepare as material_preparation
        material_preparation.main(
            subject_alias="georg",
            geometry_path=SOURCE / "georg_screened/geometry.local.json",
            reference_path=SOURCE / "georg_fem/results.local.json",
            work=WORK,
        )
    elif stage == "matrices":
        matlab_job("shared_prepare", lambda result:
                   f"bmstu_five_tissue_pilot('prepare',{quote(WORK)},{quote(result)},[],6,0);")
    elif stage == "solve":
        groups = ([50, 70, 90, 110, 130], [60, 80, 100, 120, 140])
        def worker(index):
            sizes = ",".join(map(str, groups[index]))
            matlab_job(f"worker_{index+1}", lambda result:
                       f"bmstu_all_sizes({quote(WORK)},{quote(result)},[{sizes}]);")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(worker, range(2)))
    elif stage == "merged-fat":
        control = WORK / "merged_fat_plan.local.json"
        plan = json.loads((WORK / "plan.local.json").read_text(encoding="utf-8"))
        scenario = next(s for s in plan["scenarios"]
                        if s["frequency_hz"] == 50000 and s["heart_scenario"] == "blood_proxy")
        scenario["rho"][4] = scenario["rho"][0]
        payload = json.dumps(dict(scenarios=[scenario]), indent=2)+"\n"
        if control.exists():
            assert control.read_text(encoding="utf-8") == payload
        else:
            control.write_text(payload, encoding="utf-8")
        groups = ([50, 70, 90, 110, 130], [60, 80, 100, 120, 140])
        def worker(index):
            sizes = ",".join(map(str, groups[index]))
            matlab_job(f"merged_fat_{index+1}", lambda result:
                       f"bmstu_all_sizes({quote(WORK)},{quote(result)},[{sizes}],{quote(control)});")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(worker, range(2)))
    else:
        matlab_job("derivative_qc", lambda result:
                   f"bmstu_five_tissue_pilot('qc',{quote(WORK)},{quote(result)},[1,2,3],6,0);")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=("materials", "matrices", "solve", "qc", "merged-fat"))
    for stage in parser.parse_args().stages:
        run_stage(stage)
