"""Run and time the independent MATLAB workloads in fresh processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter, sleep

import psutil

from prepare import ROOT, WORK, core

HERE = Path(__file__).resolve().parent


def matlab_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def matlab_job(name, mode, ids, threads, gpu=0, timeout=900):
    matlab = shutil.which("matlab")
    if not matlab:
        raise RuntimeError("MATLAB executable not found")
    log = WORK / f"{name}.log"
    output = WORK / f"{name}.local.json"
    assert not log.exists() and not output.exists()
    command = (f"addpath({matlab_quote(HERE)}); "
               f"bmstu_five_tissue_pilot({matlab_quote(mode)},{matlab_quote(WORK)},"
               f"{matlab_quote(output)},[{','.join(map(str,ids))}],{threads},{gpu});")
    start = perf_counter()
    print(f"Start {name}: {len(ids)} tasks, {threads} host threads, GPU {gpu}", flush=True)
    proc = subprocess.Popen([matlab, "-wait", "-logfile", str(log), "-batch", command],
                            cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    peak = 0
    samples = 0
    timed_out = False
    process = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            processes = [process, *process.children(recursive=True)]
            rss = 0
            for child in processes:
                try:
                    rss += child.memory_info().rss
                except psutil.Error:
                    pass
            peak = max(peak, rss)
            samples += 1
        except psutil.Error:
            pass
        if perf_counter()-start > timeout:
            for child in reversed(process.children(recursive=True)):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            proc.terminate()
            timed_out = True
            break
        sleep(.5)
    rc = proc.wait(timeout=20)
    status = dict(name=name, exit_code=rc, timed_out=timed_out, wall_s=perf_counter()-start,
                  peak_process_tree_rss_gib=peak/(1<<30), memory_samples=samples,
                  output_present=output.is_file(), logical_host_threads=threads)
    core.write_new(WORK / f"{name}_process.local.json", status)
    print(status, flush=True)
    if mode != "gpu" and (rc != 0 or not output.is_file()):
        raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-5000:] if log.exists() else str(status))
    return status


def run_stage(stage):
    ids = list(range(1, 13))
    start = perf_counter()
    if stage == "prepare":
        attempt = 1
        name = "shared_prepare"
        while (WORK / f"{name}.log").exists():
            attempt += 1
            name = f"shared_prepare_{attempt}"
        jobs = [matlab_job(name, "prepare", [], 6)]
    elif stage == "cpu1":
        jobs = [matlab_job("cpu_one", "cpu", ids, 12)]
    elif stage == "cpu2":
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(matlab_job, f"cpu_two_{i+1}", "cpu", ids[i::2], 6)
                       for i in range(2)]
            jobs = [x.result() for x in futures]
    elif stage == "qc":
        jobs = [matlab_job("derivative_qc", "qc", [1,2,3], 6)]
    else:
        # Same full-size workload, isolated on each card for a direct comparison.
        jobs = [matlab_job(f"{stage}_{gpu}", "gpu", [1], 6, gpu, timeout=90) for gpu in (1,2)]
    core.write_new(WORK / f"{stage}_stage.local.json",
                   dict(stage=stage, wall_s=perf_counter()-start, workers=jobs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+", choices=("prepare", "cpu1", "cpu2", "qc", "gpu", "gpu_retry"))
    for stage in p.parse_args().stages:
        run_stage(stage)


if __name__ == "__main__":
    main()
