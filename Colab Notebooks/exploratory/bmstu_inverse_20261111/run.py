"""Local orchestration for the two-subject tissue inverse study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIPE = ROOT / "MATLAB_TRKG4_real_subjects"
WORK = PIPE / "output/exploratory/bmstu_inverse_20261111"
ALIASES = {"nik": "У1", "georg": "У2"}
KERNEL = PIPE / "src/trkg4_lateral_cem_response.m"
DRIVER = PIPE / "src/trkg4_bmstu_inverse_worker.m"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+".writing")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def prepare():
    pulse_path = PIPE / "output/exploratory/bmstu_pulse_20261107/inputs/pulse.local.json"
    subjects = {s["subject_alias"]: s for s in read(pulse_path)["subjects"]}
    for subject, code in ALIASES.items():
        folder = WORK / subject
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "plan.local.json"
        if path.exists():
            raise FileExistsError(path)
        previous = PIPE / "output/exploratory" / (
            "bmstu_five_tissue_pilot_20261110" if subject == "nik" else "bmstu_georg_all_sizes_20261110")
        old = read(previous / "plan.local.json")
        g = read(old["geometry_path"])
        ref = read(old["reference_path"])
        records = sorted(subjects[subject]["records"], key=lambda r: r["size_mm"])
        expected = list(range(50, 141, 10))
        if subject == "nik": expected.remove(100)
        assert [r["size_mm"] for r in records] == expected
        y = [r["Z0_ohm"] for r in records]
        observed = {r["size_mm"]: r["observed_Z_ohm"] for r in ref["answers"]}
        np.testing.assert_allclose(y, [observed[s] for s in expected], atol=1e-10)
        waves = [np.asarray([c["centered_native_mohm"] for c in r["cycles"]])*1e-3 for r in records]
        median = np.asarray([np.median(w, axis=0) for w in waves])
        median -= median.mean(axis=1, keepdims=True)
        scenario = next(s for s in old["scenarios"] if s["frequency_hz"] == 50000 and s["heart_scenario"] == "blood_proxy")
        contract = read(PIPE / "output/georg_current_model.local.json") if subject == "georg" else None
        write(path, dict(root=str(ROOT), work=str(folder), participant=code, subject_alias=subject,
            geometry_path=old["geometry_path"], geometry_sha256=old["geometry_sha256"],
            reference_path=old["reference_path"], reference_sha256=old["reference_sha256"],
            mesh_sha256=g["mesh_sha256"], shared_file=str(previous / "shared.mat"),
            previous_plan_sha256=digest(previous / "plan.local.json"),
            canonical_kernel_sha256=digest(KERNEL), driver_sha256=digest(DRIVER),
            registry_sha256=digest(PIPE / "configs/tissue_literature_v2.json"),
            sizes_mm=expected, measured_Z_ohm=y, median_pulse_ohm=median.tolist(),
            initial_rho_ohm_m=scenario["rho"], frequency_hz=50000,
            technical_bounds_ohm_m=[.1, 100.],
            phase_rr=(np.arange(median.shape[1])/median.shape[1]).tolist(),
            pulse_input=str(pulse_path), pulse_input_sha256=digest(pulse_path),
            record_sources=[dict(record_id=r["record_id"], size_mm=r["size_mm"],
                source_sha256=r["source_sha256"], ecg_sha256=r["ecg_sha256"],
                breathing_sha256=r["breathing_sha256"], window_s=r["window_s"], n_cycles=len(r["cycles"])) for r in records],
            base_weights="equal_ohm_residuals_explicit_working_assumption",
            pulse_weights="equal_ohm_residuals_explicit_working_assumption",
            global_mesh_convergence_proven=False, physiological_validation=False,
            georg_current_contract_status=contract["status"] if contract else None,
            georg_strict_contract_passed=False if contract else None,
            status="exploratory_hypothesis_not_validated"))
        print(subject, len(records), "records prepared", flush=True)


def worker(subject):
    folder = WORK / subject
    matlab = shutil.which("matlab")
    if not matlab: raise RuntimeError("MATLAB executable unavailable")
    planfile = folder / "plan.local.json"
    assert read(planfile)["driver_sha256"] == digest(DRIVER)
    quote = lambda x: "'"+str(x).replace("'", "''")+"'"
    command = f"addpath({quote(PIPE/'src')}); {DRIVER.stem}({quote(planfile)});"
    for sub in ("preferences", "temp"): (folder / sub).mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(MATLAB_PREFDIR=str(folder / "preferences"), TEMP=str(folder / "temp"), TMP=str(folder / "temp"))
    attempt = len(list(folder.glob("launcher_*.log")))+1
    if (folder / "exit.local.json").exists():
        (folder / "exit.local.json").replace(folder / f"exit_attempt_{attempt-1}.local.json")
    start = time.monotonic()
    with (folder / f"launcher_{attempt}.log").open("w", encoding="utf-8") as stream:
        process = subprocess.Popen([matlab, "-wait", "-logfile", str(folder / f"matlab_{attempt}.log"), "-batch", command],
            stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW)
        write(folder / "process.local.json", dict(pid=process.pid, attempt=attempt, command=command))
        print(subject, "worker PID", process.pid, flush=True)
        exit_code = process.wait()
    write(folder / "exit.local.json", dict(exit_code=exit_code, seconds=time.monotonic()-start))
    if exit_code: raise RuntimeError((folder / f"matlab_{attempt}.log").read_text(encoding="utf-8", errors="replace")[-4000:])


def request(subject, rho=None, *, enrich=True, coarse=False, indices=None, canonical_check=False, stop=False):
    folder = WORK / subject
    number = len(list(folder.glob("request_*.local.json")))+1
    input_path = folder / f"request_{number:04d}.local.json"
    output = folder / f"answer_{number:04d}.local.json"
    payload = dict(operation="stop" if stop else "evaluate", enrich=enrich, coarse=coarse,
                   canonical_check=canonical_check)
    if rho is not None: payload["rho_ohm_m"] = np.asarray(rho).tolist()
    if indices is not None: payload["indices"] = [int(i)+1 for i in indices]
    existing = next((p for p in sorted(folder.glob("request_*.local.json")) if read(p) == payload), None) if not stop else None
    if existing:
        input_path = existing
        output = folder / existing.name.replace("request_", "answer_")
    else:
        write(input_path, payload)
    while not output.exists():
        exitfile = folder / "exit.local.json"
        if exitfile.exists() and read(exitfile)["exit_code"]:
            raise RuntimeError(f"{subject} worker failed")
        time.sleep(1)
    result = read(output)
    result["answer_file"] = str(output)
    return result


def seed(subject):
    p = read(WORK / subject / "plan.local.json")
    answer = request(subject, p["initial_rho_ohm_m"])
    previous = HERE.parent / ("bmstu_all_sizes_20261110" if subject == "nik" else "bmstu_georg_all_sizes_20261110")
    import csv
    with (previous / "sensitivity.csv").open(encoding="utf-8-sig") as stream: prior = list(csv.DictReader(stream))
    for r in answer["rows"]:
        known = [v for v in prior if int(v["size_mm"]) == r["size_mm"] and v["frequency_hz"] == "50000" and v["heart_scenario"] == "blood_proxy"]
        np.testing.assert_allclose(r["Z_ohm"], float(known[0]["modeled_Z_ohm"]), atol=1e-8, rtol=1e-9)
        np.testing.assert_allclose(r["J_logrho_ohm"], [float(x["dZ_dlogrho_ohm"]) for x in known], atol=1e-8, rtol=1e-9)
    write(WORK / subject / "seed_verification.local.json", dict(passed=True, answer_sha256=digest(answer["answer_file"])))
    print(subject, "seed and canonical saved responses verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "workers", "seed", "stop"])
    action = parser.parse_args().action
    if action == "prepare": prepare()
    else:
        function = {"workers": worker, "seed": seed, "stop": lambda s: request(s, stop=True)}[action]
        with ThreadPoolExecutor(max_workers=2) as pool: list(pool.map(function, ALIASES))
