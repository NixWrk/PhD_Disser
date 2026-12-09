"""Prepare, run and audit U1 posterior CEM states. Run with python -B."""
import argparse
import csv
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
WORK = ROOT / "MATLAB_TRKG4_real_subjects/output/exploratory" / HERE.name / "rear"
PAIRS = HERE.parent / "back_measurement_20261123/inspiration_rho/model_families/array_pairs/fem_pairs.csv"
TISSUES = ("soft", "lung", "bone", "heart", "fat")
SIZES = (60, 140, 200, 100)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def prepare():
    WORK.mkdir(exist_ok=True, parents=True)
    with PAIRS.open(encoding="utf-8-sig", newline="") as f:
        selected = [r for r in csv.DictReader(f) if
                    (r["participant"], r["model"], r["train_a_mm"], r["train_b_mm"]) ==
                    ("U1", "pure_fem_separate_q", "140", "200")]
    assert sorted(r["posture"] for r in selected) == ["lying", "seated"]
    states = []
    for r in sorted(selected, key=lambda x: x["posture"], reverse=True):
        manifest_path = ROOT / r["manifest_json"]
        assert sha(manifest_path) == r["manifest_sha256"]
        prior = read(manifest_path)
        job, = [j for j in prior["jobs"] if j["participant"] == "U1"]
        rho = [float(r[f"rho_{t}_ohm_m"]) for t in TISSUES]
        obs = [float(r["observed60_ohm"] if s == 60 else r[f"observed_{s}_ohm"]) for s in SIZES]
        imported = []
        for s in (140, 200, 100):
            source = ROOT / r[f"solve_{s}_json"]
            field = read(source)
            assert sha(source) == r[f"solve_{s}_sha256"]
            assert field["rho_ohm_m"] == rho and field["Z_ohm"] == float(r[f"predicted_{s}_ohm"])
            assert field["id"] == f"right_L{s}" and len(field["J_logrho_ohm"]) == 5
            imported.append(dict(size=s, path=str(source), sha256=sha(source)))
        states.append(dict(pose=r["posture"], rho=rho, obs=obs, imported=imported))
    data = dict(root=str(ROOT), work=str(WORK), kernel_sha256=r["kernel_sha256"],
                pairs_sha256=sha(PAIRS), sources=job["sources"], states=states,
                parent_manifest_sha256=sha(manifest_path), sizes=SIZES)
    save(WORK / "input.local.json", data)


def write_rows(name, rows):
    if not rows:
        return
    temp = WORK / (name + ".writing")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, HERE / (name + ".csv"))


def export():
    """Audit the original direct rows, including source hashes and signed residuals."""
    manifest = read(WORK / "input.local.json")
    fields, sets, trace = [], [], []
    for p in sorted(WORK.glob("set_*.local.json")):
        v = read(p)
        pose = v["pose"]
        ref = read(WORK / f"set_{pose}_ref.local.json")
        state, = [s for s in manifest["states"] if s["pose"] == pose]
        rho = v["rho"]
        assert 0 < rho[0] < rho[1] <= 17 and rho[4] > rho[0] and rho[2] == state["rho"][2]
        assert v["sizes"][:3] == [60, 140, 200]
        common = dict(state_id=v["id"], posture=pose, **{f"rho_{t}_ohm_m": x for t, x in zip(TISSUES, rho)})
        delta = []
        for i, s in enumerate(v["sizes"]):
            path = Path(v["files"][i])
            assert sha(path) == v["hashes"][i]
            row = read(path)
            assert row["rho_ohm_m"] == rho and row["size_mm"] == s
            assert row["family"] == ("extended" if s == 200 else "small")
            qc = row["qc"]
            assert qc["reciprocity_ohm"] < 1e-7 and qc["system_relative_residual"] < 1e-7
            assert len(row["J_logrho_ohm"]) == 5 and row["Z_ohm"] == v["F"][i]
            diff = row["Z_ohm"] - ref["F"][i] if i < len(ref["F"]) else None
            if i < 3:
                delta.append(diff)
            fields.append(dict(**common, size_mm=s, family=row["family"], F_ohm=row["Z_ohm"],
                               Z_obs_ohm=state["obs"][i], e_F_minus_Z_ohm=row["Z_ohm"]-state["obs"][i],
                               delta_F_vs_ref_ohm=diff, **{f"J_logrho_{t}_ohm": x for t, x in
                               zip(TISSUES, row["J_logrho_ohm"])}, **qc,
                               source=str(path.relative_to(ROOT)), sha256=v["hashes"][i]))
        assert max(map(abs, delta)) <= 0.03
        j = np.array([read(Path(f))["J_logrho_ohm"] for f in v["files"][:3]])
        sets.append(dict(**common, q_fat_over_soft=rho[4]/rho[0], iterations=v["iterations"],
                         fixed_q_steps=v["fixed_steps"], free_newton_steps=v["free_steps"],
                         cond2_fixed_q=np.linalg.cond(np.column_stack((j[:,0]+j[:,4], j[:,1]))),
                         cond2_3x3=v["cond2"], max_abs_delta_ohm=max(map(abs, delta)),
                         heldout100_complete=100 in v["sizes"]))
    for p in sorted(WORK.glob("trial_*.local.json")):
        v = read(p)
        j = np.asarray(v["J"])
        trace.append(dict(state_id=v["id"], trial=v["trial"], phase=v["phase"],
                          **{f"rho_{t}_ohm_m": x for t, x in zip(TISSUES,v["rho"])},
                          **{f"delta_{s}_ohm": x for s, x in zip(SIZES,v["delta"])},
                          cond2_fixed_q=np.linalg.cond(np.column_stack((j[:,0]+j[:,4],j[:,1]))),
                          cond2_3x3=v["cond2"], direct_files="|".join(str(Path(f).relative_to(ROOT)) for f in v["files"])))
    status = []
    for p in sorted(WORK.glob("status_*.local.json")):
        v = read(p)
        status.append(dict(state_id=v["id"], matched=v["matched"], reason=v["reason"],
                           direct_triples=v["trial_count"], best_trial=v["best_trial"],
                           **{f"best_rho_{t}_ohm_m": x for t, x in zip(TISSUES,v["best_rho"])},
                           **{f"delta_{s}_ohm": x for s, x in zip(SIZES,v["best_delta"])},
                           fixed_steps=v["fixed_steps"], free_steps=v["free_steps"]))
    extra = []
    for path in sorted(WORK.glob("extra_*.local.json")):
        v = read(path)
        source = Path(v["file"])
        row = read(source)
        assert sha(source) == v["sha256"] and row["id"] == "right_L60"
        st, = [s for s in manifest["states"] if s["pose"] == v["pose"]]
        rho = st["rho"].copy()
        rho[1] = 12.
        assert rho == row["rho_ohm_m"] and row["family"] == "small"
        qc = row["qc"]
        assert qc["reciprocity_ohm"] < 1e-7 and qc["system_relative_residual"] < 1e-7
        ref = read(WORK / f"set_{v['pose']}_ref.local.json")
        extra.append(dict(state_id=v["id"], posture=v["pose"], size_mm=60,
                          **{f"rho_{t}_ohm_m": x for t, x in zip(TISSUES,rho)},
                          F_ohm=row["Z_ohm"], Z_obs_ohm=st["obs"][0],
                          e_F_minus_Z_ohm=row["Z_ohm"]-st["obs"][0],
                          delta_F_vs_ref_ohm=row["Z_ohm"]-ref["F"][0],
                          **{f"J_logrho_{t}_ohm": x for t, x in zip(TISSUES,row["J_logrho_ohm"])},
                          **qc, source=str(source.relative_to(ROOT)), sha256=v["sha256"]))
    for name, rows in (("rear_sets", sets), ("rear_fields", fields), ("rear_trials", trace),
                       ("rear_lung12_60", extra), ("rear_fit_status", status)):
        write_rows(name, rows)
    return len(sets), len(fields)


def run(cpu_affinity=None, state=""):
    import psutil
    prepare()
    for name in ("preferences", "temp"):
        (WORK / name).mkdir(exist_ok=True)
    env = dict(os.environ, MATLAB_PREFDIR=str(WORK/"preferences"), TEMP=str(WORK/"temp"), TMP=str(WORK/"temp"))
    quote = lambda p: "'" + str(p).replace("'", "''") + "'"
    cmd = f"addpath({quote(HERE)});rear_driver({quote(WORK / 'input.local.json')},{quote(state)});"
    log = WORK / f"rear_matlab_{time.time_ns()}.log"
    args = [shutil.which("matlab"), "-wait", "-logfile", str(log), "-batch", cmd]
    with (WORK / "launcher.log").open("a") as out:
        proc = subprocess.Popen(args, cwd=WORK, env=env, stdout=out, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        parent = psutil.Process(proc.pid)
        pinned = set()
        resource_file = WORK / "resources.local.json"
        peaks = read(resource_file)["sampled_peak_tree_rss_bytes"] if resource_file.exists() else {}
        previous = None
        while proc.poll() is None:
            family = "startup"
            active = WORK / "current.local.json"
            if active.exists():
                family = read(active)["family"]
            rss = 0
            for child in [parent, *parent.children(recursive=True)]:
                try:
                    if cpu_affinity and child.pid != parent.pid and child.pid not in pinned and child.name().lower()=="matlab.exe":
                        child.cpu_affinity(cpu_affinity)
                        pinned.add(child.pid)
                    rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peaks[family] = max(peaks.get(family, 0), rss)
            save(WORK / "resources.local.json", dict(pid=proc.pid, sampled_peak_tree_rss_bytes=peaks))
            stamp = tuple((p.name, p.stat().st_mtime_ns) for p in sorted(WORK.glob("set_*.local.json")))
            if stamp and stamp != previous:
                try:
                    print("Verified states, fields", export(), flush=True)
                    previous = stamp
                except PermissionError:
                    pass
            time.sleep(1)
    if proc.returncode:
        raise RuntimeError(f"MATLAB exit {proc.returncode}, see {log}")
    print("Final verified states, fields", export(), "peak RSS bytes", peaks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "run", "export"))
    cli.add_argument("--cpu-affinity", type=int, nargs="+", help="Logical CPUs reserved for the MATLAB worker")
    cli.add_argument("--state", default="", choices=[f"{p}_{s}" for p in ("lying","seated") for s in ("h1p5","h3","q6")],
                     help="Resume a single scenario against the exact reference states")
    args = cli.parse_args()
    {"prepare": prepare, "run": lambda: run(args.cpu_affinity, args.state), "export": lambda: print(export())}[args.action]()
