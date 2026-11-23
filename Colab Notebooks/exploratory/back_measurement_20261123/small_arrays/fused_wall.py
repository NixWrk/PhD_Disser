"""One absolute effective rho for the union of soft tissue and fat, full 3D CEM.

python -B fused_wall.py prepare --archive PATH
python -B fused_wall.py run
python -B fused_wall.py export

Only fused_wall.* and fused_*.csv are public. All plans, logs and solve receipts
live in the pre-existing ignored small_arrays/fused_wall output directory.
No existing solver, mesh, contact matrix, material matrix or record is edited.

Each participant AND posture is fitted independently to the raw median right
100-mm back_arm impedance in the previously fixed 8-second inspiration candidate.
Both soft tissue and fat are assigned the same rho BEFORE assembling the full
conductivity operator. Lung, bone and heart remain exactly gabriel100_proxy.
Positive rho is searched in log coordinates, without tissue-range barriers;
factor-three step damping and a sign bracket stabilize Newton, not a prior.
Every objective and derivative is a full canonical CEM solve. J_common is
J_soft+J_fat at the new COMMON absolute base, checked by finite differences.

Right 60/140 and left 100 are holdouts. Left 100 seated comes from a separate
bilateral acquisition; its right 100 baseline is also reported as a transfer
control, not refitted. Each size retains its own fixed inspiration candidate.
60-mm raw and pair-mean baselines are both kept; no failed pulse is rehabilitated.
The same CT geometry is used for both postures; posture-specific rho can absorb
geometrical/contact/model discrepancies and is not a tissue truth.

Phase prediction uses only the bilateral right 100 contrast from Plato's CSV
to infer delta ln rho_common; the simultaneous left contrast is a holdout.
The base rho comes from the separately recorded back_arm inspiration window.
No baseline or phase is fitted using the left channel. Existing timing/QC and
the noncontemporaneous baseline transfer are retained, not upgraded. It is a
local linear contrast prediction, not a finite nonlinear cardiac-cycle fit.

One electrical lung, no AI, no heart volumes. Resistive-only kernel, unverified
mapping to measured complex BEI, fixed contact impedance, four finite contacts
per solve (not simultaneous eight-contact CEM), unproven global mesh convergence
and U2 strict convergence failure remain limitations. This user-authorized
exploratory inverse is not a promotion of the model to validated tissue estimates.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PIPE = ROOT / "MATLAB_TRKG4_real_subjects"
WORK = PIPE / "output/exploratory/back_measurement_20261123/small_arrays/fused_wall"
FIELDS = WORK.parent / "fields"
sys.path.insert(0, str(HERE.parent))
from analyze_recordings_20261119 import ARCHIVE_SHA256, iter_exports


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_fields():
    spec = importlib.util.spec_from_file_location("sagan_fused_dependency", HERE/"tissue_fields.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.HERE == HERE and module.ROOT == ROOT
    assert sha(PIPE/"src/trkg4_lateral_cem_response.m") == module.KERNEL_HASH
    assert sha(PIPE/"src/trkg4_back_comparison.m") == module.DRIVER_HASH
    return module


def observations(archive):
    windows = pd.read_csv(HERE.parent/"inspiration_windows_20261119.csv").set_index(
        ["participant", "posture", "pair", "size_mm"])
    prior = pd.read_csv(HERE.parent/"pulse_levels_20261119.csv")
    prior = prior[prior.window.eq("inspiration_candidate")].set_index(windows.index.names)
    rows = []
    for key, data in iter_exports(archive):
        if key[3] not in (60, 100, 140):
            continue
        window = windows.loc[key]
        if not np.isfinite(window.start_s):
            continue
        a, b = int(window.start_s*1000), int(window.stop_s*1000)
        assert b-a == 8000
        for channel in ((1,) if key[2] == "back_arm" else (1, 2)):
            z = data[a:b, channel+2]
            value = float(np.median(z))
            old = float(prior.loc[key, f"ch{channel}_median_Z_ohm"])
            assert abs(old-value) < 1e-6, "Existing inspiratory baseline differs"
            rows.append(dict(zip(windows.index.names, key), channel=channel,
                side="right" if channel == 1 else "left", start_s=window.start_s, stop_s=window.stop_s,
                measured_Z_ohm=value, q25_Z_ohm=float(np.quantile(z, .25)),
                q75_Z_ohm=float(np.quantile(z, .75)),
                adjacent_pair_mean_median_ohm=float(np.median(z.reshape(-1, 2).mean(axis=1))),
                alternating_step_mohm=float(np.median(np.diff(z)*(1-2*(data[a+1:b, 0] % 2)))*1000),
                window_evidence=window.interpretation, prior_baseline_error_ohm=value-old,
                baseline_role="calibration" if key[2] == "back_arm" and key[3] == 100 else "holdout",
                source_array_sha256=hashlib.sha256(data.astype("<f8").tobytes()).hexdigest()))
    return pd.DataFrame(rows)


def prepare(archive):
    if (WORK/"manifest.local.json").exists():
        raise FileExistsError("Prepared manifest exists; run/export rather than overwrite")
    assert subprocess.run(["git", "check-ignore", "-q", str(WORK/"probe.mat")], cwd=ROOT).returncode == 0
    fields = load_fields()
    registry, _ = fields.verify_frequency()
    rho = [registry["tissues"][t]["gabriel_at_frequency"]["100000"]["rho_ohm_m"] for t in fields.PROXIES]
    table = observations(archive)
    jobs = []
    for source_job in read(FIELDS/"manifest.local.json")["jobs"]:
        if source_job["family"] != "small":
            continue
        participant = source_job["participant"]
        source = Path(source_job["source_plan"])
        p = read(source)
        sagan = read(source_job["plan"])
        scenario = next(s for s in sagan["scenarios"] if s["name"] == "gabriel100_proxy")
        np.testing.assert_array_equal(scenario["rho_ohm_m"], rho)
        assert p["material_order"] == list(fields.TISSUES)
        assert sha(source) == fields.PLAN_HASHES[participant, "small"]
        assert sha(p["mesh_path"]) == p["mesh_sha256"]
        assert sha(p["shared_file"]) == sagan["shared_sha256"]
        assert sha(source.parent/"contacts.mat") == source_job["source_contacts_sha256"]
        assert p["nominal_diameter_mm"] == 5
        assert read(source.parent/"contact_qc.local.json")["passed"]
        contact_ids = ["right_L60", "right_L100", "right_L140", "left_L100"]
        assert set(contact_ids).issubset(c["id"] for c in p["contacts"])
        assert all(s["quality"]["passed"] and s["boundary_identity"]["passed"]
                   and s["original_nodes_unchanged"] for s in p["refinement_history"])
        baseline = Path(source_job["plan"]).parent/"gabriel100_proxy_right_L100.local.json"
        reference = read(baseline)
        assert reference["plan_sha256"] == sha(source_job["plan"])
        assert reference["canonical_kernel_sha256"] == fields.KERNEL_HASH
        np.testing.assert_array_equal(reference["rho_ohm_m"], rho)
        selected = table[table.participant.eq(participant) & table.baseline_role.eq("calibration")]
        assert set(selected.posture) == {"seated", "lying"} and len(selected) == 2
        jobs.append(dict(participant=participant, source_plan=str(source), source_plan_sha256=sha(source),
            mesh_sha256=p["mesh_sha256"], shared_sha256=sha(p["shared_file"]),
            contacts_file=str(source.parent/"contacts.mat"), contacts_sha256=sha(source.parent/"contacts.mat"),
            rho_proxy=rho, contact_ids=contact_ids, baseline_file=str(baseline), baseline_sha256=sha(baseline),
            targets=[dict(posture=r.posture, Z_ohm=r.measured_Z_ohm) for r in selected.itertuples()],
            global_mesh_convergence_proven=p["global_mesh_convergence_proven"],
            strict_U2_contract_passed=p.get("georg_strict_contract_passed", False)))
    assert len(jobs) == 2
    WORK.mkdir(parents=True, exist_ok=True)
    table.to_csv(HERE/"fused_observations.csv", index=False, float_format="%.12g")
    manifest = dict(root=str(ROOT), work=str(WORK), jobs=jobs,
        status="exploratory_inverse_not_validated", frequency_hz=100000,
        archive_sha256=ARCHIVE_SHA256, observations_sha256=sha(HERE/"fused_observations.csv"),
        windows_sha256=sha(HERE.parent/"inspiration_windows_20261119.csv"),
        parser_sha256=sha(HERE.parent/"analyze_recordings_20261119.py"),
        sagan_code_sha256=sha(HERE/"tissue_fields.py"), registry_sha256=fields.REGISTRY_HASH,
        kernel_sha256=fields.KERNEL_HASH, driver_sha256=fields.DRIVER_HASH,
        python_code_sha256=sha(__file__), matlab_code_sha256=sha(HERE/"fused_wall.m"),
        root_tolerance_ohm=1e-5, fd_log_step=.001, initial_rho_ohm_m=5.,
        log_step_factor_limit=3., hard_tissue_bounds=False, root_iterations_max=12,
        same_CT_for_both_postures=True, separate_fit_per_participant_and_posture=True,
        resistive_only=True, measured_complex_mapping_validated=False,
        physical_contact_location_verification_in_scope=False,
        simultaneous_eight_contact_CEM=False, global_mesh_convergence_proven=False)
    write(WORK/"manifest.local.json", manifest)
    print("Prepared four independent inverse fits;", len(table), "8-second baseline observations", flush=True)
    print(selected[["participant", "posture", "measured_Z_ohm"]].to_string(index=False))


def run():
    # Sagan may be outside this sandbox's process list. His completion receipt
    # is therefore checked in addition to OS processes and available RAM.
    process = read(FIELDS/"process.local.json")
    receipt = FIELDS/f"exit_{process['attempt']}.local.json"
    if not receipt.exists():
        raise RuntimeError("Sagan MATLAB has no exit receipt yet; do not overlap full solves")
    if psutil.virtual_memory().available < 30*1024**3:
        raise RuntimeError("Less than 30 GiB RAM available; defer the single MATLAB process")
    for p in psutil.process_iter(["name"]):
        if "matlab" in (p.info["name"] or "").lower():
            raise RuntimeError("A visible MATLAB process is active; coordinate before running")
    manifest = read(WORK/"manifest.local.json")
    assert sha(HERE/"fused_observations.csv") == manifest["observations_sha256"]
    assert sha(HERE/"fused_wall.m") == manifest["matlab_code_sha256"]
    executable = shutil.which("matlab")
    assert executable, "MATLAB executable unavailable"
    for folder in ("preferences", "temp"):
        (WORK/folder).mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(MATLAB_PREFDIR=str(WORK/"preferences"), TEMP=str(WORK/"temp"), TMP=str(WORK/"temp"))
    quote = lambda s: "'"+str(s).replace("'", "''")+"'"
    command = f"addpath({quote(HERE)});fused_wall({quote(WORK/'manifest.local.json')});"
    attempt = len(list(WORK.glob("launcher_*.log")))+1
    start = time.monotonic()
    with (WORK/f"launcher_{attempt}.log").open("w", encoding="utf-8") as logfile:
        p = subprocess.Popen([executable, "-wait", "-logfile", str(WORK/f"matlab_{attempt}.log"),
            "-batch", command], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        write(WORK/"process.local.json", dict(pid=p.pid, attempt=attempt,
            available_gib_at_launch=psutil.virtual_memory().available/1024**3))
        print("Single MATLAB PID", p.pid, "attempt", attempt, flush=True)
        for line in p.stdout:
            logfile.write(line);logfile.flush();print(line.rstrip(), flush=True)
        code = p.wait()
    write(WORK/f"exit_{attempt}.local.json", dict(exit_code=code, elapsed_s=time.monotonic()-start))
    if code:
        raise RuntimeError(f"MATLAB exit {code}; completed private solves are retained")


def export():
    m = read(WORK/"manifest.local.json")
    assert sha(HERE/"fused_observations.csv") == m["observations_sha256"]
    obs = pd.read_csv(HERE/"fused_observations.csv")
    fits, holds, curve, checks, phase = [], [], [], [], []
    for job in m["jobs"]:
        participant = job["participant"]
        folder = WORK/participant
        meta = dict(participant=participant, frequency_hz=100000,
            rho_lung_ohm_m=job["rho_proxy"][1], rho_bone_ohm_m=job["rho_proxy"][2],
            rho_heart_ohm_m=job["rho_proxy"][3], mesh_sha256=job["mesh_sha256"],
            contacts_sha256=job["contacts_sha256"], shared_sha256=job["shared_sha256"],
            source_plan_sha256=job["source_plan_sha256"],
            global_mesh_convergence_proven=False, physiological_validation=False,
            canonical_kernel_sha256=m["kernel_sha256"], registry_sha256=m["registry_sha256"])
        if (folder/"baseline_check.local.json").exists():
            checks.append(dict(check="fresh_proxy_baseline_reproduction", **meta,
                               **read(folder/"baseline_check.local.json")))
        for file in sorted(folder.glob("solve_*.local.json")):
            r = read(file)
            assert r["manifest_sha256"] == sha(WORK/"manifest.local.json")
            fused = r["rho_ohm_m"][0] == r["rho_ohm_m"][4]
            curve.append(dict(participant=participant, id=r["id"], purpose=r["purpose"],
                rho_common_ohm_m=r["rho_ohm_m"][0] if fused else np.nan,
                Z_ohm=r["Z_ohm"], J_common_ohm=sum(r["J_logrho_ohm"][k] for k in (0, 4)) if fused else np.nan,
                J_soft_ohm=r["J_logrho_ohm"][0], J_fat_ohm=r["J_logrho_ohm"][4],
                seconds=r["seconds"], **r["qc"], result_sha256=sha(file)))
        for posture in ("seated", "lying"):
            file = folder/f"fit_{posture}.local.json"
            if not file.exists():
                fits.append(dict(**meta, posture=posture, status="not_computed"));continue
            r = read(file)
            if not r["complete"]:
                fits.append(dict(**meta, posture=posture, status="root_or_holdouts_incomplete"));continue
            prediction = {v["id"]: v for v in r["predictions"]}
            right = prediction["right_L100"]
            J = sum(right["J_logrho_ohm"][k] for k in (0, 4))
            fitted = dict(**meta, posture=posture, status="conditional_effective_parameter_not_validated",
                rho_common_ohm_m=r["rho_common_ohm_m"], measured_right100_ohm=r["target_Z_ohm"],
                predicted_right100_ohm=right["Z_ohm"], fit_residual_ohm=right["Z_ohm"]-r["target_Z_ohm"],
                J_common_right100_ohm=J, dZ_drho_right100_per_m=J/r["rho_common_ohm_m"],
                full_root_evaluations=len(r["history"]), J_common_fd_ohm=r["J_common_fd_ohm"],
                J_common_fd_relative_error=r["J_common_fd_relative_error"],
                result_sha256=sha(file), baseline_pair="back_arm", calibration_size_mm=100)
            fits.append(fitted)
            sample = obs[obs.participant.eq(participant) & obs.posture.eq(posture)]
            for o in sample.to_dict("records"):
                id_ = f"{o['side']}_L{o['size_mm']}"
                if id_ not in prediction:
                    continue
                q = prediction[id_]
                holds.append(dict(**o, rho_common_ohm_m=r["rho_common_ohm_m"],
                    predicted_Z_ohm=q["Z_ohm"], predicted_minus_measured_ohm=q["Z_ohm"]-o["measured_Z_ohm"],
                    relative_error_pct=100*(q["Z_ohm"]/o["measured_Z_ohm"]-1),
                    predicted_minus_pair_mean_ohm=q["Z_ohm"]-o["adjacent_pair_mean_median_ohm"],
                    J_common_ohm=sum(q["J_logrho_ohm"][k] for k in (0, 4)),
                    J_soft_at_common_base_ohm=q["J_logrho_ohm"][0],
                    J_fat_at_common_base_ohm=q["J_logrho_ohm"][4],
                    status="model_holdout_not_tissue_validation",
                    sixty_mm_pulse_QC_failed=o["size_mm"] == 60))
            phase.extend(phase_prediction(participant, posture, r, prediction))
    for name, rows in (("fits", fits), ("holdouts", holds), ("curve", curve), ("checks", checks), ("phase", phase)):
        if rows:
            pd.DataFrame(rows).to_csv(HERE/f"fused_{name}.csv", index=False, float_format="%.12g")
    write(WORK/"export_receipt.local.json", dict(manifest_sha256=sha(WORK/"manifest.local.json"),
        python_code_sha256=sha(__file__), matlab_code_sha256=sha(HERE/"fused_wall.m"),
        tables={p.name: sha(p) for p in HERE.glob("fused_*.csv")},
        limitations=__doc__, raw_waveforms_written=False, existing_FEM_modified=False))
    print(pd.DataFrame(fits)[["participant", "posture", "status", "rho_common_ohm_m",
        "fit_residual_ohm", "J_common_right100_ohm", "J_common_fd_relative_error"]].to_string(index=False))
    if holds:
        h = pd.DataFrame(holds)
        print(h[h.baseline_role.eq("holdout")][["participant", "posture", "pair", "side", "size_mm",
            "measured_Z_ohm", "predicted_Z_ohm", "relative_error_pct"]].to_string(index=False))


def phase_prediction(participant, posture, fit, prediction):
    source = HERE/"coherent_signals.csv"
    if not source.exists():
        return [dict(participant=participant, posture=posture, status="phase_CSV_unavailable")]
    data = pd.read_csv(source)
    selected = data[data.participant.eq(participant) & data.posture.eq(posture) & data.pair.eq("bilateral")
                    & data.size_mm.eq(100) & data.window.eq("inspiration_candidate")]
    if len(selected) != 2:
        return [dict(participant=participant, posture=posture, status="no_paired_inspiration_candidate")]
    selected = selected.set_index("channel").loc[["BEI1", "BEI2"]]
    if selected.N.nunique() != 1 or selected.cycle_set_sha256.nunique() != 1:
        raise ValueError("Plato channel contrast cycles do not match")
    y = selected.contrast_mohm.to_numpy()
    jr = sum(prediction["right_L100"]["J_logrho_ohm"][k] for k in (0, 4))
    jl = sum(prediction["left_L100"]["J_logrho_ohm"][k] for k in (0, 4))
    delta = y[0]/1000/jr
    return [dict(participant=participant, posture=posture, size_mm=100, pair="bilateral",
        window="inspiration_candidate", status="linear_conditional_prediction_keep_source_QC",
        right_source_status=selected.iloc[0].status, left_source_status=selected.iloc[1].status,
        N=selected.iloc[0].N, contrast_definition=selected.iloc[0].contrast_definition,
        cycle_set_sha256=selected.iloc[0].cycle_set_sha256, source_csv_sha256=sha(source),
        base_rho_common_ohm_m=fit["rho_common_ohm_m"],
        baseline_pair="separate_back_arm_record", baseline_temporal_transfer_validated=False,
        J_common_right_ohm=jr, J_common_left_ohm=jl,
        right_contrast_mohm=y[0], delta_ln_rho_common_from_right=delta,
        predicted_left_contrast_mohm=jl*delta*1000, observed_left_contrast_mohm=y[1],
        observed_minus_predicted_left_mohm=y[1]-jl*delta*1000,
        other_three_tissue_changes_fixed_zero=True, physiological_validation=False)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "export"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.archive is None:
            parser.error("prepare requires --archive")
        prepare(args.archive)
    elif args.action == "run":
        run()
    else:
        export()
