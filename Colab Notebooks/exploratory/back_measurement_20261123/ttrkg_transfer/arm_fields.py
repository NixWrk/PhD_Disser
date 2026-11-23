"""Arm-to-arm signed tissue fields on the posterior study's own CT meshes.

Run from project root: python <this-file> prepare, then run, then export.
Optional export-base writes only the two completed Gabriel primary states
while the remaining direct states are still running.
Requires the sibling small_arrays/tissue_fields.py and its private manifest,
fused_fits.csv, the pinned local source geometry, MATLAB and canonical kernels.
No source mesh, material matrix, electrode code or historical result is edited.
Private plans, operators and logs: MATLAB_TRKG4_real_subjects/output/exploratory/
back_measurement_20261123/small_arrays/arm_fields. Public output: arm_fields.csv.

Primary joins: participant U1/U2; scenario gabriel100_proxy (posture fixed_ct)
or fused100_common (posture seated/lying); tissue soft_background/lung/bone/
heart/fat; placement arm_arm_top_1x1_step100; role primary. J_logrho_ohm is
dZ/d ln(rho) in ohms, Z_ohm is resistive own-drive transfer resistance.

Geometry: four TOP 5-mm discs, voltage electrode 20 mm from the original CT
crop-plane shoulder proxy; current electrode another 100 mm distally. This
100-mm per-arm step is NOT posterior L (outer current-to-current arc span).
Use LPS coordinates to identify anatomical sides: negative X is right,
positive X left. Historical U2 port labels left/right reverse that meaning.
The model drives +1 A at the anatomical right current contact and -1 A left;
reads U_right-U_left. Reversing BOTH pairs leaves Z and all J unchanged;
reversing one pair changes both signs. No empirical pulse sign is fitted.
BEI2 identifies the experimental arm channel in back_arm, but available
protocol/export information does not establish its complex-component or
wiring-polarity mapping to this real-valued FEM transfer. Keep that unresolved.

Both participants use exactly the posterior small mesh and q4096 material
matrices (60/100/140 primary). The posterior 200 primary uses another local
refinement; it is not an exact same-mesh comparison. The original heart mask
and one electrical lung are retained. Sphere material matrices are excluded.
Primary arms have four physical contacts only: old floating bottom/lateral
pads are omitted. A separate historical full-contact replay verifies the
original q4096 CT solver result at the SAME Gabriel 100-kHz properties.
This replay is not the primary four-pad model, and is labelled control.
No second-channel injected current is included in primary own-drive fields.
Arm z_contact=.01 ohm m2 retains the historical arm scenario. Posterior
z_contact=.00015915494309189532 ohm m2 differs; do not claim matched contact
impedance even though both use 5-mm discs. Neither is individually measured.

Spatial transfer limitation: soft_background is the complement of the four
explicit tissue masks, including arm tissue. Outside-CT points are assigned
to it by tools/ct_fem_core.py; this is a material-assignment assumption, not
a segmented arm-tissue observation. Cylindrical arms extend 180 mm outward
from each CT crop, radius 370/(2*pi) mm. They also join inside the native
body by the recorded full-section construction. Arms outside the crop have
no separately recovered bone/fat structure. A global change of soft rho
therefore changes those arms too. Transferring the posterior effective common
rho to the whole model (soft AND fat) is a further spatial-homogeneity
assumption. No matching current-model regional arm-versus-trunk J is saved.
Historical arm_sigma_20260908/baseline_sensitivity.csv separates regions on
another mesh/material partition and is NOT inserted into the current fields.
Its U1 50-kHz in20_out100_point_disc_5mm row gives, using
J_logrho=-sigma_soft*dZ/dsigma_soft, 65.8342651509 ohm for distal soft tissues
and 117.625565318 ohm for torso soft tissues. The distal part is 0.358848392
of that historical soft derivative, NOT a fraction of measured pulse. That
model has no separate fat region and is not a regional audit of this run.
Current surface receipts place the full-section cylinder joins inside the
crop planes by 30.5/19.5 mm (U1 right/left) and 22.5/16.5 mm (U2 right/left).
The outward additions remain 180 mm per arm; a further 0.5-mm inner overlap
is a union-construction setting. Outside-CT inventory volume is not a direct
anatomical measurement of all arm tissue and is not an arm J contribution.

The Gabriel/IT'IS 100-kHz sigma-only proxies are identical to tissue_fields.
rho=1/sigma [ohm m], no fitted mixture rule or displacement current. The four
common rho values are read from fused_fits.csv, not fitted here. Posture
labels change properties only; anatomy and contacts stay fixed. Numerical
checks do not establish global mesh convergence or physiological validity.
"""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("posterior_fields", HERE.parent / "small_arrays/tissue_fields.py")
tf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tf)
ROOT, PIPE = tf.ROOT, tf.PIPE
WORK = PIPE / "output/exploratory/back_measurement_20261123/small_arrays/arm_fields"
FITS = HERE.parent / "small_arrays/fused_fits.csv"
PLACEMENT = "arm_arm_top_1x1_step100"


def result_row(path):
    rows = tf.read(path)["rows"]
    return rows[0] if isinstance(rows, list) else rows


def prepare():
    if (WORK / "manifest.local.json").exists():
        raise FileExistsError("Existing run is immutable; use run/export")
    assert subprocess.run(["git", "check-ignore", str(WORK / "manifest.local.json")], cwd=ROOT, capture_output=True).returncode == 0
    reg, _ = tf.verify_frequency()
    rho = np.array([reg["tissues"][t]["gabriel_at_frequency"]["100000"]["rho_ohm_m"] for t in tf.PROXIES])
    fits = list(csv.DictReader(FITS.open(encoding="utf-8-sig")))
    assert len(fits) == 4
    jobs = []
    for sourcejob in tf.read(tf.WORK / "manifest.local.json")["jobs"]:
        if sourcejob["family"] != "small":
            continue
        participant = sourcejob["participant"]
        source = Path(sourcejob["plan"])
        old = tf.read(source)
        base = Path(old["configuration_path"]).parent
        cfg = tf.read(old["configuration_path"])
        assert cfg["coordinates"]["geometry_frame"] == "LPS"
        assert cfg["materials"]["outside_ct"] == "soft_background"
        cfile = base / "materials/contacts.local.json"
        contacts = tf.read(cfile)
        physical = {c["id"]: c for c in contacts["physical_contacts"]}
        legacy_scenario = next(s for s in cfg["contacts"]["scenarios"] if s["id"] == "L60_TT1x1_ttrkg")
        groups = legacy_scenario["groups"]
        drive, measure = legacy_scenario["drive_groups"], legacy_scenario["measure_groups"]
        ids = [groups[drive[0]][0], groups[measure[0]][0], groups[measure[1]][0], groups[drive[1]][0]]
        assert all(len(groups[g]) == 1 for g in drive+measure)
        centres = np.array([physical[i]["projected_lps_mm"] for i in ids])
        raw = np.array([physical[i]["raw_lps_mm"] for i in ids])
        # Correct anatomical side by the coordinate frame, never by the old label.
        if raw[0, 0] > raw[3, 0]:
            ids = ids[::-1]
            centres, raw = centres[::-1], raw[::-1]
        assert raw[0, 0] < raw[1, 0] < 0 < raw[2, 0] < raw[3, 0]
        np.testing.assert_allclose(raw[1]-raw[0], [100, 0, 0], atol=1e-10)
        np.testing.assert_allclose(raw[3]-raw[2], [100, 0, 0], atol=1e-10)
        # The chosen contacts are the superior surface points at both X levels.
        arm_raw = np.array([c["raw_lps_mm"] for k, c in physical.items() if k.startswith("arm")])
        for point in raw:
            same_level = np.isclose(arm_raw[:, 0], point[0], atol=1e-6)
            assert np.isclose(point[2], np.max(arm_raw[same_level, 2]), atol=1e-8)
        cuts = sorted(c["cut_x_mm"] for c in cfg["synthetic_cylinders"])
        np.testing.assert_allclose([cuts[0]-raw[1, 0], raw[2, 0]-cuts[1]], [20, 20], atol=1e-8)
        for i in ids:
            assert abs(physical[i]["nominal_area_mm2"]-np.pi*2.5**2) < 1e-10
        folder = WORK / participant
        p = dict(old)
        p.pop("traces", None)
        p["work"] = str(folder)
        p["contacts"] = [dict(id=PLACEMENT, side="arm_arm", size_mm=100,
            centres_lps_mm=centres.tolist(), native_centres_lps_mm=raw.tolist(),
            roles=["I+", "U+", "U-", "I-"], projection_mm=[physical[i]["displacement_mm"] for i in ids],
            size_definition="per_arm_I_to_U_step_not_posterior_outer_span")]
        p["scenarios"] = [dict(name="gabriel100_proxy", scenario="gabriel100_proxy", posture="fixed_ct", rho_ohm_m=rho.tolist())]
        for f in fits:
            if f["participant"] != participant:
                continue
            assert f["mesh_sha256"] == p["mesh_sha256"] and f["shared_sha256"] == p["shared_sha256"]
            np.testing.assert_allclose([float(f[k]) for k in ("rho_lung_ohm_m", "rho_bone_ohm_m", "rho_heart_ohm_m")], rho[1:4], rtol=2e-11)
            common = rho.copy()
            common[[0, 4]] = float(f["rho_common_ohm_m"])
            p["scenarios"].append(dict(name="fused100_"+f["posture"], scenario="fused100_common", posture=f["posture"], rho_ohm_m=common.tolist()))
        assert len(p["scenarios"]) == 3
        for label, step in (("plus", 1e-4), ("minus", -1e-4)):
            check = rho.copy()
            check[[0, 4]] *= np.exp(step)
            p["scenarios"].append(dict(name="fd_wall_"+label, scenario="finite_difference_control", posture="fixed_ct", rho_ohm_m=check.tolist()))
        p.update(physical_contact_presence="four_top_arm_contacts_only", arm_step_mm=100,
            nominal_area_mm2=np.pi*2.5**2, z_contact_ohm_m2=.01,
            parameter_rationale="same_100kHz_properties_and_global_common_rho_scenarios_as_posterior",
            frequency_hz=100000, profile_id=reg["screening_profiles"]["100000"]["id"])
        assert tf.sha(p["mesh_path"]) == p["mesh_sha256"]
        assert tf.sha(p["shared_file"]) == p["shared_sha256"]
        tf.write(folder / "plan.local.json", p)
        legacyfile = base / "electrical/answer_L60_TT1x1_q4096_inhale.local.json"
        legacy = tf.read(legacyfile)
        np.testing.assert_array_equal(legacy["rho_ohm_m"], rho)
        inventory = tf.read(base / "materials/material_inventory.local.json")
        paths = dict(configuration=Path(old["configuration_path"]), physical_contacts=cfile,
            legacy_materials=base / "electrical/prepared_materials.mat",
            legacy_cem=base / "cem/cem_contacts.mat", legacy_answer=legacyfile,
            inventory=base / "materials/material_inventory.local.json")
        jobs.append(dict(participant=participant, plan=str(folder / "plan.local.json"),
            posterior_source_plan_sha256=sourcejob["source_plan_sha256"], source_posterior_plan_sha256=tf.sha(source),
            paths={k: str(v) for k, v in paths.items()}, hashes={k: tf.sha(v) for k, v in paths.items()},
            raw_centres_lps_mm=raw.tolist(), projected_centres_lps_mm=centres.tolist(),
            contact_ids=ids, drive_groups=drive, measure_groups=measure,
            source_port_side_labels_are_anatomical=False if participant == "U2" else None,
            cylinders=cfg["synthetic_cylinders"], outside_CT_volume_ml=inventory["inventory"]["4096"]["sampled_outside_CT_volume_ml"],
            total_soft_region_volume_ml=inventory["inventory"]["4096"]["volume_ml"][0],
            saved_matching_regional_arm_J_available=False))
    tf.write(WORK / "manifest.local.json", dict(root=str(ROOT), jobs=jobs, fits_sha256=tf.sha(FITS),
        registry_sha256=tf.REGISTRY_HASH, kernel_sha256=tf.KERNEL_HASH, canonical_driver_sha256=tf.DRIVER_HASH,
        code_sha256_at_prepare=tf.sha(__file__), matlab_source_sha256=tf.sha(HERE / "arm_fields.m"),
        tissue_order=list(tf.TISSUES), model_to_export_polarity_verified=False,
        posterior_200_exact_same_mesh=False, no_heart_shape_replacement=True))
    print("Prepared two arm geometries, six primary states, two legacy replays, four FD controls", flush=True)


def run():
    m = tf.read(WORK / "manifest.local.json")
    assert tf.sha(HERE / "arm_fields.m") == m["matlab_source_sha256"]
    for part in ("preferences", "temp"):
        (WORK / part).mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(MATLAB_PREFDIR=str(WORK / "preferences"), TEMP=str(WORK / "temp"), TMP=str(WORK / "temp"))
    q = lambda x: "'"+str(x).replace("'", "''")+"'"
    command = f"addpath({q(HERE)});arm_fields({q(WORK/'manifest.local.json')});"
    attempt = len(list(WORK.glob("matlab_*.log")))+1
    start = time.monotonic()
    with (WORK/f"launcher_{attempt}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([shutil.which("matlab"), "-wait", "-logfile", str(WORK/f"matlab_{attempt}.log"), "-batch", command],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        tf.write(WORK / "process.local.json", dict(pid=process.pid, command=command))
        print("MATLAB PID", process.pid, flush=True)
        code = process.wait()
    tf.write(WORK/f"exit_{attempt}.local.json", dict(exit_code=code, seconds=time.monotonic()-start))
    if code:
        raise RuntimeError(f"MATLAB exit {code}; inspect private matlab_{attempt}.log")
    print("Arm FEM complete", flush=True)


def export(partial=False):
    m = tf.read(WORK / "manifest.local.json")
    assert tf.sha(FITS) == m["fits_sha256"]
    rows = []
    for job in m["jobs"]:
        planfile = Path(job["plan"])
        p, folder = tf.read(planfile), planfile.parent
        if not partial:
            assert tf.read(folder / "complete.local.json")["completed"]
        qc = tf.read(folder / "contact_qc.local.json")
        assert qc["passed"]
        contact_qc = qc["rows"] if isinstance(qc["rows"], dict) else qc["rows"][0]
        patches = contact_qc["contacts"]
        centres = np.array(job["projected_centres_lps_mm"])
        baseline = result_row(folder / "gabriel100_proxy.local.json")
        error = ""
        if (folder / "fd_wall_minus.local.json").exists():
            plus = result_row(folder / "fd_wall_plus.local.json")
            minus = result_row(folder / "fd_wall_minus.local.json")
            fd = (plus["Z_ohm"]-minus["Z_ohm"])/2e-4
            analytic = baseline["J_logrho_ohm"][0]+baseline["J_logrho_ohm"][4]
            error = abs(fd-analytic)/max(abs(analytic), 1e-12)
            assert error < 1e-5
        elif not partial:
            raise FileNotFoundError("FD controls are incomplete")
        legacy = tf.read(folder / "legacy_reproduction.local.json")
        for k, path in job["paths"].items():
            assert tf.sha(path) == job["hashes"][k], f"Source changed: {k}"
        states = []
        for state in p["scenarios"][:1 if partial else 3]:
            resultfile = folder/(state["name"]+".local.json")
            r = result_row(resultfile)
            assert r["plan_sha256"] == tf.sha(planfile) and r["canonical_kernel_sha256"] == tf.KERNEL_HASH
            states.append((state, r, "primary", resultfile))
        if not partial:
            states.append((dict(scenario="legacy100_full_contacts_reproduction", posture="fixed_ct"), legacy, "control", folder/"legacy_reproduction.local.json"))
        for state, r, role, resultfile in states:
            for k, tissue in enumerate(tf.TISSUES):
                rows.append(dict(participant=job["participant"], scenario=state["scenario"], posture=state["posture"],
                    frequency_hz=100000, placement=PLACEMENT, role=role, tissue=tissue,
                    J_logrho_ohm=r["J_logrho_ohm"][k], Z_ohm=r["Z_ohm"], rho_ohm_m=r["rho_ohm_m"][k],
                    dZ_drho_per_m=r["J_logrho_ohm"][k]/r["rho_ohm_m"][k],
                    scenario_status="conditional_CT_cylindrical_arms_global_tissue_properties_not_validated",
                    mesh_sha256=p["mesh_sha256"] if role == "primary" else legacy["mesh_sha256"],
                    shared_sha256=p["shared_sha256"] if role == "primary" else job["hashes"]["legacy_materials"],
                    contact_sha256=tf.sha(folder/"contacts.mat") if role == "primary" else job["hashes"]["legacy_cem"],
                    posterior_source_plan_sha256=job["posterior_source_plan_sha256"],
                    posterior_same_mesh_sizes_mm="60;100;140" if role == "primary" else "",
                    posterior_200_exact_mesh_match=False, kernel_sha256=tf.KERNEL_HASH,
                    registry_sha256=tf.REGISTRY_HASH, result_sha256=tf.sha(resultfile), run_plan_sha256=tf.sha(planfile),
                    arm_I_U_step_mm=100, voltage_distance_from_CT_crop_mm=20, posterior_L_definition_used=False,
                    nominal_contact_diameter_mm=5, z_contact_ohm_m2=.01,
                    contact_qc_passed=True if role == "primary" else "",
                    max_contact_area_relative_error=max(c["area_relative_error"] for c in patches) if role == "primary" else "",
                    max_contact_centroid_error_mm=max(c["centroid_error_mm"] for c in patches) if role == "primary" else "",
                    projected_I_U_right_mm=float(np.linalg.norm(centres[1]-centres[0])),
                    projected_I_U_left_mm=float(np.linalg.norm(centres[3]-centres[2])),
                    posterior_z_contact_ohm_m2=.00015915494309189532, posterior_contact_impedance_matched=False,
                    contact_impedance_individually_measured=False,
                    physical_contact_presence="four_top_arm_discs" if role == "primary" else "historical_arm_and_lateral_floating_contacts",
                    current_direction="anatomical_right_to_left", voltage_definition="U_right_minus_U_left",
                    anatomical_sides_from="LPS_negative_X_right_positive_X_left", polarity_to_BEI2_verified=False,
                    measured_complex_component_mapping_verified=False, own_drive_only=True,
                    active_conductivity_only=True, original_heart_mask=True, electrical_lung_compartments=1,
                    posture_specific_geometry=False, arm_circumference_mm=370, outward_extension_per_arm_mm=180,
                    outside_CT_assigned_soft_volume_ml=job["outside_CT_volume_ml"],
                    outside_CT_volume_inventory_source="original_q4096_material_inventory_not_regional_sensitivity",
                    outside_CT_assigned_rho_ohm_m=r["rho_ohm_m"][0],
                    soft_region_includes_arms=True, matching_regional_arm_J_available=False,
                    global_common_rho_applied_to_arms=state["scenario"] == "fused100_common",
                    posterior_to_arms_homogeneity_validated=False, global_mesh_convergence_proven=False,
                    system_relative_residual=r["qc"]["system_relative_residual"], reciprocity_ohm=r["qc"]["reciprocity_ohm"],
                    J_soft_plus_fat_FD_relative_error=error if role == "primary" and state["scenario"] == "gabriel100_proxy" else "",
                    FD_control_scope="gabriel100_proxy_fixed_ct_only",
                    legacy_Z_reproduction_error_ohm=legacy["Z_error_ohm"],
                    legacy_max_J_reproduction_error_ohm=legacy["max_J_error_ohm"]))
    assert len(rows) == (10 if partial else 40)
    tf.csv_write(HERE / "arm_fields.csv", rows)
    tf.write(WORK / "export_receipt.local.json", dict(rows=len(rows), primary_rows=10 if partial else 30,
        all_requested_states_complete=not partial,
        source_code_sha256=tf.sha(__file__), source_matlab_sha256=tf.sha(HERE / "arm_fields.m"),
        table_sha256=tf.sha(HERE / "arm_fields.csv"), sources_readonly=True,
        private_geometry_coordinates_in_manifest_only=True, no_measured_pulse_sign_fitted=True))
    print(len(rows), "tissue rows exported; all states complete:", not partial, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("prepare", "run", "export", "export-base"))
    action = ap.parse_args().action
    {"prepare": prepare, "run": run, "export": export, "export-base": lambda: export(True)}[action]()
