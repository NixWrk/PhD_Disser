"""Signed fixed-anatomy FEM sensitivities; no fitting of recordings.

Run from the project root (Python: numpy; MATLAB/EIDORS already installed)::

    python "Colab Notebooks/exploratory/back_measurement_20261123/small_arrays/tissue_fields.py" prepare
    python "Colab Notebooks/exploratory/back_measurement_20261123/small_arrays/tissue_fields.py" run
    python "Colab Notebooks/exploratory/back_measurement_20261123/small_arrays/tissue_fields.py" export

Only this file and tissue_fields.csv / field_design.csv are public outputs.
Plans, contact operators, MATLAB wrapper, logs and validation receipts go to
the pre-existing ignored output/exploratory/back_measurement_20261123/small_arrays/fields.
Original meshes, quadrature matrices, contacts and results remain immutable.
Participant identity is resolved locally by pinned plan hashes, not published names.

J = dZ/d ln(rho) [ohm], rho = 1/sigma [ohm m]. All derivatives retain sign.
legacy50 is the controlled historical synthetic base, NOT individual tissue rho.
Its parent assigns the registered 50-kHz Muscle / inflated Lung / cortical
Bone / Fat values, but a fixed 1.35 ohm m blood proxy to the whole heart.
The synthetic experiment then multiplies these five values by
[1.15, 0.85, 0.9, 1.1, 1.25]. Thus its heart rho=1.485 is not the registered
Gabriel blood value. Source functions: bmstu_five_tissue_pilot_20261110/
prepare.py, bmstu_inverse_20261111/analyze.py:synthetic, and
back_placements_20261111/prepare.py; all under Colab Notebooks/exploratory.
gabriel100_proxy assigns Muscle / Lung (Inflated) / Bone (Cortical) / Heart
Muscle / Fat to the existing five masks; these are explicit material proxies.
In particular, the whole-heart mask is not pure myocardium and the remaining
soft-tissue mask is not pure muscle. No mixture fractions have been inferred.
The registered four-dispersion model supplies sigma and eps_r at 100 kHz;
only sigma enters the unchanged resistive canonical FEM kernel. Therefore Z
is the resistive model transfer resistance, not a validated modulus or real
part of the measured complex impedance. Contact impedance is held fixed.
The comparison legacy50 -> gabriel100 changes material scenario AND frequency.
It does not isolate frequency dispersion.

Source: pinned IT'IS V5.0 registry, DOI 10.13099/VIP21000-05-0, official
https://itis.swiss/assets/Downloads/TissueDb/Database-V5-0.zip . The source
assignment Fat is Fat (Average Infiltrated), Muscle is Muscles. LF intervals
up to 1 MHz are never used as individual nominal values or pulse bounds.

Design metrics use unweighted signed log-rho columns. For each same-size L/R
pair, a shared tissue perturbation is a MODEL assumption across both sides
of one simultaneous record. Different sizes were measured at different times:
stacked matrices below are prospective common-state design calculations ONLY,
not a joint inverse of those observed pulses. SVD metrics assume equal error
variance in ohms; no measured noise covariance is claimed. Two-column metrics
hold the other three tissues fixed. A five-tissue pair has at least three
null directions regardless of good conditioning of its soft/fat submatrix.
Absolute J fractions are NOT fractions of a measured pulse (not exported).

One CT state, frozen heart geometry, one electrical lung; no posture-specific
geometry, global mesh-convergence proof, tissue validation or heart function.
Contacts are four 5-mm CEM discs per solve, at arc offsets -L/2,-L/4,L/4,L/2.
L is the model OUTER current-contact arc span; voltage span is L/2. Equality
to the physical ruler convention and simultaneous-channel cross-talk are not
established here. Four inactive contacts from the other side are not included.
60-mm pulse pairs failed the original QC in all six recordings; simulated
60-mm sensitivity does not rehabilitate those recordings.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PIPE = ROOT / "MATLAB_TRKG4_real_subjects"
WORK = PIPE / "output/exploratory/back_measurement_20261123/small_arrays/fields"
PREVIOUS = PIPE / "output/exploratory/back_placements_20261111"
REGISTRY = PIPE / "configs/tissue_literature_v2.json"
REGISTRY_HASH = "faf79c08cdf83a0717ed56ab88751b7cfeccbdf1167226ac363c08bd943936f3"
KERNEL_HASH = "3ec838f002014fd8f813d40c4ddeaec85f724c391d08354d1ba36b01c47d43b4"
DRIVER_HASH = "01b21e9c3565f800df5998b7fe5e61b1190c40bd4abcad680874e1c116e8f779"
PLAN_HASHES = {
    ("U1", "small"): "e5e0b4f088818252ddc344bd04347616344924786625a71d9b17d3089dcbcb82",
    ("U2", "small"): "de0820fd03eb1cce8879bd0de6d3c560bed3eff61f9ecd6f8de9e9c24e5db33e",
    ("U1", "extended"): "9705c6d4b2b5f353827ea52b12ea7a23d0864009dee817220f64bde113702923",
    ("U2", "extended"): "f2dfc3f2a9b55360b043dcf6d83dc3b9dcb2b561dbc42bcc145b15be2baf9e00",
}
TISSUES = ("soft_background", "lung", "bone", "heart", "fat")
NAMES = ("мягкие ткани без отдельно выделенной жировой ткани", "лёгкие",
         "кость", "сердечная область", "жир")
PROXIES = ("Muscle", "Lung (Inflated)", "Bone (Cortical)", "Heart Muscle", "Fat")
SIZES = (60, 100, 140, 200)
LEGACY_RHO = np.array([3.2686443940366066, 8.280080766098095,
                       43.60061345216715, 1.4850000000000003, 28.885759400836875])


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".writing")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def csv_write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def verify_frequency():
    assert sha(REGISTRY) == REGISTRY_HASH, "Review changed registry before use"
    reg = read(REGISTRY)
    initial = np.array([reg["tissues"][t]["gabriel_at_frequency"]["50000"]["rho_ohm_m"] for t in PROXIES])
    initial[3] = 1.35  # The historical source explicitly used this blood proxy.
    np.testing.assert_allclose(initial*np.array([1.15, .85, .9, 1.1, 1.25]), LEGACY_RHO, rtol=2e-14)
    evidence = []
    for name in PROXIES + ("Blood",):
        tissue = reg["tissues"][name]
        c = list(tissue["coefficients"].values())
        for f in (50000, 100000):
            w = 2 * math.pi * f
            eps = complex(c[0], -c[7] / (w * 8.8542e-12))
            for d, t, a in ((c[1], c[2]*1e-12, c[3]), (c[4], c[5]*1e-9, c[6]),
                            (c[8], c[9]*1e-6, c[10]), (c[11], c[12]*1e-3, c[13])):
                eps += d / (1 + (1j*w*t)**(1-a))
            sigma = -eps.imag * w * 8.8542e-12
            expected = tissue["gabriel_at_frequency"][str(f)]
            np.testing.assert_allclose([sigma, 1/sigma, eps.real],
                [expected["sigma_S_m"], expected["rho_ohm_m"], expected["relative_permittivity"]], rtol=2e-14)
            evidence.append(dict(tissue=name, source_assignment=tissue["source_assignment"],
                frequency_hz=f, **expected,
                displacement_to_conduction_ratio=w*8.8542e-12*eps.real/sigma))
    return reg, evidence


# This wrapper only dispatches the unchanged canonical CEM driver and verifies
# exact contact-operator identity. It implements no alternative FEM solver.
MATLAB_WRAPPER = r"""function tissue_fields_run(manifestfile)
m=jsondecode(fileread(manifestfile));addpath(fullfile(m.root,'MATLAB_TRKG4_real_subjects','src'));
for j=1:numel(m.jobs)
 job=m.jobs(j);p=jsondecode(fileread(job.plan));
 assert(strcmp(trkg4_file_sha256(job.source_plan),job.source_plan_sha256));
 assert(strcmp(trkg4_file_sha256(p.shared_file),p.shared_sha256));
 assert(strcmp(trkg4_file_sha256(job.source_contacts),job.source_contacts_sha256));
 d=load(p.shared_file,'identity');
 assert(strcmp(d.identity.mesh_sha256,p.mesh_sha256));
 assert(strcmp(d.identity.plan_sha256,job.source_plan_sha256));clear d;
 trkg4_back_comparison(job.plan,'contacts');
 a=load(job.source_contacts,'C','plan_sha256');b=load(fullfile(p.work,'contacts.mat'),'C','plan_sha256');
 assert(strcmp(a.plan_sha256,job.source_plan_sha256));
 assert(strcmp(b.plan_sha256,trkg4_file_sha256(job.plan)));
 for k=1:numel(job.source_contact_indices)
  assert(nnz(a.C{job.source_contact_indices(k)}-b.C{k})==0,'Changed nominal contact operator');
 end
 clear a b;
 f=fopen(fullfile(p.work,'operator_identity.local.json'),'w');
 fprintf(f,'%s\n',jsonencode(struct('exact_contact_operator_identity',true,'count',numel(p.contacts))));fclose(f);
 trkg4_back_comparison(job.plan,'all');
end
end
"""


def prepare():
    if (WORK / "manifest.local.json").exists():
        raise FileExistsError("Prepared manifest exists; use run/export without replacing it")
    ignored = subprocess.run(["git", "check-ignore", str(WORK / "manifest.local.json")],
                             cwd=ROOT, capture_output=True)
    assert ignored.returncode == 0, "Private output must already be ignored"
    assert sha(PIPE / "src/trkg4_lateral_cem_response.m") == KERNEL_HASH
    assert sha(PIPE / "src/trkg4_back_comparison.m") == DRIVER_HASH
    reg, evidence = verify_frequency()
    proxy = [reg["tissues"][t]["gabriel_at_frequency"]["100000"]["rho_ohm_m"] for t in PROXIES]
    found = {sha(p): p for p in PREVIOUS.glob("*/*/plan.local.json")}
    jobs = []
    for (participant, family), expected in PLAN_HASHES.items():
        source = found[expected]
        old = read(source)
        assert old["frequency_hz"] == 50000 and old["material_order"] == list(TISSUES)
        assert old["registry_sha256"] == REGISTRY_HASH
        assert sha(old["mesh_path"]) == old["mesh_sha256"]
        assert sha(old["native_body"]) == old["native_body_sha256"]
        assert read(source.parent / "contact_qc.local.json")["passed"]
        for step in old["refinement_history"]:
            assert step["quality"]["passed"] and step["boundary_identity"]["passed"]
            assert step["original_nodes_unchanged"]
        for ref in old["fraction_files"]:
            assert sha(ref["path"]) == ref["sha256"]
        baseline = read(source.parent / "base.local.json")
        np.testing.assert_array_equal(baseline["scenario"]["rho_ohm_m"], LEGACY_RHO)
        selected = (60, 100, 140) if family == "small" else (140, 200)
        indices = [i for i, c in enumerate(old["contacts"]) if c["size_mm"] in selected]
        folder = WORK / "direct_v2" / participant / family
        p = dict(old)
        p.pop("fraction_files")  # Reuse hashed material matrices; never assemble into the source folder.
        p.pop("frequency_hz")   # Frequencies belong to individual scenarios below.
        p.update(work=str(folder), shared_sha256=sha(old["shared_file"]),
            contacts=[old["contacts"][i] for i in indices], profile_id="explicit_per_scenario",
            parameter_rationale="historical_control_and_conditional_Gabriel_material_proxies",
            scenarios=[dict(name="legacy50", frequency_hz=50000, rho_ohm_m=LEGACY_RHO.tolist(),
                            source_tissues=["historical_synthetic_base"]*5, profile_id=reg["screening_profiles"]["50000"]["id"],
                            rationale="historical_controlled_synthetic_base_not_individual_nominal"),
                       dict(name="gabriel100_proxy", frequency_hz=100000, rho_ohm_m=proxy,
                            source_tissues=list(PROXIES), profile_id=reg["screening_profiles"]["100000"]["id"],
                            rationale="pure_material_proxies_no_individual_mixture_rule_active_only")])
        for c in p["contacts"]:
            np.testing.assert_allclose(c["arc_offsets_mm"], np.array([-0.5, -0.25, 0.25, 0.5])*c["size_mm"], atol=1e-12)
            assert c["roles"] == ["I+", "U+", "U-", "I-"]
        write(folder / "plan.local.json", p)
        jobs.append(dict(participant=participant, family=family, plan=str(folder / "plan.local.json"),
            source_plan=str(source), source_plan_sha256=expected,
            source_contacts=str(source.parent / "contacts.mat"),
            source_contacts_sha256=sha(source.parent / "contacts.mat"),
            source_contact_indices=[i+1 for i in indices], source_base_sha256=sha(source.parent / "base.local.json")))
    manifest = dict(root=str(ROOT), jobs=jobs, registry_id=reg["registry_id"], registry_sha256=REGISTRY_HASH,
        registry_source=reg["source"], material_mapping=dict(zip(TISSUES, PROXIES)), frequency_evidence=evidence,
        code_sha256_at_preparation=sha(__file__), canonical_kernel_sha256=KERNEL_HASH, canonical_driver_sha256=DRIVER_HASH,
        fixed_contact_impedance_not_frequency_validated=True, no_individual_100khz_mixture_rule=True,
        resistive_only=True, no_raw_recordings_read=True, global_mesh_convergence_proven=False,
        U2_strict_convergence_not_passed=True, physiological_validation=False)
    write(WORK / "manifest.local.json", manifest)
    (WORK / "tissue_fields_run.m").write_text(MATLAB_WRAPPER, encoding="utf-8")
    print("Prepared four pinned-mesh jobs, 20 configurations, two material scenarios", flush=True)


def run():
    matlab = shutil.which("matlab")
    if not matlab:
        raise RuntimeError("MATLAB is unavailable")
    for part in ("preferences", "temp"):
        (WORK / part).mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(MATLAB_PREFDIR=str(WORK / "preferences"), TEMP=str(WORK / "temp"), TMP=str(WORK / "temp"))
    quote = lambda s: "'" + str(s).replace("'", "''") + "'"
    command = f"addpath({quote(WORK)});tissue_fields_run({quote(WORK / 'manifest.local.json')});"
    attempt = len(list(WORK.glob("matlab_*.log")))+1
    start = time.monotonic()
    with (WORK / f"launcher_{attempt}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([matlab, "-wait", "-logfile", str(WORK / f"matlab_{attempt}.log"), "-batch", command],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        write(WORK / "process.local.json", dict(pid=process.pid, command=command, attempt=attempt))
        print("MATLAB PID", process.pid, "attempt", attempt, flush=True)
        code = process.wait()
    write(WORK / f"exit_{attempt}.local.json", dict(exit_code=code, seconds=time.monotonic()-start))
    if code:
        raise RuntimeError(f"MATLAB exit {code}; inspect private matlab_{attempt}.log")
    print("Canonical direct solves complete", flush=True)


def collect():
    manifest = read(WORK / "manifest.local.json")
    rows, checks = [], []
    for job in manifest["jobs"]:
        planfile = Path(job["plan"])
        p = read(planfile)
        folder = planfile.parent
        assert read(folder / "complete.local.json")["completed"]
        assert read(folder / "operator_identity.local.json")["exact_contact_operator_identity"]
        qc = read(folder / "contact_qc.local.json")
        assert qc["passed"]
        oldfile = Path(job["source_plan"]).parent / "base.local.json"
        assert sha(oldfile) == job["source_base_sha256"]
        old = {r["id"]: r for r in read(oldfile)["rows"]}
        for scenario in p["scenarios"]:
            resultfile = folder / (scenario["name"] + ".local.json")
            result = read(resultfile)
            for r in result["rows"]:
                assert r["plan_sha256"] == sha(planfile)
                assert r["canonical_kernel_sha256"] == KERNEL_HASH and r["driver_sha256"] == DRIVER_HASH
                assert r["qc"]["system_relative_residual"] < 1e-10 and r["qc"]["reciprocity_ohm"] < 1e-8
                rho, j = np.asarray(r["rho_ohm_m"]), np.asarray(r["J_logrho_ohm"])
                assert len(j) == 5 and np.isfinite(j).all() and np.isfinite(r["Z_ohm"])
                if scenario["name"] == "legacy50":
                    before = old[r["id"]]
                    np.testing.assert_allclose(r["Z_ohm"], before["Z_ohm"], rtol=2e-9, atol=1e-10)
                    np.testing.assert_allclose(j, before["J_logrho_ohm"], rtol=2e-9, atol=1e-10)
                    checks.append(dict(participant=job["participant"], family=job["family"], id=r["id"],
                        Z_reproduction_error_ohm=r["Z_ohm"]-before["Z_ohm"],
                        max_J_reproduction_error_ohm=float(np.max(np.abs(j-before["J_logrho_ohm"])))))
                contact = next(c for c in p["contacts"] if c["id"] == r["id"])
                centres = np.array(contact["centres_lps_mm"])
                contact_qc = next(c for c in qc["rows"] if c["id"] == r["id"])["contacts"]
                is_bridge = job["family"] == "extended" and r["size_mm"] == 140
                for k, tissue in enumerate(TISSUES):
                    prop = next(e for e in manifest["frequency_evidence"] if e["tissue"] == PROXIES[k] and e["frequency_hz"] == 100000)
                    rows.append(dict(participant=job["participant"], scenario=scenario["name"],
                        frequency_hz=scenario["frequency_hz"], placement="back_"+r["side"], size_mm=r["size_mm"],
                        role="mesh_bridge_only" if is_bridge else "primary", mesh_family=job["family"],
                        tissue=tissue, tissue_ru=NAMES[k], rho_ohm_m=float(rho[k]), sigma_S_m=float(1/rho[k]),
                        Z_ohm=r["Z_ohm"], J_logrho_ohm=float(j[k]), dZ_drho_per_m=float(j[k]/rho[k]),
                        linear_delta_Z_for_delta_lnrho_0p01_mohm=float(10*j[k]),
                        active_only=True, individual_rho_measured=False,
                        scenario_status="controlled_historical_synthetic" if scenario["name"] == "legacy50" else "conditional_material_proxies_not_individual_100khz_model",
                        measured_complex_component_mapping_verified=False,
                        source_material=PROXIES[k] if scenario["name"] == "gabriel100_proxy" else "historical_synthetic_base",
                        source_assignment=prop["source_assignment"] if scenario["name"] == "gabriel100_proxy" else "",
                        relative_permittivity_not_in_solver=prop["relative_permittivity"] if scenario["name"] == "gabriel100_proxy" else "",
                        displacement_to_conduction_ratio=prop["displacement_to_conduction_ratio"] if scenario["name"] == "gabriel100_proxy" else "",
                        nominal_contact_diameter_mm=p["nominal_diameter_mm"], z_contact_ohm_m2=p["z_contact_ohm_m2"],
                        model_current_arc_span_mm=r["size_mm"], model_voltage_arc_span_mm=r["size_mm"]/2,
                        projected_current_chord_mm=float(np.linalg.norm(centres[3]-centres[0])),
                        projected_voltage_chord_mm=float(np.linalg.norm(centres[2]-centres[1])),
                        max_projection_mm=max(contact["projection_mm"]),
                        max_contact_area_relative_error=max(c["area_relative_error"] for c in contact_qc),
                        max_contact_centroid_error_mm=max(c["centroid_error_mm"] for c in contact_qc),
                        finite_contact_operator_identical=True, original_anatomy_preserved=True,
                        simultaneous_eight_contact_CEM=False, global_mesh_convergence_proven=False,
                        U2_strict_convergence_passed=False if job["participant"] == "U2" else "",
                        registry_sha256=REGISTRY_HASH, mesh_sha256=p["mesh_sha256"],
                        registry_id=manifest["registry_id"], profile_id=scenario["profile_id"],
                        source_plan_sha256=job["source_plan_sha256"], run_plan_sha256=sha(planfile),
                        result_sha256=sha(resultfile), kernel_sha256=KERNEL_HASH,
                        system_relative_residual=r["qc"]["system_relative_residual"], reciprocity_ohm=r["qc"]["reciprocity_ohm"]))
    assert len(rows) == 200
    write(WORK / "reproduction.local.json", checks)
    return rows


def matrices(rows, participant, scenario, role="primary"):
    selected = [r for r in rows if r["participant"] == participant and r["scenario"] == scenario and r["role"] == role]
    by_contact = {}
    for r in selected:
        by_contact.setdefault((r["placement"], r["size_mm"]), {})[r["tissue"]] = r
    return {key: np.array([t[tissue]["J_logrho_ohm"] for tissue in TISSUES]) for key, t in by_contact.items()}


def design_row(participant, scenario, keys, matrix, simultaneous):
    a = matrix[:, [0, 4]]
    lengths = np.linalg.norm(a, axis=0)
    normalized = a / lengths
    cosine = float(normalized[:, 0] @ normalized[:, 1])
    _, singular, vt = np.linalg.svd(a, full_matrices=False)
    ns = np.linalg.svd(normalized, compute_uv=False)
    fs = np.linalg.svd(matrix, compute_uv=False)
    tol = np.finfo(float).eps * max(matrix.shape) * fs[0]
    full_rank = int(np.sum(fs > tol))
    nuisance = matrix[:, [1, 2, 3]]
    u, ss, _ = np.linalg.svd(nuisance, full_matrices=False)
    nrank = int(np.sum(ss > np.finfo(float).eps * max(nuisance.shape) * ss[0]))
    residual = a-u[:, :nrank] @ (u[:, :nrank].T @ a)
    projected_s = np.linalg.svd(residual, compute_uv=False)
    # Roundoff left by a full row-space nuisance projection carries no information.
    projected_s[projected_s < tol] = 0
    weak = vt[-1] * (0.001 / np.max(np.abs(vt[-1])))
    if weak[0] < 0:
        weak = -weak
    weak_y = a @ weak
    inverse = np.linalg.pinv(a)
    sd = 0.001 * np.sqrt(np.sum(inverse**2, axis=1))
    return dict(record_type="design", participant=participant, scenario=scenario,
        frequency_hz=50000 if scenario == "legacy50" else 100000,
        design="simultaneous_LR" if simultaneous else "prospective_sizes_common_state",
        measurements=";".join(f"{s}:{l}" for s, l in keys), n_measurements=len(keys),
        time_basis="one_bilateral_record" if simultaneous else "hypothetical_common_state_not_recorded",
        use_as_joint_inverse_of_different_time_pulses=False,
        soft_fat_other_tissues_fixed=True, log_parameter_scale="equal_dimensionless_logrho",
        noise_model="equal_independent_ohm_errors_assumed_not_measured",
        soft_column_norm_ohm=float(lengths[0]), fat_column_norm_ohm=float(lengths[1]),
        soft_fat_signed_cosine=cosine, soft_fat_angle_deg=float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
        soft_fat_smax_ohm=float(singular[0]), soft_fat_smin_ohm=float(singular[-1]),
        soft_fat_condition=float(singular[0]/singular[-1]),
        soft_fat_column_normalized_condition=float(ns[0]/ns[-1]),
        full_five_rank=full_rank, full_five_nullity=5-full_rank,
        full_five_condition=float(fs[0]/fs[-1]) if full_rank == 5 else "",
        nuisance_rank=nrank, soft_fat_rank_after_other_three_free=int(np.sum(projected_s > tol)),
        soft_fat_smin_after_other_three_free_ohm=float(projected_s[-1]),
        assumed_sigma_Z_mohm=1.0, soft_logrho_sd_if_sigmaZ_1mohm=float(sd[0]),
        fat_logrho_sd_if_sigmaZ_1mohm=float(sd[1]),
        weak_delta_ln_rho_soft=float(weak[0]), weak_delta_ln_rho_fat=float(weak[1]),
        weak_max_delta_Z_mohm=float(1000*np.max(np.abs(weak_y))),
        weak_RMS_delta_Z_mohm=float(1000*np.sqrt(np.mean(weak_y**2))),
        max_log_perturbation_for_weak_example=0.001,
        linearized_model_not_measured_pulse=True,
        includes_60mm_with_failed_original_pulse_QC=any(l == 60 for _, l in keys))


def counterexample(participant, scenario, size, matrix):
    """Two different small tissue perturbations with the same linear L/R pair."""
    a = matrix[:, [0, 4]]
    v = np.linalg.solve(a, matrix[:, 1])
    amplitude = 0.001 / max(1., float(np.max(np.abs(v))))
    x_lung = np.zeros(5)
    x_lung[1] = amplitude
    x_soft_fat = np.zeros(5)
    x_soft_fat[[0, 4]] = amplitude*v
    y_lung, y_soft_fat = matrix@x_lung, matrix@x_soft_fat
    np.testing.assert_allclose(y_lung, y_soft_fat, rtol=1e-11, atol=1e-14)
    return dict(record_type="linear_counterexample", participant=participant, scenario=scenario,
        frequency_hz=50000 if scenario == "legacy50" else 100000,
        design="simultaneous_LR", measurements=f"back_right:{size};back_left:{size}",
        size_mm=size, n_measurements=2, time_basis="one_bilateral_record_model_prediction",
        use_as_joint_inverse_of_different_time_pulses=False,
        interpretation="lung_only_and_soft_plus_fat_give_same_signed_pair_to_first_order",
        A_delta_ln_rho_soft=0., A_delta_ln_rho_lung=float(x_lung[1]), A_delta_ln_rho_fat=0.,
        B_delta_ln_rho_soft=float(x_soft_fat[0]), B_delta_ln_rho_lung=0., B_delta_ln_rho_fat=float(x_soft_fat[4]),
        both_delta_ln_rho_bone=0., both_delta_ln_rho_heart=0.,
        A_right_delta_Z_mohm=float(1000*y_lung[0]), A_left_delta_Z_mohm=float(1000*y_lung[1]),
        B_right_delta_Z_mohm=float(1000*y_soft_fat[0]), B_left_delta_Z_mohm=float(1000*y_soft_fat[1]),
        alternative_max_difference_mohm=float(1000*max(abs(y_lung-y_soft_fat))),
        max_log_perturbation=0.001, nonlinear_equivalence_verified=False,
        physiological_plausibility_validated=False,
        linearized_model_not_measured_pulse=True,
        includes_60mm_with_failed_original_pulse_QC=size == 60)


def design_table(rows):
    out = []
    for participant in ("U1", "U2"):
        for scenario in ("legacy50", "gabriel100_proxy"):
            by_contact = matrices(rows, participant, scenario)
            for size in SIZES:
                keys = [("back_right", size), ("back_left", size)]
                matrix = np.array([by_contact[k] for k in keys])
                out.append(design_row(participant, scenario, keys, matrix, True))
                out.append(counterexample(participant, scenario, size, matrix))
            for sizes in ((60, 100, 140, 200), (100, 140, 200)):
                for sides in (("back_right",), ("back_left",), ("back_right", "back_left")):
                    keys = [(side, size) for size in sizes for side in sides]
                    out.append(design_row(participant, scenario, keys, np.array([by_contact[k] for k in keys]), False))
            bridges = matrices(rows, participant, scenario, "mesh_bridge_only")
            for side in ("back_right", "back_left"):
                old_j, new_j = by_contact[side, 140], bridges[side, 140]
                z = {r["role"]: r["Z_ohm"] for r in rows if r["participant"] == participant
                     and r["scenario"] == scenario and r["size_mm"] == 140 and r["placement"] == side}
                out.append(dict(record_type="mesh_bridge", participant=participant, scenario=scenario,
                    frequency_hz=50000 if scenario == "legacy50" else 100000, measurements=f"{side}:140",
                    size_mm=140, interpretation="same_native_contacts_materials_different_local_mesh_refinement",
                    old_Z_ohm=z["primary"], extended_Z_ohm=z["mesh_bridge_only"],
                    Z_mesh_difference_pct=100*(z["mesh_bridge_only"]/z["primary"]-1),
                    **{f"{t}_J_mesh_difference_pct": float(100*(new_j[k]/old_j[k]-1)) for k, t in enumerate(TISSUES)},
                    global_mesh_convergence_proven=False))
    assert len(out) == 64
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "export"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "run":
        run()
    else:
        registry, frequency = verify_frequency()
        rows = collect()
        csv_write(HERE / "tissue_fields.csv", rows)
        design = design_table(rows)
        csv_write(HERE / "field_design.csv", design)
        write(WORK / "export_receipt.local.json", dict(
            code_sha256=sha(__file__), table_sha256=sha(HERE / "tissue_fields.csv"),
            design_sha256=sha(HERE / "field_design.csv"), registry_sha256=REGISTRY_HASH,
            frequency_recomputed_from_registered_coefficients=frequency,
            original_registry_source=registry["source"], source_archive_reopened_this_run=False,
            historical_parameter_source_sha256={
                str(p.relative_to(ROOT)): sha(p) for p in (
                    HERE.parent.parent / "bmstu_five_tissue_pilot_20261110/prepare.py",
                    HERE.parent.parent / "bmstu_inverse_20261111/analyze.py",
                    HERE.parent.parent / "back_placements_20261111/prepare.py",
                    PIPE / "tools/build_tissue_literature_registry.py")},
            historical_base_recomputed_from_50khz_initial_and_explicit_multipliers=True,
            total_tissue_rows=len(rows), primary_tissue_rows=sum(r["role"] == "primary" for r in rows),
            table_signs_not_changed=True, raw_measurements_read=False,
            no_individual_material_mixture_rule_available=True,
            displacement_current_omitted=True, posterior_nominal_ruler_convention_not_verified=True,
            old_results_modified=False, actual_installation_accuracy_not_in_scope=True))
        # Small frozen replay source belongs with the private receipt, not in
        # a second public code location.
        (WORK / f"tissue_fields_source_{sha(__file__)}.py").write_bytes(Path(__file__).read_bytes())
        print(len(rows), "signed tissue rows and", len(design), "design/counterexample/bridge rows exported")


if __name__ == "__main__":
    main()
