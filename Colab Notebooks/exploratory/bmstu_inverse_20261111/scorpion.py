"""Apply the same tissue-only inverse comparisons to frozen Scorpion inputs.

This reuses the numerical study, without importing any changing geometry.
Fewer observations than tissue parameters are explicitly underdetermined.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
import run
import study
import analyze

WORK = run.PIPE / "output/exploratory/scorpion_inverse_20261111"
SOURCE = run.ROOT / "Colab Notebooks/Отчёт_ГПХ_РНЦХ/calculation_20261109_fem_sv/exploratory"
run.WORK = study.WORK = analyze.WORK = WORK
run.DRIVER = run.PIPE / "src/trkg4_scorpion_tissue_worker.m"


def prepare():
    jobs = run.read(SOURCE / "jobs.json")["jobs"]
    signals = run.read(SOURCE / "signals.json")
    for subject, alias in run.ALIASES.items():
        folder = WORK / subject; folder.mkdir(parents=True, exist_ok=True)
        if (folder / "plan.local.json").exists(): continue
        job = next(j for j in jobs if j["id"] == subject+"_F2_H1.35")
        old = run.read(SOURCE / "fem" / (job["id"]+".json"))
        by_id = {r["record_id"]:r for r in signals["subjects"][subject]["records"]}
        records = sorted([by_id[r] for r in job["record_ids"]], key=lambda r:r["size_mm"])
        converted = []
        for r in records:
            converted.append(dict(record_id=r["record_id"],size_mm=r["size_mm"],
                cycles=[dict(centered_native_mohm=(1000*np.asarray(c["centered_Z_ohm"])).tolist())
                    for c in r["signal"]["lateral"]["cycles"]]))
        pulsefile = folder / "pulse.local.json"
        run.write(pulsefile,dict(subjects=[dict(subject_alias=subject,records=converted)],
            origin=str(SOURCE/"signals.json"),origin_sha256=run.digest(SOURCE/"signals.json")))
        median = np.asarray([np.median([c["centered_Z_ohm"] for c in r["signal"]["lateral"]["cycles"]],axis=0) for r in records])
        # Use the same mean centring as BMSTU; contrasts remain unchanged.
        median -= median.mean(axis=1,keepdims=True)
        block=job["material_blocks"][1]
        run.write(folder/"plan.local.json",dict(root=str(run.ROOT),work=str(folder),
            subject_alias=subject,participant=alias,series="Scorpion",frequency_hz=100000,
            parts_file=block["parts_file"],parts_sha256=block["sha256"],
            cem_file=job["cem_file"],cem_sha256=job["cem_sha256"],
            canonical_kernel_sha256=run.digest(run.KERNEL),driver_sha256=run.digest(run.DRIVER),
            source_jobs_sha256=run.digest(SOURCE/"jobs.json"),
            seed_reference=str(SOURCE/"fem"/(job["id"]+".json")),
            seed_reference_sha256=run.digest(SOURCE/"fem"/(job["id"]+".json")),
            sizes_mm=[r["size_mm"] for r in records],case_ids=[r["case_id"] for r in records],
            record_sources=[dict(record_id=r["record_id"],source_sha256=r["source_sha256"],
                annotation_status=r["annotation_status"],window_s=r["window_s"],
                n_cycles=r["signal"]["lateral"]["n_cycles"]) for r in records],
            initial_rho_ohm_m=old["fit"]["rho_ohm_m"],
            measured_Z_ohm=[r["signal"]["lateral"]["Z0_ohm"] for r in records],
            median_pulse_ohm=median.tolist(),phase_rr=signals["phase_rr"],
            pulse_input=str(pulsefile),pulse_input_sha256=run.digest(pulsefile),
            technical_bounds_ohm_m=[.1,100.],has_coarse_quadrature=False,
            geometry_fixed=True,global_mesh_convergence_proven=False,physiological_validation=False,
            base_weights="equal_ohm_residuals",sequential_record_reproducibility_is_assumed=True,
            five_tissue_baseline_structurally_underdetermined=len(records)<5))
        print(subject,"Scorpion inputs",len(records),flush=True)


def control(subject):
    p=run.read(WORK/subject/"plan.local.json")
    answer=run.request(subject,p["initial_rho_ohm_m"],canonical_check=True)
    old=run.read(p["seed_reference"])
    reference={r["case_id"]:r for r in old["fit"]["baseline"]}
    for row,cid in zip(answer["rows"],p["case_ids"]):
        np.testing.assert_allclose(row["Z_ohm"],reference[cid]["Z_b_ohm"],rtol=1e-8,atol=1e-7)
        np.testing.assert_allclose(np.asarray(row["J_logrho_ohm"])[[0,1,3,4]],reference[cid]["J_b_logrho"],rtol=1e-8,atol=1e-7)
    run.write(WORK/subject/"seed_verification.local.json",dict(passed=True,
        full_original_contact_system_checked=True,answer_sha256=run.digest(answer["answer_file"])))
    study.baseline(subject)
    analyze.analyze(subject)
    run.request(subject,stop=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=["prepare","all","control","stop"])
    parser.add_argument('--subject',choices=list(run.ALIASES));args=parser.parse_args();action=args.action
    selected=[args.subject] if args.subject else run.ALIASES
    if action=="prepare":prepare()
    elif action=="stop":
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda s:run.request(s,stop=True),selected))
    elif action=='control':
        with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(control,selected))
    else:
        with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=4) as pool:
            workers=[pool.submit(run.worker,s) for s in selected]
            controllers=[pool.submit(control,s) for s in selected]
            for future in controllers:future.result()
            for future in workers:future.result()
