"""Uncertainty diagnostics, synthetic recovery and two-assembly comparisons."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import time

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from run import ALIASES, HERE, WORK, read, write, request, digest
from study import Operator, mapping, decode, fit, BOUNDS, full_arrays


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def save(subject, name, value):
    write(WORK / subject / (name+".local.json"), clean(value))


def profile(op, model, fixed, y, best):
    x0 = np.asarray(best["parameters_logrho"])
    rows = []
    for parameter in range(len(x0)):
        nodes = np.unique(np.r_[np.geomspace(.1, 100., 11), np.exp(x0[parameter]), 12., 50.])
        free = [i for i in range(len(x0)) if i != parameter]
        for value in nodes:
            x = x0.copy(); x[parameter] = np.log(value)
            def objective(v, jac=False):
                xx = x.copy(); xx[free] = v
                z, j = op(decode(xx, model, fixed))
                return (j@mapping(model)[0])[:, free] if jac else z-y
            f = least_squares(objective, x0[free], jac=lambda v: objective(v, True),
                bounds=BOUNDS, max_nfev=250, ftol=1e-9, xtol=1e-8, gtol=1e-7)
            x[free] = f.x
            rows.append(dict(parameter_index=parameter, fixed_rho_ohm_m=float(value),
                RMSE_ohm=float(np.sqrt(np.mean(f.fun**2))), rho_ohm_m=decode(x, model, fixed).tolist(),
                status=int(f.status), local_profile=True, forward_source="Galerkin_projection"))
    return rows


def pulse_bootstrap(p, count=512):
    source = next(s for s in read(p["pulse_input"])["subjects"] if s["subject_alias"] == p["subject_alias"])
    records = sorted(source["records"], key=lambda r: r["size_mm"])
    rng = np.random.default_rng(20261111)
    curves = []
    for record in records:
        cycles = np.asarray([c["centered_native_mohm"] for c in record["cycles"]])*1e-3
        ids = rng.integers(len(cycles), size=(count, len(cycles)))
        sample = np.median(cycles[ids], axis=1)
        sample -= sample.mean(axis=1, keepdims=True)
        curves.append(sample)
    return np.stack(curves, axis=1)


def pulses(subject, p, baseline, boot):
    model = baseline["model"]; b = baseline["best"]
    rho = np.asarray(b["rho_ohm_m"]); matrix, active = mapping(model)
    j = np.asarray(b["full_J_all_logrho_ohm"])@matrix
    y = np.asarray(p["median_pulse_ohm"])
    inverse = np.linalg.pinv(j); u = inverse@y; prediction = j@u
    ub = np.einsum('ij,bjk->bik', inverse, boot)
    # Preserve failure of the local approximation; do not clip fitted u.
    finite_transform = bool(np.max(abs(u)) < 50)
    delta = rho[active, None]*np.expm1(u) if finite_transform else None
    quantile = np.quantile(ub, [.025, .5, .975], axis=0)
    result = dict(model=model, rho0_ohm_m=rho, J_parameters_logrho_ohm=j,
        full_tissue_to_estimated_parameter_log_gain=inverse@np.asarray(b["full_J_all_logrho_ohm"]),
        unrepresented_tissue_sensitivity_ohm=np.asarray(b["full_J_all_logrho_ohm"])-j@inverse@np.asarray(b["full_J_all_logrho_ohm"]),
        condition_raw=float(np.linalg.cond(j)), condition_column_normalized=float(np.linalg.cond(j/np.linalg.norm(j, axis=0))),
        delta_logrho=u, delta_rho_parameters_ohm_m=delta,
        max_abs_delta_logrho=float(abs(u).max()), finite_transform_reported=finite_transform,
        pulse_RMSE_mOhm=float(1000*np.sqrt(np.mean((prediction-y)**2))),
        bootstrap_logrho_quantiles=quantile, bootstrap_replicates=len(boot),
        bootstrap_scope="within_record_cycles_only_not_between_sessions_or_baseline_uncertainty",
        baseline_bound_parameters=b["bound_parameters"], direct_checks=[])
    # Compare phase contrasts, so mean-centred measured signals and full FEM
    # responses have exactly the same centring without estimating a DC shift.
    for parameter in range(min(2, len(active))):
        low, high = int(np.argmin(u[parameter])), int(np.argmax(u[parameter]))
        rho_lo = rho*np.exp(matrix@u[:, low]) if finite_transform else None
        rho_hi = rho*np.exp(matrix@u[:, high]) if finite_transform else None
        if not finite_transform or min(rho_lo.min(), rho_hi.min()) < 1e-4 or max(rho_lo.max(), rho_hi.max()) > 1e4:
            result["direct_checks"].append(dict(parameter_index=parameter, checked=False,
                reason="unbounded_linear_estimate_outside_declared_numerical_forward_domain_1e-4_to_1e4",
                fitted_curve_clipped=False))
            continue
        a = request(subject, rho_lo, enrich=False)
        b2 = request(subject, rho_hi, enrich=False)
        za, _ = full_arrays(a); zb, _ = full_arrays(b2)
        direct = zb-za; linear = prediction[:, high]-prediction[:, low]; observed = y[:, high]-y[:, low]
        result["direct_checks"].append(dict(parameter_index=parameter, checked=True,
            low_phase_rr=p["phase_rr"][low], high_phase_rr=p["phase_rr"][high],
            direct_contrast_ohm=direct, linear_contrast_ohm=linear, measured_contrast_ohm=observed,
            max_direct_minus_linear_mOhm=float(1000*abs(direct-linear).max()),
            relative_linearization_error=float(np.linalg.norm(direct-linear)/max(np.linalg.norm(linear), 1e-15)),
            direct_data_RMSE_mOhm=float(1000*np.sqrt(np.mean((direct-observed)**2))),
            forward_files=[a["answer_file"], b2["answer_file"]]))
    save(subject, "pulse_"+model, result)
    print(subject, "pulse", model, "max|dlogrho|", result["max_abs_delta_logrho"], flush=True)
    return result


def holdout(subject, p, baseline):
    op = Operator(subject); model=baseline["model"]
    fixed = np.asarray(p["initial_rho_ohm_m"]); y=np.asarray(p["measured_Z_ohm"])
    rows=[]
    parameter_count=len(mapping(model)[1])
    for excluded in range(len(y)):
        ids=[i for i in range(len(y)) if i != excluded]
        guesses=[np.log(np.full(parameter_count,v)) for v in (3.,10.,30.)]
        f=fit(op, model, fixed, y, indices=ids, multistart=True,initial_guesses=guesses)
        alternatives=[]
        for solution in f['multistart']:
            zz,_=op(decode(np.asarray(solution['x']),model,fixed))
            alternatives.append(dict(training_SSE_ohm2=solution['cost'],heldout_projected_Z_ohm=float(zz[excluded]),
                rho_ohm_m=decode(np.asarray(solution['x']),model,fixed).tolist()))
        if len(ids)<parameter_count:
            rows.append(dict(excluded_size_mm=p['sizes_mm'][excluded],measured_Z_ohm=float(y[excluded]),
                error_ohm=None,projection_error_ohm=None,heldout_full_FEM_Z_ohm=None,
                training_records=len(ids),parameters=parameter_count,
                identifiable_prediction=False,reason='fewer_training_observations_than_free_parameters',
                starting_points_independent_of_excluded_observation=True,
                projected_alternatives=alternatives))
            continue
        direct=request(subject, f["rho_ohm_m"], indices=[excluded], enrich=False)
        z,_=full_arrays(direct)
        rows.append(dict(excluded_size_mm=p["sizes_mm"][excluded],
            fitted_rho_ohm_m=f["rho_ohm_m"], heldout_full_FEM_Z_ohm=float(z[0]),
            measured_Z_ohm=float(y[excluded]), error_ohm=float(z[0]-y[excluded]),
            projection_error_ohm=float(z[0]-f["prediction_ohm"][excluded]),
            training_RMSE_projected_ohm=float(np.sqrt(f["cost"]/len(ids))),
            full_answer=direct["answer_file"], training_solution="local_projected_fit",
            heldout_forward="full_FEM",starting_points_independent_of_excluded_observation=True,
            projected_alternatives=alternatives))
    errors=[r['error_ohm'] for r in rows if r['error_ohm'] is not None]
    result=dict(model=model, rows=rows, input_isolation_verified=True,
        heldout_full_FEM_RMSE_ohm=float(np.sqrt(np.mean(np.asarray(errors)**2))) if len(errors)==len(y) else None,
        enough_training_observations_for_parameter_count=len(y)-1>=parameter_count)
    save(subject, "holdout_"+model, result)
    print(subject,"holdout",model,result["heldout_full_FEM_RMSE_ohm"],flush=True)
    return result


def pair_comparison(subject, p, baselines):
    op=Operator(subject); y=np.asarray(p["measured_Z_ohm"]); wave=np.asarray(p["median_pulse_ohm"])
    base=next(b["best"] for b in baselines if b["model"]=="merged")
    fixed=np.asarray(base["rho_ohm_m"]); initial=np.asarray(base["parameters_logrho"])
    rows=[]
    for small,large in combinations(range(len(y)),2):
        fitted=fit(op,"merged",fixed,y,indices=[small,large],extra=initial,multistart=False)
        rho=np.asarray(fitted["rho_ohm_m"])
        j=np.asarray(fitted["J_all_logrho_ohm"])@mapping("merged")[0]
        pair=j[[small,large]]
        u=np.linalg.solve(pair,wave[[small,large]])
        sequential=np.zeros_like(u)
        sequential[0]=wave[small]/pair[0,0]
        sequential[1]=(wave[large]-pair[1,0]*sequential[0])/pair[1,1]
        other=[i for i in range(len(y)) if i not in (small,large)]
        # Sequential baseline requires an explicitly supplied lung reference.
        # Use the predeclared property scenario, not the two-record solution.
        lung_reference=p["initial_rho_ohm_m"][1]
        def fit_scalar(index, parameter, x):
            def f(v, jac=False):
                xx=x.copy();xx[parameter]=v[0];zz,jj=op(decode(xx,"merged",fixed))
                return np.array([[(jj@mapping("merged")[0])[index,parameter]]]) if jac else np.array([zz[index]-y[index]])
            result=least_squares(f,[x[parameter]],jac=lambda v:f(v,True),bounds=BOUNDS,max_nfev=150,
                ftol=1e-10,xtol=1e-9,gtol=1e-8)
            x=x.copy();x[parameter]=result.x[0];return x
        seqx=np.array([initial[0],np.log(lung_reference)])
        seqx=fit_scalar(small,0,seqx);seqx=fit_scalar(large,1,seqx)
        seqrho=decode(seqx,"merged",fixed);seqz,_=op(seqrho)
        rows.append(dict(small_mm=p["sizes_mm"][small],large_mm=p["sizes_mm"][large],
            joint_rho_eff_ohm_m=float(rho[0]),joint_rho_lung_ohm_m=float(rho[1]),
            sequential_rho_eff_ohm_m=float(seqrho[0]),sequential_rho_lung_ohm_m=float(seqrho[1]),
            sequential_lung_reference_ohm_m=lung_reference,
            baseline_joint_fit_RMSE_ohm=float(np.sqrt(fitted["cost"]/2)),
            baseline_joint_other_RMSE_ohm=float(np.sqrt(np.mean((np.asarray(fitted["prediction_ohm"])[other]-y[other])**2))),
            baseline_sequential_other_RMSE_ohm=float(np.sqrt(np.mean((seqz[other]-y[other])**2))),
            pulse_joint_other_RMSE_mOhm=float(1000*np.sqrt(np.mean((j[other]@u-wave[other])**2))),
            pulse_sequential_other_RMSE_mOhm=float(1000*np.sqrt(np.mean((j[other]@sequential-wave[other])**2))),
            condition_raw=float(np.linalg.cond(pair)),
            small_lung_to_soft_sensitivity_ratio=float(pair[0,1]/pair[0,0]),
            lung_logrho_pulse_range_joint=float(np.ptp(u[1])),
            lung_logrho_pulse_range_sequential=float(np.ptp(sequential[1])),
            baseline_bound_hit=bool(any(abs(np.asarray(fitted["parameters_logrho"])-BOUNDS[0])<1e-4)
                or any(abs(np.asarray(fitted["parameters_logrho"])-BOUNDS[1])<1e-4)),
            forward_source="Galerkin_projection", two_parameter_model="merged_soft_and_fat"))
    # Choose on baseline held-out errors before evaluating an additional pulse
    # criterion. This is an internal comparison, not an independent final test.
    ranking=sorted(rows,key=lambda r:r["baseline_joint_other_RMSE_ohm"])
    chosen=ranking[0]
    rho=fixed.copy();rho[[0,4]]=chosen["joint_rho_eff_ohm_m"];rho[1]=chosen["joint_rho_lung_ohm_m"]
    exact=request(subject,rho,enrich=False);z,j5=full_arrays(exact)
    small=p["sizes_mm"].index(chosen["small_mm"]);large=p["sizes_mm"].index(chosen["large_mm"])
    j=j5@mapping("merged")[0];u=np.linalg.solve(j[[small,large]],wave[[small,large]])
    other=[i for i in range(len(y)) if i not in (small,large)]
    check=dict(small_mm=chosen["small_mm"],large_mm=chosen["large_mm"],rho_ohm_m=rho,
        full_FEM_Z_ohm=z,full_J_parameters_logrho_ohm=j,
        baseline_other_RMSE_ohm=float(np.sqrt(np.mean((z[other]-y[other])**2))),
        pulse_linear_other_RMSE_mOhm=float(1000*np.sqrt(np.mean((j[other]@u-wave[other])**2))),
        source=exact["answer_file"], final_pair_selected=False)
    result=dict(rows=rows,selected_for_full_check=check,selection_used_all_baseline_records=True,
        status="internal_pair_comparison_not_an_independently_validated_two_record_protocol")
    save(subject,"pairs",result)
    print(subject,"pairs",len(rows),"best internal",chosen["small_mm"],chosen["large_mm"],flush=True)
    return result


def synthetic(subject,p,baselines):
    reference=np.asarray(p["initial_rho_ohm_m"])
    truth=reference*np.array([1.15,.85,.9,1.1,1.25])
    direction=np.array([.01,-.02,0.,.01,.005])
    scenarios=[("base",truth,False),("pulse_plus",truth*np.exp(direction),False),
        ("pulse_minus",truth*np.exp(-direction),False),
        ("fat_plus25pct",truth*np.array([1,1,1,1,1.25]),False)]
    if p.get("has_coarse_quadrature", True):scenarios.append(("coarse_base",truth,True))
    data=[]
    for name,rho,coarse in scenarios:
        answer=request(subject,rho,enrich=not coarse,coarse=coarse)
        z,j=full_arrays(answer)
        data.append(dict(name=name,truth_rho_ohm_m=rho.tolist(),Z_ohm=z.tolist(),J_logrho_ohm=j.tolist(),
            coarse=coarse,source=answer["answer_file"]))
    op=Operator(subject);rows=[]
    for scenario in data:
        y=np.asarray(scenario["Z_ohm"])
        for model in ("five","separate","merged"):
            _,active=mapping(model)
            guesses=[np.log(np.full(len(active),v)) for v in (3.,10.,30.)]
            fitted=fit(op,model,truth,y,multistart=True,initial_guesses=guesses)
            rows.append(dict(scenario=scenario["name"],model=model,true_rho_ohm_m=scenario["truth_rho_ohm_m"],
                fitted_rho_ohm_m=fitted["rho_ohm_m"],RMSE_ohm=float(np.sqrt(fitted["cost"]/len(y))),
                lung_error_pct=100*(fitted["rho_ohm_m"][1]/scenario["truth_rho_ohm_m"][1]-1),
                truth_operator="full_FEM",inverse_operator="Galerkin_projection",
                identical_mesh_and_equations_self_check=scenario["name"]!="coarse_base",
                active_true_parameters_used_as_start=False))
    # Adaptive full-FEM refinement is performed by refine_synthetic.py.
    # Avoid duplicating its full evaluations with discarded preliminary fits.
    controls=[]
    pulse_recovery=[]
    true_delta=np.asarray(data[1]["truth_rho_ohm_m"])-np.asarray(data[2]["truth_rho_ohm_m"])
    for model in ("five","separate","merged"):
        plus=next(r for r in rows if r["scenario"]=="pulse_plus" and r["model"]==model)
        minus=next(r for r in rows if r["scenario"]=="pulse_minus" and r["model"]==model)
        recovered=np.asarray(plus["fitted_rho_ohm_m"])-np.asarray(minus["fitted_rho_ohm_m"])
        pulse_recovery.append(dict(model=model,true_contrast_ohm_m=true_delta,
            recovered_contrast_ohm_m=recovered,lung_contrast_error_pct=100*(recovered[1]/true_delta[1]-1),
            method="nonlinear_absolute_inverse_at_two_known_synthetic_phases"))
    result=dict(scenarios=data,recovery=rows,physiological_validation=False,
        full_FEM_controls=controls,pulse_recovery=pulse_recovery,
        final_controlled_result_file='synthetic_controlled.local.json',
        same_mesh_discretization_different_quadrature_in_coarse_case=p.get("has_coarse_quadrature", True),
        pulse_scenario_log_amplitudes=direction.tolist())
    save(subject,"synthetic",result)
    print(subject,"synthetic",len(rows),"recoveries",flush=True)
    return result


def analyze(subject):
    folder=WORK/subject
    while not (folder/"baselines.local.json").exists():
        if (folder/"exit.local.json").exists():raise RuntimeError(f"{subject} worker exited")
        time.sleep(2)
    p=read(folder/"plan.local.json");bases=read(folder/"baselines.local.json")
    op=Operator(subject);y=np.asarray(p["measured_Z_ohm"]);fixed=np.asarray(p["initial_rho_ohm_m"])
    for base in bases:
        target=folder/("profile_"+base["model"]+".local.json")
        if not target.exists():
            rows=profile(op,base["model"],fixed,y,base["best"])
            save(subject,"profile_"+base["model"],dict(model=base["model"],rows=rows,
                confidence_interval_calculated=False,noise_model_established=False))
    boot=pulse_bootstrap(p)
    for base in bases:
        if not (folder/("pulse_"+base["model"]+".local.json")).exists():pulses(subject,p,base,boot)
        holdfile=folder/("holdout_"+base["model"]+".local.json")
        if not holdfile.exists() or not read(holdfile).get('input_isolation_verified',False):holdout(subject,p,base)
    if not (folder/"pairs.local.json").exists():pair_comparison(subject,p,bases)
    if not (folder/"synthetic.local.json").exists():synthetic(subject,p,bases)
    save(subject,"analysis_complete",dict(completed=True,steps=[1,2,3,4],
        validated=False,status="exploratory_hypothesis_not_validated"))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--subject',choices=list(ALIASES));args=parser.parse_args()
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(analyze,[args.subject] if args.subject else ALIASES))
