"""Conditional pulse sensitivity to baseline choices; no invented confidence CI."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from threadpoolctl import threadpool_limits
import run
from study import Operator, mapping, full_arrays
from analyze import save, pulse_bootstrap


def summarize(rho, j5, model, wave, bootstrap):
    matrix, active = mapping(model)
    rho = np.asarray(rho); j = np.asarray(j5)@matrix
    inv = np.linalg.pinv(j); u = inv@wave
    ub = np.einsum('ij,bjk->bik',inv,bootstrap)
    joint_finite=bool(abs(u).max()<50)
    return dict(delta_logrho=u, max_abs_delta_logrho=float(abs(u).max()),
        joint_finite_transform_reported=joint_finite,
        lung_delta_logrho_range=float(np.ptp(u[1])),
        lung_delta_rho_min_ohm_m=float(rho[1]*np.expm1(u[1].min())) if joint_finite else None,
        lung_delta_rho_max_ohm_m=float(rho[1]*np.expm1(u[1].max())) if joint_finite else None,
        bootstrap_logrho_quantiles=np.quantile(ub,[.025,.5,.975],axis=0),
        parameters=len(active),rank=int(np.linalg.matrix_rank(j)),
        nullspace_dimension=len(active)-int(np.linalg.matrix_rank(j)),
        singular_values=np.linalg.svd(j,compute_uv=False),
        condition_nonzero_spectrum=float(np.linalg.cond(j)),
        tissue_to_parameter_absolute_gain=np.diag(rho[active])@inv@np.asarray(j5)@np.diag(1/rho),
        pulse_fit_RMSE_mOhm=float(1000*np.sqrt(np.mean((j@u-wave)**2))))


def check(subject):
    folder=run.WORK/subject
    while not (folder/'analysis_complete.local.json').exists():time.sleep(2)
    p=run.read(folder/'plan.local.json');wave=np.asarray(p['median_pulse_ohm']);boot=pulse_bootstrap(p)
    results=[]
    for base in run.read(folder/'baselines.local.json'):
        b=base['best'];model=base['model']
        results.append(dict(model=model,baseline_source='fitted_baseline_full_FEM',
            rho_ohm_m=b['rho_ohm_m'],baseline_RMSE_ohm=b['full_RMSE_ohm'],
            **summarize(b['rho_ohm_m'],b['full_J_all_logrho_ohm'],model,wave,boot)))
        # A declared scenario at lung rho=12, without reinterpreting it as a CI.
        profile=run.read(folder/('profile_'+model+'.local.json'))
        row=next(r for r in profile['rows'] if r['parameter_index']==1 and abs(r['fixed_rho_ohm_m']-12)<1e-9)
        a=run.request(subject,row['rho_ohm_m'],enrich=False)
        z,j=full_arrays(a)
        results.append(dict(model=model,baseline_source='lung_fixed_12_local_profile_full_FEM_checked',
            rho_ohm_m=row['rho_ohm_m'],baseline_RMSE_ohm=float(np.sqrt(np.mean((z-np.asarray(p['measured_Z_ohm']))**2))),
            projected_profile_RMSE_ohm=row['RMSE_ohm'],local_profile_optimizer_status=row['status'],
            source=a['answer_file'],**summarize(row['rho_ohm_m'],j,model,wave,boot)))
    save(subject,'baseline_uncertainty',dict(scenarios=results,confidence_intervals=False,
        scope='conditional_scenarios_plus_within_record_bootstrap_not_a_baseline_probability_distribution'))
    print(subject,'baseline uncertainty scenarios',len(results),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(check,run.ALIASES))
