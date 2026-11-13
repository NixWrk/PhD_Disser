"""Full-FEM-controlled synthetic inversion and the actual pulse estimator.

The preliminary independent phase fits are retained as diagnostics; the
controlled pulse test uses a fitted baseline and its full FEM Jacobian.
"""
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from threadpoolctl import threadpool_limits
import run
import study
import analyze


def controlled_fit(subject, scenario, model, fixed):
    folder=run.WORK/subject
    target=folder/('synthetic_control_'+scenario['name']+'_'+model+'.local.json')
    if target.exists():
        prior=run.read(target)
        if model=='merged' or prior['best']['full_RMSE_ohm']<=1e-5:return prior
        backup=target.with_name(target.name.replace('.local.json','_initial_local_minimum.local.json'))
        if not backup.exists():shutil.copy2(target,backup)
    y=np.asarray(scenario['Z_ohm']);matrix,active=study.mapping(model)
    guesses=[np.log(np.full(len(active),v)) for v in (3.,10.,30.)]
    history=[];extra=None
    progress=folder/('synthetic_control_'+scenario['name']+'_'+model+'_progress.local.json')
    if progress.exists():
        history=run.read(progress)['history']
        extra=np.asarray(min(history,key=lambda r:r['full_RMSE_ohm'])['parameters_logrho'])
    continuation=False
    baseline_file=folder/('synthetic_control_base_'+model+'.local.json')
    if scenario['name']=='fat_plus25pct' and model!='merged' and history and min(r['full_RMSE_ohm'] for r in history)>1e-5 and baseline_file.exists():
        extra=np.asarray(run.read(baseline_file)['best']['parameters_logrho']);continuation=True
    for iteration in range(len(history),12):
        op=study.Operator(subject)
        # Continue the chosen local branch. Re-running unrelated starts in a
        # rank-deficient system otherwise jumps between zero-residual families.
        starts=guesses if extra is None else [extra]
        f=study.fit(op,model,fixed,y,initial_guesses=starts)
        answer=run.request(subject,f['rho_ohm_m'],enrich=True)
        z,j=study.full_arrays(answer);e=z-y
        x=np.asarray(f['parameters_logrho']);g=(j@matrix).T@e
        low=x-study.BOUNDS[0]<1e-4;high=study.BOUNDS[1]-x<1e-4
        g[low&(g>0)]=0;g[high&(g<0)]=0
        scaled=g/np.maximum(np.linalg.norm(j@matrix,axis=0)*np.linalg.norm(e),1.)
        ze=abs(z-np.asarray(f['prediction_ohm']));je=abs(j-np.asarray(f['J_all_logrho_ohm']))
        numerical_ok=bool(np.all(ze<=1e-6+1e-8*abs(z)) and np.all(je<=1e-6+3e-5*abs(j)) and max(abs(scaled))<3e-5)
        exact_fit_ok=bool(model=='merged' or np.sqrt(np.mean(e*e))<=1e-5)
        accepted=numerical_ok and exact_fit_ok
        truth=np.asarray(scenario['truth_rho_ohm_m']);rho=np.asarray(f['rho_ohm_m'])
        row=dict(**f,iteration=iteration,full_RMSE_ohm=float(np.sqrt(np.mean(e*e))),
            full_prediction_ohm=z,full_J_all_logrho_ohm=j,projection_accepted=accepted,
            max_projection_Z_error_ohm=float(ze.max()),max_projection_J_error_ohm=float(je.max()),
            projected_gradient_scaled=scaled,true_rho_ohm_m=truth,
            lung_error_pct=float(100*(rho[1]/truth[1]-1)),
            bound_parameters=np.flatnonzero(low|high),full_answer=answer['answer_file'])
        row['fit_consistent_with_known_exact_model']=exact_fit_ok
        history.append(row);analyze.save(subject,'synthetic_control_'+scenario['name']+'_'+model+'_progress',dict(history=history))
        print(subject,'synthetic control',scenario['name'],model,iteration,
            'RMSE',round(row['full_RMSE_ohm'],7),'projection',round(ze.max(),7),'accepted',accepted,flush=True)
        extra=x
        if accepted:break
        if numerical_ok and not exact_fit_ok and scenario['name']=='fat_plus25pct' and not continuation and baseline_file.exists():
            extra=np.asarray(run.read(baseline_file)['best']['parameters_logrho']);continuation=True
    result=dict(model=model,scenario=scenario['name'],best=history[-1],history=history,
        numerical_status='FEM_checked_local_fit' if accepted else 'projection_or_stationarity_unresolved',
        Z_projection_tolerance='1e-6_ohm_plus_1e-8_absZ',
        J_projection_tolerance='1e-6_ohm_plus_3e-5_absJ',scaled_gradient_tolerance=3e-5,
        baseline_continuation_used=continuation,
        exact_model_data_fit_tolerance_ohm=1e-5 if model!='merged' else None,
        physiological_validation=False,is_global_optimum_proven=False)
    analyze.save(subject,'synthetic_control_'+scenario['name']+'_'+model,result)
    return run.read(target)


def refine(subject, series):
    folder=run.WORK/subject
    required=['analysis_complete.local.json']
    if series=='BMSTU':required.append('baseline_uncertainty.local.json')
    while not all((folder/f).exists() for f in required):time.sleep(2)
    worker_pool=None;worker_future=None
    if series=='Scorpion':
        import psutil
        oldpid=run.read(folder/'process.local.json')['pid']
        attach=psutil.pid_exists(oldpid) and bool(list(folder.glob('synthetic_control_*_progress.local.json')))
        # The first controller stops this worker on completion. Wait for that
        # confirmed stop before starting a new instance on its saved basis.
        if not attach:
            while True:
                stopped=[f for f in folder.glob('answer_*.local.json') if run.read(f).get('stopped')]
                if stopped:break
                time.sleep(2)
            while psutil.pid_exists(oldpid):time.sleep(2)
            worker_pool=ThreadPoolExecutor(max_workers=1);worker_future=worker_pool.submit(run.worker,subject)
        else:
            for q in folder.glob('request_*.local.json'):
                while not q.with_name(q.name.replace('request_','answer_')).exists():time.sleep(1)
    source=run.read(folder/'synthetic.local.json')
    scenarios=source['scenarios'];fixed=np.asarray(scenarios[0]['truth_rho_ohm_m'])
    results=[]
    for scenario in scenarios:
        if scenario['name'] not in ('base','fat_plus25pct'):continue
        for model in ('five','separate','merged'):
            results.append(controlled_fit(subject,scenario,model,fixed))
    # Test the same local pulse estimator used for measured recordings.
    plus=next(s for s in scenarios if s['name']=='pulse_plus')
    minus=next(s for s in scenarios if s['name']=='pulse_minus')
    contrast=np.asarray(plus['Z_ohm'])-np.asarray(minus['Z_ohm'])
    true_delta=np.asarray(plus['truth_rho_ohm_m'])-np.asarray(minus['truth_rho_ohm_m'])
    pulses=[]
    for model in ('five','separate','merged'):
        cache=folder/('synthetic_pulse_control_'+model+'.local.json')
        if cache.exists():pulses.append(run.read(cache));continue
        base=next(r['best'] for r in results if r['scenario']=='base' and r['model']==model)
        matrix,active=study.mapping(model);rho=np.asarray(base['rho_ohm_m']);j=np.asarray(base['full_J_all_logrho_ohm'])@matrix
        u=np.linalg.pinv(j)@contrast;okay=bool(abs(u).max()<50)
        lo=rho*np.exp(-matrix@u/2) if okay else None
        hi=rho*np.exp(matrix@u/2) if okay else None
        recovered=hi-lo if okay else None
        result=dict(model=model,method='pulse_inverse_at_full_FEM_checked_fitted_baseline',
            true_contrast_ohm_m=true_delta,recovered_contrast_ohm_m=recovered,
            delta_logrho_parameters=u,baseline_rho_ohm_m=rho,
            baseline_projection_accepted=base['projection_accepted'],
            rank=int(np.linalg.matrix_rank(j)),parameters=len(active),
            lung_contrast_error_pct=float(100*(recovered[1]/true_delta[1]-1)) if okay else None,
            linear_pulse_RMSE_mOhm=float(1000*np.sqrt(np.mean((j@u-contrast)**2))),
            true_signal_source='full_FEM',full_direct_check=False)
        if okay and min(lo.min(),hi.min())>=1e-4 and max(lo.max(),hi.max())<=1e4:
            a=run.request(subject,lo,enrich=False);b=run.request(subject,hi,enrich=False)
            za,_=study.full_arrays(a);zb,_=study.full_arrays(b);actual=zb-za
            result.update(full_direct_check=True,
                full_direct_data_RMSE_mOhm=float(1000*np.sqrt(np.mean((actual-contrast)**2))),
                full_direct_linearization_relative_error=float(np.linalg.norm(actual-j@u)/max(np.linalg.norm(j@u),1e-15)),
                full_direct_contrast_ohm=actual,sources=[a['answer_file'],b['answer_file']])
        else:result['check_failure_reason']='local_estimate_outside_numerical_domain'
        analyze.save(subject,'synthetic_pulse_control_'+model,result);pulses.append(run.read(cache))
    analyze.save(subject,'synthetic_controlled',dict(recovery=results,pulse_recovery=pulses,
        preliminary_independent_phase_fits_not_used_for_pulse_conclusions=True,
        all_controlled_baselines_accepted=all(r['best']['projection_accepted'] for r in results),
        physiological_validation=False))
    print(subject,series,'controlled synthetic study complete',flush=True)
    run.request(subject,stop=True)
    if worker_future:worker_future.result();worker_pool.shutdown()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('series',choices=['BMSTU','Scorpion'])
    parser.add_argument('--subject',choices=list(run.ALIASES));args=parser.parse_args()
    if args.series=='Scorpion':
        run.WORK=study.WORK=analyze.WORK=run.PIPE/'output/exploratory/scorpion_inverse_20261111'
        run.DRIVER=run.PIPE/'src/trkg4_scorpion_tissue_worker.m'
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda s:refine(s,args.series),[args.subject] if args.subject else run.ALIASES))
