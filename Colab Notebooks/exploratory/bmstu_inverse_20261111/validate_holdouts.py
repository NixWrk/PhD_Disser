"""Refine only held-out fits whose measured projection discrepancy failed tolerance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import shutil
import time
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
import run
import study
import analyze


def refine_row(subject,p,model,row):
    folder=run.WORK/subject
    cache=folder/('heldout_control_'+model+'_L'+str(row['excluded_size_mm'])+'.local.json')
    if cache.exists():return run.read(cache)
    y=np.asarray(p['measured_Z_ohm']);fixed=np.asarray(p['initial_rho_ohm_m'])
    excluded=p['sizes_mm'].index(row['excluded_size_mm']);ids=[i for i in range(len(y)) if i!=excluded]
    matrix,active=study.mapping(model)
    guesses=[np.log(np.full(len(active),v)) for v in (3.,10.,30.)];history=[];extra=None
    for iteration in range(12):
        op=study.Operator(subject)
        f=study.fit(op,model,fixed,y,indices=ids,initial_guesses=guesses if extra is None else [extra])
        answer=run.request(subject,f['rho_ohm_m'],enrich=True);z,j=study.full_arrays(answer)
        ze=abs(z-np.asarray(f['prediction_ohm']));je=abs(j-np.asarray(f['J_all_logrho_ohm']))
        x=np.asarray(f['parameters_logrho']);e=(z-y)[ids];jm=(j@matrix)[ids]
        g=jm.T@e;g[(x-study.BOUNDS[0]<1e-4)&(g>0)]=0;g[(study.BOUNDS[1]-x<1e-4)&(g<0)]=0
        g/=np.maximum(np.linalg.norm(jm,axis=0)*np.linalg.norm(e),1.)
        accepted=bool(np.all(ze<=.001+1e-5*abs(z)) and np.all(je<=.0002+.003*abs(j)) and max(abs(g))<.003)
        item=dict(iteration=iteration,rho_ohm_m=f['rho_ohm_m'],full_prediction_ohm=z,
            training_full_FEM_RMSE_ohm=float(np.sqrt(np.mean(e*e))),
            max_projection_Z_error_ohm=float(ze.max()),max_projection_J_error_ohm=float(je.max()),
            accepted=accepted,source=answer['answer_file'])
        history.append(item);extra=x
        print(subject,'heldout control',model,row['excluded_size_mm'],iteration,'accepted',accepted,
            'error',round(float(z[excluded]-y[excluded]),6),'projection',round(ze.max(),6),flush=True)
        if accepted:break
    result=dict(original_row=row,history=history,projection_accepted=accepted,
        excluded_size_mm=row['excluded_size_mm'],fitted_rho_ohm_m=f['rho_ohm_m'],
        heldout_full_FEM_Z_ohm=float(z[excluded]),measured_Z_ohm=float(y[excluded]),
        error_ohm=float(z[excluded]-y[excluded]),projection_error_ohm=float(z[excluded]-f['prediction_ohm'][excluded]),
        initial_projection_error_ohm=row['projection_error_ohm'],
        training_RMSE_projected_ohm=float(np.sqrt(f['cost']/len(ids))),
        training_RMSE_full_FEM_ohm=float(np.sqrt(np.mean(e*e))),
        full_answer=answer['answer_file'],training_solution='full_FEM_checked_local_fit',
        heldout_forward='full_FEM',starting_points_independent_of_excluded_observation=True,
        full_training_checked=True)
    analyze.save(subject,cache.name.removesuffix('.local.json'),result)
    return run.read(cache)


def validate(subject):
    folder=run.WORK/subject
    while not (folder/'synthetic_controlled.local.json').exists():time.sleep(2)
    while True:
        pid=run.read(folder/'process.local.json')['pid']
        if not psutil.pid_exists(pid):break
        time.sleep(2)
    p=run.read(folder/'plan.local.json');data={m:run.read(folder/('holdout_'+m+'.local.json')) for m in study.MODELS}
    failed=[]
    for model,d in data.items():
        for i,r in enumerate(d['rows']):
            if r.get('projection_error_ohm') is not None and abs(r['projection_error_ohm'])>.001+1e-5*abs(r['heldout_full_FEM_Z_ohm']):
                failed.append((model,i,r))
    refined=[]
    if failed:
        pool=ThreadPoolExecutor(max_workers=1);future=pool.submit(run.worker,subject)
        for model,i,row in failed:
            result=refine_row(subject,p,model,row)
            data[model]['rows'][i]={k:v for k,v in result.items() if k not in ('history','original_row')}
            refined.append(dict(model=model,size_mm=row['excluded_size_mm'],accepted=result['projection_accepted']))
        run.request(subject,stop=True);future.result();pool.shutdown()
    for model,d in data.items():
        path=folder/('holdout_'+model+'.local.json')
        if failed:
            backup=folder/('holdout_'+model+'_before_projection_refinement.local.json')
            if not backup.exists():shutil.copy2(path,backup)
        errors=[r['error_ohm'] for r in d['rows'] if r['error_ohm'] is not None]
        d['heldout_full_FEM_RMSE_ohm']=float(np.sqrt(np.mean(np.asarray(errors)**2))) if len(errors)==len(d['rows']) else None
        if 'uniquely_defined_by_equation_count' in d:
            d['enough_training_observations_for_parameter_count']=d.pop('uniquely_defined_by_equation_count')
        analyze.save(subject,'holdout_'+model,d)
    analyze.save(subject,'heldout_validation',dict(completed=True,refined=refined,
        all_refined_fits_accepted=all(r['accepted'] for r in refined),
        initializations_independent_of_excluded_measurements=True,
        scope='refine_rows_exceeding_heldout_projection_tolerance'))
    print(subject,'heldout validation complete',len(refined),'refined',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('series',choices=['BMSTU','Scorpion']);args=parser.parse_args()
    if args.series=='Scorpion':
        run.WORK=study.WORK=analyze.WORK=run.PIPE/'output/exploratory/scorpion_inverse_20261111'
        run.DRIVER=run.PIPE/'src/trkg4_scorpion_tissue_worker.m'
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(validate,run.ALIASES))
