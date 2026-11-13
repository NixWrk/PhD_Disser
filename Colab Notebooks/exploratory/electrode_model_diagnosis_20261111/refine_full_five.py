"""Enrich an isolated copy of the FEM basis after a failed numerical check."""
import copy
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from common import ROOT,PIPE,WORK,read,write,sha
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/bmstu_inverse_20261111'))
import run as worker
import study


def main():
    old=PIPE/'output/exploratory/bmstu_inverse_20261111/georg';folder=WORK/'bmstu_five_refinement/georg';folder.mkdir(parents=True,exist_ok=True)
    source=WORK/'bmstu/georg';d=read(source/'inverse.local.json');r=copy.deepcopy(next(r for r in d['results'] if r['method']=='full_FEM_five'))
    original=read(old/'plan.local.json');p=dict(original,work=str(folder),warm_start_plan=str(old/'plan.local.json'),warm_start_plan_sha256=sha(old/'plan.local.json'),
        underlying_worker_sha256=sha(PIPE/'src/trkg4_bmstu_inverse_worker.m'),driver_sha256=sha(PIPE/'src/trkg4_warm_tissue_worker.m'))
    planfile=folder/'plan.local.json'
    if planfile.exists():assert read(planfile)==p
    else:write(planfile,p)
    worker.WORK=study.WORK=folder.parent;worker.DRIVER=PIPE/'src/trkg4_warm_tissue_worker.m'
    use=np.flatnonzero(np.array(p['sizes_mm'])>=60);y=np.array(p['measured_Z_ohm']);history=[]
    with ThreadPoolExecutor(max_workers=1) as pool,threadpool_limits(1):
        running=pool.submit(worker.worker,'georg')
        try:
            worker.request('georg',r['rho'],enrich=True)
            for iteration in range(5):
                op=study.Operator('georg');candidate=study.fit(op,'five',p['initial_rho_ohm_m'],y,indices=use,extra=np.log(r['rho']),multistart=False)
                exact=worker.request('georg',candidate['rho_ohm_m'],enrich=True);z,J=study.full_arrays(exact);rho=np.array(candidate['rho_ohm_m'])
                residual=z[use]-y[use];gradient=J[use].T@residual;pg=gradient.copy();pg[(rho<=.100001)&(pg>0)]=0;pg[(rho>=99.999)&(pg<0)]=0
                scaled=abs(pg)/np.maximum(np.linalg.norm(J[use],axis=0)*np.linalg.norm(residual),1.)
                ze=float(np.max(abs(z-np.array(candidate['prediction_ohm']))));accepted=bool(ze<.001+1e-5*np.max(abs(z)) and scaled.max()<.003)
                history.append(dict(rho=rho.tolist(),projection_error_ohm=ze,scaled_projected_gradient=scaled.tolist(),accepted=accepted,answer=exact['answer_file'],answer_sha256=sha(exact['answer_file'])))
                r.update(rho=rho.tolist(),predicted_Z_ohm=candidate['prediction_ohm'],J_logrho=candidate['J_all_logrho_ohm'],
                    bound_parameters=np.flatnonzero((rho<.100001)|(rho>99.999)).tolist(),baseline_RMSE_ohm=float(np.sqrt(np.mean(residual**2))))
                write(folder/'progress.local.json',dict(history=history));print('FIVE REFINEMENT',iteration,rho,'gradient',scaled.max(),'accepted',accepted,flush=True)
                if accepted:break
            # Same schema as other exact checks, but keep the new worker answer as provenance.
            destination=source/'fullcheck_refinement';destination.mkdir(exist_ok=True)
            result=dict(id='full_FEM_five_base',rho_ohm_m=rho.tolist(),rows=[exact['rows'][i] for i in use],
                refined_answer=exact['answer_file'],refined_answer_sha256=sha(exact['answer_file']))
            write(destination/'full_FEM_five_base.local.json',result)
            write(source/'candidate_refinement.local.json',dict(result=r,history=history,accepted=history[-1]['accepted'],producer_sha256=sha(__file__),original_inverse_sha256=sha(source/'inverse.local.json')))
        finally:worker.request('georg',stop=True)
        running.result()


if __name__=='__main__':main()
