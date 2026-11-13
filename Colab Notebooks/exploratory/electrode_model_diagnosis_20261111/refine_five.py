"""Finish the one five-parameter candidate that failed full-FEM stationarity."""
import sys
import copy
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
from common import ROOT,PIPE,WORK,read,write,sha
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/bmstu_inverse_20261111'))
import study


def run():
    old=PIPE/'output/exploratory/bmstu_inverse_20261111/georg';study.WORK=old.parent;op=study.Operator('georg');p=read(old/'plan.local.json')
    folder=WORK/'bmstu/georg';d=read(folder/'inverse.local.json');r=copy.deepcopy(next(r for r in d['results'] if r['method']=='full_FEM_five'))
    use=np.flatnonzero(np.array(p['sizes_mm'])>=60);y=np.array(p['measured_Z_ohm']);x=np.log(r['rho']);
    with threadpool_limits(1):
        result=least_squares(lambda x:op(np.exp(x))[0][use]-y[use],x,jac=lambda x:op(np.exp(x))[1][use],
            bounds=np.log([.1,100]),max_nfev=5000,x_scale='jac',ftol=1e-12,xtol=1e-12,gtol=1e-10)
    rho=np.exp(result.x);z,J=op(rho)
    r.update(rho=rho.tolist(),predicted_Z_ohm=z.tolist(),J_logrho=J.tolist(),
        bound_parameters=np.flatnonzero((rho<.100001)|(rho>99.999)).tolist(),baseline_RMSE_ohm=float(np.sqrt(np.mean((z[use]-y[use])**2))),
        refinement_reason='full-FEM projected gradient exceeded 0.003 in initial five-parameter candidate',
        refinement_optimizer=dict(success=bool(result.success),nfev=int(result.nfev),optimality=float(result.optimality)))
    write(folder/'candidate_refinement.local.json',dict(result=r,producer_sha256=sha(__file__),original_inverse_sha256=sha(folder/'inverse.local.json')))
    write(folder/'refinement_job.local.json',dict(root=str(ROOT),work=str(folder/'fullcheck_refinement'),series='bmstu',
        source_plan=str(old/'plan.local.json'),source_plan_sha256=sha(old/'plan.local.json'),
        requests=[dict(id=r['method']+'_base',rho_ohm_m=rho.tolist(),indices=(use+1).tolist())]))
    print(rho,'nfev',result.nfev,'optimality',result.optimality,flush=True)


if __name__=='__main__':run()
