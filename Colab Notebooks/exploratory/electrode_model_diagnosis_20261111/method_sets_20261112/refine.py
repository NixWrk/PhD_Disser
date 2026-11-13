"""One exact-Jacobian Newton correction after full-operator disagreement."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from compute import LOCAL,PIPE,ROOT,read,write,sha,clean,fem,launch


def main():
    series,subject='bmstu','nik';folder=LOCAL/series/subject
    old=read(folder/'candidates.local.json');pfile=PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}/plan.local.json'
    p=read(pfile);sizes=np.asarray(p['sizes_mm']);use=np.flatnonzero(sizes>=60);y=np.asarray(p['measured_Z_ohm'])[use]
    fem.WORK=pfile.parent.parent;op=fem.Operator(subject);requests=[]
    for r in old['results']:
        if 'FEM' not in r['method']:continue
        exactfile=folder/'full'/(r['method']+'.local.json');e=read(exactfile)
        z=np.array([x['Z_ohm'] for x in e['rows']]);J=np.array([x['J_logrho_ohm'] for x in e['rows']])
        fit=np.isin(use,r['fit_indices']);rho=np.array(r['rho']);merged=r['method']=='full_FEM_merged'
        Jfree=J@fem.mapping('merged')[0] if merged else J[:,[1]]
        step=np.linalg.lstsq(Jfree[fit],y[fit]-z[fit],rcond=None)[0]
        assert np.max(abs(step))<.02
        if merged:rho[[0,4]]*=np.exp(step[0]);rho[1]*=np.exp(step[1])
        else:rho[1]*=np.exp(step[0])
        znew,Jnew=op(rho)
        r.update(rho=rho,z=znew,J=Jnew,full_check_folder='full_refined',full_newton_step=dict(
            delta_log_parameters=step,source_path=str(exactfile),source_sha256=sha(exactfile),
            previous_rho=e['rho_ohm_m'],previous_pair_RMSE_ohm=float(np.sqrt(np.mean((z[fit]-y[fit])**2)))))
        requests.append(dict(id=r['method'],rho_ohm_m=rho.tolist(),indices=(use+1).tolist()))
        print(r['method'],'full Newton step',step,'rho',rho,flush=True)
    old['full_refinement_producer_sha256']=sha(__file__)
    write(folder/'candidates_refined.local.json',clean(old))
    job=folder/'refine_job.local.json'
    write(job,dict(root=str(ROOT),work=str(folder/'full_refined'),series=series,source_plan=str(pfile),source_plan_sha256=sha(pfile),requests=requests))
    launch('trkg4_requested_tissue_checks',job)


if __name__=='__main__':main()
