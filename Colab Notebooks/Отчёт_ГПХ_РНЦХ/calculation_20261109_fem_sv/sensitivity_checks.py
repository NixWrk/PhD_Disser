"""Limited closure/record-set diagnostics using the same FEM Jacobians."""
import numpy as np
import pandas as pd
from prepare_fem import HERE,OUT,read,write
def main():
    sig=read(OUT/'signals.json');config=read(OUT/'jobs.json');x=np.array(sig['phase_rr']);out=[]
    for job in config['jobs']:
        path=OUT/'fem'/(job['id']+'.json')
        if not path.exists():continue
        data=read(path);base=data['fit']['baseline'];records=sig['subjects'][job['subject']]['records']
        jb=np.array([b['J_b_logrho'] for b in base]);y=np.array([r['signal']['lateral']['delta_Z_from_QRS_ohm'] for r in records])
        variants=data['volume_variants'];v0=job['sphere']['volume_ml']
        primary=0;kv=(variants[1]['rows'][primary]['Z_t_ohm']-variants[0]['rows'][primary]['Z_t_ohm'])/(.1*v0)
        jt=np.array(base[primary]['J_t_logrho']);zt=np.array(records[primary]['signal']['ttrkg']['delta_Z_from_QRS_ohm'])
        definitions=[('fat_fixed',jb[:,:2],jt[:2]),('fat_same_fractional_change_as_soft',np.column_stack([jb[:,0]+jb[:,3],jb[:,1]]),np.array([jt[0]+jt[3],jt[1]])),
           ('fat_independent_third_unknown',jb[:,[0,1,3]],jt[[0,1,3]])]
        for name,J,T in definitions:
            for omit in [-1]+list(range(len(records))):
                mask=np.array([i!=omit for i in range(len(records))]);A=J[mask];b=y[mask];sing=np.linalg.svd(A,compute_uv=False)
                delta=np.linalg.lstsq(A,b,rcond=None)[0];vol=v0+(zt-T@delta)/kv
                dh=float(np.interp(.1,x,vol)-np.interp(.4,x,vol));rank=np.linalg.matrix_rank(A)
                out.append(dict(job_id=job['id'],subject=job['subject'],closure=name,omitted_record=None if omit<0 else records[omit]['record_id'],
                    n_unknowns=A.shape[1],rank=int(rank),unique_linear_solution=bool(rank==A.shape[1]),
                    condition_number=float(sing[0]/sing[-1]),minimum_norm_when_underdetermined=rank<A.shape[1],
                    maximum_absolute_dlogrho=float(np.max(abs(delta))),lateral_rmse_ohm=float(np.sqrt(np.mean((A@delta-b)**2))),
                    A0_primary_ml=dh/2,Vmin_ml=float(vol.min()),Vmax_ml=float(vol.max()),status='diagnostic_not_main_estimate'))
    pd.DataFrame(out).to_csv(HERE/'closure_and_record_sensitivity.csv',index=False,encoding='utf-8-sig')
    stress=[]
    for k in [0,.25,.5,.75,.9,.95,.98,.99,.999,1,1.01]:
        stress.append(dict(k=k,multiplier=1/(1-k) if 0<=k<1 else None,derivative_of_multiplier=1/(1-k)**2 if 0<=k<1 else None,
            status='admissible_time_hypothesis_only' if 0<=k<1 else 'rejected_k_outside_domain',measured=False))
    pd.DataFrame(stress).to_csv(HERE/'k_near_one_sensitivity.csv',index=False,encoding='utf-8-sig')
    print('Closure diagnostics',len(out))
if __name__=='__main__':main()
