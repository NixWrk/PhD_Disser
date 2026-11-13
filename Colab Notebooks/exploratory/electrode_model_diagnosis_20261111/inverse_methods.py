"""Requested simultaneous and 60-mm sequential tissue estimates, with failures retained."""
import sys
import importlib.util
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares,minimize_scalar
from threadpoolctl import threadpool_limits
from common import ROOT,PIPE,WORK,read,write,sha

sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/bmstu_inverse_20261111'))
import study as fem
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111'))
spec=importlib.util.spec_from_file_location('flat_study',ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111/study.py')
flat=importlib.util.module_from_spec(spec);spec.loader.exec_module(flat);flat.WORK=WORK


def scalarfit(evaluate,y,indices):
    nodes=np.linspace(np.log(.1),np.log(100),61)
    def cost(x):
        z,j=evaluate(np.exp(x));return float(np.sum((z[indices]-y[indices])**2))
    values=[cost(x) for x in nodes];candidates=[(values[0],nodes[0]),(values[-1],nodes[-1])]
    for i in range(1,len(nodes)-1):
        if values[i]<=values[i-1] and values[i]<=values[i+1]:
            o=minimize_scalar(cost,bounds=nodes[i-1:i+2:2],method='bounded',options={'xatol':1e-10});candidates.append((o.fun,o.x))
    _,x=min(candidates);return float(np.exp(x))


def run(series,subject):
    old=PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}';p=read(old/'plan.local.json')
    out=WORK/series/subject;out.mkdir(parents=True,exist_ok=True)
    fem.WORK=old.parent;op=fem.Operator(subject)
    sizes=np.array(p['sizes_mm']);use=np.flatnonzero(sizes>=60);large=np.flatnonzero(sizes>60);i60=int(np.flatnonzero(sizes==60)[0])
    y=np.array(p['measured_Z_ohm']);waves=np.array(p['median_pulse_ohm']);rho_fixed=np.array(p['initial_rho_ohm_m'])
    observed=read(WORK/'observed.local.json')['records']
    if series=='bmstu':r60=next(r for r in observed if r['series']==series and r['subject']==subject and r['size_mm']==60)
    else:
        rid=p['record_sources'][i60]['record_id'];r60=next(r for r in observed if r['id']==rid)
    geo=read(PIPE/f'output/exploratory/flat_ct_comparison_20261111/{series}_{subject}.local.json')['geometrical_proxy']
    h=geo['median_mm'];m=flat.Selected(flat.model(h),((sizes-50)//10).astype(int));results=[];requests=[]
    for model in ['separate','merged','five']:
        b=fem.fit(op,model,rho_fixed,y,indices=use);rho=np.array(b['rho_ohm_m']);J=np.array(b['J_all_logrho_ohm'])
        matrix,active=fem.mapping(model);D=(J/rho)@matrix;delta=np.linalg.pinv(D[use])@waves[use]
        name='full_FEM_'+model
        result=dict(method=name,rho=rho.tolist(),baseline_RMSE_ohm=float(np.sqrt(b['cost']/len(use))),
            bound_parameters=[k for k in active if min(abs(rho[k]-.1),abs(rho[k]-100))<1e-3],
            delta_rho=delta.tolist(),delta_parameter_indices=active,direct_checks=[],fitted_sizes_mm=sizes[use].tolist(),
            predicted_Z_ohm=b['prediction_ohm'],J_logrho=J.tolist(),
            linear_pulse_RMSE_mOhm=float(1000*np.sqrt(np.mean((D[use]@delta-waves[use])**2))),
            multistart=b['multistart'],structurally_underdetermined=len(use)<len(active))
        requests.append(dict(id=name+'_base',rho_ohm_m=rho.tolist(),indices=(use+1).tolist()))
        for k in [0,1]:
            a,c=int(np.argmin(delta[k])),int(np.argmax(delta[k]));lo=rho+matrix@delta[:,a];hi=rho+matrix@delta[:,c]
            check=dict(parameter=k,low_index=a,high_index=c,linear_contrast_ohm=(D@(delta[:,c]-delta[:,a])).tolist())
            if min(lo.min(),hi.min())<.1 or max(lo.max(),hi.max())>100:check.update(checked=False,reason='outside_0.1_100')
            else:
                check.update(checked=False,reason='full_FEM_pending',request_low=name+f'_p{k}_lo',request_high=name+f'_p{k}_hi')
                for tag,rr in [('lo',lo),('hi',hi)]:requests.append(dict(id=name+f'_p{k}_{tag}',rho_ohm_m=rr.tolist(),indices=(use+1).tolist()))
            result['direct_checks'].append(check)
        results.append(result)
    f=flat.fit(flat.Selected(m,use),y[use]);q=np.array(f['rho']);z,J=m.evaluate(q);D=J/q
    delta=np.linalg.pinv(D[use])@waves[use]
    direct=[]
    for k in [0,1]:
        a,b=np.argmin(delta[k]),np.argmax(delta[k]);qa=q+delta[:,a];qb=q+delta[:,b]
        if min(qa.min(),qb.min())<.1 or max(qa.max(),qb.max())>100:direct.append(dict(parameter=k,checked=False,reason='outside_0.1_100'))
        else:
            full=m.evaluate(qb)[0]-m.evaluate(qa)[0];linear=D@(delta[:,b]-delta[:,a]);direct.append(dict(parameter=k,checked=True,
                relative_linearization_error=float(np.linalg.norm(full-linear)/max(np.linalg.norm(linear),1e-15))))
    results.append(dict(method='full_flat',rho=q.tolist(),delta_rho=delta.tolist(),baseline_RMSE_ohm=f['rmse'],
        bound_parameters=np.flatnonzero(f['boundary']).tolist(),h_mm=h,delta_parameter_indices=[0,1],direct_checks=direct,
        fitted_sizes_mm=sizes[use].tolist(),upper_parameter_is_effective=True))
    for conversion in ['CT','flat']:
        soft=r60['rho_'+conversion];soft_wave=waves[i60]*r60[conversion+'_factor']
        for method in ['flat','FEM_fat_fixed','FEM_fat_merged']:
            fixed=rho_fixed.copy();fixed[0]=soft
            if method=='FEM_fat_merged':fixed[4]=soft
            def evaluate(lung):
                if method=='flat':return m.evaluate([soft,lung])
                rho=fixed.copy();rho[1]=lung;return op(rho)
            lung=scalarfit(evaluate,y,large);z,J=evaluate(lung)
            rho=np.array([soft,lung]) if method=='flat' else fixed.copy()
            rho[1]=lung;D=J/rho
            softD=D[:,0]+(D[:,4] if method=='FEM_fat_merged' else 0)
            target=waves-softD[:,None]*soft_wave
            lungwave=(D[large,1]@target[large])/(D[large,1]@D[large,1])
            delta=np.zeros((len(rho),waves.shape[1]));delta[0]=soft_wave;delta[1]=lungwave
            if method=='FEM_fat_merged':delta[4]=soft_wave
            name=f'sequential_{method}_rho60_{conversion}'
            result=dict(method=name,rho=rho.tolist(),delta_rho=delta.tolist(),delta_parameter_indices=list(range(len(rho))),
                baseline_RMSE_ohm=float(np.sqrt(np.mean((z[large]-y[large])**2))),
                withheld_60_error_ohm=float(z[i60]-y[i60]),bound_parameters=[1] if min(abs(lung-.1),abs(lung-100))<1e-3 else [],
                fitted_sizes_mm=sizes[large].tolist(),rho60_source_id=r60['id'],h_mm=h if method=='flat' else None,
                nuisance_rule='fat follows soft' if method=='FEM_fat_merged' else 'fat/bone/heart fixed to predeclared values',
                predicted_Z_ohm=z.tolist(),J_logrho=J.tolist(),linear_pulse_RMSE_mOhm=float(1000*np.sqrt(np.mean((D@delta-waves)**2))),
                direct_checks=[])
            if method!='flat':requests.append(dict(id=name+'_base',rho_ohm_m=rho.tolist(),indices=(use+1).tolist()))
            for k in [0,1]:
                a,b=int(np.argmin(delta[k])),int(np.argmax(delta[k]));lo=rho+delta[:,a];hi=rho+delta[:,b]
                check=dict(parameter=k,low_index=a,high_index=b,linear_contrast_ohm=(D@(delta[:,b]-delta[:,a])).tolist())
                if min(lo.min(),hi.min())<.1 or max(lo.max(),hi.max())>100:check.update(checked=False,reason='outside_0.1_100')
                elif method=='flat':
                    actual=m.evaluate(hi)[0]-m.evaluate(lo)[0];lin=np.array(check['linear_contrast_ohm']);check.update(checked=True,
                        relative_linearization_error=float(np.linalg.norm(actual-lin)/max(np.linalg.norm(lin),1e-15)))
                else:
                    check.update(checked=False,reason='full_FEM_pending',request_low=name+f'_p{k}_lo',request_high=name+f'_p{k}_hi')
                    for tag,rr in [('lo',lo),('hi',hi)]:requests.append(dict(id=name+f'_p{k}_{tag}',rho_ohm_m=rr.tolist(),indices=(use+1).tolist()))
                result['direct_checks'].append(check)
            results.append(result)
    write(out/'inverse.local.json',dict(series=series,subject=subject,sizes_mm=p['sizes_mm'],phase_rr=p['phase_rr'],
        results=results,technical_bounds=[.1,100],producer_sha256=sha(__file__),
        plan_sha256=sha(old/'plan.local.json'),observed_sha256=sha(WORK/'observed.local.json')))
    write(out/'fullcheck_job.local.json',dict(root=str(ROOT),work=str(out/'fullcheck'),series=series,
        source_plan=str(old/'plan.local.json'),source_plan_sha256=sha(old/'plan.local.json'),requests=requests))
    print(series,subject,'results',len(results),'full checks',len(requests),flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        for series in ['bmstu','scorpion']:
            for subject in ['nik','georg']:run(series,subject)
