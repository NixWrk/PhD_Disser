"""Use exact full-CEM predictions/Jacobians and verify the reported pulse curves."""
import argparse
import copy
import sys
import numpy as np
from common import ROOT,PIPE,WORK,read,write,sha
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111'))
import study
study.WORK=WORK


def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(np.generic,)):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def run(series,subject,partial=False):
    out=WORK/series/subject;original=read(out/'inverse.local.json');old=PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}'
    p=read(old/'plan.local.json');sizes=np.array(p['sizes_mm']);use=np.flatnonzero(sizes>=60);selected_sizes=sizes[use]
    measured=np.array(p['measured_Z_ohm'])[use];wave=np.array(p['median_pulse_ohm'])[use];i60=int(np.flatnonzero(selected_sizes==60)[0])
    historic=WORK/'initial_timebase_diagnostic/observed.local.json'
    assert sha(historic)==original['observed_sha256']
    prior_observed={r['id']:r for r in read(historic)['records']};current={r['id']:r for r in read(WORK/'observed.local.json')['records']}
    for source in p['record_sources']:
        rid=source['record_id']
        for key in ['Z0_ohm','rho_CT','rho_flat','CT_factor','flat_factor','waves']:assert prior_observed[rid][key]==current[rid][key]
    r60=current[p['record_sources'][p['sizes_mm'].index(60)]['record_id']]
    results=[];extra=[];missing=[];refinement_file=out/'candidate_refinement.local.json'
    refinement=read(refinement_file) if refinement_file.exists() else None
    for original_row in original['results']:
        refined=bool(refinement and refinement.get('accepted') and original_row['method']==refinement['result']['method'])
        if refined:original_row=refinement['result']
        r=copy.deepcopy(original_row);name=r['method'];rho=np.array(r['rho']);isfem='FEM' in name
        if isfem:
            file=out/('fullcheck_refinement' if refined else 'fullcheck')/(name+'_base.local.json')
            if not file.exists():missing.append(name);continue
            full=read(file);assert [v['size_mm'] for v in full['rows']]==selected_sizes.tolist()
            z=np.array([v['Z_ohm'] for v in full['rows']]);J=np.array([v['J_logrho_ohm'] for v in full['rows']])
            r['full_baseline_source']=dict(path=str(file),sha256=sha(file))
            if refined:r['refinement_source']=dict(path=str(refinement_file),sha256=sha(refinement_file))
            r['max_projection_Z_error_ohm']=float(np.max(abs(z-np.array(r['predicted_Z_ohm'])[use])))
            r['max_projection_J_error_ohm']=float(np.max(abs(J-np.array(r['J_logrho'])[use])))
        else:
            m=study.Selected(study.model(r['h_mm']),((selected_sizes-50)//10).astype(int));z,J=m.evaluate(rho)
        fitted=np.isin(selected_sizes,r['fitted_sizes_mm']);D=J/rho
        if name.startswith('full_FEM'):
            active=r['delta_parameter_indices'];matrix=np.eye(5)[:,active]
            if name.endswith('merged'):matrix[4,0]=1
            DP=D@matrix;delta=np.linalg.pinv(DP)@wave;all_delta=matrix@delta;Jfree=J@matrix;free_rho=rho[active]
        elif name=='full_flat':
            active=[0,1];DP=D;delta=np.linalg.pinv(D)@wave;all_delta=delta;Jfree=J;free_rho=rho
        else:
            conversion='CT' if name.endswith('_CT') else 'flat';soft_wave=wave[i60]*r60[conversion+'_factor']
            sd=D[:,0]+(D[:,4] if 'fat_merged' in name else 0)
            target=wave-sd[:,None]*soft_wave;lung=(D[fitted,1]@target[fitted])/(D[fitted,1]@D[fitted,1])
            all_delta=np.zeros((len(rho),wave.shape[1]));all_delta[0]=soft_wave;all_delta[1]=lung
            if 'fat_merged' in name:all_delta[4]=soft_wave
            active=list(range(len(rho)));delta=all_delta;DP=D[:,[1]];Jfree=J[:,[1]];free_rho=rho[[1]]
        residual=z[fitted]-measured[fitted];gradient=Jfree[fitted].T@residual
        lower=free_rho<=.100001;upper=free_rho>=99.999;pg=gradient.copy();pg[lower&(pg>0)]=0;pg[upper&(pg<0)]=0
        scale=np.maximum(np.linalg.norm(Jfree[fitted],axis=0)*np.linalg.norm(residual),1.)
        normalized=np.abs(pg)/scale;singular=np.linalg.svd(DP,compute_uv=False)
        unit=DP/np.maximum(np.linalg.norm(DP,axis=0),1e-30)
        rho_wave=rho[:,None]+all_delta;inside=bool(np.all(rho_wave>=.1-1e-10)&np.all(rho_wave<=100+1e-10))
        r.update(exact_baseline_Z_ohm=z.tolist(),exact_J_logrho=J.tolist(),RMSE_all_sizes_ohm=float(np.sqrt(np.mean((z-measured)**2))),
            RMSE_fitted_sizes_ohm=float(np.sqrt(np.mean(residual**2))),relative_signal_error=float(np.linalg.norm(z-measured)/np.linalg.norm(measured)),
            exact_delta_rho_all=all_delta.tolist(),linear_pulse_RMSE_mOhm=float(1000*np.sqrt(np.mean((D@all_delta-wave)**2))),
            delta_peak_to_peak_all=np.ptp(all_delta,axis=1).tolist(),pulse_curve_within_technical_bounds=inside,
            normalized_projected_baseline_gradient=normalized.tolist(),full_baseline_local_stationarity_passed=bool(np.max(normalized)<.003),
            free_parameter_count=DP.shape[1],sensitivity_numerical_rank=int(np.linalg.matrix_rank(DP)),
            sensitivity_condition_column_normalized=float(np.linalg.cond(unit)),singular_values_absolute=singular.tolist(),
            exact_pulse_checks=[],reported_sizes_mm=selected_sizes.tolist())
        for k in [0,1]:
            a,b=int(np.argmin(all_delta[k])),int(np.argmax(all_delta[k]));lo=rho+all_delta[:,a];hi=rho+all_delta[:,b]
            check=dict(parameter=k,low_phase_rr=p['phase_rr'][a],high_phase_rr=p['phase_rr'][b],low_index=a,high_index=b)
            if min(lo.min(),hi.min())<.1 or max(lo.max(),hi.max())>100:
                check.update(checked=False,reason='phase_parameters_outside_0.1_100_ohm_m');r['exact_pulse_checks'].append(check);continue
            if isfem:
                files=[];states=[]
                for tag,rr in [('lo',lo),('hi',hi)]:
                    previous=out/'fullcheck'/(name+f'_p{k}_{tag}.local.json');new=out/'fullcheck_exact_pulse'/(name+f'_p{k}_{tag}.local.json')
                    chosen=None
                    for candidate in [new,previous]:
                        if candidate.exists() and np.allclose(read(candidate)['rho_ohm_m'],rr,atol=1e-8,rtol=1e-5):chosen=candidate;break
                    if chosen:
                        files.append(dict(path=str(chosen),sha256=sha(chosen)));states.append(np.array([v['Z_ohm'] for v in read(chosen)['rows']]))
                    else:extra.append(dict(id=name+f'_p{k}_{tag}',rho_ohm_m=rr.tolist(),indices=(use+1).tolist()))
                if len(states)<2:
                    check.update(checked=False,reason='full_FEM_pending');r['exact_pulse_checks'].append(check);continue
                direct=states[1]-states[0];check['sources']=files
            else:direct=m.evaluate(hi)[0]-m.evaluate(lo)[0]
            linear=D@(all_delta[:,b]-all_delta[:,a]);check.update(checked=True,
                relative_linearization_error=float(np.linalg.norm(direct-linear)/max(np.linalg.norm(linear),1e-15)),
                measured_contrast_RMSE_mOhm=float(1000*np.sqrt(np.mean((direct-(wave[:,b]-wave[:,a]))**2))))
            r['exact_pulse_checks'].append(check)
        r['tissue_estimate_validated']=False;results.append(r)
    if missing and not partial:raise RuntimeError((series,subject,missing))
    write(out/'inverse_checked.local.json',clean(dict(series=series,subject=subject,results=results,missing_baselines=missing,
        pending_pulse_checks=len(extra),input_revision_does_not_change_fitted_records=True,
        input_used_sha256=original['observed_sha256'],current_observed_sha256=sha(WORK/'observed.local.json'),
        producer_sha256=sha(__file__),original_inverse_sha256=sha(out/'inverse.local.json'))))
    if extra:
        write(out/'exact_pulse_job.local.json',dict(root=str(ROOT),work=str(out/'fullcheck_exact_pulse'),series=series,
            source_plan=str(old/'plan.local.json'),source_plan_sha256=sha(old/'plan.local.json'),requests=extra))
    print(series,subject,'baselines',len(results),'missing',len(missing),'extra full pulse checks',len(extra),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--series',choices=['bmstu','scorpion']);p.add_argument('--subject',choices=['nik','georg']);p.add_argument('--partial',action='store_true');a=p.parse_args()
    for series in [a.series] if a.series else ['bmstu','scorpion']:
        for subject in [a.subject] if a.subject else ['nik','georg']:run(series,subject,a.partial)
