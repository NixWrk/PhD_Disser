"""Export anonymous small tables and figures from completed electrical studies."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import HERE, PIPE, read, write, digest
from study import mapping
import study
from threadpoolctl import threadpool_limits

SERIES={'BMSTU':'bmstu_inverse_20261111','Scorpion':'scorpion_inverse_20261111'}
MATERIALS=['soft','lung','bone','heart','fat']
LABELS={'merged':'2 параметра: мягкие ткани + жир, лёгкие',
        'separate':'3 параметра: мягкие ткани, лёгкие, жир','five':'5 параметров'}
COLORS={'merged':'#2765a4','separate':'#c27022','five':'#6b458c'}


def table(name, rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def export():
    base_rows=[];pulse_rows=[];trace_rows=[];hold_rows=[];pair_rows=[];syn_rows=[];syn_pulse_rows=[];preliminary_syn_rows=[];pair_controls=[];synthetic_transfers=[]
    control_rows=[];uncertainty_rows=[];profile_rows=[];sensitivity_rows=[];checks=[];objects={};derivative_checks=[];gain_rows=[];hold_summary=[]
    for series,dirname in SERIES.items():
        for subject,alias in [('nik','U1'),('georg','U2')]:
            folder=PIPE/'output/exploratory'/dirname/subject
            assert (folder/'analysis_complete.local.json').exists(),str(folder)
            heldout_validation=read(folder/'heldout_validation.local.json')
            assert heldout_validation['completed'],str(folder)
            assert heldout_validation['all_refined_fits_accepted'],str(folder)
            p=read(folder/'plan.local.json');bases=read(folder/'baselines.local.json')
            assert p['canonical_kernel_sha256']==digest(PIPE/'src/trkg4_lateral_cem_response.m')
            assert p['pulse_input_sha256']==digest(p['pulse_input'])
            study.WORK=folder.parent
            op=study.Operator(subject)
            objects[(series,alias)]=(p,bases,folder)
            common=dict(series=series,participant=alias)
            files=[folder/'plan.local.json',folder/'baselines.local.json']
            for base in bases:
                b=base['best'];model=base['model'];matrix,active=mapping(model)
                row=dict(**common,model=model,records=len(p['sizes_mm']),
                    full_FEM_RMSE_ohm=b['full_RMSE_ohm'],projection_accepted=b['projection_accepted'],
                    max_projection_Z_error_ohm=b['max_projection_Z_error_ohm'],
                    max_projection_J_error_ohm=b['max_projection_J_error_ohm'],
                    bound_parameter_indices=';'.join(map(str,b['bound_parameters'])))
                for k,name in enumerate(MATERIALS):
                    row['rho_'+name+'_ohm_m']=b['rho_ohm_m'][k]
                    row[name+'_estimated']=bool(matrix[k].sum())
                base_rows.append(row)
                rho=np.asarray(b['rho_ohm_m']);zz,jj=op(rho);step_study=[];errors={}
                for epsilon in (3e-3,1e-3,3e-4,1e-4,1e-5):
                    fd=[]
                    for k in range(5):
                        change=np.zeros(5);change[k]=epsilon
                        fd.append((op(rho*np.exp(change))[0]-op(rho*np.exp(-change))[0])/(2*epsilon))
                    error=abs(jj-np.asarray(fd).T);errors[epsilon]=error
                    ratio=float(np.max(error/(1e-6+1e-4*abs(jj))))
                    step_study.append(dict(logrho_step=epsilon,max_error_ohm=float(error.max()),
                        max_tolerance_ratio=ratio,passed=ratio<=1))
                # The smallest step loses digits in the weak cardiac column.
                # Require agreement at two resolved steps; keep the entire sweep.
                epsilon=1e-3;error=errors[epsilon]
                derivative_tolerance=1e-6+1e-4*abs(jj)
                assert all(np.all(errors[h]<=derivative_tolerance) for h in (1e-3,3e-4)),(series,alias,model,'projected derivative')
                derivative_checks.append(dict(**common,model=model,logrho_step=epsilon,
                    max_finite_difference_error_ohm=float(error.max()),
                    max_error_scaled=float(np.max(error/(1e-7+abs(jj)))),
                    finite_difference_check_passed=True,
                    confirmation_logrho_step=3e-4,step_study=step_study,
                    finite_difference_tolerance='1e-6_ohm_plus_1e-4_absJ',
                    final_projection_Z_error_ohm=float(abs(zz-np.asarray(b['full_prediction_ohm'])).max())))
                for i,size in enumerate(p['sizes_mm']):
                    for k,name in enumerate(MATERIALS):
                        j=b['full_J_all_logrho_ohm'][i][k]
                        sensitivity_rows.append(dict(**common,model=model,size_mm=size,tissue=name,
                            rho_ohm_m=b['rho_ohm_m'][k],J_logrho_ohm=j,dZ_drho_per_m=j/b['rho_ohm_m'][k]))
                pulse=read(folder/('pulse_'+model+'.local.json'))
                j=np.asarray(pulse['J_parameters_logrho_ohm']);u=np.asarray(pulse['delta_logrho'])
                rank=int(np.linalg.matrix_rank(j));delta=pulse['delta_rho_parameters_ohm_m']
                inverse=np.linalg.pinv(j);rho=np.asarray(b['rho_ohm_m'])
                gain=np.diag(rho[active])@inverse@np.asarray(b['full_J_all_logrho_ohm'])@np.diag(1/rho)
                for a,k in enumerate(active):
                    for t,tissue in enumerate(MATERIALS):
                        gain_rows.append(dict(**common,model=model,estimated_parameter='soft_and_fat' if model=='merged' and k==0 else MATERIALS[k],
                            perturbed_tissue=tissue,delta_rho_gain=float(gain[a,t]),
                            noise_scenario_rho_sd_per_1mOhm=float(rho[k]*np.linalg.norm(inverse[a])*1e-3) if rank==len(active) else None,
                            noise_scenario_is_measured=False))
                pr=dict(**common,model=model,parameters=j.shape[1],rank=rank,nullspace_dimension=j.shape[1]-rank,
                    condition_nonzero_spectrum=pulse['condition_raw'],
                    condition_column_normalized=pulse['condition_column_normalized'],
                    max_abs_delta_logrho=pulse['max_abs_delta_logrho'],
                    pulse_RMSE_mOhm=pulse['pulse_RMSE_mOhm'],
                    measured_pulse_RMS_mOhm=float(1000*np.sqrt(np.mean(np.asarray(p['median_pulse_ohm'])**2))),
                    relative_pulse_residual=float(pulse['pulse_RMSE_mOhm']/(1000*np.sqrt(np.mean(np.asarray(p['median_pulse_ohm'])**2)))),
                    lung_logrho_peak_to_peak=float(np.ptp(u[1])),
                    lung_delta_rho_min_ohm_m=min(delta[1]) if delta else None,
                    lung_delta_rho_max_ohm_m=max(delta[1]) if delta else None,
                    bootstrap_replicates=pulse['bootstrap_replicates'],
                    baseline_on_search_bound=bool(b['bound_parameters']),
                    rank_deficient=rank<j.shape[1],
                    finite_joint_delta_rho_reported=delta is not None,
                    tissue_estimate_uniquely_identified=False,
                    physiological_validation=False)
                verified=[r for r in pulse['direct_checks'] if r['checked']]
                pr['direct_check_count']=len(verified)
                pr['max_relative_linearization_error']=max([r['relative_linearization_error'] for r in verified],default=None)
                pulse_rows.append(pr)
                for r in pulse['direct_checks']:
                    control_rows.append(dict(**common,model=model,**{k:v for k,v in r.items() if not isinstance(v,list)}))
                for a,k in enumerate(active):
                    for t,phase in enumerate(p['phase_rr']):
                        trace_rows.append(dict(**common,model=model,parameter='soft_and_fat' if model=='merged' and k==0 else MATERIALS[k],
                            phase_rr=phase,rho0_ohm_m=b['rho_ohm_m'][k],delta_logrho=u[a,t],
                            delta_rho_ohm_m=delta[a][t] if delta else None,
                            bootstrap_logrho_q025=pulse['bootstrap_logrho_quantiles'][0][a][t],
                            bootstrap_logrho_q975=pulse['bootstrap_logrho_quantiles'][2][a][t],
                            uniquely_identified=False))
                hold=read(folder/('holdout_'+model+'.local.json'))
                assert hold.get('input_isolation_verified',False),'Excluded observations affected initialization'
                hold_summary.append(dict(**common,model=model,excluded_records=len(hold['rows']),
                    training_records_per_fit=len(p['sizes_mm'])-1,parameters=len(active),
                    full_FEM_heldout_RMSE_ohm=hold['heldout_full_FEM_RMSE_ohm'],
                    fewer_training_records_than_parameters=len(p['sizes_mm'])-1<len(active),
                    numerically_refined_fits=sum(r['model']==model for r in heldout_validation['refined']),
                    independent_initializations=True,independent_subject_validation=False))
                for r in hold['rows']:
                    alternatives=r.get('projected_alternatives',[])
                    hold_rows.append(dict(**common,model=model,**{k:v for k,v in r.items() if not isinstance(v,list) and k!='full_answer'},
                        alternative_prediction_min_projected_ohm=min([a['heldout_projected_Z_ohm'] for a in alternatives],default=None),
                        alternative_prediction_max_projected_ohm=max([a['heldout_projected_Z_ohm'] for a in alternatives],default=None)))
                prof=read(folder/('profile_'+model+'.local.json'))
                for r in prof['rows']:
                    row=dict(**common,model=model,**{k:v for k,v in r.items() if not isinstance(v,list)})
                    row.update({'rho_'+name+'_ohm_m':r['rho_ohm_m'][k] for k,name in enumerate(MATERIALS)})
                    profile_rows.append(row)
                files.extend([folder/('pulse_'+model+'.local.json'),folder/('holdout_'+model+'.local.json')])
            pairs=read(folder/'pairs.local.json')
            for r in pairs['rows']:
                small=p['sizes_mm'].index(r['small_mm']);large=p['sizes_mm'].index(r['large_mm'])
                other=[i for i in range(len(p['sizes_mm'])) if i not in (small,large)]
                joint=np.asarray(p['initial_rho_ohm_m']);joint[[0,4]]=r['joint_rho_eff_ohm_m'];joint[1]=r['joint_rho_lung_ohm_m']
                _,j5joint=op(joint);jp=(j5joint@mapping('merged')[0])[[small,large]]
                transfer=np.diag(joint[[0,1]])@np.linalg.pinv(jp)@j5joint[[small,large]]@np.diag(1/joint)
                rho=np.asarray(p['initial_rho_ohm_m']);rho[[0,4]]=r['sequential_rho_eff_ohm_m'];rho[1]=r['sequential_rho_lung_ohm_m']
                _,j5=op(rho);jj=j5@mapping('merged')[0];wave=np.asarray(p['median_pulse_ohm'])
                u=np.empty((2,wave.shape[1]));u[0]=wave[small]/jj[small,0]
                u[1]=(wave[large]-jj[large,0]*u[0])/jj[large,1]
                pair_rows.append(dict(**common,**r,
                    lung_gain_from_heart_drho=float(transfer[1,3]),
                    lung_gain_from_fat_drho=float(transfer[1,4]),
                    lung_gain_from_bone_drho=float(transfer[1,2]),
                    sequential_lung_logrho_gain_at_joint_baseline=float(1-jp[1,0]*jp[0,1]/(jp[1,1]*jp[0,0])),
                    small_heart_fraction_equal_relative_perturbations=float(abs(j5joint[small,3])/sum(abs(j5joint[small]))),
                    large_heart_fraction_equal_relative_perturbations=float(abs(j5joint[large,3])/sum(abs(j5joint[large]))),
                    nuisance_gain_source='final_Galerkin_projection',
                    sequential_pulse_in_original_comparison_uses_joint_baseline=True,
                    pulse_sequential_own_baseline_other_RMSE_mOhm=float(1000*np.sqrt(np.mean((jj[other]@u-wave[other])**2))),
                    pulse_sequential_own_baseline_lung_logrho_range=float(np.ptp(u[1]))))
            check=pairs['selected_for_full_check'];answer=read(check['source']);_,j5=study.full_arrays(answer)
            rho=np.asarray(check['rho_ohm_m']);ids=[p['sizes_mm'].index(check[k]) for k in ['small_mm','large_mm']]
            jp=(j5@mapping('merged')[0])[ids];transfer=np.diag(rho[[0,1]])@np.linalg.pinv(jp)@j5[ids]@np.diag(1/rho)
            pair_controls.append(dict(**common,small_mm=check['small_mm'],large_mm=check['large_mm'],
                full_FEM_baseline_other_RMSE_ohm=check['baseline_other_RMSE_ohm'],
                full_FEM_pulse_linear_other_RMSE_mOhm=check['pulse_linear_other_RMSE_mOhm'],
                full_FEM_lung_gain_from_heart_drho=float(transfer[1,3]),
                full_FEM_lung_gain_from_fat_drho=float(transfer[1,4]),
                full_FEM_sequential_lung_logrho_gain=float(1-jp[1,0]*jp[0,1]/(jp[1,1]*jp[0,0])),
                final_pair_selected=False))
            synth=read(folder/'synthetic.local.json')
            for r in synth['recovery']:
                row=dict(**common,**{k:v for k,v in r.items() if not isinstance(v,list)})
                for k,tissue in enumerate(MATERIALS):
                    row['true_'+tissue+'_ohm_m']=r['true_rho_ohm_m'][k]
                    row['fitted_'+tissue+'_ohm_m']=r['fitted_rho_ohm_m'][k]
                control=next((c for c in synth['full_FEM_controls'] if c['scenario']==r['scenario'] and c['model']==r['model']),None)
                row['full_FEM_RMSE_ohm']=control['full_FEM_RMSE_ohm'] if control else None
                preliminary_syn_rows.append(row)
            controlled=read(folder/'synthetic_controlled.local.json')
            for item in controlled['recovery']:
                b=item['best']
                assert b['projection_accepted'],(series,alias,item['scenario'],item['model'])
                matrix,active=mapping(item['model']);j=np.asarray(b['full_J_all_logrho_ohm'])@matrix
                inv=np.linalg.pinv(j);rank=int(np.linalg.matrix_rank(j));rho=np.asarray(b['rho_ohm_m'])
                row=dict(**common,scenario=item['scenario'],model=item['model'],
                    full_FEM_RMSE_ohm=b['full_RMSE_ohm'],lung_error_pct=b['lung_error_pct'],
                    projection_accepted=b['projection_accepted'],
                    max_projection_Z_error_ohm=b['max_projection_Z_error_ohm'],
                    numerical_status=item['numerical_status'],rank=rank,parameters=len(active),
                    condition_nonzero_spectrum=float(np.linalg.cond(j)),
                    noise_scenario_lung_rho_sd_per_1mOhm=float(rho[1]*np.linalg.norm(inv[1])*1e-3) if rank==len(active) else None,
                    noise_scenario_is_measured=False,
                    baseline_continuation_used=item.get('baseline_continuation_used',False))
                for k,tissue in enumerate(MATERIALS):
                    row['true_'+tissue+'_ohm_m']=b['true_rho_ohm_m'][k]
                    row['fitted_'+tissue+'_ohm_m']=b['rho_ohm_m'][k]
                syn_rows.append(row)
                if item['scenario']=='base':
                    truth=next(s for s in synth['scenarios'] if s['name']=='base')
                    t=np.diag(rho[active])@inv@np.asarray(truth['J_logrho_ohm'])@np.diag(1/np.asarray(truth['truth_rho_ohm_m']))
                    for a,k in enumerate(active):
                        for c,tissue in enumerate(MATERIALS):
                            synthetic_transfers.append(dict(**common,model=item['model'],
                                estimated_parameter='soft_and_fat' if item['model']=='merged' and k==0 else MATERIALS[k],
                                true_perturbed_tissue=tissue,delta_rho_gain=float(t[a,c]),
                                source='full_J_at_true_state_and_full_J_at_estimated_baseline'))
            for r in controlled['pulse_recovery']:
                row=dict(**common,**{k:v for k,v in r.items() if not isinstance(v,list)})
                for k,tissue in enumerate(MATERIALS):
                    row['true_'+tissue+'_contrast_ohm_m']=r['true_contrast_ohm_m'][k]
                    row['recovered_'+tissue+'_contrast_ohm_m']=r['recovered_contrast_ohm_m'][k] if r['recovered_contrast_ohm_m'] else None
                syn_pulse_rows.append(row)
            if (folder/'baseline_uncertainty.local.json').exists():
                for r in read(folder/'baseline_uncertainty.local.json')['scenarios']:
                    r['joint_finite_transform_reported']=r['max_abs_delta_logrho']<50
                    if not r['joint_finite_transform_reported']:
                        r['lung_delta_rho_min_ohm_m']=r['lung_delta_rho_max_ohm_m']=None
                    row=dict(**common,**{k:v for k,v in r.items() if not isinstance(v,list) and k!='source'})
                    row.update({'rho_'+name+'_ohm_m':r['rho_ohm_m'][k] for k,name in enumerate(MATERIALS)})
                    uncertainty_rows.append(row)
            for path in sorted(folder.glob('answer_*.local.json')):
                a=read(path)
                if 'rows' not in a:continue
                rows=a['rows'] if isinstance(a['rows'],list) else [a['rows']]
                for r in rows:
                    checks.append(dict(**common,answer=path.name,size_mm=r['size_mm'],**r['qc']))
            files.extend([folder/'pairs.local.json',folder/'synthetic.local.json',folder/'synthetic_controlled.local.json',folder/'heldout_validation.local.json'])
            write(HERE/(series.lower()+'_'+alias.lower()+'_sources.json'),dict(
                files=[dict(file=f.name,sha256=digest(f)) for f in files],
                physiological_validation=False,global_mesh_convergence_proven=False))
    for name,rows in [('baseline_estimates.csv',base_rows),('pulse_summary.csv',pulse_rows),
        ('pulse_traces.csv',trace_rows),('direct_pulse_checks.csv',control_rows),
        ('heldout_records.csv',hold_rows),('heldout_summary.csv',hold_summary),('pair_comparisons.csv',pair_rows),
        ('selected_pair_full_checks.csv',pair_controls),
        ('synthetic_recovery.csv',syn_rows),('baseline_uncertainty.csv',uncertainty_rows),
        ('synthetic_pulse_recovery.csv',syn_pulse_rows),('preliminary_synthetic_diagnostics.csv',preliminary_syn_rows),
        ('synthetic_sensitivity_transfer.csv',synthetic_transfers),
        ('baseline_profiles.csv',profile_rows),('fitted_baseline_sensitivity.csv',sensitivity_rows),
        ('tissue_cross_talk.csv',gain_rows),('numerical_checks.csv',checks)]:table(name,rows)
    verification=dict(full_forward_cases=len(checks),baseline_fits=len(base_rows),
        accepted_baseline_fits=sum(r['projection_accepted'] for r in base_rows),
        controlled_synthetic_fits=len(syn_rows),
        accepted_controlled_synthetic_fits=sum(r['projection_accepted'] for r in syn_rows),
        compared_pairs=len(pair_rows),
        heldout_initializations_independent=True,
        max_system_relative_residual=max(r['system_relative_residual'] for r in checks),
        max_reciprocity_ohm=max(r['reciprocity_ohm'] for r in checks),
        projected_operator_derivative_checks=derivative_checks,
        physiological_validation=False,global_mesh_convergence_proven=False,
        frozen_canonical_kernel_and_pulse_inputs_verified=True,
        code_hashes={f.name:digest(f) for f in HERE.glob('*.py')})
    write(HERE/'verification.json',verification)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,((series,alias),(p,bases,folder)) in zip(axs.flat,objects.items()):
        ax.plot(p['sizes_mm'],p['measured_Z_ohm'],'o',color='black',mfc='none',ms=7,mew=1.4,zorder=5,label='Измерения')
        for b in bases:
            ax.plot(p['sizes_mm'],b['best']['full_prediction_ohm'],marker='o',ms=3,lw=2,
                linestyle={'merged':'--','separate':'-','five':':'}[b['model']],
                color=COLORS[b['model']],label=LABELS[b['model']])
        ax.set(title=('МГТУ' if series=='BMSTU' else series)+' · '+alias.replace('U','У'),xlabel='Размер сборки, мм',ylabel='Базовый импеданс, Ом');ax.grid(alpha=.2)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=2)
    fig.savefig(HERE/'baseline_fit.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    fig.suptitle('Квадраты — совместный подбор; кресты — ρ лёгких = 12 Ом·м',fontsize=10)
    for ax,alias in zip(axs,['U1','U2']):
        p,bases,folder=objects[('BMSTU',alias)]
        for r in read(folder/'baseline_uncertainty.local.json')['scenarios']:
            fitted=r['baseline_source']=='fitted_baseline_full_FEM'
            ax.semilogx(r['rho_ohm_m'][1],r['baseline_RMSE_ohm'],
                marker='s' if fitted else 'x',ls='none',ms=8,mew=1.5,
                color=COLORS[r['model']],label=LABELS[r['model']] if fitted else None)
        ax.set(title='МГТУ · '+alias.replace('U','У'),xlabel='ρ лёгких, Ом·м',ylabel='RMSE базовых импедансов, Ом');ax.grid(alpha=.2)
        ax.set_xticks([.1,1.,12.,100.],labels=['0,1','1','12','100']);ax.set_xlim(.08,130.)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=1)
    fig.savefig(HERE/'baseline_scenarios.png',dpi=170);plt.close(fig)
    print(json.dumps(verification,ensure_ascii=False,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):export()
