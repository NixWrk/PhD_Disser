"""Invert the physical local model, then compare with independently tabulated CT.

CT targets enter only compare_ct(), after all electrical trajectories are frozen.
"""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare import HERE, OUT, ROOT, read, dump

WINDOWS={'main':(.10,.40),'early':(.08,.38),'late':(.12,.42),
         'short':(.10,.35),'long':(.10,.45)}
PR_SECONDS=[.12,.16,.20]
NAMES={'nik':'Ник','georg':'Георгий'}

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def radius(volume_ml):
    v=np.asarray(volume_ml)
    return np.where(v>0,np.cbrt(3000*v/(4*np.pi)),np.nan)

def listify(x):return [x] if isinstance(x,dict) else x

def interpolate(p,x,y):return float(np.interp(p,x,y))

def correction(rr,ts,pr):
    if rr<=pr or ts<0:return dict(k=np.nan,multiplier=np.nan,valid=False)
    k=ts/(rr-pr)
    return dict(k=k,multiplier=1/(1-k) if k<1 else np.nan,valid=bool(0<=k<1))

def main():
    prep=read(OUT/'prepared.json');jobs=read(OUT/'forward_jobs.json')['jobs']
    x=np.array(prep['phase_rr']);tissues={t['id']:t for t in prep['tissue_scenarios']}
    forward=[];waves=[];results=[];cycles=[];timings=[];operators=[];equations=[];checks=[];heldout=[]
    trajectories={}
    for job in jobs:
        ff=OUT/'fem'/(job['id']+'.json');f=read(ff)
        assert f['job']==job
        for r in listify(f['answers']):
            forward.append(dict(job_id=job['id'],subject=job['subject'],variant=r['variant'],
                volume_ml=r['volume_ml'],Z_t_ohm=r['Z_t_ohm'],Z_b_ohm=r['Z_b_ohm'],
                solve_seconds=r['seconds'],**r['system_checks']))
        rows=sorted(listify(f['answers']),key=lambda r:r['volume_ml'])
        v=np.array([r['volume_ml'] for r in rows]);z=np.array([r['Z_t_ohm'] for r in rows])
        slopes=np.diff(z)/np.diff(v);kv=(z[2]-z[0])/(v[2]-v[0]);v0=v[1]
        mono=bool(np.all(slopes>0) or np.all(slopes<0))
        assert np.isfinite(kv) and kv!=0
        tissue=tissues[job['tissue_scenario']];jb=np.array(tissue['jacobian_logrho'])
        jt=np.array(rows[1]['J_t_logrho']);jtissue=np.array([jt[0]+jt[3],jt[1]])
        s=prep['subjects'][job['subject']];records=s['records'];rec=records[0]
        zb=np.array([r['signal']['lateral']['delta_Z_from_QRS_ohm'] for r in records])
        zt=np.array(rec['signal']['ttrkg']['delta_Z_from_QRS_ohm']);rr=rec['signal']['ttrkg']['rr_median_s']
        # Unknowns are dlogrho_soft, dlogrho_lung, dV/V0. Raw channel contrasts
        # are simultaneous observations of one physical model; no corrected TT signal.
        A=np.r_[np.c_[jb,np.zeros(len(jb))],[[*jtissue,kv*v0]]]
        observations=np.vstack([zb,zt])
        state=np.linalg.lstsq(A,observations,rcond=1e-12)[0]
        assert np.allclose(state[:2],tissue['dlogrho'],atol=1e-9,rtol=1e-7)
        assert abs(state[:,0]).max()<1e-10
        predicted=A@state
        dv=state[2]*v0;volume=v0+dv;r=radius(volume)
        baseline_tt=rec['signal']['ttrkg']['Z0_ohm'];model_tt=z[1]
        baseline_residuals=np.r_[np.array(tissue['baseline_observed_ohm'])-np.array(tissue['baseline_predicted_ohm']),baseline_tt-model_tt]
        absolute_state=np.linalg.lstsq(A,observations+baseline_residuals[:,None],rcond=1e-12)[0]
        absolute_volume=v0*(1+absolute_state[2]);absolute_r=radius(absolute_volume)
        fit_error_tt=float(abs(predicted[-1]-zt).max())
        assert fit_error_tt<1e-9
        condition=float(np.linalg.cond(A))
        operator=dict(job_id=job['id'],subject=job['subject'],h_mm=tissue['h_mm'],
            rho_soft_ohm_m=job['rho_ohm_m'][0],rho_lung_ohm_m=job['rho_ohm_m'][1],rho_heart_ohm_m=job['rho_ohm_m'][3],
            V0_ml=v0,r0_mm=job['sphere']['radius_mm'],Z_t0_measured_ohm=baseline_tt,Z_t0_model_ohm=model_tt,
            Z_t0_model_minus_measured_ohm=model_tt-baseline_tt,
            Z_t0_error_percent=100*(model_tt-baseline_tt)/baseline_tt,
            baseline_inside_direct_volume_span=bool(min(z)<=baseline_tt<=max(z)),
            K_volume_ohm_per_ml=kv,K_left_ohm_per_ml=slopes[0],K_right_ohm_per_ml=slopes[1],
            monotone_at_three_volumes=mono,local_slope_relative_spread=abs(slopes[1]-slopes[0])/abs(kv),
            J_T_soft_ohm=jtissue[0],J_T_lung_ohm=jtissue[1],scaled_matrix_condition=condition,
            lateral_baseline_rmse_ohm=tissue['baseline_fit']['rmse_ohm'],
            lateral_pulse_rmse_mohm=tissue['pulse_residual_rmse_mohm'],
            abs_volume_at_QRS_ml=absolute_volume[0],absolute_radius_at_QRS_mm=absolute_r[0],
            absolute_origin_volume_shift_percent=100*absolute_state[2,0],
            max_abs_volume_change_percent=100*abs(dv).max()/v0,
            fraction_phase_outside_tested_volume=float(np.mean(abs(dv)>.05*v0)),
            negative_volume_phase_count=int(np.sum(volume<=0)),
            joint_forward_TT_residual_mohm=1000*fit_error_tt)
        operators.append(operator)
        equations.append(dict(job_id=job['id'],unknowns=['dlogrho_soft','dlogrho_lung','delta_V_over_V0'],
            matrix=A,observations=observations,predicted=predicted,
            baseline_observation_minus_model=baseline_residuals,
            delta_V_is_reconstructed_not_CT_input=True))
        for q,phase in enumerate(x):
            waves.append(dict(job_id=job['id'],subject=job['subject'],phase_rr=phase,time_from_QRS_s=phase*rr,
                delta_Z_t_measured_ohm=zt[q],delta_Z_t_model_ohm=predicted[-1,q],
                rho_soft_ohm_m=tissue['rho_time_ohm_m'][0][q],rho_lung_ohm_m=tissue['rho_time_ohm_m'][1][q],
                rho_heart_ohm_m=job['rho_ohm_m'][3],delta_V_ml=dv[q],V_ml=volume[q],radius_mm=r[q],
                absolute_linear_V_ml=absolute_volume[q],absolute_linear_radius_mm=absolute_r[q],
                outside_direct_volume_span=bool(abs(dv[q])>.05*v0)))
        for control in listify(f['property_controls']) if f['property_controls'] else []:
            checks.append(dict(job_id=job['id'],subject=job['subject'],phase_rr=control['phase_rr'],
                direct_Z_t_ohm=control['Z_t_ohm'],linear_Z_t_ohm=control['linear_Z_t_ohm'],
                difference_mohm=1000*control['linearization_error_ohm'],
                equivalent_volume_error_ml=control['linearization_error_ohm']/kv))
        trajectories[job['id']]=dict(operator=operator,record=rec,phase=x,volume=volume,zt=zt,
            tissue=tissue,rr=rr,rows=rows,A=A,observations=observations)
        # Leave one lateral pulse curve out; baseline rho and physical operators
        # stay fixed. The withheld curve tests the sequential-template closure.
        for omitted,record in enumerate(records):
            keep=[i for i in range(len(records)+1) if i!=omitted]
            state_loo=np.linalg.lstsq(A[keep],observations[keep],rcond=1e-12)[0]
            v_loo=v0*(1+state_loo[2]);a0=(interpolate(.1,x,v_loo)-interpolate(.4,x,v_loo))/2
            error=A[omitted]@state_loo-observations[omitted]
            heldout.append(dict(job_id=job['id'],subject=job['subject'],withheld_record_id=record['record_id'],
                withheld_size_mm=record['size_mm'],baseline_rho_held_fixed=True,
                withheld_pulse_RMSE_mohm=1000*np.sqrt(np.mean(error**2)),
                withheld_zero_predictor_RMSE_mohm=1000*np.sqrt(np.mean(observations[omitted]**2)),
                A0_ml=a0,A1_ml=a0*correction(rr,.3*rr,.16)['multiplier']))
        for window,(start,end) in WINDOWS.items():
            base=interval_row(trajectories[job['id']],window,start,end)
            ts=(end-start)*rr
            for pr in PR_SECONDS:
                corr=correction(rr,ts,pr)
                timings.append(dict(job_id=job['id'],subject=job['subject'],window=window,
                    RR_s=rr,Ts_s=ts,PR_s=pr,k=corr['k'],multiplier=corr['multiplier'],
                    A0_ml=base['A0_ml'],A1_ml=base['A0_ml']*corr['multiplier'],
                    atrial_domain_valid=corr['valid'],
                    timing_measured=False,PR_is_scenario=True,Ts_is_scenario=True))
            corr=correction(rr,ts,.16)
            base.update(PR_s=.16,Ts_s=ts,k=corr['k'],atrial_multiplier=corr['multiplier'],
                A1_ml=base['A0_ml']*corr['multiplier'],A1_status='conditional_full_systolic_window_hypothesis_unverified' if corr['valid'] else 'rejected_k_outside_0_to_1')
            variations=[correction(rr+drr,ts+dts,.16+dpr)['multiplier']
                for drr in [-.02,.02] for dts in [-.02,.02] for dpr in [-.02,.02]]
            valid_variations=bool(np.isfinite(variations).all())
            base.update(multiplier_timing_sensitivity_min=min(variations) if valid_variations else None,
                multiplier_timing_sensitivity_max=max(variations) if valid_variations else None,
                timing_perturbations_all_within_k_domain=valid_variations)
            results.append(base)
        # Per-cycle range: tissue template is held shared, not independent repeats.
        for n,c in enumerate(rec['signal']['ttrkg']['cycles']):
            obs=observations.copy();zw=np.array(c['centered_Z_ohm']);obs[-1]=zw-zw[0]
            ss=np.linalg.lstsq(A,obs,rcond=1e-12)[0];vv=v0*(1+ss[2])
            dh=interpolate(.1,x,vv)-interpolate(.4,x,vv);cor=correction(c['rr_s'],.3*c['rr_s'],.16)
            cycles.append(dict(job_id=job['id'],subject=job['subject'],cycle=n+1,**{k:c[k] for k in ['start_sample','stop_sample','rr_s']},
                A0_ml=dh/2,A1_ml=dh/2*cor['multiplier'],k=cor['k'],multiplier=cor['multiplier'],
                shared_tissue_template=True,independent_subject=False))
    # Freeze the electrical arrays before opening any CT target table.
    pd.DataFrame(waves).to_csv(OUT/'electrical_phase_series.csv',index=False)
    dump(OUT/'physical_equations.json',equations)
    electrical_hash=sha(OUT/'electrical_phase_series.csv')
    pd.DataFrame(operators).to_csv(OUT/'electrical_operators.csv',index=False)
    pd.DataFrame(forward).to_csv(OUT/'fem_forward.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'direct_property_checks.csv',index=False)
    pd.DataFrame(cycles).to_csv(OUT/'per_cycle_estimates.csv',index=False)
    pd.DataFrame(timings).to_csv(OUT/'timing_sensitivity.csv',index=False)
    pd.DataFrame(heldout).to_csv(OUT/'lateral_pulse_heldout.csv',index=False)
    results=compare_ct(results,trajectories)
    assert electrical_hash==sha(OUT/'electrical_phase_series.csv')
    main=pd.DataFrame(results)
    main.to_csv(HERE/'main_results.csv',index=False)
    dump(HERE/'results.json',dict(schema='scorpion_sv_results_20261109',electrical_results_sha256=electrical_hash,
        CT_targets_used_for_electrical_estimation=False,clinical_validation=False,
        A1_source='Exact formula fragment supplied by author; RFBR 2021 v2.1 eq49 p134 not independently opened',
        phase_windows=WINDOWS,PR_scenarios_s=PR_SECONDS,operators=operators,intervals=results,direct_checks=checks,
        numerical_QC=dict(max_system_residual=max(r['system_relative_residual'] for r in forward),
            max_reciprocity_ohm=max(r['reciprocity_ohm'] for r in forward),
            all_source_matrices_and_signals_SHA_checked=True,global_mesh_convergence=False)))
    stress=[]
    for k in [0,.25,.5,.75,.9,.95,.99,1,1.01]:
        stress.append(dict(k=k,multiplier=1/(1-k) if k<1 else np.nan,
            derivative_dM_dk=1/(1-k)**2 if k<1 else np.nan,accepted_domain=bool(0<=k<1)))
    pd.DataFrame(stress).to_csv(OUT/'atrial_factor_stress.csv',index=False)
    plots(prep,trajectories,main,pd.DataFrame(cycles))
    print(main[(main.window=='main')][['job_id','A0_ml','A1_ml','status']].to_string(index=False))

def interval_row(tr,window,start,end):
    op=tr['operator'];x=tr['phase'];v=tr['volume'];rho=np.array(tr['tissue']['rho_time_ohm_m'])
    vs,ve=interpolate(start,x,v),interpolate(end,x,v);rs,re=radius([vs,ve]);dh=vs-ve
    intervals=(x>=start)&(x<=end)
    flagged=[]
    if min(vs,ve,float(np.min(v[intervals])))<=0:flagged.append('nonpositive_volume')
    if not op['monotone_at_three_volumes']:flagged.append('nonmonotone_operator')
    if max(abs(v[intervals]-op['V0_ml']),default=0)>.05*op['V0_ml']:flagged.append('beyond_direct_volume_span')
    if dh<0:flagged.append('negative_ejection_estimate')
    # 5% is the actual tested volume radius, not an invented physiological tolerance.
    if abs(op['absolute_origin_volume_shift_percent'])>5:flagged.append('absolute_baseline_incompatible_with_CT_anchor')
    if tr['tissue']['baseline_fit']['rho_boundary_indices']:flagged.append('lateral_property_at_search_boundary')
    return dict(job_id=op['job_id'],subject=op['subject'],record_id=tr['record']['record_id'],
        recording_window_start_s=tr['record']['window_s'][0],recording_window_end_s=tr['record']['window_s'][1],
        window=window,start_phase_rr=start,end_phase_rr=end,RR_s=tr['rr'],h_mm=op['h_mm'],
        rho_soft0_ohm_m=op['rho_soft_ohm_m'],rho_lung0_ohm_m=op['rho_lung_ohm_m'],rho_heart_ohm_m=op['rho_heart_ohm_m'],
        rho_soft_start_ohm_m=interpolate(start,x,rho[0]),rho_soft_end_ohm_m=interpolate(end,x,rho[0]),
        rho_lung_start_ohm_m=interpolate(start,x,rho[1]),rho_lung_end_ohm_m=interpolate(end,x,rho[1]),
        Z_t0_ohm=op['Z_t0_measured_ohm'],Z_t0_model_ohm=op['Z_t0_model_ohm'],
        Z_b0_ohm=tr['record']['signal']['lateral']['Z0_ohm'],
        delta_Z_b_end_minus_start_ohm=interpolate(end,x,tr['record']['signal']['lateral']['delta_Z_from_QRS_ohm'])-interpolate(start,x,tr['record']['signal']['lateral']['delta_Z_from_QRS_ohm']),
        delta_Z_t_end_minus_start_ohm=interpolate(end,x,tr['zt'])-interpolate(start,x,tr['zt']),
        r0_mm=op['r0_mm'],r_start_mm=rs,r_end_mm=re,V_start_ml=vs,V_end_ml=ve,
        D_H_ml=dh,A0_ml=dh/2,PR_s=None,Ts_s=None,k=None,atrial_multiplier=None,A1_ml=None,
        status=';'.join(flagged) if flagged else 'conditional_local_estimate',
        phase_origin='candidate_dominant_QRS_extremum_not_confirmed_R',
        CT_comparison_status='pending',CT_DL_ml=None,CT_DR_ml=None,
        A0_minus_CT_DL_ml=None,A0_error_CT_DL_percent=None,A1_minus_CT_DL_ml=None,A1_error_CT_DL_percent=None)

def compare_ct(results,trajectories):
    refs=pd.read_csv(HERE/'ct_reference/scenario_references.csv')
    partial=pd.read_csv(HERE/'ct_reference/maximal_joint_decrease.csv')
    for row in results:
        ct_subject='nix' if row['subject']=='nik' else 'georg'
        matches=refs[(refs.subject_id==ct_subject)&(refs.scenario_id==row['window'])&refs.whole_interval_within_one_RR]
        row['CT_comparison_status']='outside_coverage_of_every_single_CT_RR_no_full_SV_reference'
        if len(matches)==1:
            ct=matches.iloc[0]
            add_ct(row,ct,'conditional_same_RR_fraction_across_sessions_scenario_interval_only')
        elif len(matches)>1:
            row['CT_comparison_status']='multiple_CT_RR_candidates_not_collapsed'
    for jid,tr in trajectories.items():
        ct_subject='nix' if tr['operator']['subject']=='nik' else 'georg'
        for _,ct in partial[partial.subject_id==ct_subject].iterrows():
            row=interval_row(tr,'CT_partial_RR'+str(int(ct.cycle_index)),ct.start_phase_fraction,ct.end_phase_fraction)
            row['A1_status']='not_applied_to_partial_CT_interval'
            add_ct(row,ct,'descriptive_same_RR_fraction_different_sessions_partial_CT_only')
            results.append(row)
    return results

def add_ct(row,ct,status):
    row.update(CT_comparison_status=status,CT_cycle_index=int(ct.cycle_index),CT_RR_ms=ct.rr_interval_ms,
        CT_DL_ml=ct.DL_mL,CT_DR_ml=ct.DR_mL,CT_D_H_ml=ct.D_H_mL,CT_atrial_increase_ml=ct.A_mL,CT_k=ct.k_CT)
    for scenario in ['A0','A1']:
        for chamber in ['DL','DR']:
            value=row.get(scenario+'_ml');reference=ct[chamber+'_mL']
            row[scenario+'_minus_CT_'+chamber+'_ml']=value-reference if value is not None else None
            row[scenario+'_error_CT_'+chamber+'_percent']=100*(value-reference)/abs(reference) if value is not None and reference!=0 else None

def plots(prep,trajectories,main,cycles):
    folder=HERE/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.grid':True,'grid.alpha':.2})
    for subject in ['nik','georg']:
        sub=prep['subjects'][subject];r=sub['records'][0];x=np.array(prep['phase_rr'])
        fig,ax=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
        for rec in sub['records']:
            ax[0,0].plot(x*100,np.array(rec['signal']['lateral']['delta_Z_from_QRS_ohm'])*1000,label=f"{rec['size_mm']} мм")
        ax[0,0].set(title='Боковые сигналы: последовательные записи',xlabel='Доля RR, %',ylabel='ΔZ от QRS, мОм');ax[0,0].legend()
        ax[0,1].plot(x*100,np.array(r['signal']['ttrkg']['delta_Z_from_QRS_ohm'])*1000,color='black')
        ax[0,1].axvspan(10,40,alpha=.15);ax[0,1].set(title=f"ТТРКГ {r['record_id']}: заданное окно 10–40 %",xlabel='Доля RR, %',ylabel='ΔZ от QRS, мОм')
        for t in prep['tissue_scenarios']:
            if t['subject']!=subject:continue
            for j in [0,1]:
                rho=np.array(t['rho_time_ohm_m'])[j];ax[1,j].plot(x*100,rho,label=f"h={t['h_mm']} мм")
        for j,label in enumerate(['Мягкие ткани','Лёгкие']):
            ax[1,j].set(title=label+' — условная оценка',xlabel='Доля RR, %',ylabel='ρ, Ом·м');ax[1,j].legend()
        fig.suptitle(NAMES[subject]+': измерения и двуслойная модель. Разметка кандидатная.')
        fig.savefig(folder/(subject+'_signals_tissues.png'),dpi=160);plt.close(fig)
        fig,ax=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
        for jid,tr in trajectories.items():
            if tr['operator']['subject']!=subject:continue
            op=tr['operator'];label=f"h={op['h_mm']}, ρH={op['rho_heart_ohm_m']:.2f}"
            ax[0].plot(tr['phase']*100,tr['volume']-op['V0_ml'],label=label)
            vv=[r['volume_ml'] for r in tr['rows']];zz=[r['Z_t_ohm'] for r in tr['rows']]
            ax[1].plot(100*(np.array(vv)/op['V0_ml']-1),1000*(np.array(zz)-zz[1]),'o-',label=label)
        ax[0].axhspan(-.05*sub['sphere']['volume_ml'],.05*sub['sphere']['volume_ml'],color='gray',alpha=.15,label='Прямо проверенный объём ±5 %')
        ax[0].set(title='Восстановленное изменение объёма',xlabel='Доля RR, %',ylabel='ΔV относительно КТ-опоры, мл')
        ax[1].set(title='Новые прямые CEM-решения',xlabel='Изменение объёма, %',ylabel='Изменение ТТРКГ, мОм')
        ax[0].legend(fontsize=8);ax[1].legend(fontsize=8);fig.suptitle(NAMES[subject]+': условная инверсия и прямые проверки')
        fig.savefig(folder/(subject+'_volume_forward.png'),dpi=160);plt.close(fig)
        raw=pd.read_csv(OUT/(r['record_id']+'_window.csv'))
        t0=r['signal']['ttrkg']['cycles'][0]['start_sample']/r['fs_hz'];sel=raw[(raw.time_s>=t0-.25)&(raw.time_s<=t0+2.2)]
        fig,ax=plt.subplots(2,1,figsize=(11,5),sharex=True,constrained_layout=True)
        ax[0].plot(sel.time_s,sel.ecg_filtered_mV,label='50/100/150 Гц + 0,5–40 Гц')
        ax[0].plot(sel.time_s,sel.ecg_50Hz_comparison_mV,alpha=.5,label='Сохранённый вариант 50 Гц')
        for q in r['candidate_QRS_samples']:
            t=q/r['fs_hz']
            if sel.time_s.min()<=t<=sel.time_s.max():ax[0].axvline(t,color='gray',lw=.8)
        ax[0].set(ylabel='ЭКГ, мВ',title='Кандидаты QRS; P и механические границы не приняты');ax[0].legend(fontsize=8)
        ax[1].plot(sel.time_s,sel.Z_t_pulse_ohm*1000);ax[1].set(xlabel='Время записи, с',ylabel='Пульсовая ТТРКГ, мОм')
        fig.suptitle(NAMES[subject]+' — '+r['record_id']);fig.savefig(folder/(subject+'_ecg_window.png'),dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for j,subject in enumerate(['nik','georg']):
        d=main[(main.subject==subject)&(main.window=='main')];pos=np.arange(len(d));labels=[f"{r.h_mm} мм\nρH={r.rho_heart_ohm_m:.2f}" for r in d.itertuples()]
        ax[j].bar(pos-.18,d.A0_ml,.36,label='A0');ax[j].bar(pos+.18,d.A1_ml,.36,label='A1; PR=0,16 с')
        ax[j].axhline(0,color='black',lw=.8);ax[j].set(xticks=pos,xticklabels=labels,ylabel='Условная оценка, мл',title=NAMES[subject]);ax[j].legend()
    fig.suptitle('Окно 10–40 % RR. Это сценарные оценки, не валидированный УО.')
    fig.savefig(folder/'A0_A1_scenarios.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    k=np.linspace(0,.97,400);ax.plot(k,1/(1-k));ax.set(xlabel='k',ylabel='Множитель 1/(1−k)',title='Чувствительность предсердной поправки');ax.set_ylim(0,35)
    fig.savefig(folder/'atrial_multiplier.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
