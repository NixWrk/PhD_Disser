"""Независимая арифметическая сверка и обезличенные таблицы двух боковых измерений."""
import copy,csv,itertools,json,math,sys
from pathlib import Path
from datetime import datetime
import numpy as np
from prepare_two_lateral import HERE,ROOT,OLD,OUT,ALIASES,read,write,sha,table,pair_metrics

PINS={};CHECKS=[]
def get(p):
    p=p.resolve();d=read(p);PINS[p.as_posix()]=sha(p);return d
def check(name,a,b,atol=1e-8,rtol=1e-9):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    error=float(np.max(np.abs(a-b))) if a.size else 0.
    CHECKS.append(dict(name=name,error=error,tolerance_absolute=atol,tolerance_relative=rtol,
        passed=bool(np.allclose(a,b,atol=atol,rtol=rtol))))
def radius(v):return float(np.cbrt(3000*v/(4*np.pi))) if v>0 else None

def geometry_nodes(sub):
    """Nominal sphere volumes and actual weighted material volumes stay distinct."""
    paths=[ROOT/'Experiments/scorpion_20261022/derived/exploratory/fem_smart_20261026'/sub/'heart_pilot/plan.local.json',
        OLD/'exploratory/extended_volume'/sub/'plan.local.json',OUT/'additional_geometry'/sub/'plan.local.json']
    out={}
    for path in paths:
        plan=get(path)
        for row in plan['geometry']['rows']:
            if not row['id'].startswith('sphere_v') or not row['id'].endswith('_q4096'):continue
            factor=int(row['id'].split('_')[1][1:])/100
            target=row['target_heart_volume_ml'];actual=row['volume_ml_by_material'][3]
            out[factor]=dict(volume_factor=factor,V_nominal_ml=target,V_integrated_FEM_ml=actual,
                integrated_minus_nominal_ml=actual-target,integration_points=4096,
                evidence=dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),variant_id=row['id']))
    out[0.]=dict(volume_factor=0.,V_nominal_ml=0.,V_integrated_FEM_ml=0.,integrated_minus_nominal_ml=0.,
        diagnostic_zero_limit=True,evidence=dict(definition='heart material block set to zero; original CT heart merged into background'))
    return out
def state(d,records):
    b=d['fit']['baseline'];v0=d['job']['sphere']['volume_ml'];rho=np.array(d['fit']['rho_ohm_m'])
    J=np.array([r['J_b_logrho'][:2] for r in b]);y=np.array([r['signal']['lateral']['delta_Z_from_QRS_ohm'] for r in records])
    # Direct square solve, independent of the stored pseudoinverse calculation.
    u=np.linalg.solve(J,y);check(d['job']['participant_code']+' square solve',u,d['dlogrho_FEM'],1e-10)
    lo=d['volume_variants'][0]['rows'];hi=d['volume_variants'][1]['rows']
    kv=(hi[0]['Z_t_ohm']-lo[0]['Z_t_ohm'])/(.1*v0)
    kb=np.array([(h['Z_b_ohm']-l['Z_b_ohm'])/(.1*v0) for l,h in zip(lo,hi)])
    jt=np.array(b[0]['J_t_logrho'][:2]);zt=np.array(records[0]['signal']['ttrkg']['delta_Z_from_QRS_ohm'])
    dv=(zt-jt@u)/kv;v=v0+dv
    M=np.vstack([np.column_stack([J,kb*v0]),np.r_[jt,kv*v0]])
    joint=np.linalg.solve(M,np.vstack([y,zt]));jointv=v0*(1+joint[2])
    check(d['job']['participant_code']+' pulse equation',J@u,y,1e-12)
    check(d['job']['participant_code']+' TT equation',jt@u+kv*dv,zt,1e-12)
    return dict(b=b,rho=rho,v0=v0,J=J,y=y,u=u,kv=kv,kb=kb,jt=jt,zt=zt,dv=dv,v=v,M=M,joint=joint,jointv=jointv)
def interval(s,RR,start=.1,end=.4,PR=.16):
    x=np.arange(s['v'].size)/s['v'].size
    vs,ve=np.interp([start,end],x,s['v']);ts=(end-start)*RR;k=ts/(RR-PR)
    dh=float(vs-ve);a0=dh/2;mult=1/(1-k) if 0<=k<1 else None
    flags=['conditional_not_validated','static_CT_volume_assigned_to_phase_zero','sequential_record_reproducibility_unverified']
    mask=(x>=start)&(x<=end)
    if np.any(s['v'][mask]<=0):flags.append('nonpositive_volume_in_interval')
    if a0<0:flags.append('negative_ejection_estimate')
    if np.max(abs(s['dv'][mask]))>.05*s['v0']:flags.append('outside_initial_5pct_volume_span')
    return dict(start_phase_rr=start,end_phase_rr=end,V_start_ml=float(vs),V_end_ml=float(ve),
        R_start_mm=radius(vs),R_end_mm=radius(ve),DH_ml=dh,A0_ml=a0,RR_s=RR,Ts_s=ts,PR_s=PR,k=k,
        multiplier=mult,A1_ml=a0*mult if mult else None,
        A0_joint_heart_lateral_diagnostic_ml=float((np.interp(start,x,s['jointv'])-np.interp(end,x,s['jointv']))/2),
        Ts_PR_scenarios_not_measured=True,SV_accepted=False,
        value_status='rejected_raw_algebra_nonpositive_volume' if 'nonpositive_volume_in_interval' in flags else 'conditional_linear_calculation_not_validated',status=flags)
def roots(curve,target):
    found=[]
    for a,b in zip(curve[:-1],curve[1:]):
        za,zb=a['F_TT_ohm'],b['F_TT_ohm'];va,vb=a['V_ml'],b['V_ml']
        if (za-target)*(zb-target)<0:
            w=(target-za)/(zb-za);v=(1-w)*va+w*vb
            found.append(dict(V_ml=v,R_mm=radius(v),left=a,right=b,right_weight=w,
                interpolation_residual_ohm=(1-w)*za+w*zb-target,exact_FEM_residual_at_root_ohm=None))
    for a in curve:
        if abs(a['F_TT_ohm']-target)<1e-11:
            found.append(dict(V_ml=a['V_ml'],R_mm=radius(a['V_ml']),exact_saved_node=True,
                interpolation_residual_ohm=a['F_TT_ohm']-target,exact_FEM_residual_at_root_ohm=a['F_TT_ohm']-target))
    return found
def extended(sub,d,s,iv,geometry):
    sources=list((OUT/'direct_nodes'/sub).glob('sphere*.json'))
    zero=OUT/'direct_nodes'/sub/'zero_volume_limit.json'
    if zero.exists():sources.append(zero)
    sources+=list((OUT/'additional_geometry'/sub).glob('checked_*/result.json'))
    nodes=[]
    for path in sorted(sources):
        q=get(path);factor=q['variant'].get('volume_factor',q['variant'].get('factor'))
        for a in q['answers']:
            nodes.append(dict(volume_factor=factor,V_ml=factor*s['v0'],phase_rr=a['phase_rr'],F_TT_ohm=a['Z_t_ohm'],
                F_b_ohm=a['Z_b_ohm'],rho_ohm_m=a['rho_ohm_m'],system_checks=a['system_checks'],
                diagnostic_zero_limit=factor==0,geometry=geometry[factor],
                evidence=dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path))))
    endpoints=[]
    for phase,idx in [(.1,20),(.4,80)]:
        pc=next(p for p in d['property_controls'] if abs(p['phase_rr']-phase)<1e-10)
        curve=[dict(V_ml=n['V_ml'],F_TT_ohm=n['F_TT_ohm'],volume_factor=n['volume_factor'],geometry=n['geometry'],evidence=n['evidence']) for n in nodes if abs(n['phase_rr']-phase)<1e-10]
        curve.append(dict(V_ml=s['v0'],F_TT_ohm=pc['rows'][0]['Z_t_ohm'],volume_factor=1.,
            geometry=geometry[1.],evidence=dict(path='new_baseline/property_controls',phase=phase)))
        curve.sort(key=lambda n:n['V_ml']);target=s['b'][0]['Z_t_ohm']+s['zt'][idx]
        cross=roots(curve,target)
        endpoints.append(dict(phase_rr=phase,target_F0_plus_deltaZ_ohm=float(target),curve=curve,crossings=cross,
            extrapolation_performed=False,status='unique_interpolated_root' if len(cross)==1 else 'no_crossing_in_checked_span' if not cross else 'multiple_interpolated_roots'))
    combos=[]
    for a,b in itertools.product(endpoints[0]['crossings'],endpoints[1]['crossings']):
        if a['V_ml']>0 and b['V_ml']>0:
            dh=a['V_ml']-b['V_ml'];combos.append(dict(V_start_ml=a['V_ml'],V_end_ml=b['V_ml'],R_start_mm=a['R_mm'],R_end_mm=b['R_mm'],DH_ml=dh,A0_ml=dh/2,A1_ml=dh/2*iv['multiplier']))
    unique=combos[0] if len(combos)==1 else {k:None for k in ['V_start_ml','V_end_ml','R_start_mm','R_end_mm','DH_ml','A0_ml','A1_ml']}
    return dict(equation='F_interp(V,rho_phase)-F_TT(V0,rho0)=deltaZ_TT(phase)',
        absolute_radius_inverse=False,exact_nonlinear_root_solved=False,extrapolation_performed=False,
        endpoints=endpoints,nodes=nodes,solution_combinations=combos,**unique,
        status='conditional_interpolation_only' if len(combos)==1 else 'no_unique_direct_interval_result')
def all_pairs(d):
    job=d['job'];J=np.array([r['J_b_logrho'][:2] for r in d['all_candidate_baseline']]);z=np.array(job['candidate_observed_lateral_ohm']);out=[]
    for a,b in itertools.combinations(range(len(J)),2):
        r1=job['candidate_record_ids'][a].split('-')[-1];r2=job['candidate_record_ids'][b].split('-')[-1]
        out.append(dict(participant=job['participant_code'],record_a=r1,record_b=r2,
            **pair_metrics(J[[a,b]],z[[a,b]]),selected=set([job['candidate_record_ids'][a],job['candidate_record_ids'][b]])==set(job['record_ids']),
            J_a_soft=J[a,0],J_a_lung=J[a,1],J_b_soft=J[b,0],J_b_lung=J[b,1],source_state='new_two_record_baseline'))
    out.sort(key=lambda r:r['condition_normalized'])
    for i,r in enumerate(out,1):r['rank_order']=i
    return out
def main():
    final='--final' in sys.argv
    target=HERE/('numeric_audit.json' if final else 'numeric_audit_draft.json')
    if final and target.exists():raise RuntimeError('Final audit already exists; issue a new version after warning instead of overwriting')
    sig=get(OUT/'signals.json');frozen=get(HERE.parent/'methodology_sv_20261109/work/numeric_audit_frozen.json')
    passport=get(OLD/'geometry_passport/geometry_passport.json');subjects=[];pairs=[];phase_rows=[];main_rows=[];comparison=[];timing=[];timing_uncertainty=[];parameters=[];states={}
    sources_for_original={s['evidence']['subject']:s for s in frozen['subjects']}
    for sub,code in ALIASES.items():
        path=OUT/'fem'/f'{sub}_two_lateral_H1.35.json'
        if not path.exists():continue
        d=get(path);job=d['job'];records=sig['subjects'][sub]['records'];s=state(d,records);geometry=geometry_nodes(sub)
        states[sub]=s
        assert len(records)==2 and d['fit_used_lateral_record_count']==2
        RR=records[0]['signal']['ttrkg']['rr_median_s'];iv=interval(s,RR)
        inputs=copy.deepcopy(sources_for_original[sub]['inputs'])
        inputs.update(rho0_ohm_m=s['rho'].tolist(),sigma0_S_m=(1/s['rho']).tolist(),search_lower_ohm_m=job['lower_rho_ohm_m'],
            search_upper_ohm_m=job['upper_rho_ohm_m'],n_lateral_records=2,initial_rho_ohm_m=job['initial_rho_ohm_m'],
            sequential_records_not_physically_synchronous=True,original_mesh=passport['models'][sub]['mesh'],
            historical_QC_promoted=False,technical_bound_not_individual_measurement=True)
        inputs.update(shared_export_rows_within_record=True,hardware_channel_delay_measured=False,
            materials_replaced_without_mechanical_displacement=True,phase_zero_is_not_measured_CT_phase=True,
            literature_bounds_are_not_hard_constraints_in_main=True,
            volume_parameter_definition='nominal analytic sphere volume; not weighted FEM material volume',
            V0_integrated_FEM_ml=geometry[1.]['V_integrated_FEM_ml'],
            pulse_bound_applied=False,pulse_log_linearization_max_abs_by_material=np.max(abs(s['u']),axis=1).tolist())
        rec_rows=[]
        for idx,r in enumerate(records):
            rec_rows.append(dict(participant_code=code,record_number=r['record_id'].split('-')[-1],record_label=code+', запись '+r['record_id'].split('-')[-1],
                size_mm=r['size_mm'],window_s=r['window_s'],RR_s=r['signal']['ttrkg']['rr_median_s'],n_cycles=r['signal']['lateral']['n_cycles'],
                Zb_median_ohm=r['signal']['lateral']['Z0_ohm'],Zb_FEM_ohm=s['b'][idx]['Z_b_ohm'],
                residual_FEM_minus_measured_ohm=s['b'][idx]['Z_b_ohm']-r['signal']['lateral']['Z0_ohm'],
                Jb_soft_lung_ohm=s['J'][idx].tolist(),deltaZb_010_ohm=s['y'][idx,20],deltaZb_040_ohm=s['y'][idx,80],
                evidence=dict(record_id=r['record_id'],case_id=r['case_id'],raw_source=r['source_relative_path'],raw_sha256=r['source_sha256'])))
        phases=[]
        for ph,idx in [(.1,20),(.4,80)]:
            rho=s['rho'].copy();rho[:2]*=np.exp(s['u'][:,idx]);terms=s['jt']*s['u'][:,idx]
            pc=next(p for p in d['property_controls'] if abs(p['phase_rr']-ph)<1e-10)
            phases.append(dict(phase_rr=ph,time_since_candidate_QRS_s=ph*RR,deltaZ_TT_ohm=s['zt'][idx],
                deltaZ_both_lateral_ohm=s['y'][:,idx].tolist(),dlogrho_soft_lung=s['u'][:,idx].tolist(),
                rho_soft_lung_ohm_m=rho[:2].tolist(),delta_rho_soft_lung_ohm_m=(rho[:2]-s['rho'][:2]).tolist(),
                rho_all_ohm_m=rho.tolist(),sigma_all_S_m=(1/rho).tolist(),delta_sigma_all_S_m=(1/rho-1/s['rho']).tolist(),
                TT_tissue_terms_ohm=terms.tolist(),TT_tissue_sum_ohm=float(terms.sum()),
                TT_geometry_remainder_ohm=float(s['zt'][idx]-terms.sum()),deltaV_ml=s['dv'][idx],V_ml=s['v'][idx],R_mm=radius(s['v'][idx]),
                lateral_linear_residual_ohm=(s['J']@s['u'][:,idx]-s['y'][:,idx]).tolist(),
                direct_property_TT_residual_ohm=pc['rows'][0]['Z_t_ohm']-(s['b'][0]['Z_t_ohm']+terms.sum()),
                direct_property_lateral_residuals_ohm=[p['Z_b_ohm']-p['linear_Z_b_ohm'] for p in pc['rows']]))
        selected_metric=pair_metrics(s['J'],[r['Zb_median_ohm'] for r in rec_rows]);A=s['J']/np.array([r['Zb_median_ohm'] for r in rec_rows])[:,None]
        sens=dict(Jb_free=s['J'].tolist(),Jt_free=s['jt'].tolist(),full_active_order=['soft_background','lung','heart','fat'],
            Jb_both_full=[b['J_b_logrho'] for b in s['b']],Jt_primary_full=s['b'][0]['J_t_logrho'],
            J_units='ohm_per_unit_natural_log_resistivity',KV_TT_ohm_per_ml=s['kv'],KV_both_lateral_ohm_per_ml=s['kb'].tolist(),
            KV_b_used_in_main=[0.,0.],rank_Jb=selected_metric['rank'],condition_Jb=selected_metric['condition_raw'],
            normalization=dict(definition='A=diag(1/Zb_measured) J; B=A diag(1/||A_column||2)',
                row_scales_inverse_ohm=(1/np.array([r['Zb_median_ohm'] for r in rec_rows])).tolist(),
                column_norms=np.linalg.norm(A,axis=0).tolist(),relative_matrix=A.tolist(),normalized_matrix=(A/np.linalg.norm(A,axis=0)).tolist(),
                metrics=selected_metric,noise_model_established=False,removes_column_amplitude=True),
            singular_values_raw=np.linalg.svd(s['J'],compute_uv=False).tolist(),
            joint_matrix_for_relative_volume=s['M'].tolist(),joint_matrix_rank=int(np.linalg.matrix_rank(s['M'])),
            volume_nodes=[dict(volume_factor=f,V_ml=f*s['v0'],Zt_ohm=b['Z_t_ohm'],Zb_ohm=b['Z_b_ohm'],geometry=geometry[f]) for f,b in [(.95,d['volume_variants'][0]['rows'][0]),(1.,s['b'][0]),(1.05,d['volume_variants'][1]['rows'][0])]])
        absolute=dict(RMSE_b_ohm=d['fit']['rmse_lateral_ohm'],Zb_measured_ohm=[r['Zb_median_ohm'] for r in rec_rows],
            Zb_FEM_ohm=[b['Z_b_ohm'] for b in s['b']],ZT_raw_median_ohm=records[0]['signal']['ttrkg']['Z0_ohm'],
            F0_FEM_ohm=s['b'][0]['Z_t_ohm'],mismatch_F0_minus_median_ohm=s['b'][0]['Z_t_ohm']-records[0]['signal']['ttrkg']['Z0_ohm'],
            absolute_TT_not_fitted=True,absolute_R_not_inverted=True,fit_lateral_record_count=2,
            objective='sum of squared absolute lateral residuals in ohm; unweighted; no CT target',
            optimization=dict(exitflag=d['fit']['exitflag'],output=d['fit']['output'],global_minimum_proven=False))
        ex=extended(sub,d,s,iv,geometry);profile=OUT/f'bound_profile_{sub}.json'
        subj=dict(participant_code=code,record_number=records[0]['record_id'].split('-')[-1],
            record_label=code+', запись '+records[0]['record_id'].split('-')[-1],
            evidence=dict(subject=sub,record_id=records[0]['record_id'],job_id=job['id'],result=path.relative_to(ROOT).as_posix(),sha256=sha(path)),
            inputs=inputs,multi_size_inputs=rec_rows,absolute=absolute,sensitivity=sens,phases=phases,interval=iv,extended=ex,
            bound_profile=get(profile) if profile.exists() else None)
        subj['evidence']['acquisition_metadata']=[dict(record_id=r['record_id'],fs_status=r['fs_status'],
            source_sha256=r['source_sha256'],hardware_channel_delay_measured=r['hardware_channel_delay_measured'],
            confirmed_R_waves=r['confirmed_R_waves']) for r in records]
        subjects.append(subj);pairs+=all_pairs(d)
        for idx,ph in enumerate(d['phase_rr']):
            rho=s['rho'][:2]*np.exp(s['u'][:,idx])
            phase_rows.append(dict(participant=code,primary_record=subj['record_number'],phase_rr=ph,
                deltaZ_TT_ohm=s['zt'][idx],deltaZ_lateral_1_ohm=s['y'][0,idx],deltaZ_lateral_2_ohm=s['y'][1,idx],
                dlogrho_soft=s['u'][0,idx],dlogrho_lung=s['u'][1,idx],rho_soft_ohm_m=rho[0],rho_lung_ohm_m=rho[1],
                sigma_soft_S_m=1/rho[0],sigma_lung_S_m=1/rho[1],deltaV_ml=s['dv'][idx],V_ml=s['v'][idx],R_mm=radius(s['v'][idx]),joint_V_ml=s['jointv'][idx]))
        main_rows.append(dict(participant=code,primary_record=subj['record_number'],lateral_record_1=rec_rows[0]['record_number'],lateral_record_2=rec_rows[1]['record_number'],
            rho_soft_ohm_m=s['rho'][0],rho_lung_ohm_m=s['rho'][1],rho_heart_ohm_m=s['rho'][3],
            Z0_TT_measured_ohm=absolute['ZT_raw_median_ohm'],Z0_TT_FEM_ohm=absolute['F0_FEM_ohm'],absolute_lateral_RMSE_ohm=absolute['RMSE_b_ohm'],
            deltaZ_TT_end_minus_start_ohm=s['zt'][80]-s['zt'][20],**{k:v for k,v in iv.items() if k!='status'},
            direct_A0_ml=ex['A0_ml'],direct_A1_ml=ex['A1_ml'],direct_status=ex['status'],status=';'.join(iv['status'])))
        for start,end in [(.08,.38),(.1,.4),(.12,.42),(.1,.35),(.1,.45)]:
            for pr in [.12,.16,.20]:timing.append(dict(participant=code,**{k:v for k,v in interval(s,RR,start,end,pr).items() if k!='status'}))
        for dr,dt,dp in itertools.product([-.02,0.,.02],repeat=3):
            rr=RR+dr;ts=.3*RR+dt;pr=.16+dp;k=ts/(rr-pr);mult=1/(1-k) if 0<=k<1 else None
            timing_uncertainty.append(dict(participant=code,RR_s=rr,Ts_s=ts,PR_s=pr,k=k,multiplier=mult,
                A0_fixed_ml=iv['A0_ml'],A1_ml=iv['A0_ml']*mult if mult else None,
                duration_perturbation_s=.02,measured=False,scope='time_coefficient_only_volume_endpoints_fixed'))
        old=get(OLD/'exploratory/fem'/f'{sub}_F2_H1.35.json');olds=sources_for_original[sub]
        old_pair=[next(b for b in old['fit']['baseline'] if b['case_id']==r['case_id']) for r in records]
        old_rmse=math.sqrt(np.mean([(b['Z_b_ohm']-r['signal']['lateral']['Z0_ohm'])**2 for b,r in zip(old_pair,records)]))
        comparison.append(dict(participant=code,scenario='multiple_records_previous_bounds',n_records=len(old['fit']['baseline']),
            rho_soft_ohm_m=old['fit']['rho_ohm_m'][0],rho_lung_ohm_m=old['fit']['rho_ohm_m'][1],
            lower_soft=2.,upper_soft=3.,lower_lung=2.,upper_lung=12.,RMSE_same_selected_pair_ohm=old_rmse,
            RMSE_fitted_set_ohm=old['fit']['rmse_lateral_ohm'],A0_ml=olds['interval']['A0_ml'],A1_ml=olds['interval']['A1_ml'],
            calculation='saved_nonlinear_FEM_multiple_record_fit',V_start_ml=olds['phases'][0]['V_ml'],
            V_end_ml=olds['phases'][1]['V_ml'],SV_accepted=False,
            value_status='historical_conditional_linear_result_not_validated'))
        narrow=OUT/'fem'/f'{sub}_two_lateral_narrow_H1.35.json'
        for scenario,nd,ns,bounds in [('two_records_technical_bounds',d,s,[.1,100,.1,100])]+([('two_records_previous_bounds',get(narrow),None,[2,3,2,12])] if narrow.exists() else []):
            if ns is None:ns=state(nd,records)
            ni=interval(ns,RR);f=nd['fit']
            comparison.append(dict(participant=code,scenario=scenario,n_records=2,rho_soft_ohm_m=f['rho_ohm_m'][0],rho_lung_ohm_m=f['rho_ohm_m'][1],
                lower_soft=bounds[0],upper_soft=bounds[1],lower_lung=bounds[2],upper_lung=bounds[3],
                RMSE_same_selected_pair_ohm=f['rmse_lateral_ohm'],RMSE_fitted_set_ohm=f['rmse_lateral_ohm'],A0_ml=ni['A0_ml'],A1_ml=ni['A1_ml'],calculation='new_nonlinear_FEM_two_record_fit',
                V_start_ml=ni['V_start_ml'],V_end_ml=ni['V_end_ml'],SV_accepted=False,value_status=ni['value_status']))
        for idx,(name,rho) in enumerate(zip(['Мягкотканный фон','Лёгкие','Кость','Сердце','Жир'],s['rho'])):
            parameters.append(dict(participant=code,category='Электрические свойства',parameter='ρ: '+name,unit='Ом·м',value=float(rho),
                source_status='Оценено по двум абсолютным измерениям; условное' if idx<2 else 'Фиксированный сценарий',
                range_or_nodes='0,1–100' if idx<2 else 'Не изменяется в цикле',role='Базовая проводимость FEM'))
            parameters.append(dict(participant=code,category='Электрические свойства',parameter='σ: '+name,unit='См/м',value=float(1/rho),source_status='Вычислено как 1/ρ',range_or_nodes='Соответствует ρ',role='Электрическая прямая задача'))
        for name,value,unit,status in [('V₀',s['v0'],'мл','Статическая маска; механическая фаза неизвестна'),('R₀',job['sphere']['radius_mm'],'мм','Равновеликая сфера'),
            ('Центр LPS',json.dumps(job['sphere']['centre_lps_mm']),'мм','По статической маске; фиксирован'),('h','Не применяется как скалярный вход FEM','—','КТ-распределение тканей'),
            ('Частота зондирования',100000,'Гц','Параметр серии'),('Рабочая частота дискретизации',1000,'Гц','Рабочая трактовка; единицы протокола независимо не подтверждены'),
            ('Диаметр контакта',5,'мм','Номинальный сценарий'),('Контактный импеданс',.01,'Ом·м²','Фиксированное допущение'),('Ток в FEM',1,'А','Нормировка передаточного импеданса'),
            ('Число тетраэдров',inputs['original_mesh']['tetrahedra'],'шт.','Сохранённая индивидуальная сетка'),('Правило интегрирования',4096,'точек','Вложенное семплирование'),
            ('RR',RR,'с','Медиана кандидатных QRS'),('Ts',iv['Ts_s'],'с','0,30 RR; сценарий'),('PR',.16,'с','Сценарий'),('k',iv['k'],'1','Временная гипотеза'),
            ('Фильтр импеданса','Баттерворт, порядок 4; вперёд и назад','—','0,7–12 Гц'),('Фазовая сетка',200,'узлов','Шаг 0,005 RR; собственная медиана цикла вычитается перед медианным ансамблем')]:
            parameters.append(dict(participant=code,category='Геометрия, регистрация и время',parameter=name,unit=unit,value=value,source_status=status,range_or_nodes='',role='Расчёт и интерпретация'))
        for name,value,unit,nodes,role in [('Итерации',30,'не более','0–30','Ограничение локального решения'),
            ('Вычисления целевой функции',40,'не более','0–40','Ограничение локального решения'),
            ('FunctionTolerance',1e-7,'1','Фиксирован','Численный критерий остановки'),('StepTolerance',1e-6,'1','Фиксирован','Численный критерий остановки'),
            ('OptimalityTolerance',1e-5,'1','Фиксирован','Численный критерий остановки'),
            ('Смещение центра',[0,0,0],'мм','Только нуль','Движение сердца в этом сценарии не оценивается'),
            ('Ориентация боковых электродов','Вдоль z LPS','—','Фиксирована','Продольное расположение по описанию серии'),
            ('Ток экспериментального источника',7,'мА','Номинальный; амплитудная конвенция не установлена','Контекст регистрации'),
            ('Нормировка отбора пары','Строки: 1/Zбок; столбцы: 1/норма₂','—','Точные коэффициенты в sensitivity.normalization','Сравнение направлений, без модели экспериментального шума')]:
            parameters.append(dict(participant=code,category='Численные параметры и допущения',parameter=name,unit=unit,
                value=json.dumps(value,ensure_ascii=False) if isinstance(value,list) else value,source_status='Явно задано',range_or_nodes=nodes,role=role))
    # Full selected contact geometry is evidence, not an inferred scalar h.
    with (OLD/'geometry_passport/contacts.csv').open(encoding='utf-8-sig',newline='') as f:contacts=list(csv.DictReader(f))
    PINS[(OLD/'geometry_passport/contacts.csv').resolve().as_posix()]=sha(OLD/'geometry_passport/contacts.csv')
    for subject in subjects:
        sub=subject['evidence']['subject'];selected={r['evidence']['case_id']:r['record_number'] for r in subject['multi_size_inputs']}
        rows=[]
        for c in contacts:
            if c['subject']!=sub or c['case_id'] not in selected:continue
            rows.append(dict(record_number=selected[c['case_id']],contact_id=c['id'],group_id=c['group_id'],floating=c['floating']=='true',
                center_LPS_mm=json.loads(c['fem_projected_lps_mm']),centroid_LPS_mm=json.loads(c['centroid_lps_mm']),
                surface_normal_LPS=json.loads(c['area_weighted_normal_LPS']),nominal_area_mm2=float(c['nominal_area_mm2']),
                actual_area_mm2=float(c['actual_area_mm2']),nominal_diameter_mm=5.,z_contact_ohm_m2=float(c['z_contact_ohm_m2']),
                coordinate_status='model_assumption_not_instrumental_measurement',
                evidence=dict(source=c['geometry_source'],sha256=c['geometry_source_sha256'],case_id=c['case_id'])))
        subject['geometry_contacts']=rows
        for r in subject['multi_size_inputs']:
            contacts_here=[c for c in rows if c['record_number']==r['record_number']]
            def group(g):return next(c for c in contacts_here if c['group_id']==g)
            r['actual_AB_chord_mm']=float(np.linalg.norm(np.array(group('A')['center_LPS_mm'])-group('B')['center_LPS_mm']))
            r['actual_MN_chord_mm']=float(np.linalg.norm(np.array(group('M')['center_LPS_mm'])-group('N')['center_LPS_mm']))
            r['size_is_nominal_surface_base']=True
            r['TT_connection']=r['evidence']['case_id'].split('_')[-1]
    for r in parameters:
        s=next(s for s in subjects if s['participant_code']==r['participant'])
        r.update(evidence_source=s['evidence']['result'],evidence_sha256=s['evidence']['sha256'],
            geometry_evidence_source=(OLD/'geometry_passport/geometry_passport.json').relative_to(ROOT).as_posix(),
            geometry_evidence_sha256=PINS[(OLD/'geometry_passport/geometry_passport.json').resolve().as_posix()])
    # Electrical data are persisted before reading phase-resolved CT references.
    frozen_electrical=OUT/'electrical_summary_before_CT.json'
    write(frozen_electrical,dict(subjects=subjects,phase_rows=phase_rows,CT_phase_targets_used=False))
    ct_path=OLD/'ct_geometry_atrial_check.csv';PINS[ct_path.resolve().as_posix()]=sha(ct_path)
    with ct_path.open(encoding='utf-8-sig',newline='') as f:ct_source=list(csv.DictReader(f))
    partial=[]
    for c in ct_source:
        sub='nik' if c['subject_id']=='nix' else c['subject_id']
        if sub not in states:continue
        s=states[sub];start=float(c['start_phase_fraction']);end=float(c['end_phase_fraction']);x=np.arange(s['v'].size)/s['v'].size
        vs,ve=np.interp([start,end],x,s['v']);vmin=float(min(vs,ve,np.min(s['v'][(x>=start)&(x<=end)])))
        dh=float(vs-ve);a0=dh/2;DL=float(c['DL_mL']);DR=float(c['DR_mL'])
        partial.append(dict(participant_code=ALIASES[sub],record_number=sig['subjects'][sub]['records'][0]['record_id'].split('-')[-1],
            start_phase_rr=start,end_phase_rr=end,V_start_ml=float(vs),V_end_ml=float(ve),V_min_interval_ml=vmin,
            R_start_mm=radius(vs),R_end_mm=radius(ve),DH_ml=dh,A0_ml=a0,A1_ml=None,
            value_status='rejected_raw_algebra_nonpositive_volume' if vmin<=0 else 'half_partial_volume_change_not_full_SV',
            negative_DH=dh<0,CT_DL_ml=DL,CT_DR_ml=DR,CT_DH_ml=float(c['D_H_mL']),CT_A0_ml=float(c['A0_mL']),
            CT_LA_increase_ml=float(c['LA_increase_mL']),CT_RA_increase_ml=float(c['RA_increase_mL']),CT_A_ml=float(c['A_mL']),CT_k=float(c['k_CT']),
            CT_residual_change_ml=float(c['residual_change_end_minus_start_mL']),
            CT_RR_ms=float(c['rr_interval_ms']),CT_cycle_index=int(c['cycle_index']),CT_complete_ED_ES_confirmed=False,
            A0_minus_CT_DL_ml=a0-DL,A0_minus_CT_DR_ml=a0-DR,A0_error_CT_DL_percent=100*(a0-DL)/abs(DL) if DL else None,
            A0_error_CT_DR_percent=100*(a0-DR)/abs(DR) if DR else None,
            comparison_status='same_RR_fraction_different_sessions_not_synchronous_validation',
            A1_status='not_applied_to_partial_CT_interval',
            evidence=dict(CT_reference_path=ct_path.relative_to(ROOT).as_posix(),CT_reference_sha256=sha(ct_path),
                CT_interval_id=c['interval_id'],CT_source_flags=json.loads(c['source_flags']),electrical_frozen_sha256=sha(frozen_electrical))))
    prior_pairs=get(OUT/'pair_selection_prior.json')
    audit=dict(schema='numeric_audit_two_lateral_fem_v1',compatible_core='numeric_audit_scorpion_sv_v2',created=datetime.now().astimezone().isoformat(timespec='seconds'),
        status='final' if final else 'draft_do_not_freeze',subjects=subjects,pair_selection_prior=prior_pairs,pair_selection_at_new_base=pairs,
        all_pairs=dict(normalization=prior_pairs['normalization'],prior_baseline=prior_pairs['pairs'],two_record_baseline=pairs),
        narrow_comparison=comparison,ct_partial_intervals=partial,
        timing_uncertainty=timing_uncertainty,
        k_limit_diagnostic=[dict(k=k,multiplier=1/(1-k) if k<1 else None,
            multiplier_derivative=1/(1-k)**2 if k<1 else None,measured=False,accepted_domain=k<1) for k in [0,.25,.5,.75,.9,.95,.98,.99,.999,1.,1.01]],
        scenarios=comparison,checks=CHECKS,check_count=len(CHECKS),arithmetic_failures=[c for c in CHECKS if not c['passed']],
        evidence=dict(sources=[dict(path=Path(p).relative_to(ROOT).as_posix(),sha256=h) for p,h in PINS.items()]),
        limitations=['Два боковых сигнала получены последовательно; повторяемость является допущением.',
          'Нормировка столбцов устраняет масштаб чувствительности; выбранная пара не оптимизирована по экспериментальной ошибке.',
          'Граничная оценка ρ лёгкого не является индивидуальным измерением; абсолютная невязка сохраняется.',
          'Объём определяется по пульсовым изменениям при присвоении V₀ фазе 0; абсолютная инверсия радиуса не выполнена.',
          'Ненайденные пересечения не экстраполируются; малый остаток интерполяции не является точностью FEM в корне.',
          'Временные границы и PR заданы сценарно; исходник РФФИ независимо не проверен.'])
    if final:
        assert len(subjects)==2 and not audit['arithmetic_failures']
        assert all(s['bound_profile'] is not None and len(s['bound_profile']['profile'])==2 for s in subjects)
        assert len(comparison)==6
        assert len(partial)==4
    write(target,audit)
    if pairs:table(HERE/'pair_selection_new_base.csv',pairs)
    if phase_rows:table(HERE/'phase_trajectories.csv',phase_rows)
    if main_rows:table(HERE/'main_results.csv',main_rows)
    if comparison:table(HERE/'scenario_comparison.csv',comparison)
    if timing:table(HERE/'timing_scenarios.csv',timing)
    if timing_uncertainty:table(HERE/'timing_parameter_perturbations.csv',timing_uncertainty)
    if parameters:table(HERE/'parameters.csv',parameters)
    if partial:table(HERE/'ct_partial_intervals.csv',[{k:v for k,v in r.items() if k!='evidence'} for r in partial])
    direct_rows=[];direct_intervals=[]
    for subject in subjects:
        ex=subject['extended']
        for ep in ex['endpoints']:
            for node in ep['curve']:
                direct_rows.append(dict(participant=subject['participant_code'],phase_rr=ep['phase_rr'],
                    volume_factor=node['volume_factor'],V_nominal_ml=node['V_ml'],
                    V_integrated_FEM_ml=node['geometry']['V_integrated_FEM_ml'],
                    integrated_minus_nominal_ml=node['geometry']['integrated_minus_nominal_ml'],
                    F_TT_ohm=node['F_TT_ohm'],target_F0_plus_deltaZ_ohm=ep['target_F0_plus_deltaZ_ohm'],
                    residual_ohm=node['F_TT_ohm']-ep['target_F0_plus_deltaZ_ohm'],
                    diagnostic_zero_limit=node['volume_factor']==0))
        direct_intervals.append(dict(participant=subject['participant_code'],**{k:ex[k] for k in
            ['V_start_ml','V_end_ml','R_start_mm','R_end_mm','DH_ml','A0_ml','A1_ml','status','extrapolation_performed']},
            start_root_count=len(ex['endpoints'][0]['crossings']),end_root_count=len(ex['endpoints'][1]['crossings'])))
    table(HERE/'direct_nodes.csv',direct_rows);table(HERE/'extended_interval_results.csv',direct_intervals)
    write(HERE/'parameters.json',dict(schema='two_lateral_parameter_passport_v1',parameters=parameters,
        contact_geometry=[dict(participant=s['participant_code'],contacts=s['geometry_contacts']) for s in subjects]))
    print('Сохранён',target.name,'участников',len(subjects),'проверок',len(CHECKS),'расхождений',len(audit['arithmetic_failures']))
if __name__=='__main__':main()
