"""Сборка неизменяемого аудита из завершённых расчётов; FEM не запускается."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import hashlib, json, math, shutil
import numpy as np
from ecg_pipeline import HERE, ROOT, PARENT, PARENT_SHA, read, write, sha, table, parent

RUN_ID = '3989b7ee17beb5a0'
FINAL_INPUT_SHA = '5c519a25fd8dfacba496253cebf572e2d12549e325f01aa73201c86ae4a64d6e'
RUN = HERE / 'exploratory/runs' / RUN_ID

def relative(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()

def main():
    target=HERE/'numeric_audit.json'
    if target.exists():raise FileExistsError('Итоговый аудит уже зафиксирован; перезапись запрещена')
    source=HERE/'ecg_endpoint_inputs.json'
    assert sha(source)==FINAL_INPUT_SHA
    author=read(source);assert author['status']=='algorithmic_visual_QC'
    equality=read(RUN/'qc_update_equivalence.json')
    assert equality['final_author_input_sha256']==FINAL_INPUT_SHA and equality['failed_count']==0 and equality['check_count']==320
    verification=read(RUN/'verification.json');assert verification['failed_count']==0 and verification['check_count']==203
    a=read(RUN/'results.json');bases={s['participant_code']:s for s in parent()['subjects']}
    variation=read(RUN/'algorithm_sensitivity.json')['rows']
    final_snapshot=HERE/'exploratory/author_inputs'/FINAL_INPUT_SHA/'author_snapshot.json'
    final_snapshot.parent.mkdir(parents=True,exist_ok=True)
    if final_snapshot.exists():assert sha(final_snapshot)==FINAL_INPUT_SHA
    else:final_snapshot.write_bytes(source.read_bytes())
    for code in ['У1','У2']:assert read(RUN/code/'process.json')['status']=='completed'
    assert (RUN/'У1/continuation/40d7724f33/completed.json').exists()

    subjects=[];range_rows=[];root_rows=[];parameter_rows=[]
    for old in a['subjects']:
        code=old['participant_code'];base=bases[code]
        supplied=next(s for s in author['subjects'] if s['participant_code']==code)
        records=[deepcopy(next(r for r in author['records'] if r['participant_code']==code and r['record_number']==n)) for n in supplied['record_order']]
        primary=records[0]
        maincase=deepcopy(old['scenarios'][0]);secondary=deepcopy(old['scenarios'][1])
        def refresh_qc(case):
            case['qc']['annotation_status']=[r['annotation_status'] for r in records]
            case['qc']['input_status']=author['status'];case['qc']['expert_accepted']=False
            case['qc']['final_author_input_sha256']=FINAL_INPUT_SHA
            for t in case['measured_timing_per_record']:
                r=next(r for r in records if r['record_number']==t['record_number'])
                t['annotation_status']=r['annotation_status']
            case['interval']['PR_s']=case['interval']['TPR_s']
            i=case['interval'];i['status']=i['value_status']
            i['Ts_PR_scenarios_not_measured']=False
            i['Ts_mechanically_measured']=False
            i['Ts_is_measured_electrical_proxy']=True
            i['A1_sensitivity_at_fixed_A0_ml_per_s']={
                'Ts':i['A0_ml']/((i['RR_s']-i['TPR_s'])*(1-i['k'])**2),
                'TPR':i['A0_ml']*i['Ts_s']/((i['RR_s']-i['TPR_s'])**2*(1-i['k'])**2)}
        refresh_qc(maincase);refresh_qc(secondary)
        inp=deepcopy(old['inputs'])
        historical_phase=inp['phase_origin'];historical_pulse_max=inp['pulse_log_linearization_max_abs_by_material']
        inp['phase_origin']='dominant_R_peak_confirmed_within_one_sample_algorithmic_visual_QC'
        inp['pulse_log_linearization_max_abs_by_material']=np.max(np.abs([e['dlogrho_soft_lung'] for e in maincase['endpoints']]),axis=0).tolist()
        inp['input_sha256']=FINAL_INPUT_SHA
        inp['endpoint_names']=supplied['endpoint_names'];inp['deltaZb_ohm']=supplied['deltaZb_ohm'];inp['deltaZT_ohm']=supplied['deltaZT_ohm']
        inp['baseline_reestimated']=False;inp['endpoint_alignment']='own_ECG_landmarks_in_sequential_records'
        phases=[]
        for j,e in enumerate(maincase['endpoints']):
            p=deepcopy(e);t=primary['QRS_onset_relative_s'] if j==0 else primary['T_end_relative_s']
            p.update(phase_rr=t/primary['RR_s'],time_since_R_peak_s=t,
                phase_rr_scope='primary_record_only_not_common_phase_of_two_lateral_records',
                deltaZ_TT_ohm=e['deltaZT_ohm'],deltaZ_both_lateral_ohm=e['deltaZb_ohm'],
                rho_soft_lung_ohm_m=e['rho_all_ohm_m'][:2],
                delta_sigma_all_S_m=(np.array(e['sigma_all_S_m'])-inp['sigma0_S_m']).tolist(),
                TT_tissue_terms_ohm=(np.array(e['dlogrho_soft_lung'])*old['sensitivity']['Jt_free']).tolist(),
                TT_tissue_sum_ohm=e['TT_tissue_term_ohm'],lateral_linear_residual_ohm=e['lateral_equation_residual_ohm'])
            phases.append(p)
        ext=maincase['extended'];ext['A0_ml']=None;ext['A1_ml']=None
        ext['piecewise_linear_interpolation']=True
        ext['zero_volume_is_diagnostic_limit']=True
        ext['global_nonexistence_proven']=False
        ext['conclusion_scope']='no_positive_pair_in_checked_piecewise_linear_volume_curve_at_linear_endpoint_rho'
        direct_diagnostics=[]
        for ep in ext['endpoints']:
            curve=ep['curve'];target_z=ep['target_ohm']
            ep['volume_factor_range']=[min(n['volume_factor'] for n in curve),max(n['volume_factor'] for n in curve)]
            ep['volume_ml_range']=[min(n['V_ml'] for n in curve),max(n['V_ml'] for n in curve)]
            ep['F_TT_ohm_range']=[min(n['Z_t_ohm'] for n in curve),max(n['Z_t_ohm'] for n in curve)]
            nearest=min(curve,key=lambda n:abs(n['Z_t_ohm']-target_z))
            ep['closest_saved_node']={k:nearest[k] for k in ['V_ml','volume_factor','Z_t_ohm']}
            ep['closest_saved_node']['residual_ohm']=nearest['Z_t_ohm']-target_z
            ep['additional_exact_nodes']=[dict(V_ml=n['V_ml'],volume_factor=n['volume_factor'],F_TT_ohm=n['Z_t_ohm'],
                residual_to_target_ohm=n['Z_t_ohm']-target_z,evidence=n['evidence']) for n in curve if 'continuation' in n['evidence']['path']]
            z0=next(n for n in curve if n['volume_factor']==1)
            endpoint=next(e for e in phases if e['endpoint']==ep['endpoint'])
            db=np.array([z0['Z_b_ohm'],z0['second_lateral_at_V0']['Z_b_ohm']])-old['absolute']['Zb_FEM_ohm']
            direct_diagnostics.append(dict(endpoint=ep['endpoint'],V_ml=inp['V0_ml'],
                measured_deltaZb_ohm=endpoint['deltaZb_ohm'],direct_deltaZb_at_fixed_V0_ohm=db.tolist(),
                residual_to_measured_deltaZb_ohm=(db-endpoint['deltaZb_ohm']).tolist(),
                direct_deltaZT_at_fixed_V0_ohm=z0['Z_t_ohm']-old['absolute']['F0_FEM_ohm'],
                linear_TT_material_term_ohm=endpoint['TT_tissue_term_ohm'],
                direct_minus_linear_TT_material_ohm=z0['Z_t_ohm']-old['absolute']['F0_FEM_ohm']-endpoint['TT_tissue_term_ohm']))
            root_rows.append(dict(participant=code,endpoint=ep['endpoint'],target_ohm=target_z,
                Fmin_ohm=ep['F_TT_ohm_range'][0],Fmax_ohm=ep['F_TT_ohm_range'][1],
                factor_min=ep['volume_factor_range'][0],factor_max=ep['volume_factor_range'][1],
                roots_ml=[v['V_ml'] for v in ep['crossings']],brackets=ep['crossings'],
                extra_exact_nodes=ep['additional_exact_nodes']))
        alg=[]
        for v in variation:
            if v['participant']!=code:continue
            d=deepcopy(v);refresh_qc(d['calculation']);alg.append(d)
        ranges=[]
        for scenario in ['QRS_onset_to_T_end','R_peak_to_T_end']:
            rows=[d['calculation']['interval'] for d in alg if d['calculation']['scenario_id']==scenario]
            assert len(rows)==9
            ranges.append(dict(scenario_id=scenario,n_settings=9,confidence_interval=False,
                **{k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in ['A0_ml','A1_ml','k','Ts_s','TPR_s','V_start_ml','V_end_ml']},
                nonpositive_volume_count=sum(r['V_start_ml']<=0 or r['V_end_ml']<=0 for r in rows)))
            range_rows.append(dict(participant=code,**ranges[-1]))
        subject=dict(participant_code=code,record_number=base['record_number'],record_label=f"{code}, запись {base['record_number']}",
            inputs=inp,absolute=deepcopy(old['absolute']),sensitivity=deepcopy(old['sensitivity']),
            phases=phases,interval=maincase['interval'],extended=ext,
            secondary_R_peak_to_T_end=secondary,algorithm_sensitivity=dict(ranges=ranges,rows=alg),
            lateral_nonlinearity_at_fixed_V0=direct_diagnostics,
            multi_size_inputs=base['multi_size_inputs'],geometry_contacts=base['geometry_contacts'],
            measured_timing_per_record=maincase['measured_timing_per_record'],
            ecg_records=records,alignment=maincase['alignment'],periodic_interpolation_used=False,
            baseline_reestimated=False,interior_trajectory_evaluated=False,CT_phase_targets_used=False,
            ct_reference=dict(value_ml=None,error_ml=None,error_percent=None,
                status='no_matched_CT_reference_for_new_electrical_endpoint_pair',
                historical_partial_intervals_not_recomputed=True,CT_signal_synchronous=False),
            evidence=dict(parent_subject=base['evidence'],parent_audit_sha256=PARENT_SHA,
                source_result=relative(RUN/'results.json'),source_result_sha256=sha(RUN/'results.json'),
                initial_normalized_input_sha256=a['input_sha256'],final_author_input_sha256=FINAL_INPUT_SHA,
                inherited_historical_phase_origin=historical_phase,inherited_historical_pulse_max=historical_pulse_max))
        subjects.append(subject)
        for k,value in inp.items():
            if isinstance(value,dict):continue
            unit='Ом·м' if 'ohm_m' in k else 'См/м' if 'S_m' in k else 'мл' if k.endswith('_ml') else 'мм' if k.endswith('_mm') else 'Гц' if k.endswith('_hz') else 'с' if k.endswith('_s') else '1'
            parameter_rows.append(dict(participant=code,category='physical_and_geometry',parameter=k,value=value,unit=unit,
                source='new ECG endpoints' if k in ['phase_origin','input_sha256','endpoint_names','deltaZb_ohm','deltaZT_ohm','pulse_log_linearization_max_abs_by_material'] else 'unchanged parent numeric_audit',
                role='fixed_in_current_calculation'))
        for scenario in [maincase,secondary]:
            for k in ['RR_s','Ts_s','TPR_s','k','multiplier']:
                parameter_rows.append(dict(participant=code,category=scenario['scenario_id'],parameter=k,value=scenario['interval'][k],unit='с' if k.endswith('_s') else '1',source='actual ECG endpoint input',role='measured_electrical_or_derived_not_mechanical'))
    limitations=[
        'QRS_onset–T_end характеризует электрический интервал; механическое изгнание не измерено. В A1 его длительность принята вместо Ts как проверяемая гипотеза.',
        'TPR измерен между пиками P и R. Это выбранная реализация определения, а не клинический интервал от начала P до начала QRS.',
        'Боковые записи последовательные. Объединяются собственные одноимённые ЭКГ-границы при допущении воспроизводимости состояния; общей физической синхронности нет.',
        'V0 статической сферы присвоен R. Абсолютный радиус по измеренному ZТТ не определялся; абсолютное расхождение FEM и измерений сохранено.',
        'Линейная оценка использует пульсовые изменения мягких тканей и единого лёгочного компартмента. Динамическое влияние сердца на боковые сигналы в основной обратной задаче принято нулевым.',
        'Базовое сопротивление лёгочного компартмента находится у верхнего технического предела 100 Ом·м; невязки абсолютных боковых сигналов сохраняются.',
        'При У1 положительные конечные объёмы линеаризованного расчёта не подтверждены парой пересечений прямой модели. При У2 конечный линейный объём отрицателен.',
        'Отсутствие пересечения установлено для кусочно-линейной кривой по сохранённым узлам и заданным конечным сопротивлениям. Глобальное отсутствие решений непрерывной нелинейной задачи не доказано.',
        'По двум конечным значениям положительность объёма внутри всего интервала не проверена. Согласованного КТ-референса для новых пар границ в этом расчёте нет.',
        'Девять настроек порога и сглаживания показывают условную алгоритмическую чувствительность, не доверительный интервал и не полную погрешность метода.'
    ]
    audit=dict(schema='numeric_audit_ecg_boundaries_fem_v1',status='final_frozen',
        created=datetime.now().astimezone().isoformat(timespec='seconds'),run_id=RUN_ID,
        input_sha256=FINAL_INPUT_SHA,input_status=author['status'],parent_audit_sha256=PARENT_SHA,
        compatible_core='subjects[].inputs/absolute/sensitivity/phases/interval/extended; phases are named ECG endpoints',
        subjects=subjects,method=author['method'],
        equations=dict(lateral='deltaZb=Jb*eta; eta=delta(log(rho_soft),log(rho_lung))',
            TT='deltaZT=Jt*eta+KV*deltaV',rho='rho=rho0*exp(eta)',V='V=V0+deltaV',
            DH='V_start-V_end',A0='DH/2',k='Ts/(RR-TPR)',A1='A0/(1-k), 0<=k<1',
            direct='F_interp(V,rho_endpoint)=F_TT(V0,rho0)+measured_endpoint_deltaZT'),
        numerical_controls=dict(material_derivative='canonical analytic adjoint derivative with respect to log rho; no finite-difference eta step',
            sphere_q_main=4096,sphere_q_geometry_comparison=1024,threads_per_process=2,
            new_absolute_optimization=False,base_optimization_inherited=True,
            direct_node_files=22,primary_direct_endpoint_answers=44,additional_second_lateral_answers_at_V0=4,
            relative_system_residual_limit=1e-7,reciprocity_limit_ohm=1e-7,
            exact_root_residual_distinct_from_interpolation_residual=True),
        verification=dict(arithmetic_and_direct=verification,numerical_input_equivalence=equality,
            scope='internal_checks_not_physiological_validation'),limitations=limitations,
        evidence=dict(parent_audit=relative(PARENT/'numeric_audit.json'),final_author_input=relative(source),
            final_author_snapshot=relative(final_snapshot),initial_author_snapshot=read(RUN/'author_source.json'),
            normalized_input=relative(RUN/'ecg_input.json'),normalized_input_sha256=sha(RUN/'ecg_input.json'),
            run_results=relative(RUN/'results.json'),run_results_sha256=sha(RUN/'results.json'),
            direct_config=relative(RUN/'fem_config.local.json'),direct_config_sha256=sha(RUN/'fem_config.local.json'),
            driver_sha256=sha(HERE/'run_ecg_nodes.m'),pipeline_sha256=sha(HERE/'ecg_pipeline.py'),
            RFBR_and_ECG_independent_review=relative(HERE/'ecg_evidence_review.md'),
            RFBR_and_ECG_review_sha256=sha(HERE/'ecg_evidence_review.md')))
    # Check the complete object before the immutable file is written.
    assert all(s['extended']['unique_result'] is None for s in subjects)
    assert all(not s['interval']['SV_accepted'] for s in subjects)
    assert sum(len(s['algorithm_sensitivity']['rows']) for s in subjects)==36
    assert len(subjects[0]['extended']['endpoints'][0]['crossings'])==1
    assert not subjects[0]['extended']['endpoints'][1]['crossings']
    assert all(not e['crossings'] for e in subjects[1]['extended']['endpoints'])
    assert subjects[1]['interval']['V_end_ml']<0
    assert sha(source)==FINAL_INPUT_SHA and sha(PARENT/'numeric_audit.json')==PARENT_SHA
    json.dumps(audit,allow_nan=False)
    for name in ['interval_results.csv','endpoint_results.csv','algorithm_sensitivity.csv','direct_nodes.csv','У1_direct.png','У2_direct.png']:
        shutil.copyfile(RUN/name,HERE/name)
    table(HERE/'direct_roots.csv',root_rows);table(HERE/'algorithm_ranges.csv',range_rows);table(HERE/'parameters.csv',parameter_rows)
    write(HERE/'parameters.json',dict(input_sha256=FINAL_INPUT_SHA,parent_audit_sha256=PARENT_SHA,
        subjects=[{k:s[k] for k in ['participant_code','inputs','absolute','sensitivity','geometry_contacts','measured_timing_per_record']} for s in subjects],
        numerical_controls=audit['numerical_controls']))
    write(target,audit)
    digest=sha(target);(HERE/'numeric_audit.sha256').write_text(digest+'  numeric_audit.json\n',encoding='utf-8')
    print('FINAL',target,'\nSHA256',digest,'\nSCHEMA',audit['schema'])

if __name__=='__main__':main()
