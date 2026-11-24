"""Read-only adapter of the author's ecg_endpoint_inputs_v1 and nine settings."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from ecg_pipeline import HERE,OUT,PARENT_SHA,read,write,sha,parent,prepare,calculate_endpoints,table

def timing(record,variant=None):
    d=record if variant is None else variant
    return dict(record_number=record['record_number'],ECGRonset_s_from_Rref=d['QRS_onset_relative_s'],
        Tend_s_from_Rref=d['T_end_relative_s'],TPRpeak_s=d['TPR_peak_s'] if variant is None else d['PRpeak_s'],
        RR_s=record['RR_s'],annotation_status=record['annotation_status'],expert_accepted=record['expert_accepted'],
        evidence=dict(raw_sha256=record['source_sha256']),
        bootstrap_interdecile=record['bootstrap_interdecile'])

def normalized_subject(s,records):
    r=[next(x for x in records if x['participant_code']==s['participant_code'] and x['record_number']==rn) for rn in s['record_order']]
    expected_b=[[rec['channels']['lateral']['deltaZ_ohm'][ep] for rec in r] for ep in s['endpoint_names']]
    expected_t=[r[0]['channels']['ttrkg']['deltaZ_ohm'][ep] for ep in s['endpoint_names']]
    if not np.allclose(s['deltaZb_ohm'],expected_b,atol=1e-13,rtol=0) or not np.allclose(s['deltaZT_ohm'],expected_t,atol=1e-13,rtol=0):
        raise ValueError('Сводные конечные значения не совпали с записью')
    return dict(participant_code=s['participant_code'],primary_record_number=s['record_number'],
        lateral_record_numbers=s['record_order'],endpoint_names=s['endpoint_names'],deltaZb_ohm=s['deltaZb_ohm'],
        deltaZT_ohm=s['deltaZT_ohm'],RR_s=s['RR_s'],Ts_s=s['Ts_s'],TPR_s=s['TPR_s'],
        Rref=dict(landmark='dominant_R_peak',baseline_rule='cycle_200_point_median_then_median_R_baseline',
            max_abs_refinement_samples=max(max(abs(v) for v in rec['R_refinement_displacements_samples']) for rec in r),
            original_R_samples_confirmed_within_one_sample=all(max(abs(v) for v in rec['R_refinement_displacements_samples'])<=1 for rec in r),
            volume_anchor='static_V0_assigned_to_R_not_absolute_radius_inverse'),
        measured_timing_per_record=[timing(rec) for rec in r],
        qc=dict(endpoint_values_from_actual_samples=True,centering_and_R_baseline_confirmed=True,
            accepted_cycles_per_record=[rec['n_cycles'] for rec in r],
            expert_accepted=all(rec['expert_accepted'] for rec in r),
            annotation_status=[rec['annotation_status'] for rec in r],
            supplied_boundary_source=s['boundary_source']))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('input',type=Path);args=parser.parse_args()
    raw=args.input.read_bytes();digest=__import__('hashlib').sha256(raw).hexdigest();src=json.loads(raw.decode('utf-8-sig'))
    if src['schema']!='ecg_endpoint_inputs_v1':raise ValueError('Неверная схема авторского файла')
    a=parent();base={s['participant_code']:s for s in a['subjects']};checks=[]
    for r in src['records']:
        for v in [r]+r['algorithm_sensitivity']:
            for channel in v['channels'].values():
                cycles=channel['per_cycle_centered'];rb=float(np.median([c['R_peak'] for c in cycles]))
                for endpoint,delta in channel['deltaZ_ohm'].items():
                    value=float(np.median([c[endpoint] for c in cycles]))-rb
                    if abs(value-delta)>1e-11:raise ValueError('Не воспроизводится центрирование конечной точки')
                    checks.append(abs(value-delta))
    normalized=dict(schema='ecg_endpoint_fem_v1',status='measured_ECG_candidates',parent_audit_sha256=PARENT_SHA,
        source_status=src['status'],source_method=src['method'],author_input_sha256=digest,
        alignment='own_ECG_landmarks_in_sequential_records',subjects=[normalized_subject(s,src['records']) for s in src['subjects']])
    folder=OUT/'author_inputs'/digest;folder.mkdir(parents=True,exist_ok=True)
    snapshot=folder/'author_snapshot.json'
    if snapshot.exists() and snapshot.read_bytes()!=raw:raise ValueError('Нарушена неизменность снимка')
    snapshot.write_bytes(raw)
    path=folder/'normalized.json';write(path,normalized)
    write(folder/'endpoint_arithmetic_check.json',dict(check_count=len(checks),max_error_ohm=max(checks),source_status=src['status'],source_sha256=digest))
    prepare(path);run=Path(read(OUT/'latest_run.json')['path'])
    write(run/'author_source.json',dict(path=str(snapshot),sha256=digest,status=src['status'],method=src['method']))
    rows=[];details=[]
    for main in normalized['subjects']:
        records=[next(r for r in src['records'] if r['participant_code']==main['participant_code'] and r['record_number']==rn) for rn in main['lateral_record_numbers']]
        key=lambda d:(d['qrs_threshold_fraction'],d['pt_smoothing_ms'])
        variants=[{key(v):v for v in r['algorithm_sensitivity']} for r in records]
        if set(variants[0])!=set(variants[1]) or len(variants[0])!=9:raise ValueError('Нужны одинаковые девять настроек обеих записей')
        for k in sorted(variants[0]):
            pair=[v[k] for v in variants];data=copy.deepcopy(main)
            data.update(deltaZb_ohm=[[v['channels']['lateral']['deltaZ_ohm'][ep] for v in pair] for ep in data['endpoint_names']],
                deltaZT_ohm=[pair[0]['channels']['ttrkg']['deltaZ_ohm'][ep] for ep in data['endpoint_names']],
                Ts_s=pair[0]['QT_s'],TPR_s=pair[0]['PRpeak_s'],
                measured_timing_per_record=[timing(r,v) for r,v in zip(records,pair)])
            for scenario in ['QRS_onset_to_T_end','R_peak_to_T_end']:
                dd=copy.deepcopy(data)
                if scenario=='R_peak_to_T_end':dd.update(endpoint_names=['R_peak','T_end'],deltaZb_ohm=[[0.,0.],data['deltaZb_ohm'][1]],deltaZT_ohm=[0.,data['deltaZT_ohm'][1]],Ts_s=pair[0]['T_end_relative_s'])
                calc=calculate_endpoints(base[main['participant_code']],dd,scenario)
                rows.append(dict(participant=main['participant_code'],scenario=scenario,qrs_threshold_fraction=k[0],pt_smoothing_ms=k[1],**calc['interval']))
                details.append(dict(participant=main['participant_code'],qrs_threshold_fraction=k[0],pt_smoothing_ms=k[1],calculation=calc))
    table(run/'algorithm_sensitivity.csv',rows);write(run/'algorithm_sensitivity.json',dict(
        source_sha256=digest,scope='nine_common_algorithm_settings_not_independent_samples_or_confidence_intervals',rows=details))
    print('Авторский вход:',src['status'],'SHA',digest,'; 9 настроек × 2 участника × 2 интервала =',len(rows))

if __name__=='__main__':main()
