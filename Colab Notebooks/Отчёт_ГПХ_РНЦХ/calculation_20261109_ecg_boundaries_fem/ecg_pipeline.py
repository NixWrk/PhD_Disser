"""Пересчёт по переданным ЭКГ-границам; запись только в новом пакете.

Основной вход — измеренные значения импеданса на собственных границах
каждой записи. Старые доли RR не используются вместо отсутствующих данных.
"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, os, re, subprocess, sys, time
from pathlib import Path
from datetime import datetime
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = HERE.parent / 'calculation_20261109_two_lateral_fem'
OLDER = HERE.parent / 'calculation_20261109_fem_sv'
OUT = HERE / 'exploratory'
PARENT_SHA = '8bf7bf48b9ee549984c9c2836c3c6ad89c753f4de32254ffec2e417b451567a1'

def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream, 'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, data):
    p = Path(p).resolve()
    if not p.is_relative_to(HERE):raise ValueError('Запись за пределами нового пакета')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def table(p, rows):
    if not rows:return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.DictWriter(stream, keys);w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)

def parent():
    p = PARENT/'numeric_audit.json'
    if sha(p) != PARENT_SHA:raise ValueError('Изменён зафиксированный исходный аудит')
    return read(p)

def number(x, name):
    if isinstance(x, bool) or not isinstance(x, (int,float)) or not math.isfinite(x):
        raise ValueError('Нет конечного численного значения: '+name)
    return float(x)

def radius(v):return float(np.cbrt(3000*v/(4*np.pi))) if v > 0 else None

def calculate_endpoints(base, data, scope):
    """Exact 2x2 linear algebra on supplied endpoints, without waveform wrapping."""
    names = data['endpoint_names']
    if len(names) != 2 or len(set(names)) != 2:raise ValueError('Нужны две разные границы')
    y = np.asarray(data['deltaZb_ohm'], dtype=float)
    z = np.asarray(data['deltaZT_ohm'], dtype=float)
    if y.shape != (2,2) or z.shape != (2,) or not np.isfinite(y).all() or not np.isfinite(z).all():
        raise ValueError('deltaZb: endpoint×lateral 2×2; deltaZT: два конечных значения')
    rr = number(data['RR_s'], 'RR_s');ts = number(data['Ts_s'], 'Ts_s')
    if not 0 < ts < rr:raise ValueError('Требуется 0 < длительность электрического интервала < RR')
    pr = data.get('TPR_s')
    if pr is not None:
        pr = number(pr, 'TPR_s')
        if not 0 <= pr < rr:raise ValueError('Требуется 0 ≤ TPR < RR')
    J = np.array(base['sensitivity']['Jb_free']);T = np.array(base['sensitivity']['Jt_free'])
    kv = base['sensitivity']['KV_TT_ohm_per_ml'];v0 = base['inputs']['V0_ml']
    rho0 = np.array(base['inputs']['rho0_ohm_m'])
    u = np.linalg.solve(J, y.T).T
    dv = (z-u@T)/kv;v = v0+dv
    rows = []
    for j,name in enumerate(names):
        rho = rho0.copy();rho[:2] *= np.exp(u[j])
        if not np.isfinite(rho).all() or np.any(rho <= 0):raise ValueError('Неприемлемые фазовые сопротивления')
        rows.append(dict(endpoint=name,deltaZb_ohm=y[j].tolist(),deltaZT_ohm=float(z[j]),
            dlogrho_soft_lung=u[j].tolist(),rho_all_ohm_m=rho.tolist(),sigma_all_S_m=(1/rho).tolist(),
            delta_rho_soft_lung_ohm_m=(rho[:2]-rho0[:2]).tolist(),TT_tissue_term_ohm=float(T@u[j]),
            TT_geometry_remainder_ohm=float(z[j]-T@u[j]),deltaV_ml=float(dv[j]),V_ml=float(v[j]),R_mm=radius(v[j]),
            lateral_equation_residual_ohm=(J@u[j]-y[j]).tolist(),
            TT_equation_residual_ohm=float(T@u[j]+kv*dv[j]-z[j])))
    dh = float(v[0]-v[1]);a0 = dh/2;k = ts/(rr-pr) if pr is not None else None
    mult = 1/(1-k) if k is not None and 0 <= k < 1 else None
    invalid = bool(np.any(v <= 0))
    return dict(scenario_id=scope,endpoint_names=names,endpoints=rows,
        interval=dict(RR_s=rr,Ts_s=ts,TPR_s=pr,k=k,multiplier=mult,DH_ml=dh,A0_ml=a0,
            A1_ml=a0*mult if mult is not None else None,V_start_ml=float(v[0]),V_end_ml=float(v[1]),
            R_start_mm=radius(v[0]),R_end_mm=radius(v[1]),
            value_status='rejected_nonpositive_endpoint_volume' if invalid else 'conditional_endpoint_calculation_not_validated',
            interior_volume_status='not_evaluated_from_two_endpoint_values',
            negative_volume_change=dh<0,outside_initial_5pct_span=bool(np.any(abs(dv)>.05*v0)),
            atrial_status='conditional_electrical_interval_as_Ts_proxy' if mult is not None else 'missing_PR_or_k_outside_0_1',
            mechanical_ejection_interval_measured=False,SV_accepted=False),
        alignment='own_ECG_landmarks_in_sequential_records',periodic_interpolation_used=False,
        CT_phase_targets_used=False,phase_reference=data.get('Rref'),
        measured_timing_per_record=data.get('measured_timing_per_record'),qc=data.get('qc',{}))

def matrix_inventory(base):
    """Select actual checked geometry matrices; no electrical values transferred."""
    source = ROOT/base['evidence']['result'];saved = read(source);job = saved['job'];sub = base['evidence']['subject']
    kernel = ROOT/'MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m'
    if sha(kernel) != saved['identity']['kernel_sha256']:raise ValueError('Изменилось каноническое ядро')
    nodes = []
    for block,g in zip(job['material_blocks'],base['sensitivity']['volume_nodes']):
        nodes.append(dict(id='volume_'+str(g['volume_factor']),volume_factor=g['volume_factor'],
            V_ml=g['V_ml'],V_integrated_FEM_ml=g['geometry']['V_integrated_FEM_ml'],
            kind='matrix',parts_file=block['parts_file'],parts_sha256=block['sha256']))
    cfg = read(PARENT/'exploratory/direct_nodes'/sub/'config.local.json')
    geom = {n['volume_factor']:n['geometry'] for n in base['extended']['endpoints'][0]['curve']}
    for n in cfg['variants']:
        f = n['volume_factor'];nodes.append(dict(id='volume_'+str(f),volume_factor=f,V_ml=f*base['inputs']['V0_ml'],
            V_integrated_FEM_ml=geom[f]['V_integrated_FEM_ml'],kind='matrix',parts_file=n['parts_file'],parts_sha256=n['parts_sha256']))
    for path in sorted((PARENT/'exploratory/additional_geometry'/sub).glob('checked_*/result.json')):
        d=read(path);f=d['variant']['factor'];parts=path.with_name('parts.mat')
        nodes.append(dict(id='volume_'+str(f),volume_factor=f,V_ml=f*base['inputs']['V0_ml'],
            V_integrated_FEM_ml=geom[f]['V_integrated_FEM_ml'],kind='matrix',parts_file=str(parts),parts_sha256=d['parts_sha256']))
    zero=read(PARENT/'exploratory'/f'zero_config_{sub}.json')
    nodes.append(dict(id='volume_zero_limit',volume_factor=0.,V_ml=0.,V_integrated_FEM_ml=0.,
        kind='zero_limit',parts_file=zero['original_CT_parts'],parts_sha256=zero['original_CT_parts_sha256']))
    for node in nodes:
        if sha(node['parts_file']) != node['parts_sha256']:raise ValueError('Изменена материальная матрица')
    if sha(job['cem_file']) != job['cem_sha256']:raise ValueError('Изменены контакты')
    return dict(participant_code=base['participant_code'],primary_record_number=base['record_number'],
        lateral_record_numbers=[r['record_number'] for r in base['multi_size_inputs']],
        cem_file=job['cem_file'],cem_sha256=job['cem_sha256'],case_ids=job['case_ids'],
        nodes=sorted(nodes,key=lambda n:n['volume_factor']),
        evidence=dict(parent_result=source.relative_to(ROOT).as_posix(),parent_result_sha256=sha(source),
            source_subject=sub,kernel_sha256=sha(kernel)))

def initialize():
    a=parent();inventory=[];subjects=[]
    for s in a['subjects']:
        inventory.append(matrix_inventory(s))
        subjects.append(dict(participant_code=s['participant_code'],primary_record_number=s['record_number'],
            lateral_record_numbers=[r['record_number'] for r in s['multi_size_inputs']],
            endpoint_names=['QRS_onset','T_end'],deltaZb_ohm=[[None,None],[None,None]],deltaZT_ohm=[None,None],
            RR_s=None,Ts_s=None,TPR_s=None,
            Rref=dict(landmark='dominant_R_peak',baseline_rule='each_cycle_median_then_own_R_baseline',
                coincides_with_previous_candidate_QRS=None,volume_anchor='static_V0_assigned_to_R_not_absolute_radius_inverse'),
            measured_timing_per_record=[dict(record_number=r['record_number'],ECGRonset_s_from_Rref=None,
                Tend_s_from_Rref=None,TPRpeak_s=None,RR_s=None,annotation_status=None,
                evidence=dict(raw_sha256=r['evidence']['raw_sha256'],raw_source=r['evidence']['raw_source'])) for r in s['multi_size_inputs']],
            qc=dict(endpoint_values_from_actual_samples=None,centering_and_R_baseline_confirmed=None,
                R_peak_reannotation_performed=None,accepted_cycles_per_record=None,notes=[]),
            diagnostic_R_peak_to_T_end=None))
    template=dict(schema='ecg_endpoint_fem_v1',status='awaiting_real_ECG_values',
        parent_audit_sha256=PARENT_SHA,alignment='own_ECG_landmarks_in_sequential_records',
        deltaZb_axis_order=['endpoint','lateral_140_then_60'],
        timing_definition='Ts is electrical interval; TPR is P_peak to R_peak; neither establishes mechanical ejection',subjects=subjects)
    if not (HERE/'ecg_endpoints.template.json').exists():write(HERE/'ecg_endpoints.template.json',template)
    write(OUT/'source_inventory.json',dict(parent_audit_sha256=PARENT_SHA,subjects=inventory))
    print('Подготовлено:',len(inventory),'участника; объёмных матриц',sum(len(s['nodes']) for s in inventory))

def validate_input(payload, bases):
    if payload.get('schema') != 'ecg_endpoint_fem_v1':raise ValueError('Ожидается schema=ecg_endpoint_fem_v1')
    if payload.get('parent_audit_sha256') != PARENT_SHA:raise ValueError('Иная исходная база')
    if payload.get('status') not in ['ready_for_calculation','measured_ECG_candidates']:
        raise ValueError('Ожидаются реальные ЭКГ-входы; шаблон не является расчётным заданием')
    if {s['participant_code'] for s in payload['subjects']} != set(bases):raise ValueError('Нужны У1 и У2')
    for s in payload['subjects']:
        b=bases[s['participant_code']]
        if s['lateral_record_numbers'] != [r['record_number'] for r in b['multi_size_inputs']]:raise ValueError('Неверный порядок боковых записей')
        if s['primary_record_number'] != b['record_number']:raise ValueError('Изменена основная ТТРКГ')
        if s['endpoint_names'] != ['QRS_onset','T_end']:raise ValueError('Основной интервал должен быть QRS_onset→T_end')
        if s.get('qc',{}).get('endpoint_values_from_actual_samples') is not True:raise ValueError('Не подтверждено происхождение endpoint Δz из реальных отсчётов')
        if s.get('qc',{}).get('centering_and_R_baseline_confirmed') is not True:raise ValueError('Не указан способ центрирования/Rbaseline')
        timing=s.get('measured_timing_per_record',[])
        if {r['record_number'] for r in timing} != set(s['lateral_record_numbers']):raise ValueError('Нужны временные паспорта обеих записей')
        for t in timing:
            original=next(r for r in b['multi_size_inputs'] if r['record_number']==t['record_number'])
            if t.get('evidence',{}).get('raw_sha256') != original['evidence']['raw_sha256']:raise ValueError('Хэш записи не совпал')
        primary=next(t for t in timing if t['record_number']==b['record_number'])
        q=number(primary['ECGRonset_s_from_Rref'],'ECGRonset');end=number(primary['Tend_s_from_Rref'],'Tend')
        if not q<0<end:raise ValueError('Для QRS_onset→T_end нужны начало до R и конец после R')
        discrepancy=end-q-number(s['Ts_s'],'Ts_s')
        # Median duration need not equal the difference of separately aggregated landmarks.
        tol=primary.get('duration_consistency_tolerance_s')
        if tol is not None and abs(discrepancy)>number(tol,'duration_consistency_tolerance_s'):
            raise ValueError('Ts не соответствует заявленному допуску согласованности границ')
        calculate_endpoints(b,s,'QRS_onset_to_T_end')

def prepare(input_path):
    payload=read(input_path);a=parent();bases={s['participant_code']:s for s in a['subjects']}
    validate_input(payload,bases)
    if not (OUT/'source_inventory.json').exists():initialize()
    inventory=read(OUT/'source_inventory.json');runid=sha(input_path)[:16];run=OUT/'runs'/runid
    if run.exists():raise FileExistsError('Вход уже подготовлен: '+str(run))
    run.mkdir(parents=True);write(run/'ecg_input.json',payload)
    subjects=[];jobs=[]
    for supplied in payload['subjects']:
        code=supplied['participant_code'];base=bases[code];main=calculate_endpoints(base,supplied,'QRS_onset_to_T_end')
        diag=supplied.get('diagnostic_R_peak_to_T_end')
        if diag is None:
            t=next(r for r in supplied['measured_timing_per_record'] if r['record_number']==base['record_number'])
            diag=dict(endpoint_names=['R_peak','T_end'],deltaZb_ohm=[[0.,0.],supplied['deltaZb_ohm'][1]],
                deltaZT_ohm=[0.,supplied['deltaZT_ohm'][1]],RR_s=supplied['RR_s'],Ts_s=t['Tend_s_from_Rref'],TPR_s=supplied.get('TPR_s'),
                Rref=supplied['Rref'],measured_timing_per_record=supplied['measured_timing_per_record'],
                qc=dict(derived_zero_R_from_confirmed_R_baseline=True))
        rt=calculate_endpoints(base,diag,'R_peak_to_T_end')
        # Shared T_end avoids silently comparing differently processed signals.
        if not np.allclose(main['endpoints'][1]['deltaZb_ohm'],rt['endpoints'][1]['deltaZb_ohm'],atol=1e-12,rtol=0) or abs(main['endpoints'][1]['deltaZT_ohm']-rt['endpoints'][1]['deltaZT_ohm'])>1e-12:
            raise ValueError('Диагностика R→T должна использовать ту же конечную точку')
        if np.max(abs(np.array(rt['endpoints'][0]['deltaZb_ohm'])))>1e-12 or abs(rt['endpoints'][0]['deltaZT_ohm'])>1e-12:raise ValueError('Rbaseline не равен нулю')
        tm=next(t for t in supplied['measured_timing_per_record'] if t['record_number']==base['record_number'])
        subjects.append(dict(participant_code=code,primary_record_number=base['record_number'],inputs=base['inputs'],
            absolute=base['absolute'],sensitivity=base['sensitivity'],scenarios=[main,rt],
            baseline_reestimated=False,interior_trajectory_not_supplied=True,original_RR_trajectory_not_relabelled_as_exact=True,
            timing_aggregation_discrepancy_s=tm['Tend_s_from_Rref']-tm['ECGRonset_s_from_Rref']-supplied['Ts_s'],
            evidence=dict(parent_subject=base['evidence'],ECG_input_sha256=sha(input_path))))
        job=next(j for j in inventory['subjects'] if j['participant_code']==code).copy()
        job.update(endpoints=[dict(endpoint=e['endpoint'],rho_ohm_m=e['rho_all_ohm_m'],deltaZT_ohm=e['deltaZT_ohm']) for e in main['endpoints']],
            F0_ohm=base['absolute']['F0_FEM_ohm'],output=str(run/code/'direct'))
        jobs.append(job)
    electrical=dict(schema='ecg_boundaries_fem_results_v1',status='electrical_endpoints_ready_direct_FEM_pending',
        parent_audit_sha256=PARENT_SHA,input_sha256=sha(input_path),subjects=subjects,CT_phase_targets_used=False,
        scope='conditional_endpoint_calculation_not_validated')
    write(run/'electrical.json',electrical)
    write(run/'fem_config.local.json',dict(root=str(ROOT),threads=2,subjects=jobs))
    write(OUT/'latest_run.json',dict(run_id=runid,path=str(run),input_sha256=sha(input_path)))
    export_tables(run,electrical);report(run,electrical)
    print('Электрический расчёт сохранён:',runid,'; прямые задачи подготовлены, но не запущены.')

def crossings(curve,target):
    roots=[]
    for a,b in zip(curve[:-1],curve[1:]):
        ya=a['Z_t_ohm']-target;yb=b['Z_t_ohm']-target
        if ya*yb<0:
            w=-ya/(yb-ya);v=a['V_ml']+w*(b['V_ml']-a['V_ml'])
            roots.append(dict(V_ml=v,R_mm=radius(v),left_V_ml=a['V_ml'],right_V_ml=b['V_ml'],right_weight=w,
                interpolation_residual_ohm=(1-w)*ya+w*yb,exact_FEM_residual_at_root_ohm=None))
    for n in curve:
        if abs(n['Z_t_ohm']-target)<1e-10:
            roots.append(dict(V_ml=n['V_ml'],R_mm=radius(n['V_ml']),saved_exact_node=True,
                exact_FEM_residual_at_root_ohm=n['Z_t_ohm']-target))
    return roots

def runpath(run_id):
    run=OUT/'runs'/run_id
    if not re.fullmatch('[0-9a-f]{16}',run_id) or not run.is_dir():raise ValueError('Неверный run_id')
    return run

def launch(run_id,code,matlab):
    run=runpath(run_id);cfg=run/'fem_config.local.json';parent()
    if code not in ['У1','У2']:raise ValueError('У1 или У2')
    folder=run/code;folder.mkdir(exist_ok=True)
    for name in ['prefs','temp']:(folder/name).mkdir(exist_ok=True)
    env=dict(os.environ,MATLAB_PREFDIR=str(folder/'prefs'),TEMP=str(folder/'temp'),TMP=str(folder/'temp'))
    quote=lambda p:str(p).replace('\\','/').replace("'","''")
    command=[matlab,'-batch',f"cd('{quote(HERE)}');run_ecg_nodes('{quote(cfg)}','{code}');"]
    state=dict(participant_code=code,status='running',started=time.time(),command=command)
    with (folder/'matlab.log').open('a',encoding='utf-8') as log:
        proc=subprocess.Popen(command,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        state['pid']=proc.pid;write(folder/'process.json',state);rc=proc.wait()
    state.update(status='completed' if rc==0 else 'failed',finished=time.time(),exit_code=rc);write(folder/'process.json',state)
    if rc:raise RuntimeError('Ошибка MATLAB; журнал '+str(folder/'matlab.log'))

def collect(run_id):
    run=runpath(run_id);a=read(run/'electrical.json');cfg=read(run/'fem_config.local.json')
    for s in a['subjects']:
        job=next(j for j in cfg['subjects'] if j['participant_code']==s['participant_code'])
        tasks=[(job,sha(run/'fem_config.local.json'))];nodes=[]
        for done in sorted((run/s['participant_code']/'continuation').glob('*/completed.json')):
            info=read(done)
            if info['parent_config_sha256']!=sha(run/'fem_config.local.json'):raise ValueError('Иная исходная задача продолжения')
            if sha(info['config'])!=info['config_sha256']:raise ValueError('Изменена конфигурация продолжения')
            tasks.append((read(info['config'])['subjects'][0],info['config_sha256']))
        unique={}
        for task,config_hash in tasks:
            for variant in task['nodes']:
                p=Path(task['output'])/(variant['id']+'.json')
                if not p.exists():raise FileNotFoundError('Не завершён прямой узел '+str(p))
                d=read(p)
                if d['identity']['config_sha256'] != config_hash:raise ValueError('Узел относится к другому входу')
                for e in d['answers']:
                    if e['system_checks']['system_relative_residual']>=1e-7 or e['system_checks']['reciprocity_ohm']>=1e-7:raise ValueError('Не пройден численный контроль CEM')
                    key=(e['endpoint'],variant['volume_factor'])
                    if key in unique and abs(unique[key]['Z_t_ohm']-e['Z_t_ohm'])>1e-8:raise ValueError('Противоречивые повторные прямые узлы')
                    unique[key]=dict(**e,V_ml=variant['V_ml'],V_integrated_FEM_ml=variant['V_integrated_FEM_ml'],
                        volume_factor=variant['volume_factor'],evidence=dict(path=str(p),sha256=sha(p)))
        nodes=list(unique.values())
        primary=s['scenarios'][0];endpoints=[]
        for e in primary['endpoints']:
            curve=sorted([n for n in nodes if n['endpoint']==e['endpoint']],key=lambda n:n['V_ml']);target=job['F0_ohm']+e['deltaZT_ohm']
            endpoints.append(dict(endpoint=e['endpoint'],target_ohm=target,curve=curve,crossings=crossings(curve,target),extrapolation_performed=False))
        for scenario in s['scenarios']:
            eps=endpoints if scenario is primary else [dict(endpoint='R_peak',crossings=[dict(V_ml=s['inputs']['V0_ml'],R_mm=s['inputs']['R0_mm'],assigned_static_anchor=True)],curve=[]),endpoints[1]]
            pairs=[]
            for p,q in itertools.product(eps[0]['crossings'],eps[1]['crossings']):
                if min(p['V_ml'],q['V_ml'])<=0:continue
                dh=p['V_ml']-q['V_ml'];mult=scenario['interval']['multiplier']
                pairs.append(dict(V_start_ml=p['V_ml'],V_end_ml=q['V_ml'],DH_ml=dh,A0_ml=dh/2,A1_ml=dh/2*mult if mult is not None else None))
            scenario['extended']=dict(endpoints=eps,solution_combinations=pairs,
                equation='F_interp(V,rho_endpoint)-F_TT(V0,rho0)=measured_endpoint_deltaZT',
                unique_result=pairs[0] if len(pairs)==1 else None,
                status='conditional_interpolated_pair' if len(pairs)==1 else 'no_unique_positive_pair',
                extrapolation_performed=False,absolute_radius_inverse=False)
    a['status']='direct_nodes_complete_not_clinically_validated';write(run/'results.json',a)
    export_tables(run,a);report(run,a);print('Прямые проверки собраны:',run_id)

def export_tables(run,a):
    rows=[];ends=[];direct=[]
    for s in a['subjects']:
        for c in s['scenarios']:
            rows.append(dict(participant=s['participant_code'],scenario=c['scenario_id'],**c['interval'],
                direct_status=c.get('extended',{}).get('status','not_run'),direct_result=c.get('extended',{}).get('unique_result')))
            for e in c['endpoints']:ends.append(dict(participant=s['participant_code'],scenario=c['scenario_id'],**e))
            if c['scenario_id']=='QRS_onset_to_T_end' and 'extended' in c:
                for ep in c['extended']['endpoints']:
                    for n in ep['curve']:direct.append(dict(participant=s['participant_code'],endpoint=ep['endpoint'],
                        volume_factor=n['volume_factor'],V_nominal_ml=n['V_ml'],V_integrated_FEM_ml=n['V_integrated_FEM_ml'],
                        F_TT_ohm=n['Z_t_ohm'],target_F0_plus_deltaZ_ohm=ep['target_ohm'],
                        FEM_residual_to_target_ohm=n['Z_t_ohm']-ep['target_ohm']))
    table(run/'interval_results.csv',rows);table(run/'endpoint_results.csv',ends)
    table(run/'direct_nodes.csv',direct)
    write(run/'parameters.json',dict(parent_audit_sha256=PARENT_SHA,subjects=[dict(participant=s['participant_code'],
        inherited_physical_and_geometric_inputs=s['inputs'],absolute_base=s['absolute'],sensitivity=s['sensitivity'],
        new_timing_and_ECG=[dict(scenario_id=c['scenario_id'],interval=c['interval'],Rref=c['phase_reference'],
            measured_timing_per_record=c['measured_timing_per_record'],QC=c['qc']) for c in s['scenarios']]) for s in a['subjects']]))

def report(run,a):
    lines=['# Расчёт по границам ЭКГ','',
        'Два боковых значения относятся к собственным одноимённым ЭКГ-границам последовательных записей. Это отдельное допущение воспроизводимости; физическая синхронность записей не установлена. Циклическая интерполяция прежней траектории в основном расчёте не применяется.',
        '', 'QRS_onset→T_end — электрический интервал. Его длительность используется как явно заданный заменитель Ts в гипотезе предсердного притока; механическое изгнание по этому признаку не измерено. TPR определён между максимумами P и R. Базовые сопротивления, статический объём, сетка и контакты сохранены из зафиксированного расчёта двух боковых записей.',
        '', '| Участник | Интервал | Ts, с | TPR, с | k | Vнач / Vкон, мл | A0 / A1, мл | Статус |', '|---|---|---|---|---|---|---|---|']
    for s in a['subjects']:
        for c in s['scenarios']:
            r=c['interval'];fmt=lambda v:'—' if v is None else f'{v:.9g}'
            lines.append('| '+' | '.join([s['participant_code'],c['scenario_id'],fmt(r['Ts_s']),fmt(r['TPR_s']),fmt(r['k']),fmt(r['V_start_ml'])+' / '+fmt(r['V_end_ml']),fmt(r['A0_ml'])+' / '+fmt(r['A1_ml']),r['value_status']])+' |')
    lines+=['','По двум конечным значениям нельзя проверить положительность объёма во всём интервале. Траектория между индивидуальными ЭКГ-границами не выдумывается. Значения с V≤0 отвергаются. Отсутствующий прямой корень не экстраполируется. Результаты не являются валидированными УО.','']
    if any('extended' in s['scenarios'][0] for s in a['subjects']):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for s in a['subjects']:
            ex=s['scenarios'][0].get('extended')
            if ex is None:continue
            fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
            for ax,e in zip(axes,ex['endpoints']):
                ax.plot([n['V_ml'] for n in e['curve']],[n['Z_t_ohm']-s['absolute']['F0_FEM_ohm'] for n in e['curve']],'o-')
                ax.axhline(e['target_ohm']-s['absolute']['F0_FEM_ohm'],color='black',linestyle='--')
                ax.set(title=e['endpoint'],xlabel='V, мл');ax.grid(alpha=.25)
            axes[0].set_ylabel('F(V,ρграницы) − F₀, Ом');fig.suptitle(s['participant_code']+': прямая проверка ЭКГ-границ')
            fig.tight_layout();name=s['participant_code']+'_direct.png';fig.savefig(run/name,dpi=150);plt.close(fig)
            lines+=['!['+s['participant_code']+': прямые отклики]('+name+')','']
    (run/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('init')
    p=sub.add_parser('prepare');p.add_argument('input',type=Path)
    p=sub.add_parser('run-fem');p.add_argument('run_id');p.add_argument('participant',choices=['У1','У2']);p.add_argument('--matlab',default='C:/PC/Matlab/2025b/bin/matlab.exe')
    p=sub.add_parser('collect');p.add_argument('run_id')
    args=parser.parse_args()
    if args.command=='init':initialize()
    elif args.command=='prepare':prepare(args.input)
    elif args.command=='run-fem':launch(args.run_id,args.participant,args.matlab)
    else:collect(args.run_id)

if __name__=='__main__':main()
