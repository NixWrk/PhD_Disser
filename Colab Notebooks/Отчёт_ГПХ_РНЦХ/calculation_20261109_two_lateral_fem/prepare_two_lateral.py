"""Выбор двух отведений и подготовка самостоятельной абсолютной обратной задачи."""
from pathlib import Path
from itertools import combinations
import copy,csv,hashlib,json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=HERE.parent/'calculation_20261109_fem_sv'
OUT=HERE/'exploratory'
ALIASES={'nik':'У1','georg':'У2'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def table(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pair_metrics(J,z):
    A=np.asarray(J,dtype=float);z=np.asarray(z,dtype=float)
    relative=A/z[:,None]
    norms=np.linalg.norm(relative,axis=0)
    normalized=relative/norms
    return dict(rank=int(np.linalg.matrix_rank(A)),condition_raw=float(np.linalg.cond(A)),
        condition_relative=float(np.linalg.cond(relative)),condition_normalized=float(np.linalg.cond(normalized)),
        smallest_singular_relative=float(np.linalg.svd(relative,compute_uv=False)[-1]),
        column_norm_soft=float(norms[0]),column_norm_lung=float(norms[1]),
        determinant=float(np.linalg.det(A)))
def main():
    for d in [OUT,OUT/'fem',OUT/'prefs',OUT/'temp',OUT/'direct_nodes',OUT/'figures']:d.mkdir(parents=True,exist_ok=True)
    cfg=read(OLD/'exploratory/jobs.json');signals=read(OLD/'exploratory/signals.json')
    signals_all=copy.deepcopy(signals);selected_jobs=[];pairs=[];selection=[];sources=[]
    for p in [OLD/'exploratory/jobs.json',OLD/'exploratory/signals.json',ROOT/'MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m']:
        sources.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)))
    for sub,code in ALIASES.items():
        prior=OLD/'exploratory/fem'/f'{sub}_F2_H1.35.json'
        d=read(prior);sources.append(dict(path=prior.relative_to(ROOT).as_posix(),sha256=sha(prior)))
        rec=signals['subjects'][sub]['records'];J=np.array([x['J_b_logrho'][:2] for x in d['fit']['baseline']])
        z=np.array([r['signal']['lateral']['Z0_ohm'] for r in rec]);local=[]
        for ii in combinations(range(len(rec)),2):
            a,b=ii;m=pair_metrics(J[list(ii)],z[list(ii)])
            row=dict(participant=code,record_a=rec[a]['record_id'].split('-')[-1],record_b=rec[b]['record_id'].split('-')[-1],
                size_a_mm=rec[a]['size_mm'],size_b_mm=rec[b]['size_mm'],**m,
                J_a_soft=J[a,0],J_a_lung=J[a,1],J_b_soft=J[b,0],J_b_lung=J[b,1],
                source_state='prior_multiple_record_baseline_not_two_record_estimate')
            local.append((ii,row))
        local.sort(key=lambda p:(p[1]['rank']!=2,p[1]['condition_normalized']))
        ii=local[0][0]
        for k,(_,row) in enumerate(local,1):row['rank_order']=k;row['selected']=k==1;pairs.append(row)
        selected=[rec[i] for i in ii]
        signals['subjects'][sub]['records']=selected
        job=copy.deepcopy(next(j for j in cfg['jobs'] if j['subject']==sub and abs(j['rho_fixed_ohm_m'][3]-1.35)<1e-9))
        job['id']=f'{sub}_two_lateral_H1.35';job['participant_code']=code
        job['candidate_case_ids']=job['case_ids'][:]
        job['candidate_record_ids']=job['record_ids'][:]
        job['candidate_observed_lateral_ohm']=job['observed_lateral_ohm'][:]
        job['case_ids']=[job['case_ids'][i] for i in ii]
        job['record_ids']=[r['record_id'] for r in selected]
        job['observed_lateral_ohm']=z[list(ii)].tolist()
        job['initial_rho_ohm_m']=[2.5,7.0]
        job['initial_source']='Заданная начальная точка; предыдущие оценки 3/5 записей не являются новой базой'
        job['lower_rho_ohm_m']=[.1,.1];job['upper_rho_ohm_m']=[100,100]
        job['max_function_evaluations']=40;job['max_iterations']=30
        job['bound_source']='MATLAB_TRKG4_real_subjects/AGENTS.md: технические пределы 0,1–100 Ом·м'
        job['primary_record_id']=selected[0]['record_id']
        selected_jobs.append(job)
        selection.append(dict(participant=code,indices_zero_based=list(ii),selected_records=job['record_ids'],
            selected_cases=job['case_ids'],prior_rho_ohm_m=d['fit']['rho_ohm_m'],
            metric=local[0][1],evidence=dict(prior_file=prior.relative_to(ROOT).as_posix(),sha256=sha(prior))))
    table(HERE/'pair_selection_prior.csv',pairs)
    write(OUT/'pair_selection_prior.json',dict(
        normalization='A=diag(1/Zb_measured) J_logrho; B=A diag(1/||A_column||_2); criterion=min cond2(B) among rank-two pairs',
        limitation='Нормировка используется для выбора геометрически различающихся строк; не является установленной моделью шума и не заменяет абсолютные чувствительности.',
        target_CT_used=False,sequential_reproducibility_assumed=True,selections=selection,pairs=pairs))
    write(OUT/'signals.json',signals);write(OUT/'signals_all_candidates.json',signals_all)
    cfg.update(output=str(OUT/'fem'),signals_file=str(OUT/'signals.json'),jobs=selected_jobs,threads=2)
    write(OUT/'jobs.json',cfg);write(OUT/'source_register.json',sources)
    for job in selected_jobs:
        one=copy.deepcopy(cfg);one['jobs']=[job]
        write(OUT/f"jobs_{job['subject']}.json",one)
    print('Подготовлены две независимые задачи; все пары сохранены; КТ-фазовые цели не читались.')
if __name__=='__main__':main()
