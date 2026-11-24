"""Reuse verified signal summaries and own-CT operators; no tissue estimates imported."""
from pathlib import Path
import json, hashlib, csv
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE/'exploratory'
OLD=HERE.parent/'calculation_20261109_scorpion_sv'
BASE=ROOT/'Experiments/scorpion_20261022/derived/exploratory/fem_smart_20261026'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def relative(p):return str(Path(p).resolve().relative_to(ROOT)).replace('\\','/')
def main():
    OUT.mkdir(exist_ok=True)
    for name in ['fem','figures','prefs','temp']:(OUT/name).mkdir(exist_ok=True)
    p=read(OLD/'exploratory/prepared.json')
    sig={k:p[k] for k in ['subjects','phase_rr','filters']}
    sig.update(schema='scorpion_fem_sv_signals_v1',source=relative(OLD/'exploratory/prepared.json'),
       source_sha256=sha(OLD/'exploratory/prepared.json'),tissue_estimates_imported=False,
       sequential_record_reproducibility_is_assumed=True)
    manifests=[]; jobs=[]; grid=[]
    oldjobs=read(OLD/'exploratory/forward_jobs.json')['jobs']
    for sub,info in sig['subjects'].items():
        base=BASE/sub
        source=next(j for j in oldjobs if j['subject']==sub)
        records=info['records'];cases=[]
        for r in records:
            path=ROOT/r['source_relative_path'];actual=sha(path)
            assert actual==r['source_sha256'],(r['record_id'],'raw source changed')
            cases.append(f"L{r['size_mm']}_TT{'2x2' if sub=='nik' or r['size_mm']==140 else '1x1'}")
            r['case_id']=cases[-1]
            manifests.append(dict(subject=sub,kind='measured_signal',path=relative(path),sha256=actual,
                 role='same observed channels and phase ensembles as previous packet; no old tissue/model estimates'))
        for rel,kind in [('electrical/forward.local.json','literature_forward'),
                         ('material_range/scan/results/forward.local.json','specified_material_grid'),
                         ('material_range/heart/results/forward.local.json','sphere_forward'),
                         ('heart_pilot/plan.local.json','geometry_plan'),
                         ('heart_linear_predictions.local.json','prescribed_pulse_not_inversion')]:
            path=base/rel
            manifests.append(dict(subject=sub,kind=kind,path=relative(path),sha256=sha(path),
               role='reuse/audit; not an individually accepted tissue estimate'))
        scan=read(base/'material_range/scan/results/forward.local.json')
        rows=[a for a in scan['answers'] if a['rule']==4096]
        obs=[r['signal']['lateral']['Z0_ohm'] for r in records]
        for point in sorted(set(a['point_id'] for a in rows)):
            selected=[next(a for a in rows if a['point_id']==point and a['case_id']==case) for case in cases]
            pred=[a['transfer_matrix_ohm'][3][2] for a in selected]
            obs=[r['signal']['lateral']['Z0_ohm'] for r in records]
            grid.append(dict(subject=sub,point_id=point,geometry='wholeheart_ct',rho=selected[0]['rho_ohm_m'],
                cases=cases,predicted_ohm=pred,observed_ohm=obs,rmse_ohm=float(np.sqrt(np.mean((np.array(pred)-obs)**2)))))
        blocks=source['material_blocks']
        for b in blocks:
            assert sha(b['parts_file'])==b['sha256']
            manifests.append(dict(subject=sub,kind='sphere_parts',path=relative(b['parts_file']),sha256=b['sha256'],role='direct canonical FEM input'))
        assert sha(source['cem_file'])==source['cem_sha256']
        manifests.append(dict(subject=sub,kind='cem_contacts',path=relative(source['cem_file']),sha256=source['cem_sha256'],role='same montage, own drive'))
        for heart in [1.35,4.648809057547718]:
            jobs.append(dict(id=f'{sub}_F2_H{heart:.6g}',subject=sub,case_ids=cases,
                record_ids=[r['record_id'] for r in records],observed_lateral_ohm=obs,
                cem_file=source['cem_file'],cem_sha256=source['cem_sha256'],material_blocks=blocks,
                sphere=info['sphere'],rho_fixed_ohm_m=[2.5,7,48.09767352557847,heart,23.040605218284004],
                free_materials_one_based=[1,2],initial_rho_ohm_m=([2.36923,12] if heart==1.35 else [2.5,10]) if sub=='nik' else [2.1,2.1],
                initial_source='FEM fit before sparse-SVD serialization failure; see matlab.log' if sub=='nik' and heart==1.35 else 'declared interior seed, not CT target',
                lower_rho_ohm_m=[2,2],upper_rho_ohm_m=[3,12],max_function_evaluations=12,
                max_iterations=10,phase_control_rr=[.1,.4],fat_pulse_fixed_zero_assumption=True,
                heart_pulse_fixed_zero_assumption=True))
    write(OUT/'signals.json',sig)
    write(OUT/'source_inventory.json',manifests)
    write(OUT/'saved_grid_comparison.json',grid)
    write(OUT/'jobs.json',dict(root=str(ROOT),output=str(OUT/'fem'),signals_file=str(OUT/'signals.json'),threads=2,jobs=jobs))
    with (HERE/'saved_grid_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['subject','point_id','geometry','rho','rmse_ohm','predicted_ohm','observed_ohm']);w.writeheader()
        for r in grid:w.writerow({k:r[k] for k in w.fieldnames})
    print('Prepared',len(jobs),'FEM jobs;',len(manifests),'hashed sources; no DiskModel input')
if __name__=='__main__':main()
