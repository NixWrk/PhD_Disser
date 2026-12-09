"""Upper lung limits 12 and 30 ohm m, original DC/CEM array-pair experiment.

Run sequentially with python -B fem_pair_limits.py prepare, run, verify.
The manifest pins the cap-17 inputs and all source caches. The original
100+140 states are replays at each limit. For each new pair only its two
residuals and lung sensitivities enter the search in log resistivity.
"""
import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from fem_pairs import HERE, MODELS, PIPE, PRIVATE, ROOT, IDS, PAIRS
from fem_pairs import fieldkey, read, relative, rows, sha, write

OLD = PRIVATE / 'model_families/array_pairs/fem_pairs'
WORK = OLD.with_name('fem_pair_limits')
CAPS = (12, 30)
SIZES = (100, 140, 200)
TI = ('soft', 'lung', 'bone', 'heart', 'fat')
HISTORY = ('fem60', 'sequential_lung', 'sequential_lung/bounded',
           'model_families/fem', 'model_families/array_pairs/fem_pairs')
MANIFEST = WORK / 'manifest.local.json'


def check_field(row, sources):
    path = Path(row['source'])
    assert sha(path) == row['source_sha256'], path
    actual = read(path)
    for k in ('id', 'size_mm', 'rho_ohm_m', 'Z_ohm', 'J_logrho_ohm', 'qc'):
        assert actual[k] == row[k], (path, k)
    family = 'extended' if row['size_mm'] == 200 else 'small'
    assert row['family'] == actual.get('family', family) == family
    assert row['id'] == 'right_L' + str(row['size_mm'])
    src = sources[family]
    assert actual.get('plan_sha256', src['plan_sha256']) == src['plan_sha256']
    assert len(row['rho_ohm_m']) == len(row['J_logrho_ohm']) == 5
    assert all(v > 0 and math.isfinite(v) for v in row['rho_ohm_m'])
    assert all(math.isfinite(v) for v in [row['Z_ohm'], *row['J_logrho_ohm']])
    qc = row['qc']
    assert abs(qc['system_relative_residual']) < 1e-7 and abs(qc['reciprocity_ohm']) < 1e-7


def basis(sources):
    for src in sources.values():
        plan = read(src['plan'])
        for path, digest in [(src['plan'], src['plan_sha256']), (plan['mesh_path'], src['mesh_sha256']),
                             (src['shared_file'], src['shared_sha256']), (src['contacts_file'], src['contacts_sha256'])]:
            assert sha(path) == digest, path


def prepare():
    if MANIFEST.exists():
        raise FileExistsError('Prepared manifest exists. Use run or verify.')
    previous = read(OLD/'manifest.local.json')
    paths = [HERE/name for name in ('fem_pairs.py', 'fem_pairs.m', 'fem_pairs.csv',
                                     'fem_pairs_fields.csv', 'fem_pairs_profile.csv')]
    paths += [MODELS/'comparison.csv', MODELS/'compare_methods.py', MODELS/'fem/fem_fields.csv',
              MODELS/'fem/fem_inputs.csv', MODELS.parent.parent/'inspiration_windows_20261119.csv',
              MODELS.parent.parent/'pulse_levels_20261119.csv']
    assert sha(paths[-2]) == previous['windows_sha256']
    assert sha(HERE/'fem_pairs.py') == previous['python_sha256']
    assert sha(HERE/'fem_pairs.m') == previous['matlab_sha256']
    assert sha(PIPE/'src/trkg4_lateral_cem_response.m') == previous['kernel_sha256']
    assert sha(PIPE/'configs/tissue_literature_v2.json') == previous['registry_sha256']
    inputs = rows(MODELS/'fem/fem_inputs.csv')
    fields = rows(MODELS/'fem/fem_fields.csv')
    comparison = rows(MODELS/'comparison.csv')
    levels = {(r['participant'], r['posture'], int(r['size_mm'])): float(r['ch1_median_Z_ohm'])
              for r in rows(paths[-1]) if r['pair'] == 'back_arm' and r['window'] == 'inspiration_candidate'}
    manifests = {}
    for folder in HISTORY:
        path = PRIVATE/folder/'manifest.local.json'
        paths.append(path)
        manifests[folder] = read(path)
        for k in ('kernel_sha256', 'windows_sha256', 'registry_sha256'):
            assert manifests[folder][k] == previous[k]
    jobs = []
    for job in previous['jobs']:
        u, sources = job['participant'], job['sources']
        basis(sources)
        known = {}
        for folder, m in manifests.items():
            src_job, = [j for j in m['jobs'] if j['participant'] == u]
            assert sources == src_job['sources']
            path = PRIVATE/folder/u/'cache.local.json'
            paths.append(path)
            cache = read(path)
            assert cache['manifest_sha256'] == sha(PRIVATE/folder/'manifest.local.json')
            for r in cache['rows']:
                rr = r['rho_ohm_m']
                if not any(rr[0] == s['rho_fixed'][0] and rr[2:] == s['rho_fixed'][2:]
                           and s['lower'] <= rr[1] <= max(CAPS) for s in job['states']):
                    continue
                check_field(r, sources)
                key = fieldkey(r)
                if key in known:
                    assert all(r[k] == known[key][k] for k in ('Z_ohm', 'J_logrho_ohm'))
                known[key] = r
        states = []
        imports = {}
        for old in job['states']:
            model, pose, rho = old['model'], old['posture'], old['rho_fixed']
            inp, = [r for r in inputs if (r['model_family'],r['participant'],r['posture']) == (model,u,pose)]
            fixed = [float(inp['rho_lung_reference_ohm_m'] if t == 'lung' else inp['rho_'+t+'_ohm_m']) for t in TI]
            assert rho == fixed and old['lower'] == float(inp['lung_lower_ohm_m']) == rho[0]
            assert old['calibration_source'] == inp['calibration_source']
            stage1 = rho[0] if model != 'pure_fem_separate_q' else float(inp['calibration_multiplier'])
            assert abs(old['stage1_parameter'] - stage1) < 1e-14
            obs = {o['size_mm']: o['measured_Z_ohm'] for o in old['observations']}
            assert obs == {s:levels[u,pose,s] for s in (60,*SIZES)}
            anchor = old['anchor']
            check_field(anchor, sources)
            assert anchor['size_mm'] == 60 and anchor['rho_ohm_m'] == rho
            assert anchor['Z_ohm'] == float(inp['fem60_at_r0_ohm'])
            for k, r in known.items():
                rr = r['rho_ohm_m']
                if rr[0] == rho[0] and rr[2:] == rho[2:] and rho[0] <= rr[1] <= max(CAPS):
                    imports[k] = r
            for cap in CAPS:
                ref, = [r for r in comparison if (r['model'],r['participant'],r['posture'],float(r['lung_upper_ohm_m'])) == (model,u,pose,cap)]
                q = float(ref['rho_lung_ohm_m'])
                assert ref['family'] == old['family'] and float(ref['lung_lower_ohm_m']) == rho[0] <= q <= cap
                v = rho.copy()
                v[1] = q
                preds = []
                for size in SIZES:
                    fam = 'extended' if size == 200 else 'small'
                    r = imports[fam,size,tuple(v)]
                    f, = [f for f in fields if (f['model_family'],f['participant'],f['posture'],float(f['lung_upper_ohm_m']),int(f['size_mm'])) == (model,u,pose,cap,size)]
                    assert float(f['predicted_Z_ohm']) == r['Z_ohm'] and float(f['measured_Z_ohm']) == obs[size]
                    assert [float(f['j_'+t+'_ohm']) for t in TI] == r['J_logrho_ohm']
                    assert f['solve_sha256'] == r['source_sha256'] and f['field_is_exact_FEM'] == 'True'
                    for k in ('mesh_sha256','contacts_sha256','shared_sha256'):
                        assert f[k] == sources[fam][k]
                    preds.append(r)
                e = [r['Z_ohm']-obs[r['size_mm']] for r in preds]
                sse = e[0]**2 + e[1]**2
                g = 2*sum(e[i]*preds[i]['J_logrho_ohm'][1] for i in (0,1))
                checks = dict(train_rmse_100_140_ohm=math.sqrt(sse/2), error100_ohm=e[0], error140_ohm=e[1],
                              observed200_ohm=obs[200], predicted200_ohm=preds[2]['Z_ohm'], error200_ohm=e[2],
                              error200_percent=100*e[2]/obs[200])
                delta = max(abs(v-float(ref[k])) for k,v in checks.items())
                assert delta < 2e-12
                original = dict(old['original'], rho_lung_ohm_m=q, objective_ohm2=sse, gradient_logrho_ohm2=g,
                                predictions=preds, lung_solution=ref['lung_solution'], comparison_max_abs_error=delta)
                grid = sorted({rho[0],rho[1],*[c for c in (12,17,30) if c <= cap]})
                states.append(dict(old, id=f"{old['id']}__cap{cap}", upper=cap, original=original, grid_ohm_m=grid))
        jobs.append(dict(participant=u,sources=sources,states=states,imports=list(imports.values())))
    assert len(jobs) == 2 and all(len(j['states']) == 12 for j in jobs)
    m = {k:previous[k] for k in ('root','kernel_sha256','registry_sha256','windows_sha256',
                                  'gradient_tolerance_ohm2','maximum_stationary_iterations','fit_pairs')}
    m.update(work=str(WORK),jobs=jobs,source_files=[dict(path=str(p),sha256=sha(p)) for p in paths],
             matlab_sha256=sha(HERE/'fem_pair_limits.m'),python_sha256=sha(__file__))
    write(MANIFEST,m)
    print('24 controls verified. Imported fields:', [len(j['imports']) for j in jobs], flush=True)



def result_path(st,a,b):
    return WORK/st['participant']/(st['id']+f'__{a}_{b}.local.json')


def atomic_csv(name,data):
    if not data:return
    temp=WORK/(name+'.writing')
    with temp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)),lineterminator='\n');w.writeheader();w.writerows(data)
    os.replace(temp,HERE/(name+'.csv'))


def export(require_complete=True):
    m=read(WORK/'manifest.local.json');mh=sha(WORK/'manifest.local.json');out=[];wide=[];profile=[]
    for job in m['jobs']:
        for st in job['states']:
            observed={o['size_mm']:o['measured_Z_ohm'] for o in st['observations']}
            results=[st['original']]
            for a,b,h in PAIRS:
                path=result_path(st,a,b)
                if not path.exists():assert not require_complete;continue
                d=read(path);assert d['manifest_sha256']==mh
                points=d['profile'];points=[points] if isinstance(points,dict) else points
                for p in points:
                    r=dict(family=st['family'],model=st['model'],participant=st['participant'],posture=st['posture'],train_a_mm=a,train_b_mm=b,heldout_mm=h,
                        lung_lower_ohm_m=st['lower'],lung_upper_ohm_m=st['upper'],rho_lung_ohm_m=p['rho_lung_ohm_m'],objective_ohm2=p['objective_ohm2'],gradient_logrho_ohm2=p['gradient_logrho_ohm2'])
                    for field in p['fields']:
                        size=field['size_mm'];r.update({f'predicted_{size}_ohm':field['Z_ohm'],f'j_lung_{size}_ohm':field['J_logrho_ohm'][1],f'solve_{size}_json':relative(field['source']),f'solve_{size}_sha256':field['source_sha256']})
                    profile.append(r)
                if d['complete']:results.append(d['result'])
                else:assert not require_complete
            for res in results:
                a,b,h=res['train_a_mm'],res['train_b_mm'],res['heldout_mm'];q=res['rho_lung_ohm_m']
                predictions={f['size_mm']:f for f in res['predictions']};assert set(predictions)=={100,140,200}
                errors={s:f['Z_ohm']-observed[s] for s,f in predictions.items()}
                sse=errors[a]**2+errors[b]**2;g=2*sum(errors[s]*predictions[s]['J_logrho_ohm'][1] for s in (a,b))
                assert sse==res['objective_ohm2'] and abs(g-res['gradient_logrho_ohm2'])<1e-10 and st['lower']<=q<=st['upper']
                row=dict(family=st['family'],model=st['model'],participant=st['participant'],posture=st['posture'],train_a_mm=a,train_b_mm=b,heldout_mm=h,
                    lung_upper_ohm_m=st['upper'],lung_lower_ohm_m=st['lower'],rho_lung_ohm_m=q,lung_solution=res['lung_solution'],
                    train_rmse_ohm=math.sqrt(sse/2),observed_heldout_ohm=observed[h],predicted_heldout_ohm=predictions[h]['Z_ohm'],
                    error_heldout_ohm=errors[h],error_heldout_percent=100*errors[h]/observed[h],objective_ohm2=sse,gradient_logrho_ohm2=g,
                    stage1_parameter=st['stage1_parameter'],stage1_parameter_unit=st['stage1_parameter_unit'],calibration_source=st['calibration_source'],
                    rho_soft_ohm_m=st['rho_fixed'][0],rho_fat_ohm_m=st['rho_fixed'][4],rho_bone_ohm_m=st['rho_fixed'][2],rho_heart_ohm_m=st['rho_fixed'][3],
                    stage1_lung_reference_ohm_m=st['rho_fixed'][1],observed60_ohm=observed[60],predicted60_at_r0_ohm=st['anchor']['Z_ohm'],
                    error60_at_r0_ohm=st['anchor']['Z_ohm']-observed[60],anchor60_json=relative(st['anchor']['source']),anchor60_sha256=st['anchor']['source_sha256'],
                    fit_status=res['fit_status'],result_complete=True,original_pair_replay=a==100 and b==140,
                    boundary_is_given_condition=res['lung_solution']!='interior',global_minimum_proven=False,global_monotonicity_proven=False,
                    global_mesh_convergence_proven=False,independent_physiological_identification=False,heldout_used_for_selection=False,
                    profile_nodes=res['profile_nodes'],minimum_sampled_gradient_ohm2=res['minimum_sampled_gradient_ohm2'],maximum_sampled_gradient_ohm2=res['maximum_sampled_gradient_ohm2'],
                    stationary_iterations=res['stationary_iterations'],frequency_hz=100000,material_base='gabriel100_proxy',ct_geometry='anatomical_ct',
                    manifest_json=relative(WORK/'manifest.local.json'),manifest_sha256=mh,kernel_sha256=m['kernel_sha256'])
                for size,f in predictions.items():
                    rho=st['rho_fixed'].copy();rho[1]=q;assert f['rho_ohm_m']==rho and sha(f['source'])==f['source_sha256']
                    row.update({f'predicted_{size}_ohm':f['Z_ohm'],f'observed_{size}_ohm':observed[size],f'error_{size}_ohm':errors[size],
                        f'j_lung_{size}_ohm':f['J_logrho_ohm'][1],f'solve_{size}_json':relative(f['source']),f'solve_{size}_sha256':f['source_sha256']})
                    src=job['sources'][f['family']];j=f['J_logrho_ohm']
                    wide.append(dict(family=st['family'],model=st['model'],participant=st['participant'],posture=st['posture'],train_a_mm=a,train_b_mm=b,heldout_mm=h,
                        lung_upper_ohm_m=st['upper'],size_mm=size,role='heldout' if size==h else 'train',rho_lung_ohm_m=q,rho_soft_ohm_m=rho[0],rho_fat_ohm_m=rho[4],
                        measured_Z_ohm=observed[size],predicted_Z_ohm=f['Z_ohm'],j_soft_ohm=j[0],j_lung_ohm=j[1],j_bone_ohm=j[2],j_heart_ohm=j[3],j_fat_ohm=j[4],
                        mesh_family=f['family'],mesh_sha256=src['mesh_sha256'],contacts_sha256=src['contacts_sha256'],shared_sha256=src['shared_sha256'],
                        z_contact_ohm_m2=src['z_contact_ohm_m2'],system_relative_residual=f['qc']['system_relative_residual'],reciprocity_ohm=f['qc']['reciprocity_ohm'],
                        solve_json=relative(f['source']),solve_sha256=f['source_sha256'],field_is_full_CEM=True))
                out.append(row)
    if require_complete:
        assert len(out)==72 and len(wide)==216
        for p in m['source_files']:assert sha(p['path'])==p['sha256']
        assert sha(PIPE/'src/trkg4_lateral_cem_response.m')==m['kernel_sha256']
    assert list(out[0]) == list(rows(HERE/'fem_pairs.csv')[0])
    assert len({(r['lung_upper_ohm_m'],r['model'],r['participant'],r['posture'],r['train_a_mm'],r['train_b_mm']) for r in out}) == 72
    for name,data in [('fem_pair_limits',out),('fem_pair_limits_fields',wide),('fem_pair_limits_profile',profile)]:
        data.sort(key=lambda r:(r['lung_upper_ohm_m'],r['model'],r['participant'],r['posture'],r['train_a_mm'],r['train_b_mm'],r.get('size_mm',r.get('rho_lung_ohm_m',0))))
        atomic_csv(name,data)
    if require_complete:write(WORK/'export_receipt.local.json',dict(rows=len(out),fields=len(wide),profile_rows=len(profile),manifest_sha256=mh,
        preparation_python_sha256=m['python_sha256'],exporter_python_sha256=sha(__file__),matlab_sha256=sha(HERE/'fem_pair_limits.m'),
        **{n+'_sha256':sha(HERE/(n+'.csv')) for n in ('fem_pair_limits','fem_pair_limits_fields','fem_pair_limits_profile')}))
    return len(out),len(wide),len(profile)


def run():
    m=read(WORK/'manifest.local.json');assert sha(HERE/'fem_pair_limits.m')==m['matlab_sha256']
    for name in ('preferences','temp'):(WORK/name).mkdir(exist_ok=True)
    env=os.environ.copy();env.update(MATLAB_PREFDIR=str(WORK/'preferences'),TEMP=str(WORK/'temp'),TMP=str(WORK/'temp'))
    quote=lambda p:"'"+str(p).replace("'","''")+"'"
    command=f"addpath({quote(HERE)});fem_pair_limits({quote(WORK/'manifest.local.json')});"
    attempt=len(list(WORK.glob('matlab_*.log')))+1;start=time.monotonic()
    with (WORK/f'launcher_{attempt}.log').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen([shutil.which('matlab'),'-wait','-logfile',str(WORK/f'matlab_{attempt}.log'),'-batch',command],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        write(WORK/'process.local.json',dict(pid=proc.pid,attempt=attempt));print('Single MATLAB PID',proc.pid,flush=True)
        proc.wait()
    write(WORK/f'exit_{attempt}.local.json',dict(exit_code=proc.returncode,seconds=time.monotonic()-start))
    if proc.returncode:raise RuntimeError('MATLAB failed; see private logfile')
    print('Final',export(True),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'export', 'verify'))
    action = parser.parse_args().action
    if action == 'prepare':
        prepare()
    elif action == 'run':
        import msvcrt
        with (WORK/'launcher.lock').open('a+b') as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            run()
    elif action == 'export':
        print(export())
    else:
        from fem_pair_limits_verify import verify
        print(json.dumps(verify(), indent=2, allow_nan=False))


