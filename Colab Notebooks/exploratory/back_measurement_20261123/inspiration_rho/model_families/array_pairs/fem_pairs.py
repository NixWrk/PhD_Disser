"""Exact CEM DC array-pair comparison, fixed stage1 materials; lung cap 17.

Usage: python -B fem_pairs.py prepare | run | export
Only fem_pairs*.py/.m/.csv here and the matching ignored private work are written.
Original 100/140 -> 200 is an exact 12-state replay. New 140/200 -> 100 and
100/200 -> 140 use equal-weight ohm SSE. No holdout enters parameter selection.
Every field is either an exact verified source JSON or a new canonical CEM.
Numerical profiles/brackets are evidence, not a global monotonicity proof.
One MATLAB process, original small100/140 and extended200 operators/contacts.
The soft region is residual soft tissue excluding separately segmented fat.
Private manifests/observations remain external inputs, not public raw data.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MODELS = HERE.parent
INSP = MODELS.parent
ROOT = HERE.parents[5]
PIPE = ROOT / 'MATLAB_TRKG4_real_subjects'
PRIVATE = PIPE / 'output/exploratory/back_measurement_20261123/inspiration_rho'
WORK = PRIVATE / 'model_families/array_pairs/fem_pairs'
IDS = ('pure_fem_common', 'pure_fem_separate_q', 'mixed_flat60_fem')
PAIRS = ((140, 200, 100), (100, 200, 140))


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()


def write(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.writing')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, p)


def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def relative(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def fieldkey(r):
    return r['family'], r['size_mm'], tuple(r['rho_ohm_m'])


def prepare():
    assert not (WORK/'manifest.local.json').exists(), 'Prepared run already exists; use run/export'
    assert subprocess.run(['git', 'check-ignore', str(WORK/'probe.mat')], cwd=ROOT, capture_output=True).returncode == 0
    old = read(PRIVATE/'model_families/fem/manifest.local.json')
    bounded = read(PRIVATE/'sequential_lung/bounded/manifest.local.json')
    fm = read(PRIVATE/'fem60/manifest.local.json')
    assert sha(PIPE/'src/trkg4_lateral_cem_response.m') == old['kernel_sha256']
    assert sha(PIPE/'configs/tissue_literature_v2.json') == old['registry_sha256']
    inputs = rows(MODELS/'fem/fem_inputs.csv')
    fields = rows(MODELS/'fem/fem_fields.csv')
    comparison = rows(MODELS/'comparison.csv')
    paths = [MODELS/'comparison.csv', MODELS/'primary_results.md'] + [MODELS/'fem'/f for f in ('fem_inputs.csv','fem_fields.csv','fem_fits.csv')]
    jobs = []; controls = []; missing_total = 0
    for job in old['jobs']:
        u = job['participant']; source = next(j for j in fm['jobs'] if j['participant'] == u)
        assert job['sources'] == source['sources'] == next(j for j in bounded['jobs'] if j['participant'] == u)['sources']
        known = {}
        for folder in ('fem60', 'sequential_lung/bounded', 'model_families/fem'):
            p = PRIVATE/folder/u/'cache.local.json'; paths.append(p)
            for r in read(p)['rows']:
                assert sha(r['source']) == r['source_sha256']
                key = fieldkey(r)
                if key in known:
                    assert r['Z_ohm'] == known[key]['Z_ohm'] and r['J_logrho_ohm'] == known[key]['J_logrho_ohm']
                else: known[key] = r
        states = []; imported = {}
        for model in IDS:
            for pose in ('lying', 'seated'):
                inp = next(r for r in inputs if (r['model_family'],r['participant'],r['posture']) == (model,u,pose))
                comp = next(r for r in comparison if (r['model'],r['participant'],r['posture'],float(r['lung_upper_ohm_m'])) == (model,u,pose,17.))
                rho = old['rho_proxy'].copy(); rho[0] = float(inp['rho_soft_ohm_m']); rho[4] = float(inp['rho_fat_ohm_m'])
                obs = [o for o in source['observations'] if o['posture'] == pose]
                observed = {o['size_mm']: o['measured_Z_ohm'] for o in obs}
                relevant = [r for r in known.values() if r['rho_ohm_m'][0] == rho[0] and r['rho_ohm_m'][2:] == rho[2:] and rho[0] <= r['rho_ohm_m'][1] <= 17]
                for r in relevant: imported[fieldkey(r)] = r
                def find(q, size):
                    rr = rho.copy(); rr[1] = q
                    return known[('extended' if size == 200 else 'small', size, tuple(rr))]
                q = float(comp['rho_lung_ohm_m']); predictions = [find(q,s) for s in (100,140,200)]
                anchor = find(rho[1],60)
                for p in predictions:
                    f = next(r for r in fields if (r['model_family'],r['participant'],r['posture'],float(r['lung_upper_ohm_m']),int(r['size_mm'])) == (model,u,pose,17.,p['size_mm']))
                    assert float(f['predicted_Z_ohm']) == p['Z_ohm'] and float(f['measured_Z_ohm']) == observed[p['size_mm']]
                    assert [float(f[k]) for k in ('j_soft_ohm','j_lung_ohm','j_bone_ohm','j_heart_ohm','j_fat_ohm')] == p['J_logrho_ohm']
                e = [p['Z_ohm'] - observed[p['size_mm']] for p in predictions[:2]]
                sse = sum(x*x for x in e); g = 2*sum(e[i]*predictions[i]['J_logrho_ohm'][1] for i in range(2))
                errors = [math.sqrt(sse/2)-float(comp['train_rmse_100_140_ohm']), predictions[2]['Z_ohm']-float(comp['predicted200_ohm']), observed[200]-float(comp['observed200_ohm'])]
                assert max(abs(x) for x in errors) < 2e-12
                grids = {s: {r['rho_ohm_m'][1] for r in relevant if r['size_mm'] == s} for s in (100,140,200)}
                grid = sorted({rho[0],rho[1],17.} | (grids[100] & grids[140] & grids[200]))
                missing = [(s,v) for v in grid for s in (100,140,200) if v not in grids[s]]
                missing_total += len(missing)
                common = model != 'pure_fem_separate_q'
                original = dict(train_a_mm=100,train_b_mm=140,heldout_mm=200,rho_lung_ohm_m=q,
                    objective_ohm2=sse,gradient_logrho_ohm2=g,lung_solution=comp['lung_solution'],
                    fit_status='exact_original_replay',predictions=predictions,complete=True,
                    profile_nodes=0,minimum_sampled_gradient_ohm2=None,maximum_sampled_gradient_ohm2=None,
                    stationary_iterations=0,comparison_max_abs_error=max(abs(x) for x in errors))
                st = dict(id=model+'__'+pose,model=model,family=comp['family'],participant=u,posture=pose,
                    rho_fixed=rho,lower=rho[0],upper=17.,grid_ohm_m=grid,observations=obs,
                    target_sizes_mm=[100,140,200],target_Z_ohm=[observed[s] for s in (100,140,200)],
                    stage1_parameter=rho[0] if common else rho[0]/old['rho_proxy'][0],
                    stage1_parameter_unit='ohm_m' if common else 'dimensionless_multiplier',
                    calibration_source=inp['calibration_source'],anchor=anchor,original=original)
                states.append(st); controls.append(dict(model=model,participant=u,posture=pose,comparison_errors=errors,grid=grid,missing_initial_fields=missing))
                print(u,model,pose,'grid',grid,'missing',missing,flush=True)
        jobs.append(dict(participant=u,sources=job['sources'],states=states,imports=list(imported.values())))
    paths += [PRIVATE/'model_families/fem/manifest.local.json', PRIVATE/'sequential_lung/bounded/manifest.local.json', PRIVATE/'fem60/manifest.local.json']
    manifest = dict(root=str(ROOT),work=str(WORK),jobs=jobs,source_files=[dict(path=str(p),sha256=sha(p)) for p in paths],
        kernel_sha256=old['kernel_sha256'],registry_sha256=old['registry_sha256'],windows_sha256=old['windows_sha256'],
        python_sha256=sha(__file__),matlab_sha256=sha(HERE/'fem_pairs.m'),
        gradient_tolerance_ohm2=1e-5,maximum_stationary_iterations=16,lung_upper_ohm_m=17.,
        initial_missing_fields=missing_total,fit_pairs=[list(p) for p in PAIRS])
    write(WORK/'manifest.local.json',manifest); write(WORK/'original_control.local.json',controls)
    print('Initial missing',missing_total,'original replay',export(),flush=True)


def result_path(st,a,b):
    return WORK/st['participant']/(st['id']+f'__{a}_{b}.local.json')


def atomic_csv(name,data):
    if not data:return
    temp=WORK/(name+'.writing')
    with temp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)),lineterminator='\n');w.writeheader();w.writerows(data)
    os.replace(temp,HERE/(name+'.csv'))


def export(require_complete=False):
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
                        lung_lower_ohm_m=st['lower'],lung_upper_ohm_m=17,rho_lung_ohm_m=p['rho_lung_ohm_m'],objective_ohm2=p['objective_ohm2'],gradient_logrho_ohm2=p['gradient_logrho_ohm2'])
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
                assert sse==res['objective_ohm2'] and abs(g-res['gradient_logrho_ohm2'])<1e-10 and st['lower']<=q<=17
                row=dict(family=st['family'],model=st['model'],participant=st['participant'],posture=st['posture'],train_a_mm=a,train_b_mm=b,heldout_mm=h,
                    lung_upper_ohm_m=17,lung_lower_ohm_m=st['lower'],rho_lung_ohm_m=q,lung_solution=res['lung_solution'],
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
                        size_mm=size,role='heldout' if size==h else 'train',rho_lung_ohm_m=q,rho_soft_ohm_m=rho[0],rho_fat_ohm_m=rho[4],
                        measured_Z_ohm=observed[size],predicted_Z_ohm=f['Z_ohm'],j_soft_ohm=j[0],j_lung_ohm=j[1],j_bone_ohm=j[2],j_heart_ohm=j[3],j_fat_ohm=j[4],
                        mesh_family=f['family'],mesh_sha256=src['mesh_sha256'],contacts_sha256=src['contacts_sha256'],shared_sha256=src['shared_sha256'],
                        z_contact_ohm_m2=src['z_contact_ohm_m2'],system_relative_residual=f['qc']['system_relative_residual'],reciprocity_ohm=f['qc']['reciprocity_ohm'],
                        solve_json=relative(f['source']),solve_sha256=f['source_sha256'],field_is_full_CEM=True))
                out.append(row)
    if require_complete:
        assert len(out)==36 and len(wide)==108
        for p in m['source_files']:assert sha(p['path'])==p['sha256']
        assert sha(PIPE/'src/trkg4_lateral_cem_response.m')==m['kernel_sha256']
    for name,data in [('fem_pairs',out),('fem_pairs_fields',wide),('fem_pairs_profile',profile)]:
        data.sort(key=lambda r:(r['model'],r['participant'],r['posture'],r['train_a_mm'],r['train_b_mm'],r.get('size_mm',r.get('rho_lung_ohm_m',0))))
        atomic_csv(name,data)
    if require_complete:write(WORK/'export_receipt.local.json',dict(rows=len(out),fields=len(wide),profile_rows=len(profile),manifest_sha256=mh,
        preparation_python_sha256=m['python_sha256'],exporter_python_sha256=sha(__file__),matlab_sha256=sha(HERE/'fem_pairs.m'),
        **{n+'_sha256':sha(HERE/(n+'.csv')) for n in ('fem_pairs','fem_pairs_fields','fem_pairs_profile')}))
    return len(out),len(wide),len(profile)


def run():
    m=read(WORK/'manifest.local.json');assert sha(HERE/'fem_pairs.m')==m['matlab_sha256']
    for name in ('preferences','temp'):(WORK/name).mkdir(exist_ok=True)
    env=os.environ.copy();env.update(MATLAB_PREFDIR=str(WORK/'preferences'),TEMP=str(WORK/'temp'),TMP=str(WORK/'temp'))
    quote=lambda p:"'"+str(p).replace("'","''")+"'"
    command=f"addpath({quote(HERE)});fem_pairs({quote(WORK/'manifest.local.json')});"
    attempt=len(list(WORK.glob('matlab_*.log')))+1;start=time.monotonic()
    with (WORK/f'launcher_{attempt}.log').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen([shutil.which('matlab'),'-wait','-logfile',str(WORK/f'matlab_{attempt}.log'),'-batch',command],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        write(WORK/'process.local.json',dict(pid=proc.pid,attempt=attempt));print('Single MATLAB PID',proc.pid,flush=True)
        previous=None
        while proc.poll() is None:
            time.sleep(10)
            try:
                counts=export()
                if counts!=previous:print('Partial fits/fields/profile',counts,flush=True);previous=counts
            except PermissionError:print('CSV locked; retrying export',flush=True)
    write(WORK/f'exit_{attempt}.local.json',dict(exit_code=proc.returncode,seconds=time.monotonic()-start))
    if proc.returncode:raise RuntimeError('MATLAB failed; see private logfile')
    print('Final',export(True),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=('prepare','run','export'));a=ap.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='run':run()
    else:print(export(all((WORK/u/'complete.local.json').exists() for u in ('U1','U2'))))
