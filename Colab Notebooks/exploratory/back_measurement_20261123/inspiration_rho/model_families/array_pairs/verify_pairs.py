"""Read-only independent checks of the frozen original8 DC pair experiment.

python -B verify_pairs.py [--archive ORIGINAL.zip] [--basis-hashes]
                         [--require-complete]

Writes nothing, runs no MATLAB, optimizer or FEM solve. An optional ZIP check
reuses the existing independent low-level measurement audit. Flat predictions
are replayed directly with layers.PlanarModel (32-point quadrature, tail 36),
reconstructing layer/material laws from frozen CT rows rather than importing
either fitter. A separate 257-point permitted-domain grid checks the reported
objective, but is not a proof of a global minimum. FEM predictions/derivatives
must match exact, hash-verified saved full-CEM solves: no interpolation or ROM.
Original CEM operators differ between sizes; 200 uses the extended mesh.
FEM fixed-node checks use only lower, reference R0 and upper=17. Old solutions
and earlier pair fits can seed the producer search; independence from their
initialization is not implied by excluding the heldout value from the SSE.
Three nodes, even with consistent derivative signs, do not prove monotonicity.

SSE=sum((predicted-observed)**2) [ohm^2]; RMSE=sqrt(SSE/2) [ohm]. Heldout errors
are calculated after parameter selection. Raw observations are BEI1, original
8-s inspiration candidates at nominal 1000 Hz, probe 100 kHz. Sequential sizes
and one static CT shared by both postures limit physiological interpretation.
"""
from __future__ import annotations
import argparse
import csv
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
FAMILIES = HERE.parent
INSP = FAMILIES.parent
STUDY = INSP.parent
ROOT = STUDY.parents[2]
PRIVATE = ROOT / 'MATLAB_TRKG4_real_subjects/output/exploratory/back_measurement_20261123/inspiration_rho'
SIZES = (60, 100, 140, 200)
PAIRS = ((100, 140, 200), (140, 200, 100), (100, 200, 140))
R0 = 9.315252924705511
Q = 8.337213039021787
READ_HASHES = {}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def tracked_read(path):
    path = Path(path); READ_HASHES.setdefault(path, sha(path))
    return path


def read_csv(path):
    with tracked_read(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(tracked_read(path).read_text(encoding='utf-8-sig'))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, tracked_read(path))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def near(a, b, tol=1e-8):
    if not math.isfinite(float(a)) or not math.isfinite(float(b)) or abs(float(a)-float(b)) > tol:
        raise AssertionError(f'Numeric mismatch: delta={float(a)-float(b):.12g}, tolerance={tol}')


def key(row):
    return row['model'], row['participant'], row['posture'], int(row['train_a_mm']), int(row['train_b_mm'])


def inputs(archive):
    rows = [r for r in read_csv(STUDY/'pulse_levels_20261119.csv')
            if r['pair'] == 'back_arm' and r['window'] == 'inspiration_candidate']
    obs = {(r['participant'], r['posture'], int(r['size_mm'])): r for r in rows}
    windows = {(r['participant'], r['posture'], int(r['size_mm'])): r
               for r in read_csv(STUDY/'inspiration_windows_20261119.csv') if r['pair'] == 'back_arm'}
    expected = {(u, p, s) for u in ('U1', 'U2') for p in ('seated', 'lying') for s in SIZES}
    assert set(obs) == set(windows) == expected and len(rows) == 16
    for k, r in obs.items():
        near(float(r['stop_s'])-float(r['start_s']), 8, 0)
        for f in ('start_s', 'stop_s'): near(r[f], windows[k][f], 0)
    manifest = read_json(PRIVATE/'fem60/manifest.local.json')
    for r in manifest['observations']:
        k = (r['participant'], r['posture'], int(r['size_mm']))
        near(r['measured_Z_ohm'], obs[k]['ch1_median_Z_ohm'], 0)
        for f in ('start_s', 'stop_s'): near(r[f], obs[k][f], 0)
    raw = None
    if archive:
        audit = module('pair_measurement_audit', INSP/'sequential_lung/verify_measurements.py')
        raw = audit.verify(archive)
        assert raw['status'] == 'PASS' and len(raw['observations']) == 16
    return obs, dict(observations=16, original_window_seconds=8,
                     source_Z_agreement_ohm=0, raw_ZIP_rechecked=archive is not None,
                     raw_max_delta_ohm=raw['max_abs_delta_vs_fem60_fields_ohm'] if raw else None,
                     right_side_assignment='protocol_plus_ECG_comparison_working_assignment')


def fem_inventory(basis_hashes=False):
    m = read_json(PRIVATE/'model_families/fem/manifest.local.json')
    cache_paths = [PRIVATE/f/u/'cache.local.json'
                   for f in ('fem60', 'sequential_lung/bounded', 'model_families/fem')
                   for u in ('U1', 'U2')]
    new = PRIVATE/'model_families/array_pairs'
    if new.exists(): cache_paths.extend(sorted(new.rglob('cache.local.json')))
    allrows = {'U1': {}, 'U2': {}}; source_seen = set()
    max_res = max_rec = duplicate_error = 0.
    for path in cache_paths:
        # Participant is an explicit directory component, never inferred from a personal name.
        alias = next((u for u in ('U1', 'U2') if u in path.parts), None)
        data = read_json(path)
        if alias is None: alias = data.get('participant')
        assert alias in allrows, 'Cache must identify its participant'
        for r in data['rows']:
            rp = Path(r['source'])
            if rp not in source_seen:
                assert sha(tracked_read(rp)) == r['source_sha256'], 'Saved FEM source hash differs'
                actual = read_json(rp)
                near(actual['Z_ohm'], r['Z_ohm'], 0)
                assert actual['rho_ohm_m'] == r['rho_ohm_m']
                assert actual['J_logrho_ohm'] == r['J_logrho_ohm']
                source_seen.add(rp)
            k = r['family'], int(r['size_mm']), tuple(r['rho_ohm_m'])
            if k in allrows[alias]:
                err = abs(allrows[alias][k]['Z_ohm']-r['Z_ohm'])
                duplicate_error = max(duplicate_error, err)
                assert err < 1e-8, 'Repeated exact FEM solve disagrees'
            else: allrows[alias][k] = r
            max_res = max(max_res, r['qc']['system_relative_residual'])
            max_rec = max(max_rec, r['qc']['reciprocity_ohm'])
            assert r['qc']['system_relative_residual'] < 1e-7 and r['qc']['reciprocity_ohm'] < 1e-7
    if basis_hashes:
        for job in m['jobs']:
            for s in job['sources'].values():
                for f in ('plan', 'shared_file', 'contacts_file'):
                    digest = s[{'plan':'plan_sha256','shared_file':'shared_sha256','contacts_file':'contacts_sha256'}[f]]
                    assert sha(tracked_read(s[f])) == digest
    return allrows, dict(verified_source_files=len(source_seen),
                         unique_solves={u:len(v) for u,v in allrows.items()},
                         max_system_relative_residual=max_res, max_reciprocity_ohm=max_rec,
                         duplicate_solve_max_delta_ohm=duplicate_error,
                         original_basis_and_contacts_hash_checked=basis_hashes)


def common_check(row, observed, reference):
    model, u, pose, a, b = key(row); held = int(row['heldout_mm'])
    assert (a, b, held) in PAIRS and row['family'] == reference['family']
    near(row['lung_upper_ohm_m'], 17, 0)
    near(row['lung_lower_ohm_m'], reference['lung_lower_ohm_m'], 1e-11)
    rho, lo = float(row['rho_lung_ohm_m']), float(row['lung_lower_ohm_m'])
    assert lo <= rho <= 17
    state = row['lung_solution']; assert state in ('lower','interior','upper')
    if state == 'lower': near(rho, lo, 2e-5)
    elif state == 'upper': near(rho, 17, 2e-5)
    else: assert lo < rho < 17
    pred = {s: float(row[f'predicted_{s}_ohm']) for s in (100,140,200)}
    target = {s: float(observed[u,pose,s]['ch1_median_Z_ohm']) for s in SIZES}
    for s in (100,140,200):
        if f'observed_{s}_ohm' in row: near(row[f'observed_{s}_ohm'], target[s], 1e-9)
    sse = sum((pred[s]-target[s])**2 for s in (a,b))
    near(row['train_rmse_ohm'], math.sqrt(sse/2), 1e-8)
    for field in ('train_SSE_ohm2','objective_ohm2'):
        if row.get(field): near(row[field], sse, 1e-7)
    near(row['observed_heldout_ohm'], target[held], 1e-9)
    near(row['predicted_heldout_ohm'], pred[held], 1e-9)
    near(row['error_heldout_ohm'], pred[held]-target[held], 1e-8)
    near(row['error_heldout_percent'], 100*(pred[held]-target[held])/target[held], 1e-7)
    regression = 0.
    if (a,b,held) == PAIRS[0]:
        near(rho, reference['rho_lung_ohm_m'], 2e-6)
        near(row['train_rmse_ohm'], reference['train_rmse_100_140_ohm'], 1e-7)
        regression = max(abs(pred[200]-float(reference['predicted200_ohm'])),
                         *(abs(pred[s]-target[s]-float(reference[f'error{s}_ohm'])) for s in (100,140)))
        assert regression < 1e-6
    return target, pred, sse, regression


def flat_check(rows, obs, refs):
    layers = module('pair_analytic_layers', FAMILIES/'flat/layers.py')
    geometry = {(r['participant'],int(r['size_mm'])):r for r in read_csv(FAMILIES/'ct/geometry.csv')
                if r['variant'] == 'ap_w10_volume'}
    scales = {}
    for r in read_csv(FAMILIES/'flat/flat_fits.csv'):
        if r['geometry_variant']=='ap_w10_volume' and float(r['lung_upper_ohm_m'])==17 and r['wall_parameter_ohm_m']:
            scales[r['family'],r['participant'],r['posture']] = float(r['wall_parameter_ohm_m'])
    for r in read_csv(FAMILIES/'flat/layer_order_control.csv'):
        scales[r['control_variant'],r['participant'],r['posture']] = float(r['rho_soft_ohm_m'])
    @lru_cache(None)
    def prepared(size, thickness):
        return layers.PlanarModel(size, diameter_mm=5, quad_order=32, tail_decay=36).prepare(thickness)
    def forward(model,u,size,wall,lung):
        assert wall <= lung <= 17
        g=geometry[u,size]; h=float(g['h_mm']); fat=float(g['h_fat_mm']); soft=float(g['h_soft_mm'])
        if model=='three_layer_fat_soft_q': thick=(fat,soft); rho=(Q*wall,wall,lung)
        elif model=='fat_soft_full_h': thick=(fat,soft+float(g['h_bone_mm'])); rho=(Q*wall,wall,lung)
        elif model=='soft_fat_gapdrop': thick=(soft,fat); rho=(wall,Q*wall,lung)
        elif model=='three_layer_finite_lung_shared_wall': thick=(h,float(g['lung_h_mm'])); rho=(wall,lung,wall)
        else:
            f=float(g['f_fat'])
            r=wall*(1-f+Q*f) if model=='two_layer_series_q' else wall/(1-f+f/Q) if model=='two_layer_parallel_q' else wall
            thick=(h,);rho=(r,lung)
        return prepared(size,thick).z(rho)
    max_z=max_sse=max_reg=max_grad_interior=0.; best_gap=0.; states={}
    for row in rows:
        model,u,pose,a,b=key(row); ref=refs[model,u,pose]
        target,pred,sse,reg=common_check(row,obs,ref); max_reg=max(max_reg,reg)
        wall=scales[model,u,pose];near(row['wall_parameter_ohm_m'],wall,0)
        near(row['lung_lower_ohm_m'],wall,1e-11)
        lung=float(row['rho_lung_ohm_m'])
        direct={s:forward(model,u,s,wall,lung) for s in SIZES}
        dz=max(abs(direct[s]-pred[s]) for s in (100,140,200));max_z=max(max_z,dz);assert dz<1e-7
        near(direct[60],row['predicted_60_after_stage2_ohm'],1e-7)
        def objective(r):return sum((forward(model,u,s,wall,float(r))-target[s])**2 for s in (a,b))
        direct_sse=objective(lung);max_sse=max(max_sse,abs(direct_sse-sse));assert abs(direct_sse-sse)<1e-6
        sampled=min(objective(r) for r in np.linspace(wall,17,257))
        best_gap=max(best_gap,direct_sse-sampled);assert direct_sse<=sampled+1e-6
        # Inward finite differences never evaluate outside the permitted domain.
        x=math.log(lung);lo=math.log(wall);hi=math.log(17);h=min(1e-4,(hi-lo)/4)
        ev=lambda y:objective(min(17,max(wall,math.exp(y))))
        if x-lo>=h and hi-x>=h:g=(ev(x+h)-ev(x-h))/(2*h)
        elif hi-x>=x-lo:g=(-3*ev(x)+4*ev(x+h)-ev(x+2*h))/(2*h)
        else:g=(3*ev(x)-4*ev(x-h)+ev(x-2*h))/(2*h)
        if row['lung_solution']=='lower':assert g>=-1e-3
        elif row['lung_solution']=='upper':assert g<=1e-3
        else:max_grad_interior=max(max_grad_interior,abs(g));assert abs(g)<1e-3
        assert row['heldout_used_for_fitting']=='False' and row['heldout_nan_invariance_passed']=='True'
        tag=f'{a}+{b}->{row["heldout_mm"]}';states.setdefault(tag,{'lower':0,'interior':0,'upper':0})[row['lung_solution']]+=1
    expected={(model,u,p,a,b) for model,u,p in refs if refs[model,u,p]['family']=='flat' for a,b,_ in PAIRS}
    assert len(rows)==96 and {key(r) for r in rows}==expected
    return dict(rows=len(rows),max_forward_difference_ohm=max_z,max_SSE_difference_ohm2=max_sse,
                original_pair_max_prediction_difference_ohm=max_reg,
                independent_grid_points=257,maximum_chosen_minus_grid_best_ohm2=best_gap,
                max_interior_FD_gradient_ohm2=max_grad_interior,solutions=states,
                producer_heldout_NaN_tests_reported=96,
                independent_forward_does_not_accept_heldout_measurement=True)


def fem_check(rows, obs, refs, cache):
    frozen={(r['model_family'],r['participant'],r['posture']):r
            for r in read_csv(FAMILIES/'fem/fem_inputs.csv')}
    max_z=max_reg=max_g=0.; minimum_counts=[]; fixed_checks=[]; states={}
    profile = read_csv(HERE/'fem_pairs_profile.csv')
    fields = read_csv(HERE/'fem_pairs_fields.csv')
    max_profile_error=max_profile_gradient_error=0.
    for row in rows:
        model,u,pose,a,b=key(row);ref=refs[model,u,pose]
        target,pred,sse,reg=common_check(row,obs,ref);max_reg=max(max_reg,reg)
        original=frozen[model,u,pose]
        fixed=[float(original[k]) for k in ('rho_soft_ohm_m','rho_bone_ohm_m','rho_heart_ohm_m','rho_fat_ohm_m')]
        for name in ('rho_soft_ohm_m','rho_fat_ohm_m','rho_bone_ohm_m','rho_heart_ohm_m'):
            if row.get(name):near(row[name],original[name],1e-11)
        rho=float(row['rho_lung_ohm_m']);points={s:{} for s in (100,140,200)}
        for item in cache[u].values():
            rr=item['rho_ohm_m'];size=int(item['size_mm'])
            if size not in points or max(abs(rr[i]-v) for i,v in zip((0,2,3,4),fixed))>1e-11:continue
            if float(row['lung_lower_ohm_m'])<=rr[1]<=17:points[size][rr[1]]=item
        def exact(size,r):
            candidates=[v for x,v in points[size].items() if abs(x-r)<=1e-10]
            return min(candidates,key=lambda v:abs(v['rho_ohm_m'][1]-r)) if candidates else None
        def evaluate(r,targets):
            pair=[exact(s,r) for s in (a,b)]
            if any(v is None for v in pair):return None
            residual=[v['Z_ohm']-targets[s] for s,v in zip((a,b),pair)]
            return (sum(e*e for e in residual),
                    2*sum(e*v['J_logrho_ohm'][1] for e,v in zip(residual,pair)))
        selected={}
        for size in points:
            selected[size]=exact(size,rho)
            assert selected[size], f'No exact FEM cache: {model}/{u}/{pose}/L{size}'
            err=abs(selected[size]['Z_ohm']-pred[size]);max_z=max(max_z,err);assert err<1e-7
            assert selected[size]['family']==('extended' if size==200 else 'small')
            near(row[f'j_lung_{size}_ohm'],selected[size]['J_logrho_ohm'][1],1e-10)
            assert sha(tracked_read(ROOT/row[f'solve_{size}_json']))==row[f'solve_{size}_sha256']==selected[size]['source_sha256']
            public=[r for r in fields if key(r)==key(row) and int(r['size_mm'])==size]
            assert len(public)==1
            public=public[0]
            near(public['measured_Z_ohm'],target[size],0)
            near(public['predicted_Z_ohm'],pred[size],0)
            assert public['role']==('heldout' if size==int(row['heldout_mm']) else 'train')
            assert public['field_is_full_CEM']=='True' and public['solve_sha256']==selected[size]['source_sha256']
            for i,tissue in enumerate(('soft','lung','bone','heart','fat')):
                near(public[f'j_{tissue}_ohm'],selected[size]['J_logrho_ohm'][i],0)
        assert row['heldout_used_for_selection']=='False'
        near(row['observed60_ohm'],target[60],0)
        anchor=read_json(ROOT/row['anchor60_json'])
        assert sha(ROOT/row['anchor60_json'])==row['anchor60_sha256']
        near(anchor['Z_ohm'],row['predicted60_at_r0_ohm'],0)
        near(anchor['rho_ohm_m'][1],R0,0)
        for i,v in zip((0,2,3,4),fixed):near(anchor['rho_ohm_m'][i],v,0)
        gradient=2*sum((pred[s]-target[s])*selected[s]['J_logrho_ohm'][1] for s in (a,b))
        if row.get('gradient_logrho_ohm2'):near(row['gradient_logrho_ohm2'],gradient,1e-7)
        if row['lung_solution']=='lower':assert gradient>=-1e-4
        elif row['lung_solution']=='upper':assert gradient<=1e-4
        else:max_g=max(max_g,abs(gradient));assert abs(gradient)<=1e-3
        common=set(points[a])&set(points[b]);minimum_counts.append(len(common))
        poisoned=dict(target);poisoned[int(row['heldout_mm'])]=float('nan')
        for r in common:
            value,grad=evaluate(r,target)
            assert sse<=value+1e-6, 'A saved exact training point has lower SSE'
            assert (value,grad)==evaluate(r,poisoned)
        for p in (p for p in profile if key(p)==key(row)):
            value,grad=evaluate(float(p['rho_lung_ohm_m']),target)
            dv=abs(value-float(p['objective_ohm2']));dg=abs(grad-float(p['gradient_logrho_ohm2']))
            max_profile_error=max(max_profile_error,dv);max_profile_gradient_error=max(max_profile_gradient_error,dg)
            assert dv<1e-7 and dg<1e-7
            for s in (a,b):
                item=exact(s,float(p['rho_lung_ohm_m']))
                near(p[f'predicted_{s}_ohm'],item['Z_ohm'],0)
                near(p[f'j_lung_{s}_ohm'],item['J_logrho_ohm'][1],0)
                assert p[f'solve_{s}_sha256']==item['source_sha256']
        lo=float(row['lung_lower_ohm_m']);nodes=[]
        for label,r in (('lower',lo),('R0',R0),('upper',17.)):
            ev=evaluate(r,target) if lo<=r<=17 else None
            node=dict(node=label,rho_lung_ohm_m=r,
                      status='available_exact_CEM' if ev else 'missing_exact_pair_fields' if lo<=r<=17 else 'outside_domain')
            if ev:node.update(SSE_ohm2=ev[0],gradient_logrho_ohm2=ev[1])
            nodes.append(node)
        available=sorted([n for n in nodes if n['status']=='available_exact_CEM'],key=lambda n:n['rho_lung_ohm_m'])
        brackets=[[x['rho_lung_ohm_m'],y['rho_lung_ohm_m']] for x,y in zip(available,available[1:])
                  if x['gradient_logrho_ohm2']<0<y['gradient_logrho_ohm2']]
        complete=len(available)==3
        pattern=('lower_consistent_at_three_nodes' if complete and all(n['gradient_logrho_ohm2']>0 for n in available)
                 else 'upper_consistent_at_three_nodes' if complete and all(n['gradient_logrho_ohm2']<0 for n in available)
                 else 'stationary_bracket_at_fixed_nodes' if complete and brackets else 'three_nodes_inconclusive')
        agrees=(pattern.startswith(row['lung_solution']+'_consistent') or
                row['lung_solution']=='interior' and any(l<rho<r for l,r in brackets))
        local_left=[r for r in common if r<rho and evaluate(r,target)[1]<0]
        local_right=[r for r in common if r>rho and evaluate(r,target)[1]>0]
        local_bracket=[max(local_left),min(local_right)] if local_left and local_right else None
        fixed_checks.append(dict(model=model,participant=u,posture=pose,train_a_mm=a,train_b_mm=b,
            selected_rho_lung_ohm_m=rho,selected_solution=row['lung_solution'],
            selected_gradient_logrho_ohm2=gradient,nodes=nodes,three_node_pattern=pattern,
            fixed_node_brackets_ohm_m=brackets,selected_type_or_bracket_consistent=bool(agrees),
            local_exact_profile_stationary_bracket_ohm_m=local_bracket,
            global_minimum_guaranteed_by_three_nodes=False))
        tag=f'{a}+{b}->{row["heldout_mm"]}';states.setdefault(tag,{'lower':0,'interior':0,'upper':0})[row['lung_solution']]+=1
    expected={(model,u,p,a,b) for model,u,p in frozen for a,b,_ in PAIRS}
    assert len({key(r) for r in rows})==len(rows) and len(fields)==3*len(rows)
    assert {key(r) for r in rows}<=expected
    if len(rows)==36:assert {key(r) for r in rows}==expected
    return dict(rows=len(rows),max_exact_cache_prediction_difference_ohm=max_z,
                original_pair_max_prediction_difference_ohm=max_reg,
                max_interior_gradient_ohm2=max_g,min_common_exact_profile_points=min(minimum_counts),
                max_common_exact_profile_points=max(minimum_counts),new_FEM_solves=0,
                max_profile_SSE_difference_ohm2=max_profile_error,
                max_profile_gradient_difference_ohm2=max_profile_gradient_error,
                solutions=states,fixed_lower_R0_upper_checks=fixed_checks,
                fixed_three_nodes_complete_cases=sum(all(n['status']=='available_exact_CEM' for n in r['nodes']) for r in fixed_checks),
                fixed_three_nodes_consistent_cases=sum(r['selected_type_or_bracket_consistent'] for r in fixed_checks),
                fixed_three_nodes_global_guarantee_cases=0,
                cached_objectives_and_ranking_unchanged_with_heldout_NaN=True,
                producer_search_rerun_with_altered_initialization=False,
                initialization_uses_previous_measurement_dependent_solutions=True,
                global_minimum_proven=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path);p.add_argument('--basis-hashes',action='store_true')
    p.add_argument('--require-complete',action='store_true');args=p.parse_args()
    observed,report=inputs(args.archive)
    reference={(r['model'],r['participant'],r['posture']):r for r in read_csv(FAMILIES/'comparison.csv')
               if float(r['lung_upper_ohm_m'])==17}
    assert len(reference)==44
    cache,inventory=fem_inventory(args.basis_hashes);report['FEM_cache']=inventory
    missing=[]
    for name,check in (('flat_pairs',flat_check),('fem_pairs',fem_check)):
        path=HERE/(name+'.csv')
        if not path.exists():missing.append(name);report[name]={'status':'PENDING_NOT_CREATED'};continue
        rows=read_csv(path)
        result=check(rows,observed,reference,cache) if name=='fem_pairs' else check(rows,observed,reference)
        complete=result['rows']==(96 if name=='flat_pairs' else 36)
        if not complete:missing.append(name+'_incomplete')
        report[name]=dict(status='PASS' if complete else 'PARTIAL_ROWS_CHECKED',csv_sha256=sha(path),**result)
    assert all(sha(path)==value for path,value in READ_HASHES.items()), 'Input changed during read-only verification'
    report['inputs_unchanged']=True;report['missing_outputs']=missing
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    if args.require_complete and missing:raise SystemExit('Pair outputs are not complete')


if __name__=='__main__':main()
