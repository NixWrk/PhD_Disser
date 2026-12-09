"""Read-only replay of cap-12/30 CSVs, saved CEM sources and pair selection."""
from collections import Counter, defaultdict
from itertools import product
import math
from pathlib import Path
from statistics import mean

from fem_pair_limits import (
    CAPS, HERE, IDS, MANIFEST, MODELS, PAIRS, PIPE, ROOT, SIZES, TI, WORK,
    basis, check_field, fieldkey, read, rows, sha,
)

ALL_PAIRS = ((100, 140, 200), *PAIRS)
FROZEN = {
    'fem_pairs.py': '28a295a1a2f961d19dd89175bddb6067ca2c60ba02e740adfd6763d81c611372',
    'fem_pairs.m': '7ec3b09f590442c133a48e357b6298522b8a3995c452467cc465a3cfade9ea62',
    'fem_pairs.csv': '5918fd2913efe7f0d5be90b84009c61acaf5c96d0888e904943d3627bf637517',
    'fem_pairs_fields.csv': 'b8bb12698cba61357409449ed2c610316b0ceb6aedacc7e81f5765a636b81e49',
    'fem_pairs_profile.csv': '215d14884775e2a3d2b9ac69259925d9535a5352042e2b75feb5bc8a9699334b',
}


def case(row):
    return (row['participant'], row['model'], row['posture'], int(row['lung_upper_ohm_m']),
            int(row['train_a_mm']), int(row['train_b_mm']), int(row['heldout_mm']))


def verify():
    m = read(MANIFEST)
    digest = sha(MANIFEST)
    assert sha(HERE/'fem_pair_limits.m') == m['matlab_sha256']
    assert sha(HERE/'fem_pair_limits.py') == m['python_sha256']
    assert sha(PIPE/'src/trkg4_lateral_cem_response.m') == m['kernel_sha256']
    assert sha(PIPE/'configs/tissue_literature_v2.json') == m['registry_sha256']
    for src in m['source_files']:
        assert sha(src['path']) == src['sha256'], src['path']
    for name, value in FROZEN.items():
        assert sha(HERE/name) == value, name

    fit = rows(HERE/'fem_pair_limits.csv')
    fields = rows(HERE/'fem_pair_limits_fields.csv')
    profiles = rows(HERE/'fem_pair_limits_profile.csv')
    frozen = rows(HERE/'fem_pairs.csv')
    assert list(fit[0]) == list(frozen[0])
    expected = {(u, model, posture, cap, *pair)
                for u, model, posture, cap, pair in product(('U1','U2'), IDS, ('lying','seated'), CAPS, ALL_PAIRS)}
    assert len(fit) == len(expected) == 72 and {case(r) for r in fit} == expected
    assert len(fields) == 216 and len({(case(r),int(r['size_mm'])) for r in fields}) == 216
    assert {(case(r),int(r['size_mm'])) for r in fields} == set(product(expected, SIZES))
    assert len({(case(r),float(r['rho_lung_ohm_m'])) for r in profiles}) == len(profiles)
    refs = {(r['participant'],r['model'],r['posture'],int(r['lung_upper_ohm_m'])):r
            for r in rows(MODELS/'comparison.csv') if r['model'] in IDS and int(r['lung_upper_ohm_m']) in CAPS}
    frozen60 = {(r['participant'],r['model'],r['posture']):r for r in frozen}
    obs = {(r['participant'],r['posture'],int(r['size_mm'])):float(r['ch1_median_Z_ohm'])
           for r in rows(MODELS.parent.parent/'pulse_levels_20261119.csv')
           if r['pair'] == 'back_arm' and r['window'] == 'inspiration_candidate'}

    inventory = {}
    new_counts = {}
    requests = defaultdict(list)
    worst_res = worst_rec = 0.
    for job in m['jobs']:
        u, sources = job['participant'], job['sources']
        basis(sources)
        cache = read(WORK/u/'cache.local.json')
        assert cache['manifest_sha256'] == digest
        index = {}
        original = {fieldkey(r):r for r in job['imports']}
        new_paths = set()
        for r in cache['rows']:
            k = fieldkey(r)
            assert k not in index
            check_field(r,sources)
            rp = Path(r['source'])
            assert rp.parent.name == u
            if k in original:
                assert r == original[k]
            else:
                assert rp.parent == WORK/u and read(rp)['manifest_sha256'] == digest
                assert r['provenance'] == 'array_pair_limits_full_CEM'
                new_paths.add(rp)
            index[k] = r
            worst_res = max(worst_res, abs(r['qc']['system_relative_residual']))
            worst_rec = max(worst_rec, abs(r['qc']['reciprocity_ohm']))
        done = read(WORK/u/'complete.local.json')
        assert done['completed'] and done['new_full_solves'] == cache['new_full_solves'] == len(new_paths)
        assert set((WORK/u).glob('solve_*.local.json')) == new_paths
        assert set(original) <= index.keys()
        for req in cache['requests']:
            requests[u,req['state'],req['train_a_mm'],req['train_b_mm']].append(req)
        inventory[u] = index
        new_counts[u] = len(new_paths)

    control_deltas = defaultdict(float)
    max_interior = max_gap = 0.
    totals = defaultdict(list)
    for row in fit:
        u, model, pose, cap, a, b, h = key = case(row)
        base = frozen60[u,model,pose]
        for k in ('stage1_parameter','stage1_parameter_unit','calibration_source','stage1_lung_reference_ohm_m',
                  'lung_lower_ohm_m','observed60_ohm','predicted60_at_r0_ohm','error60_at_r0_ohm',
                  'anchor60_json','anchor60_sha256',*('rho_'+t+'_ohm_m' for t in ('soft','fat','bone','heart'))):
            assert row[k] == base[k], (key,k)
        assert row['result_complete'] == 'True' and row['heldout_used_for_selection'] == 'False'
        assert (ROOT/row['manifest_json']).resolve() == MANIFEST and row['manifest_sha256'] == digest
        assert row['kernel_sha256'] == m['kernel_sha256']
        q = float(row['rho_lung_ohm_m'])
        lo = float(row['lung_lower_ohm_m'])
        assert lo <= q <= cap
        rho = [float(row['rho_'+t+'_ohm_m']) for t in TI]
        def exact(size, param):
            vector = rho.copy()
            vector[1] = param
            return inventory[u]['extended' if size == 200 else 'small',size,tuple(vector)]
        def objective(param):
            e1 = exact(a,param)['Z_ohm'] - obs[u,pose,a]
            e2 = exact(b,param)['Z_ohm'] - obs[u,pose,b]
            return e1**2 + e2**2, 2*(e1*exact(a,param)['J_logrho_ohm'][1]+e2*exact(b,param)['J_logrho_ohm'][1])
        anchor = exact(60,float(row['stage1_lung_reference_ohm_m']))
        assert anchor['Z_ohm'] == float(row['predicted60_at_r0_ohm'])
        assert sha(ROOT/row['anchor60_json']) == row['anchor60_sha256']
        sse,g = objective(q)
        assert float(row['objective_ohm2']) == sse and abs(float(row['gradient_logrho_ohm2'])-g) < 1e-10
        assert float(row['train_rmse_ohm']) == math.sqrt(sse/2)
        solution = row['lung_solution']
        assert solution == ('lower' if q == lo else 'upper' if q == cap else 'interior')
        tol = m['gradient_tolerance_ohm2']
        if solution == 'interior':
            max_interior = max(max_interior, abs(g))
            assert abs(g) <= tol
        elif solution == 'lower':
            assert g >= -tol
        else:
            assert g <= tol
        src_job, = [j for j in m['jobs'] if j['participant'] == u]
        for detail in (f for f in fields if case(f) == key):
            size = int(detail['size_mm'])
            f = exact(size,q)
            z = f['Z_ohm']
            observed = obs[u,pose,size]
            assert z == float(row[f'predicted_{size}_ohm']) == float(detail['predicted_Z_ohm'])
            assert observed == float(row[f'observed_{size}_ohm']) == float(detail['measured_Z_ohm'])
            assert z-observed == float(row[f'error_{size}_ohm'])
            assert float(row[f'j_lung_{size}_ohm']) == f['J_logrho_ohm'][1]
            assert [float(detail['j_'+t+'_ohm']) for t in TI] == f['J_logrho_ohm']
            assert (ROOT/row[f'solve_{size}_json']).resolve() == Path(f['source']) == (ROOT/detail['solve_json']).resolve()
            assert f['source_sha256'] == row[f'solve_{size}_sha256'] == detail['solve_sha256']
            assert detail['field_is_full_CEM'] == 'True' and detail['mesh_family'] == f['family']
            src = src_job['sources'][f['family']]
            assert all(detail[k] == src[k] for k in ('mesh_sha256','contacts_sha256','shared_sha256'))
            assert float(detail['z_contact_ohm_m2']) == src['z_contact_ohm_m2']
            assert detail['role'] == ('heldout' if size == h else 'train')
        held = exact(h,q)['Z_ohm']
        error = held - obs[u,pose,h]
        assert float(row['predicted_heldout_ohm']) == held and float(row['observed_heldout_ohm']) == obs[u,pose,h]
        assert float(row['error_heldout_ohm']) == error and float(row['error_heldout_percent']) == 100*error/obs[u,pose,h]
        totals[cap,a,b,h].append((solution,error,float(row['train_rmse_ohm'])))
        nodes = [p for p in profiles if case(p) == key]
        assert len(nodes) == int(row['profile_nodes'])
        if (a,b) == (100,140):
            ref = refs[u,model,pose,cap]
            assert row['original_pair_replay'] == 'True' and row['fit_status'] == 'exact_original_replay'
            assert solution == ref['lung_solution'] and not nodes
            for k,value in dict(rho_lung_ohm_m=q,train_rmse_100_140_ohm=math.sqrt(sse/2),
                                error100_ohm=exact(100,q)['Z_ohm']-obs[u,pose,100],
                                error140_ohm=exact(140,q)['Z_ohm']-obs[u,pose,140],predicted200_ohm=held,
                                observed200_ohm=obs[u,pose,h],error200_ohm=error,error200_percent=100*error/obs[u,pose,h]).items():
                control_deltas[k] = max(control_deltas[k],abs(float(ref[k])-value))
        else:
            assert row['original_pair_replay'] == 'False'
            assert {lo,float(row['stage1_lung_reference_ohm_m']),float(cap),q} <= {float(p['rho_lung_ohm_m']) for p in nodes}
            reqs = requests[u,f'{model}__{pose}__cap{cap}',a,b]
            assert reqs[-1]['role'] == 'heldout_after_selection' and reqs[-1]['r'] == q and reqs[-1]['size_mm'] == h
            for req in reqs[:-1]:
                assert req['role'] == 'train' and req['size_mm'] in (a,b) and lo <= req['r'] <= cap
            for p in nodes:
                test_q = float(p['rho_lung_ohm_m'])
                assert lo <= test_q <= cap
                ev, grad = objective(test_q)
                assert abs(float(p['objective_ohm2'])-ev) < 1e-10 and abs(float(p['gradient_logrho_ohm2'])-grad) < 1e-10
                for size in (a,b):
                    f = exact(size,test_q)
                    assert p[f'solve_{size}_sha256'] == f['source_sha256'] and float(p[f'predicted_{size}_ohm']) == f['Z_ohm']
                    assert float(p[f'j_lung_{size}_ohm']) == f['J_logrho_ohm'][1]
                assert not p[f'solve_{h}_sha256']
        # Includes nodes that became available later, even for replayed fits.
        nodes_by_size = [{v[1] for _,size,v in inventory[u] if size == s and lo <= v[1] <= cap
                          and v[0] == rho[0] and list(v[2:]) == rho[2:]} for s in (a,b)]
        gap = sse-min(objective(v)[0] for v in set.intersection(*nodes_by_size))
        max_gap = max(max_gap,gap)
        assert gap < 1e-6
    assert len(refs) == 24 and max(control_deltas.values()) < 2e-12
    by_case = {case(r): r for r in fit}
    for (u, model, posture, cap, a, b, h), r in by_case.items():
        if cap == 30:
            smaller = by_case[u,model,posture,12,a,b,h]
            assert float(r['objective_ohm2']) <= float(smaller['objective_ohm2']) + 1e-6
    return dict(rows=len(fit), columns=len(fit[0]), controls=len(refs), control_max_deltas=dict(control_deltas),
                frozen_files_verified=len(FROZEN),
                field_rows=len(fields), profile_rows=len(profiles), new_fields=new_counts,
                cache_requests=sum(len(v) for v in requests.values()),
                cache_hits=sum(r['cache_hit'] for v in requests.values() for r in v),
                max_sampled_SSE_improvement_ohm2=max_gap, max_interior_gradient_ohm2=max_interior,
                max_cache_relative_residual=worst_res,max_cache_reciprocity_ohm=worst_rec,
                summary=[dict(cap=cap,pair=[a,b],heldout=h,solutions=dict(Counter(x[0] for x in v)),
                              heldout_MAE_ohm=mean(abs(x[1]) for x in v), heldout_range_ohm=[min(x[1] for x in v),max(x[1] for x in v)])
                         for (cap,a,b,h),v in sorted(totals.items())],
                csv_sha256=sha(HERE/'fem_pair_limits.csv'))

