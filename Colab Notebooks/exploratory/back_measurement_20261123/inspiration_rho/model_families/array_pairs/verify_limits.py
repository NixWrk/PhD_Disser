"""Read-only independent audit of both FEM limits. Requires all 72 fits.

Run python -B verify_limits.py after the producer exports the three CSVs.
Reconstruct objectives from original observations and exact CEM JSONs.
No exporter, optimizer or MATLAB call is used.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from verify_pairs import FAMILIES, HERE, PAIRS, PRIVATE, R0, READ_HASHES, ROOT, inputs, near, read_csv, read_json, sha

WORK = PRIVATE / 'model_families/array_pairs/fem_pair_limits'
MODELS = ('pure_fem_common', 'pure_fem_separate_q', 'mixed_flat60_fem')
MATERIALS = ('soft', 'lung', 'bone', 'heart', 'fat')
SIZES = (100, 140, 200)


def state(row):
    return row['model'], row['participant'], row['posture'], float(row['lung_upper_ohm_m'])


def design(row):
    return (*state(row), *(int(row[k]) for k in ('train_a_mm', 'train_b_mm', 'heldout_mm')))


def index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError(f'Duplicate row: {k}')
        result[k] = row
    return result


def require_keys(table, expected, label):
    missing = expected - table.keys()
    extra = table.keys() - expected
    if missing or extra:
        raise ValueError(f'{label}: {len(missing)} missing, {len(extra)} unexpected; '
                         f'first mismatch: {next(iter(missing or extra))}')


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O: assertions are part of the audit.')
    states = set(product(MODELS, ('U1', 'U2'), ('seated', 'lying'), (12, 30)))
    expected = {(*k, *pair) for k in states for pair in PAIRS}
    fits = index(read_csv(HERE/'fem_pair_limits.csv'), design)
    require_keys(fits, expected, 'fits')
    fields = index(read_csv(HERE/'fem_pair_limits_fields.csv'), lambda r: (*design(r), int(r['size_mm'])))
    require_keys(fields, {(*k, s) for k in expected for s in SIZES}, 'fields')
    profiles = defaultdict(dict)
    for (k, q), r in index(read_csv(HERE/'fem_pair_limits_profile.csv'),
                           lambda r: (design(r), float(r['rho_lung_ohm_m']))).items():
        profiles[k][q] = r
    require_keys(profiles, {k for k in expected if k[-3:] != PAIRS[0]}, 'new pair profiles')

    obs, _ = inputs(None)
    fixed = index(read_csv(FAMILIES/'fem/fem_inputs.csv'),
                  lambda r: (r['model_family'], r['participant'], r['posture']))
    controls = index((r for r in read_csv(FAMILIES/'comparison.csv') if state(r) in states), state)
    require_keys(controls, states, 'original pair references')
    primary = index((r for r in read_csv(HERE/'fem_pairs.csv') if design(r)[-3:] == PAIRS[0]),
                    lambda r: state(r)[:3])
    require_keys(primary, {k[:3] for k in states}, 'primary 60 mm anchors')
    manifest_path = WORK/'manifest.local.json'
    manifest = read_json(manifest_path)
    manifest_hash = sha(manifest_path)
    jobs = index(manifest['jobs'], lambda r: r['participant'])
    require_keys(jobs, {'U1', 'U2'}, 'participant caches')
    pipe = ROOT/'MATLAB_TRKG4_real_subjects'
    assert sha(pipe/'src/trkg4_lateral_cem_response.m') == manifest['kernel_sha256']
    assert sha(pipe/'configs/tissue_literature_v2.json') == manifest['registry_sha256']
    for item in manifest['source_files']:
        assert sha(item['path']) == item['sha256'], item['path']
    cache = {}
    for u, job in jobs.items():
        data = read_json(WORK/u/'cache.local.json')
        assert data['manifest_sha256'] == manifest_hash
        cache[u] = index(data['rows'], lambda r: Path(r['source']))
        for src in job['sources'].values():
            plan = read_json(src['plan'])
            for path, digest in ((src['plan'], src['plan_sha256']), (plan['mesh_path'], src['mesh_sha256']),
                                 (src['contacts_file'], src['contacts_sha256']), (src['shared_file'], src['shared_sha256'])):
                assert sha(path) == digest, path

    @lru_cache(None)
    def solve(u, path, digest, size, rho):
        item = cache[u][path]
        saved = read_json(path)
        assert path.parent.name == u, path
        if path.parent == WORK/u:
            assert saved['manifest_sha256'] == manifest_hash, path
        assert sha(path) == item['source_sha256'] == digest, path
        mesh = 'extended' if size == 200 else 'small'
        assert item['family'] == saved.get('family', mesh) == mesh
        assert item['size_mm'] == saved['size_mm'] == size and saved['id'] == f'right_L{size}'
        assert tuple(saved['rho_ohm_m']) == tuple(item['rho_ohm_m']) == rho, path
        for field in ('Z_ohm', 'J_logrho_ohm', 'qc'):
            assert saved[field] == item[field], (path, field)
        assert abs(saved['qc']['system_relative_residual']) < 1e-7
        assert abs(saved['qc']['reciprocity_ohm']) < 1e-7
        return saved

    maximum = Counter()
    types = defaultdict(Counter)
    n_profiles = 0

    def compare(metric, value, reported, tolerance=1e-9):
        near(value, reported, tolerance)
        maximum[metric] = max(maximum[metric], abs(value - float(reported)))

    for k, row in fits.items():
        model, u, pose, cap, a, b, held = k
        inp = fixed[model, u, pose]
        ref = controls[k[:4]]
        original = (a, b, held) == PAIRS[0]
        assert row['result_complete'] == 'True' and row['original_pair_replay'] == str(original), k
        assert row['heldout_used_for_selection'] == 'False' and row['family'] == ref['family']
        assert row['manifest_sha256'] == manifest_hash and ROOT/row['manifest_json'] == manifest_path
        assert row['kernel_sha256'] == manifest['kernel_sha256']
        assert row['calibration_source'] == inp['calibration_source']
        rho = [float(inp['rho_lung_reference_ohm_m'] if t == 'lung' else inp[f'rho_{t}_ohm_m']) for t in MATERIALS]
        for j, t in enumerate(MATERIALS):
            field = 'stage1_lung_reference_ohm_m' if t == 'lung' else f'rho_{t}_ohm_m'
            near(rho[j], row[field], 0)
        stage1 = float(inp['calibration_multiplier']) if model == 'pure_fem_separate_q' else rho[0]
        near(stage1, row['stage1_parameter'], 1e-14)
        z = {s: float(obs[u, pose, s]['ch1_median_Z_ohm']) for s in (60, *SIZES)}
        lower = float(inp['lung_lower_ohm_m'])
        assert lower == float(ref['lung_lower_ohm_m']) == float(row['lung_lower_ohm_m']) == rho[0]
        assert rho[1] == R0
        original_anchor = primary[k[:3]]
        assert row['anchor60_json'] == original_anchor['anchor60_json']
        assert row['anchor60_sha256'] == original_anchor['anchor60_sha256']
        if inp['baseline60_solve_sha256']:
            assert row['anchor60_sha256'] == inp['baseline60_solve_sha256']
        anchor = solve(u, ROOT/row['anchor60_json'], row['anchor60_sha256'], 60, tuple(rho))
        near(z[60], row['observed60_ohm'], 0)
        near(anchor['Z_ohm'], row['predicted60_at_r0_ohm'], 0)
        near(anchor['Z_ohm'] - z[60], row['error60_at_r0_ohm'], 1e-12)

        def predictions(record, q, sizes):
            assert lower <= q <= cap, (k, q)
            materials = (rho[0], q, *rho[2:])
            errors, derivatives = {}, {}
            for s in sizes:
                digest = record[f'solve_{s}_sha256']
                source = solve(u, ROOT/record[f'solve_{s}_json'], digest, s, materials)
                compare('prediction_ohm', source['Z_ohm'], record[f'predicted_{s}_ohm'], 0)
                derivatives[s] = source['J_logrho_ohm'][1]
                near(derivatives[s], record[f'j_lung_{s}_ohm'], 0)
                errors[s] = source['Z_ohm'] - z[s]
                if record is row:
                    f = fields[(*k, s)]
                    mesh = 'extended' if s == 200 else 'small'
                    basis = jobs[u]['sources'][mesh]
                    assert f['family'] == row['family'] and f['mesh_family'] == mesh
                    assert f['role'] == ('heldout' if s == held else 'train') and f['field_is_full_CEM'] == 'True'
                    assert f['solve_sha256'] == digest and f['solve_json'] == record[f'solve_{s}_json']
                    for name in ('mesh_sha256', 'contacts_sha256', 'shared_sha256'):
                        assert f[name] == basis[name]
                    near(float(f['z_contact_ohm_m2']), basis['z_contact_ohm_m2'], 0)
                    for name in ('system_relative_residual', 'reciprocity_ohm'):
                        near(float(f[name]), source['qc'][name], 0)
                    for t, j in zip(MATERIALS, source['J_logrho_ohm'], strict=True):
                        near(j, f[f'j_{t}_ohm'], 0)
                    near(q, f['rho_lung_ohm_m'], 0)
                    near(rho[0], f['rho_soft_ohm_m'], 0)
                    near(rho[4], f['rho_fat_ohm_m'], 0)
                    near(z[s], f['measured_Z_ohm'], 0)
                    near(z[s], row[f'observed_{s}_ohm'], 0)
                    near(source['Z_ohm'], f['predicted_Z_ohm'], 0)
                    near(errors[s], row[f'error_{s}_ohm'], 1e-12)
            loss = errors[a]**2 + errors[b]**2
            gradient = 2 * (errors[a]*derivatives[a] + errors[b]*derivatives[b])
            compare('SSE_ohm2', loss, record['objective_ohm2'])
            compare('gradient_ohm2', gradient, record['gradient_logrho_ohm2'])
            return loss, gradient

        q = float(row['rho_lung_ohm_m'])
        loss, grad = predictions(row, q, SIZES)
        near(math.sqrt(loss/2), row['train_rmse_ohm'])
        near(z[held], row['observed_heldout_ohm'], 0)
        pred = float(row[f'predicted_{held}_ohm'])
        near(pred, row['predicted_heldout_ohm'], 0)
        compare('heldout_error_ohm', pred-z[held], row['error_heldout_ohm'])
        near(100*(pred-z[held])/z[held], row['error_heldout_percent'])
        kind = 'lower' if q == lower else 'upper' if q == cap else 'interior'
        assert row['lung_solution'] == kind, k
        tol = manifest['gradient_tolerance_ohm2']
        assert {'lower': grad >= -tol, 'upper': grad <= tol, 'interior': abs(grad) <= tol}[kind], k
        types[f'{cap:g}_' + ('control' if original else 'variation')][kind] += 1
        if original:
            assert int(row['profile_nodes']) == 0 and kind == ref['lung_solution']
            near(q, ref['rho_lung_ohm_m'], 0)
            for s in SIZES:
                compare('control_error_ohm', float(row[f'error_{s}_ohm']), ref[f'error{s}_ohm'])
            near(math.sqrt(loss/2), ref['train_rmse_100_140_ohm'])
            near(pred, ref['predicted200_ohm'], 0)
            continue

        source = read_json(WORK/u/f'{model}__{pose}__cap{cap:g}__{a}_{b}.local.json')
        assert source['complete'] and source['manifest_sha256'] == manifest_hash
        assert q == source['result']['rho_lung_ohm_m'] and kind == source['result']['lung_solution']
        nodes = profiles[k]
        private = index(source['profile'], lambda p: p['rho_lung_ohm_m'])
        require_keys(nodes, set(private), f'profile {k}')
        assert len(nodes) == int(row['profile_nodes']) == source['result']['profile_nodes']
        assert {lower, R0, cap, q, *(r for r in (12, 17) if r <= cap)} <= nodes.keys(), k
        for x, p in nodes.items():
            n_profiles += 1
            assert p['family'] == row['family'] and float(p['lung_lower_ohm_m']) == lower
            exact = index(private[x]['fields'], lambda v: v['size_mm'])
            require_keys(exact, {a, b}, f'training fields {k} at {x}')
            for s in (a, b):
                assert exact[s]['source_sha256'] == p[f'solve_{s}_sha256']
                assert Path(exact[s]['source']) == ROOT/p[f'solve_{s}_json']
            assert not p.get(f'solve_{held}_sha256') and not p.get(f'predicted_{held}_ohm')
            value, g = predictions(p, x, (a, b))
            near(value, private[x]['objective_ohm2'])
            near(g, private[x]['gradient_logrho_ohm2'])
            assert loss <= value + 1e-9, (k, q, x)
    for path, digest in READ_HASHES.items():
        assert sha(path) == digest, f'Input changed during audit: {path}'
    return dict(status='PASS', fits=len(fits), fields=len(fields), profile_points=n_profiles,
                solutions=dict(types), maximum_absolute_differences=dict(maximum))


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2, allow_nan=False))

