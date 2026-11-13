"""Known-truth replacement test: finite-disk two-layer inversion of CT/FEM data.

No heart geometry, volume or function is estimated. All rho values are ohm m.
The upper-layer parameter is effective; it is not labelled soft-only truth.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from geometry import HERE, ROOT, PIPE, WORK, read, sha, write

sys.path.insert(0, str(ROOT / 'Colab Notebooks/scorpion_v2'))
from lateral_pilot import DiskModel

SIZES = np.arange(50, 141, 10)
H_GRID = [5., 10., 15., 20., 30., 40., 50., 60., 80., 100., 120.]
BOUNDS = [.1, 100.]
TERMS = 8192
TISSUES = ['soft_background', 'lung', 'bone', 'heart', 'fat']


class Selected:
    def __init__(self, model, rows):
        self.model, self.rows = model, np.asarray(rows)

    def evaluate(self, rho):
        z, j = self.model.evaluate(rho)
        return z[self.rows], j[self.rows]


def model(h, radial=2, angular=8, terms=TERMS):
    path = WORK / 'kernels' / f'h{h:.6f}_r{radial}_a{angular}_n{terms}.npz'
    if path.exists():
        values = np.load(path)
        m = DiskModel.__new__(DiskModel)
        m.sizes, m.base, m.images, m.n = [values[k] for k in ('sizes','base','images','n')]
        return m
    m = DiskModel(SIZES, h, radial=radial, angular=angular, terms=terms)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, sizes=m.sizes, base=m.base, images=m.images, n=m.n)
    return m


def fit(m, y):
    """Exploit exact rho homogeneity; search ratio, then bounded scale.

    Dense log-ratio sampling plus refinement of every sampled minimum guards
    against choosing one local least-squares basin. It is not a uniqueness proof.
    """
    y = np.asarray(y); lo, hi = BOUNDS

    def at(t):
        ratio = np.exp(t)
        f = m.evaluate([1., ratio])[0]
        r1 = np.clip(float(f@y/(f@f)), max(lo,lo/ratio), min(hi,hi/ratio))
        rho = np.array([r1, r1*ratio]); residual = r1*f-y
        return float(residual@residual), rho

    grid = np.linspace(-np.log(hi/lo), np.log(hi/lo), 81)
    values = [at(t)[0] for t in grid]
    candidates = [at(grid[0]), at(grid[-1])]
    for i in range(1,len(grid)-1):
        if values[i] <= values[i-1] and values[i] <= values[i+1]:
            r = minimize_scalar(lambda t:at(t)[0], bounds=(grid[i-1],grid[i+1]),
                method='bounded', options=dict(xatol=1e-11))
            candidates.append(at(r.x))
    _, initial = min(candidates, key=lambda item:item[0])
    initial = np.clip(initial, lo, hi)
    opt = least_squares(lambda x:m.evaluate(np.exp(x))[0]-y, np.log(initial),
        jac=lambda x:m.evaluate(np.exp(x))[1], bounds=np.log(BOUNDS),
        ftol=1e-12, xtol=1e-12, gtol=1e-10, max_nfev=400)
    rho = np.exp(opt.x); z, jlog = m.evaluate(rho)
    return dict(rho=rho.tolist(), predicted=z.tolist(), rmse=float(np.sqrt(np.mean((z-y)**2))),
        relative_signal_error=float(np.linalg.norm(z-y)/np.linalg.norm(y)),
        boundary=[bool(x<lo*(1+1e-5) or x>hi*(1-1e-5)) for x in rho],
        jac_logrho=jlog.tolist(), optimizer_success=bool(opt.success),
        optimizer_optimality=float(opt.optimality), ratio_search_minima=len(candidates)-2)


def diagnostics(m, scenarios, indices=None):
    y = np.asarray(scenarios['base']['Z_ohm'])
    truth = np.asarray(scenarios['base']['truth_rho_ohm_m'])
    S = np.asarray(scenarios['base']['J_logrho_ohm'])/truth
    delta = np.asarray(scenarios['pulse_plus']['Z_ohm'])-scenarios['pulse_minus']['Z_ohm']
    true_delta = np.asarray(scenarios['pulse_plus']['truth_rho_ohm_m'])-scenarios['pulse_minus']['truth_rho_ohm_m']
    use = np.arange(len(y)) if indices is None else np.asarray(indices)
    selected = Selected(m, use)
    base = fit(selected, y[use]); q = np.asarray(base['rho'])
    D = np.asarray(base['jac_logrho'])/q
    K = np.linalg.pinv(D, rcond=1e-12); B = K@S[use]
    R = S[use]-D@B
    pulse = K@delta[use]
    plus = fit(selected, np.asarray(scenarios['pulse_plus']['Z_ohm'])[use])
    minus = fit(selected, np.asarray(scenarios['pulse_minus']['Z_ohm'])[use])
    nonlinear_pulse = np.asarray(plus['rho'])-minus['rho']
    fat = fit(selected, np.asarray(scenarios['fat_plus25pct']['Z_ohm'])[use])
    fat_truth=np.asarray(scenarios['fat_plus25pct']['truth_rho_ohm_m'])
    fat_S=np.asarray(scenarios['fat_plus25pct']['J_logrho_ohm'])[use]/fat_truth
    fat_D=np.asarray(fat['jac_logrho'])/fat['rho']
    fat_B=np.linalg.pinv(fat_D,rcond=1e-12)@fat_S
    columns_norm = np.linalg.norm(S[use], axis=0)
    remaining = [int(i) for i in range(len(y)) if i not in use]
    heldout = float(np.sqrt(np.mean((m.evaluate(q)[0][remaining]-y[remaining])**2))) if remaining else None
    # Direct contrast at the fitted base avoids assigning a baseline residual
    # to pulsation. A second calculation above independently refits both phases.
    increment_valid = bool(np.all(q-pulse/2>0) and np.all(q+pulse/2>0))
    direct_error = None; planar_nonlinearity = None
    if increment_valid:
        actual = selected.evaluate(q+pulse/2)[0]-selected.evaluate(q-pulse/2)[0]
        direct_error = float(np.linalg.norm(actual-delta[use])/np.linalg.norm(delta[use]))
        planar_nonlinearity=float(np.linalg.norm(actual-D@pulse)/np.linalg.norm(delta[use]))
    return dict(base=base, truth_rho=truth.tolist(), S_absolute=S[use].tolist(),
        D_absolute=D.tolist(), B=B.tolist(), residual_sensitivity=R.tolist(),
        relative_unrepresented_sensitivity=(np.linalg.norm(R,axis=0)/np.maximum(columns_norm,1e-30)).tolist(),
        singular_values_absolute=np.linalg.svd(D,compute_uv=False).tolist(),
        lung_noise_gain_ohm_m_per_ohm=float(np.linalg.norm(K[1])),
        noise_example_l2_1mohm_lung_error_bound=float(np.linalg.norm(K[1])*.001),
        true_pulse_delta_rho=true_delta.tolist(), linear_pulse_delta_q=pulse.tolist(),
        sensitivity_prediction_delta_q=(B@true_delta).tolist(),
        pulse_plus_fit=plus, pulse_minus_fit=minus,
        nonlinear_pulse_delta_q=nonlinear_pulse.tolist(),
        direct_planar_contrast_valid=increment_valid,
        direct_planar_contrast_relative_signal_error=direct_error,
        planar_nonlinearity_relative_to_FEM_contrast=planar_nonlinearity,
        FEM_linear_pulse_relative_error=float(np.linalg.norm(S[use]@true_delta-delta[use])/np.linalg.norm(delta[use])),
        linear_planar_pulse_relative_signal_residual=float(np.linalg.norm(D@pulse-delta[use])/np.linalg.norm(delta[use])),
        fat_plus25pct_fit=fat, fat_lung_shift=float(fat['rho'][1]-q[1]),
        fat_plus25pct_truth_rho=fat_truth.tolist(),fat_S_absolute=fat_S.tolist(),
        fat_D_absolute=fat_D.tolist(),fat_B=fat_B.tolist(),
        fat_linear_lung_shift=float(B[1,4]*truth[4]*.25),
        heldout_rmse_ohm=heldout, used_indices=use.tolist(),
        unconstrained_local_sensitivity_at_boundary=bool(any(base['boundary'])))


def load_case(series, subject):
    path = PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}'
    p, s = read(path/'plan.local.json'), read(path/'synthetic.local.json')
    scenarios = {v['name']:v for v in s['scenarios'] if not v['coarse']}
    required = ['base','pulse_plus','pulse_minus','fat_plus25pct']
    assert all(k in scenarios for k in required)
    sources = [path/'plan.local.json', path/'synthetic.local.json']
    for key in required:
        source = Path(scenarios[key]['source']); sources.append(source)
        original=read(source)
        assert not original['coarse']
        assert [v['size_mm'] for v in original['rows']]==p['sizes_mm']
        np.testing.assert_array_equal(original['rho_ohm_m'],scenarios[key]['truth_rho_ohm_m'])
        np.testing.assert_array_equal([v['Z_ohm'] for v in original['rows']],scenarios[key]['Z_ohm'])
        np.testing.assert_array_equal([v['J_logrho_ohm'] for v in original['rows']],scenarios[key]['J_logrho_ohm'])
        assert original['canonical_kernel_sha256']==sha(PIPE/'src/trkg4_lateral_cem_response.m')
    registry = PIPE/'configs/tissue_literature_v2.json'
    if 'registry_sha256' in p and p['registry_sha256'] != sha(registry):
        raise ValueError('Tissue registry changed')
    sources.append(registry)
    gp = WORK/subject/'geometry.local.json'
    geometry = read(gp)['placements'][series+'_lateral']; sources.append(gp)
    return p, scenarios, geometry, [dict(path=str(f),sha256=sha(f)) for f in sources]


def estimator_derivative(m, scenarios):
    """Differentiate the bounded nonlinear estimator, not its GN surrogate.

    FEM inputs are perturbed with the saved exact local FEM derivative. This
    checks the infinitesimal estimator map, not a new finite-amplitude FEM run.
    """
    base=scenarios['base']; y=np.asarray(base['Z_ohm'])
    truth=np.asarray(base['truth_rho_ohm_m']); j=np.asarray(base['J_logrho_ohm'])
    matrices=[]
    for step in (1e-3,3e-4):
        columns=[]
        for k in range(5):
            plus=np.asarray(fit(m,y+step*j[:,k])['rho'])
            minus=np.asarray(fit(m,y-step*j[:,k])['rho'])
            columns.append((plus-minus)/(2*step*truth[k]))
        matrices.append(np.column_stack(columns))
    return dict(logrho_steps=[1e-3,3e-4],matrices=[v.tolist() for v in matrices],
        maximum_step_difference=float(np.max(abs(matrices[0]-matrices[1]))),
        interpretation='bounded_nonlinear_refit_of_first_order_FEM_input_perturbation')


def h_diagnostic(h, q, indices, scenarios):
    derivatives=[]
    for step in (1e-3,3e-4):
        plus=Selected(model(h*np.exp(step)),indices).evaluate(q)[0]
        minus=Selected(model(h*np.exp(-step)),indices).evaluate(q)[0]
        derivatives.append((plus-minus)/(2*step))
    _,j=Selected(model(h),indices).evaluate(q)
    joint=np.column_stack([j,derivatives[-1]])
    singular=np.linalg.svd(joint,compute_uv=False)
    S=np.asarray(scenarios['base']['J_logrho_ohm'])/scenarios['base']['truth_rho_ohm_m']
    transfer=np.diag([*q,h])@np.linalg.pinv(joint,rcond=1e-12)@S
    return dict(log_parameter_order=['upper_rho','lung_rho','h'],
        jacobian_log_parameters=joint.tolist(),singular_values=singular.tolist(),
        numerical_rank=int(np.linalg.matrix_rank(joint)),
        condition=float(singular[0]/singular[-1]),
        maximum_h_derivative_step_difference=float(np.max(abs(derivatives[0]-derivatives[1]))),
        transfer_absolute_parameters=transfer.tolist(),
        local_unconstrained_diagnostic_not_anatomical_h_estimate=True)


def run():
    for series, subject in itertools.product(('bmstu','scorpion'), ('nik','georg')):
        p, scenarios, geometry, sources = load_case(series, subject)
        hct = geometry['median_mm']
        proxies=[v['median_mm'] for v in geometry['normal_radius_comparison'].values()
                 if v['median_mm'] is not None]
        hvalues = sorted(set(H_GRID+[hct]+proxies)) if hct is not None else H_GRID
        rows = []
        idx = [int(np.flatnonzero(SIZES==s)[0]) for s in p['sizes_mm']]
        for h in hvalues:
            m = Selected(model(h), idx)
            d = diagnostics(m, scenarios); d['h_mm']=h
            d['h_is_CT_median_proxy'] = h==hct
            rows.append(d)
            print(series,subject,'h',h,'rho',np.round(d['base']['rho'],4),'RMSE',round(d['base']['rmse'],4),flush=True)
        grid_best = min(rows,key=lambda r:r['base']['rmse'])
        position=rows.index(grid_best)
        if 0<position<len(rows)-1:
            result=minimize_scalar(lambda h:fit(Selected(model(h),idx),scenarios['base']['Z_ohm'])['rmse'],
                bounds=(rows[position-1]['h_mm'],rows[position+1]['h_mm']),
                method='bounded',options=dict(xatol=.01))
            d=diagnostics(Selected(model(result.x),idx),scenarios)
            d.update(h_mm=float(result.x),h_is_CT_median_proxy=False,h_fitted_from_same_signal=True)
            rows.append(d)
        best = min(rows,key=lambda r:r['base']['rmse'])
        for row in rows:
            if row is best or row['h_is_CT_median_proxy']:
                row['bounded_estimator_derivative']=estimator_derivative(Selected(model(row['h_mm']),idx),scenarios)
                row['joint_h_diagnostic']=h_diagnostic(row['h_mm'],row['base']['rho'],idx,scenarios)
        pairs = []
        for h in sorted(set([best['h_mm']]+([hct] if hct is not None else []))):
            m = Selected(model(h), idx)
            for pair in itertools.combinations(range(len(idx)),2):
                item = diagnostics(m, scenarios, pair)
                item['sizes_mm']=[p['sizes_mm'][i] for i in pair]
                item['h_mm']=h; pairs.append(item)
        result=dict(series=series,subject=subject,sizes_mm=p['sizes_mm'],frequency_hz=p['frequency_hz'],
            status='exploratory_hypothesis_not_validated',source_hashes=sources,
            geometrical_proxy=geometry,rows=rows,pairs=pairs,
            best_grid_h_mm=grid_best['h_mm'],best_h_mm=best['h_mm'],technical_bounds_ohm_m=BOUNDS,
            weights='identity_equal_ohm_residuals_assumption',
            contact_model='finite_5mm_uniform_current_disk_area_averaged_voltage_not_CEM',
            h_grid_is_anatomical_uncertainty=False,upper_rho_is_soft_only=False,
            global_mesh_convergence_proven=False,physiological_validation=False,
            back_FEM_evaluated=False)
        write(WORK/f'{series}_{subject}.local.json',result)


def verify():
    checks=[]
    for series, subject in itertools.product(('bmstu','scorpion'),('nik','georg')):
        load_case(series,subject)
        r=read(WORK/f'{series}_{subject}.local.json')
        selected=[v for v in r['rows'] if v['h_is_CT_median_proxy'] or v['h_mm']==r['best_h_mm']]
        for row in selected:
            h=row['h_mm']; low=model(h); high=model(h,radial=4,angular=16,terms=2048)
            q=np.asarray(row['base']['rho']); z,j=low.evaluate(q); zhi,jhi=high.evaluate(q)
            # Isolate disk quadrature from the already converged long image tail.
            low_short=DiskModel.__new__(DiskModel)
            low_short.base,low_short.images,low_short.n=low.base,low.images[:,:2048],low.n[:2048]
            zs,js=low_short.evaluate(q)
            eps=1e-4; fd=np.column_stack([(low.evaluate(q*np.exp(eps*np.eye(2)[k]))[0]-
                low.evaluate(q*np.exp(-eps*np.eye(2)[k]))[0])/(2*eps) for k in range(2)])
            checks.append(dict(series=series,subject=subject,h_mm=h,
                max_disk_quadrature_Z_ohm=float(np.max(abs(zhi-zs))),
                max_disk_quadrature_J_ohm=float(np.max(abs(jhi-js))),
                max_series_2048_to_8192_Z_ohm=float(np.max(abs(z-zs))),
                max_series_2048_to_8192_J_ohm=float(np.max(abs(j-js))),
                derivative_max_scaled_error=float(np.max(abs(fd-j)/(1e-7+abs(j)*1e-5)))))
    # Same-model known-truth recovery separates implementation error from mismatch.
    m=model(20.); truth=np.array([5.,12.]); y=m.evaluate(truth)[0]; recovered=fit(m,y)
    np.testing.assert_allclose(recovered['rho'],truth,rtol=1e-7,atol=1e-8)
    assert all(c['derivative_max_scaled_error']<1 for c in checks)
    assert all(c['max_disk_quadrature_Z_ohm']<1e-3 and c['max_disk_quadrature_J_ohm']<1e-3 for c in checks)
    tail=[]
    for h in (5.,120.):
        a=model(h);b=model(h,terms=16384)
        for q in ([.1,100.],[100.,.1],[.1,.1],[100.,100.]):
            za,ja=a.evaluate(q);zb,jb=b.evaluate(q)
            item=dict(h_mm=h,rho=q,max_Z_ohm=float(np.max(abs(za-zb))),
                      max_J_ohm=float(np.max(abs(ja-jb))))
            assert item['max_Z_ohm']<1e-6 and item['max_J_ohm']<1e-6
            tail.append(item)
    write(WORK/'verification.local.json',dict(checks=checks,extreme_ratio_tail_checks=tail,same_model_truth=truth.tolist(),
        same_model_recovered=recovered,producer_sha256=sha(__file__),
        finite_disk_source_sha256=sha(ROOT/'Colab Notebooks/scorpion_v2/lateral_pilot.py')))
    print('verification',checks,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['run','verify'])
    args=parser.parse_args();globals()[args.command]()
