"""Explicit observation sets and a 60/140-mm control, retaining frozen inputs."""
import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import ROOT, PIPE, WORK, read, write, sha
from inverse_methods import fem, flat, scalarfit
from matlab_job import launch

LOCAL = WORK / 'method_sets_20261112'
GROUPS = [('bmstu', 'nik'), ('bmstu', 'georg'), ('scorpion', 'nik'), ('scorpion', 'georg')]


def clean(v):
    if isinstance(v, dict): return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.generic): return clean(v.item())
    if isinstance(v, float) and not np.isfinite(v): return None
    return v


def csvwrite(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def prepare(series, subject):
    source = PIPE / f'output/exploratory/{series}_inverse_20261111/{subject}'
    p = read(source / 'plan.local.json')
    previous = read(WORK / series / subject / 'inverse_checked.local.json')
    folder = LOCAL / series / subject
    folder.mkdir(parents=True, exist_ok=True)
    sizes = np.asarray(p['sizes_mm']); use = np.flatnonzero(sizes >= 60)
    pair = np.flatnonzero(np.isin(sizes, [60, 140])); large = np.flatnonzero(sizes == 140)
    assert sizes[pair].tolist() == [60, 140]
    y = np.asarray(p['measured_Z_ohm']); fixed = np.asarray(p['initial_rho_ohm_m'])
    fem.WORK = source.parent; op = fem.Operator(subject)
    oldflat = next(r for r in previous['results'] if r['method'] == 'full_flat')
    flat.WORK = WORK
    m = flat.Selected(flat.model(oldflat['h_mm']), ((sizes - 50) // 10).astype(int))
    r60id = p['record_sources'][int(np.flatnonzero(sizes == 60)[0])]['record_id']
    r60 = next(r for r in read(WORK / 'observed.local.json')['records'] if r['id'] == r60id)
    results = []
    b = fem.fit(op, 'merged', fixed, y, indices=pair)
    results.append(dict(method='full_FEM_merged', rho=b['rho_ohm_m'],
                        z=b['prediction_ohm'], J=b['J_all_logrho_ohm'], fit_indices=pair.tolist(),
                        multistart=b['multistart']))
    f = flat.fit(flat.Selected(m, pair), y[pair]); z, J = m.evaluate(f['rho'])
    results.append(dict(method='full_flat', rho=f['rho'], z=z, J=J, fit_indices=pair.tolist()))
    soft = r60['rho_CT']
    for method in ['flat', 'FEM_fat_fixed', 'FEM_fat_merged']:
        rr = fixed.copy(); rr[0] = soft
        if method == 'FEM_fat_merged': rr[4] = soft
        def evaluate(lung):
            if method == 'flat': return m.evaluate([soft, lung])
            v = rr.copy(); v[1] = lung; return op(v)
        lung = scalarfit(evaluate, y, large); z, J = evaluate(lung)
        rho = [soft, lung] if method == 'flat' else rr.copy(); rho[1] = lung
        results.append(dict(method='sequential_' + method + '_rho60_CT', rho=rho,
                            z=z, J=J, fit_indices=large.tolist()))
    requests = []
    for r in results:
        if 'FEM' in r['method']:
            requests.append(dict(id=r['method'], rho_ohm_m=clean(r['rho']), indices=(use + 1).tolist()))
    sources = [source/'plan.local.json', source/'reduced.local.json',
               WORK/series/subject/'inverse_checked.local.json', WORK/'observed.local.json']
    write(folder/'candidates.local.json', clean(dict(series=series, subject=subject, h_mm=oldflat['h_mm'],
          rho60_source_id=r60id, sources=[dict(path=str(f), sha256=sha(f)) for f in sources],
          results=results, producer_sha256=sha(__file__), pair_is_optimal=False,
          old_windows_unchanged=True, physiological_validation=False)))
    write(folder/'job.local.json', dict(root=str(ROOT), work=str(folder/'full'), series=series,
          source_plan=str(source/'plan.local.json'), source_plan_sha256=sha(source/'plan.local.json'), requests=requests))
    print('PREPARED', series, subject, [(r['method'], np.round(r['rho'], 4).tolist()) for r in results], flush=True)


def finish():
    ledger = []; pairs = []; wave_rows = []; details = []; inputs = []
    for series, subject in GROUPS:
        folder = LOCAL/series/subject
        candidate_file=folder/('candidates_refined.local.json' if (folder/'candidates_refined.local.json').exists() else 'candidates.local.json')
        c = read(candidate_file)
        pfile = PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}/plan.local.json'
        p = read(pfile); sizes = np.asarray(p['sizes_mm']); use = np.flatnonzero(sizes >= 60)
        y = np.asarray(p['measured_Z_ohm'])[use]; wave = np.asarray(p['median_pulse_ohm'])[use]
        orig = read(WORK/series/subject/'inverse_checked.local.json')
        for r in orig['results']:
            fit = r['fitted_sizes_mm']; seq = r['method'].startswith('sequential')
            ids = [p['record_sources'][i]['record_id'] for i in use if sizes[i] in fit]
            ledger.append(dict(series=series, subject=subject, method=r['method'], set='all_available',
                fitted_sizes_mm=';'.join(map(str, fit)), fitted_record_ids=';'.join(ids),
                independent_Z_count=len(fit), free_parameters=r['free_parameter_count'],
                rho60_source=c['rho60_source_id'] if seq else '',
                rho_first_ohm_m=r['rho'][0], rho_lung_ohm_m=r['rho'][1],
                delta_first_p2p_ohm_m=r['delta_peak_to_peak_all'][0], delta_lung_p2p_ohm_m=r['delta_peak_to_peak_all'][1],
                RMSE_fit_ohm=r['RMSE_fitted_sizes_ohm'], RMSE_all_ohm=r['RMSE_all_sizes_ohm'],
                boundary=';'.join(map(str,r['bound_parameters'])), rank=r['sensitivity_numerical_rank'],
                condition=r['sensitivity_condition_column_normalized'],
                local_stationarity=r['full_baseline_local_stationarity_passed'],
                pulse_within_bounds=r['pulse_curve_within_technical_bounds'],
                provenance='previous_full_checked_result'))
        i60 = int(np.flatnonzero(sizes[use] == 60)[0])
        r60 = next(r for r in read(WORK/'observed.local.json')['records'] if r['id'] == c['rho60_source_id'])
        for r in c['results']:
            rho = np.asarray(r['rho']); isfem = 'FEM' in r['method']; seq = r['method'].startswith('sequential')
            z = np.asarray(r['z'])[use]; J = np.asarray(r['J'])[use]
            projection_z = 0.; projection_j = 0.; projection_ok = True
            if isfem:
                f = folder/r.get('full_check_folder','full')/(r['method']+'.local.json'); exact = read(f); inputs.append(f)
                zz = np.asarray([x['Z_ohm'] for x in exact['rows']]); jj = np.asarray([x['J_logrho_ohm'] for x in exact['rows']])
                assert [x['size_mm'] for x in exact['rows']] == sizes[use].tolist()
                projection_z = float(np.max(abs(zz-z))); projection_j = float(np.max(abs(jj-J)))
                projection_ok = bool(np.all(abs(zz-z) <= .001+1e-5*abs(zz)) and np.all(abs(jj-J) <= .0002+.003*abs(jj)))
                z, J = zz, jj
            fit = np.isin(use, r['fit_indices']); D = J/rho
            if seq:
                softwave = wave[i60]*r60['CT_factor']
                ds = D[:, 0] + (D[:, 4] if 'fat_merged' in r['method'] else 0)
                lungwave = D[fit,1] @ (wave[fit]-ds[fit,None]*softwave)/(D[fit,1]@D[fit,1])
                delta = np.zeros((len(rho),wave.shape[1])); delta[0]=softwave; delta[1]=lungwave
                if 'fat_merged' in r['method']:delta[4]=softwave
                Jfree=J[:,[1]]; free_rho=rho[[1]]; sensitivity=D[:,[1]]
            else:
                matrix = np.eye(2) if not isfem else fem.mapping('merged')[0]
                sensitivity = D@matrix; delta = matrix@(np.linalg.pinv(sensitivity[fit])@wave[fit])
                Jfree=J@matrix; free_rho=rho[:2]
            residual=z[fit]-y[fit]; gradient=Jfree[fit].T@residual; pg=gradient.copy()
            pg[(free_rho<=.100001)&(pg>0)] = 0; pg[(free_rho>=99.999)&(pg<0)] = 0
            stationarity=float(np.max(abs(pg)/np.maximum(np.linalg.norm(Jfree[fit],axis=0)*np.linalg.norm(residual),1.)))
            unit=sensitivity[fit]/np.maximum(np.linalg.norm(sensitivity[fit],axis=0),1e-30)
            boundary=np.flatnonzero((free_rho<=.100001)|(free_rho>=99.999)).tolist()
            inside=bool(np.all(rho[:,None]+delta >= .1-1e-10) and np.all(rho[:,None]+delta <=100+1e-10))
            row=dict(series=series,subject=subject,method=r['method'],set='pair_60_140',
                fitted_sizes_mm=';'.join(map(str,sizes[use][fit])),
                fitted_record_ids=';'.join(p['record_sources'][i]['record_id'] for i in np.asarray(r['fit_indices'])),
                independent_Z_count=int(fit.sum()),free_parameters=len(free_rho),
                rho60_source=c['rho60_source_id'] if seq else '',
                rho_first_ohm_m=float(rho[0]),rho_lung_ohm_m=float(rho[1]),
                delta_first_p2p_ohm_m=float(np.ptp(delta[0])),delta_lung_p2p_ohm_m=float(np.ptp(delta[1])),
                RMSE_fit_ohm=float(np.sqrt(np.mean(residual**2))),RMSE_all_ohm=float(np.sqrt(np.mean((z-y)**2))),
                boundary=';'.join(map(str,boundary)),rank=int(np.linalg.matrix_rank(sensitivity[fit])),
                condition=float(np.linalg.cond(unit)),local_stationarity=stationarity<.003,
                pulse_within_bounds=inside,provenance='new_full_CEM_check' if isfem else 'analytic_finite_disks')
            ledger.append(row); pairs.append(row)
            details.append(dict(**row,projection_Z_error_ohm=projection_z,projection_J_error_ohm=projection_j,
                projection_passed=projection_ok,scaled_projected_gradient=stationarity,full_J_logrho=J,
                Z_ohm=z,delta_rho=delta,rho=rho,reported_sizes_mm=sizes[use],
                search_refined_with_full_operator=bool(r.get('full_newton_step')),
                direct_pulse_extrema_check=False,physiological_validation=False))
            for k,phase in enumerate(p['phase_rr']):
                wave_rows.append(dict(series=series,subject=subject,method=r['method'],phase_RR=phase,
                    delta_first_ohm_m=delta[0,k],delta_lung_ohm_m=delta[1,k]))
        inputs += [pfile,candidate_file,WORK/series/subject/'inverse_checked.local.json']
    csvwrite(HERE/'observation_sets_and_results.csv',ledger)
    csvwrite(HERE/'pair_60_140_results.csv',pairs)
    csvwrite(HERE/'pair_tissue_waveforms.csv',wave_rows)
    write(LOCAL/'checked.local.json',clean(dict(results=details,sources=[dict(path=str(p),sha256=sha(p)) for p in inputs],
        producer_sha256=sha(__file__),original_results_unchanged=True,old_windows_unchanged=True)))
    print('FINISHED',len(ledger),'sets;',len(pairs),'new pairs; projected/full disagreements retained',
        [(d['series'],d['subject'],d['method']) for d in details if not d['projection_passed'] or not d['local_stationarity']],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','launch','finish']);a=parser.parse_args()
    if a.action=='prepare':
        with threadpool_limits(1):
            for s,u in GROUPS:prepare(s,u)
    elif a.action=='launch':
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda x:launch('trkg4_requested_tissue_checks',LOCAL/x[0]/x[1]/'job.local.json'),GROUPS))
    else:finish()
