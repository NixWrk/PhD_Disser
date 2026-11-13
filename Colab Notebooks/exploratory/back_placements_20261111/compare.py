"""Apply the previously verified planar replacement procedure to posterior FEM."""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from prepare import HERE,ROOT,PIPE,WORK,PREVIOUS,read,write,sha,MATERIALS
sys.path.insert(0,str(ROOT/'Colab Notebooks/exploratory/flat_ct_comparison_20261111'))
import study

# Reuse the exact numerical procedure, but keep new caches in this study.
study.WORK=WORK
SUBDIRS={'nik':'refined2p12_r8','georg':'refined2p12'}


def csvfile(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=keys);w.writeheader();w.writerows(rows)


def load_back(subject,side):
    folder=WORK/subject/SUBDIRS[subject];planfile=folder/'plan.local.json';p=read(planfile)
    ph=sha(planfile);complete=read(folder/'complete.local.json')
    assert complete['completed'] and complete['cases']==80 and complete['plan_sha256']==ph
    assert read(folder/'contact_qc.local.json')['passed']
    assert p['canonical_kernel_sha256']==sha(PIPE/'src/trkg4_lateral_cem_response.m')
    scenarios={};sources=[planfile,folder/'complete.local.json',folder/'contact_qc.local.json',
                         folder/'assembly_qc.local.json',WORK/subject/'depth_maps.local.json']
    for name in ['base','pulse_plus','pulse_minus','fat_plus25pct']:
        f=folder/(name+'.local.json');d=read(f);sources.append(f)
        assert d['plan_sha256']==ph
        rows=sorted((r for r in d['rows'] if r['side']==side),key=lambda r:r['size_mm'])
        assert [r['size_mm'] for r in rows]==list(range(50,141,10))
        for r in rows:
            original=folder/f'{name}_{r["id"]}.local.json'
            assert read(original)==r and r['plan_sha256']==ph
            assert r['qc']['system_relative_residual']<1e-7 and r['qc']['reciprocity_ohm']<1e-7
            sources.append(original)
        scenarios[name]=dict(Z_ohm=[r['Z_ohm'] for r in rows],
            J_logrho_ohm=[r['J_logrho_ohm'] for r in rows],truth_rho_ohm_m=d['scenario']['rho_ohm_m'])
    sources.extend([Path(study.__file__),ROOT/'Colab Notebooks/scorpion_v2/lateral_pilot.py',
                    HERE/'compare.py',PIPE/'src/trkg4_back_comparison.m'])
    profile=read(WORK/subject/'depth_maps.local.json')['line_profiles'][side]
    normalfile=WORK/subject/'normal_variants.local.json';normal=read(normalfile)
    for src in normal['source_hashes']:assert sha(src['path'])==src['sha256']
    assert normal['producer_sha256']==sha(HERE/'normal_variants.py')
    profile['normal_radius_comparison']=normal['line_profiles'][side]
    sources.extend([normalfile,HERE/'normal_variants.py'])
    return p,scenarios,profile,[dict(path=str(f),sha256=sha(f)) for f in sources]


def evaluate(subject,side):
    p,scenarios,profile,sources=load_back(subject,side)
    hct=profile['median_mm'];rows=[]
    proxies=[v['median_mm'] for v in profile['normal_radius_comparison'].values() if v['median_mm'] is not None]
    for h in sorted(set(study.H_GRID+[hct]+proxies)):
        d=study.diagnostics(study.model(h),scenarios)
        d.update(h_mm=h,h_is_CT_median_proxy=h==hct);rows.append(d)
        print(subject,side,'h',round(h,4),'rho',np.round(d['base']['rho'],5),
              'RMSE',round(d['base']['rmse'],5),flush=True)
    grid_best=min(rows,key=lambda r:r['base']['rmse']);i=rows.index(grid_best)
    if 0<i<len(rows)-1:
        fit_h=minimize_scalar(lambda h:study.fit(study.model(h),scenarios['base']['Z_ohm'])['rmse'],
            bounds=(rows[i-1]['h_mm'],rows[i+1]['h_mm']),method='bounded',options={'xatol':.01})
        d=study.diagnostics(study.model(fit_h.x),scenarios)
        d.update(h_mm=float(fit_h.x),h_is_CT_median_proxy=False,h_fitted_from_same_signal=True);rows.append(d)
    best=min(rows,key=lambda r:r['base']['rmse']);pairs=[]
    for row in rows:
        if row is best or row['h_is_CT_median_proxy']:
            m=study.model(row['h_mm'])
            row['bounded_estimator_derivative']=study.estimator_derivative(m,scenarios)
            row['joint_h_diagnostic']=study.h_diagnostic(row['h_mm'],row['base']['rho'],np.arange(10),scenarios)
            high=study.model(row['h_mm'],radial=4,angular=16,terms=2048)
            short=study.DiskModel.__new__(study.DiskModel)
            short.base,short.images,short.n=m.base,m.images[:,:2048],m.n[:2048]
            q=np.asarray(row['base']['rho']);z,j=m.evaluate(q);zs,js=short.evaluate(q);zh,jh=high.evaluate(q)
            eps=1e-4
            fd=np.column_stack([(m.evaluate(q*np.exp(eps*np.eye(2)[k]))[0]-
                m.evaluate(q*np.exp(-eps*np.eye(2)[k]))[0])/(2*eps) for k in range(2)])
            check=dict(max_disk_quadrature_Z_ohm=float(np.max(abs(zh-zs))),
                max_disk_quadrature_J_ohm=float(np.max(abs(jh-js))),
                max_series_2048_to_8192_Z_ohm=float(np.max(abs(z-zs))),
                derivative_max_scaled_error=float(np.max(abs(fd-j)/(1e-7+abs(j)*1e-5))))
            assert check['max_disk_quadrature_Z_ohm']<1e-3 and check['max_disk_quadrature_J_ohm']<1e-3
            assert check['derivative_max_scaled_error']<1
            row['planar_numerical_checks']=check
            for pair in itertools.combinations(range(10),2):
                v=study.diagnostics(m,scenarios,pair)
                v.update(h_mm=row['h_mm'],sizes_mm=[int(study.SIZES[i]) for i in pair]);pairs.append(v)
    # Nik's historical lateral data omit L100. Compare the same nine sizes as well.
    common=None
    if subject=='nik':
        idx=[i for i,size in enumerate(study.SIZES) if size!=100]
        reduced={name:dict(v,Z_ohm=np.asarray(v['Z_ohm'])[idx].tolist(),
                           J_logrho_ohm=np.asarray(v['J_logrho_ohm'])[idx].tolist()) for name,v in scenarios.items()}
        rr=[]
        for h in sorted(set(study.H_GRID+[hct,best['h_mm']])):
            v=study.diagnostics(study.Selected(study.model(h),idx),reduced);v['h_mm']=h;rr.append(v)
        common=dict(sizes_mm=study.SIZES[idx].tolist(),rows=rr,
                    best_sampled_h_mm=min(rr,key=lambda r:r['base']['rmse'])['h_mm'])
    result=dict(subject=subject,side=side,sizes_mm=study.SIZES.tolist(),frequency_hz=p['frequency_hz'],
        status='exploratory_hypothesis_not_validated',scenarios=scenarios,geometrical_proxy=profile,
        rows=rows,pairs=pairs,best_h_mm=best['h_mm'],best_grid_h_mm=grid_best['h_mm'],
        common_sizes_with_historical_lateral=common,source_hashes=sources,
        technical_bounds_ohm_m=study.BOUNDS,weights='identity_equal_ohm_residuals_assumption',
        planar_contact_model='finite_5mm_uniform_current_disk_area_averaged_voltage_not_CEM',
        FEM_contact_model='finite_5mm_CEM',h_grid_is_anatomical_uncertainty=False,
        upper_rho_is_soft_only=False,global_mesh_convergence_proven=False,physiological_validation=False)
    write(WORK/f'{subject}_{side}.local.json',result)
    print(subject,side,'comparison complete; best h',best['h_mm'],flush=True)


def summary(r,v,placement=None):
    q=np.asarray(v['base']['rho']);truth=np.asarray(v['truth_rho'])
    pulse=np.asarray(v['nonlinear_pulse_delta_q']);truepulse=np.asarray(v['true_pulse_delta_rho'])
    row=dict(subject=r['subject'],placement=placement or 'back_'+r['side'],h_mm=v['h_mm'],
        CT_median_proxy=v['h_mm']==r['geometrical_proxy']['median_mm'],best_signal_fit=v['h_mm']==r['best_h_mm'],
        rho_upper_effective_ohm_m=q[0],rho_lung_ohm_m=q[1],truth_lung_ohm_m=truth[1],
        lung_error_pct=100*(q[1]/truth[1]-1),baseline_RMSE_ohm=v['base']['rmse'],
        relative_signal_error_pct=100*v['base']['relative_signal_error'],
        lung_at_bound=v['base']['boundary'][1],pulse_lung_ohm_m=pulse[1],
        true_pulse_lung_ohm_m=truepulse[1],pulse_error_pct=100*abs(pulse[1]-truepulse[1])/abs(truepulse[1]),
        linear_pulse_lung_ohm_m=v['linear_pulse_delta_q'][1],fat25_lung_shift_ohm_m=v['fat_lung_shift'],
        lung_noise_gain=v['lung_noise_gain_ohm_m_per_ohm'],
        FEM_pulse_linearization_error=v['FEM_linear_pulse_relative_error'],
        linear_pulse_signal_residual=v['linear_planar_pulse_relative_signal_residual'],
        direct_planar_pulse_error=v['direct_planar_contrast_relative_signal_error'],
        bounded_estimator_step_difference=v.get('bounded_estimator_derivative',{}).get('maximum_step_difference'))
    for k,t in enumerate(MATERIALS):row['B_lung_from_'+t]=v['B'][1][k]
    return row


def export():
    results=[read(WORK/f'{s}_{side}.local.json') for s,side in itertools.product(SUBDIRS,['right','left'])]
    allrows=[];short=[];pairs=[];sensitivity=[];signals=[];transfer=[];sources={};checks=[];numerical=[]
    pulse_signals=[];depth_summary=[];centres=[];truth_rows=[]
    for r in results:
        for src in r['source_hashes']:
            assert sha(src['path'])==src['sha256'];sources[str(Path(src['path']).relative_to(ROOT))]=src['sha256']
        for v in r['rows']:
            row=summary(r,v);allrows.append(row)
            if row['CT_median_proxy'] or row['best_signal_fit']:
                short.append(row)
                for k,t in enumerate(MATERIALS):
                    transfer.append(dict(subject=r['subject'],side=r['side'],h_mm=v['h_mm'],tissue=t,
                        B_upper=v['B'][0][k],B_lung=v['B'][1][k],
                        nonlinear_estimator_lung=v['bounded_estimator_derivative']['matrices'][-1][1][k],
                        unrepresented_sensitivity=v['relative_unrepresented_sensitivity'][k],
                        fat25_B_lung=v['fat_B'][1][k]))
            S=np.asarray(v['S_absolute']);D=np.asarray(v['D_absolute']);B=np.asarray(v['B']);R=np.asarray(v['residual_sensitivity'])
            np.testing.assert_allclose(S,D@B+R,atol=1e-12,rtol=1e-12)
            assert np.all(np.isfinite(S)) and np.all(np.isfinite(B))
        for v in r['pairs']:
            row=summary(r,v);row.update(small_mm=v['sizes_mm'][0],large_mm=v['sizes_mm'][1],
                heldout_RMSE_ohm=v['heldout_rmse_ohm']);pairs.append(row)
        for name,sc in r['scenarios'].items():
            rho=np.asarray(sc['truth_rho_ohm_m']);j=np.asarray(sc['J_logrho_ohm']);z=np.asarray(sc['Z_ohm'])
            for i,size in enumerate(r['sizes_mm']):
                signals.append(dict(subject=r['subject'],side=r['side'],scenario=name,size_mm=size,Z_ohm=z[i]))
                for k,t in enumerate(MATERIALS):
                    sensitivity.append(dict(subject=r['subject'],side=r['side'],scenario=name,size_mm=size,tissue=t,
                        rho_ohm_m=rho[k],J_logrho_ohm=j[i,k],S_per_m=j[i,k]/rho[k],
                        elasticity=j[i,k]/z[i],absolute_log_sensitivity_share=abs(j[i,k])/np.abs(j[i]).sum()))
        for i,size in enumerate(r['sizes_mm']):
            pulse_signals.append(dict(subject=r['subject'],side=r['side'],size_mm=size,
                delta_Z_ohm=r['scenarios']['pulse_plus']['Z_ohm'][i]-r['scenarios']['pulse_minus']['Z_ohm'][i]))
        profile=r['geometrical_proxy']
        depth_summary.append(dict(subject=r['subject'],side=r['side'],median_mm=profile['median_mm'],
            minimum_mm=profile['min_mm'],maximum_mm=profile['max_mm'],IQR_mm=profile['iqr_mm'],
            rays_total=profile['rays_total'],rays_reaching_lung=profile['rays_reaching_lung']))
        checks.append(dict(subject=r['subject'],side=r['side'],full_h_cases=len(r['rows']),
            pair_cases=len(r['pairs']),all_saved_FEM_arrays_match_individual_answers=True,
            maximum_FEM_pulse_linearization_error=max(v['FEM_linear_pulse_relative_error'] for v in r['rows']),
            planar_checks=[v['planar_numerical_checks'] for v in r['rows'] if 'planar_numerical_checks' in v]))
    for subject in SUBDIRS:
        plan=read(WORK/subject/SUBDIRS[subject]/'plan.local.json')
        states={s['name']:s['rho_ohm_m'] for s in plan['scenarios']}
        for k,tissue in enumerate(MATERIALS):
            truth_rows.append(dict(subject=subject,tissue=tissue,base_rho_ohm_m=states['base'][k],
                pulse_plus_rho_ohm_m=states['pulse_plus'][k],pulse_minus_rho_ohm_m=states['pulse_minus'][k],
                delta_rho_ohm_m=states['pulse_plus'][k]-states['pulse_minus'][k],
                fat25_rho_ohm_m=states['fat_plus25pct'][k]))
        for c in plan['contacts']:
            for i,(role,xyz) in enumerate(zip(['A','M','N','B'],c['centres_lps_mm'])):
                centres.append(dict(subject=subject,side=c['side'],size_mm=c['size_mm'],role=role,
                    x_LPS_mm=xyz[0],y_LPS_mm=xyz[1],z_LPS_mm=xyz[2],
                    arc_offset_mm=c['arc_offsets_mm'][i],native_to_FEM_projection_mm=c['projection_mm'][i]))
        lateralfile=PREVIOUS/f'bmstu_{subject}.local.json';lateral=read(lateralfile)
        sources[str(lateralfile.relative_to(ROOT))]=sha(lateralfile)
        for src in lateral['source_hashes']:assert sha(src['path'])==src['sha256']
        for v in lateral['rows']:
            if v['h_mm']==lateral['best_h_mm'] or v['h_is_CT_median_proxy']:
                short.append(summary(lateral,v,placement='lateral'))
        f=WORK/subject/SUBDIRS[subject]/'numerical_controls.local.json';d=read(f)
        assert d['plan_sha256']==sha(f.parent/'plan.local.json')
        sources[str(f.relative_to(ROOT))]=sha(f)
        for group in ['quadrature','lateral_original_vs_refined_bulk']:
            for row in d[group]:
                numerical.append(dict(subject=subject,control=group,id=row.get('id','lateral'),size_mm=row['size_mm'],
                    relative_Z_difference=row['relative_Z_difference'],relative_J_l2_difference=row['relative_J_l2_difference'],
                    max_absolute_J_difference_ohm=max(row['absolute_J_difference_ohm'])))
    assert len(signals)==160 and len(sensitivity)==800
    csvfile('summary.csv',short);csvfile('h_scenarios.csv',allrows);csvfile('pairs.csv',pairs)
    csvfile('FEM_signals.csv',signals);csvfile('FEM_sensitivities.csv',sensitivity);csvfile('tissue_transfer.csv',transfer)
    csvfile('numerical_controls.csv',numerical)
    csvfile('pulse_signals.csv',pulse_signals);csvfile('depth_summary.csv',depth_summary)
    csvfile('known_truth.csv',truth_rows);csvfile('electrode_centres.csv',centres)
    write(HERE/'source_hashes.json',sources)
    write(HERE/'verification.json',dict(status='passed',checks=checks,signals=len(signals),sensitivity_values=len(sensitivity),
        source_hashes_verified=len(sources),producer_sha256=sha(__file__),
        interactive_camera_runtime_test='blocked_by_browser_local_file_policy',
        global_mesh_convergence_proven=False,physiological_validation=False))
    print('Exported',len(signals),'signals,',len(sensitivity),'sensitivities,',len(pairs),'pair cases',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--subject',choices=list(SUBDIRS))
    parser.add_argument('--side',choices=['right','left']);parser.add_argument('--export',action='store_true');a=parser.parse_args()
    if a.export:export()
    else:
        if not a.subject:parser.error('--subject is required')
        for side in [a.side] if a.side else ['right','left']:evaluate(a.subject,side)
