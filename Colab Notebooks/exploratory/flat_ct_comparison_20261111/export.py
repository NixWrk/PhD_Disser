"""Export the replacement experiment without publishing raw CT or signal files."""
import csv
import itertools

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from geometry import HERE, ROOT, WORK, read, sha, write
from study import TISSUES

NAMES={'bmstu':'МГТУ','scorpion':'Scorpion','nik':'Ник','georg':'Георгий'}
LABELS=['Мягкие ткани','Лёгкие','Кость','Сердце','Жир']


def csvfile(name, rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def selected(r):
    return [v for v in r['rows'] if v['h_is_CT_median_proxy'] or v['h_mm']==r['best_h_mm']]


def summary_row(r,v):
    q=v['base']['rho'];t=v['truth_rho'];dq=v['nonlinear_pulse_delta_q'];dt=v['true_pulse_delta_rho']
    out=dict(series=r['series'],subject=r['subject'],h_mm=v['h_mm'],
        CT_median_proxy=v['h_mm']==r['geometrical_proxy']['median_mm'],best_signal_fit=v['h_mm']==r['best_h_mm'],
        rho_upper_effective=q[0],rho_lung=q[1],truth_rho_lung=t[1],
        lung_base_error_pct=100*(q[1]/t[1]-1),RMSE_ohm=v['base']['rmse'],
        relative_signal_error_pct=v['base']['relative_signal_error']*100,
        lung_at_search_bound=v['base']['boundary'][1],
        pulse_true_lung=dt[1],pulse_linear_lung=v['linear_pulse_delta_q'][1],
        pulse_nonlinear_lung=dq[1],pulse_nonlinear_error_pct=100*abs(dq[1]-dt[1])/abs(dt[1]),
        fat25_lung_shift=v['fat_lung_shift'],
        noise_l2_1mohm_lung_bound=v['noise_example_l2_1mohm_lung_error_bound'],
        FEM_pulse_linearization_error=v['FEM_linear_pulse_relative_error'],
        linear_pulse_signal_residual=v['linear_planar_pulse_relative_signal_residual'],
        direct_planar_pulse_signal_error=v['direct_planar_contrast_relative_signal_error'],
        planar_nonlinearity=v['planar_nonlinearity_relative_to_FEM_contrast'])
    for tissue,x in zip(TISSUES,v['B'][1]):out['B_lung_from_'+tissue]=x
    return out


def run():
    results=[read(WORK/f'{s}_{p}.local.json') for s,p in itertools.product(('bmstu','scorpion'),('nik','georg'))]
    verification=read(WORK/'verification.local.json')
    if verification['producer_sha256']!=sha(HERE/'study.py'):
        raise ValueError('Verify the final study code before export')
    sources={}
    for r in results:
        for ref in r['source_hashes']:
            if sha(ref['path'])!=ref['sha256']:raise ValueError('Calculation input changed')
            sources[str(ROOT.joinpath(ref['path']).relative_to(ROOT))]=ref['sha256']
    for subject in ('nik','georg'):
        for ref in read(WORK/subject/'geometry.local.json')['sources']:
            if sha(ref['path'])!=ref['sha256']:raise ValueError('Geometry input changed')
            sources[str(ROOT.joinpath(ref['path']).relative_to(ROOT))]=ref['sha256']
    allrows=[summary_row(r,v) for r in results for v in r['rows']]
    short=[summary_row(r,v) for r in results for v in selected(r)]
    csvfile('h_scenarios.csv',allrows);csvfile('summary.csv',short)
    pairrows=[];matrixrows=[];response=[];truth=[]
    for r in results:
        for v in r['pairs']:
            row=summary_row(r,v);row.update(size_small_mm=v['sizes_mm'][0],size_large_mm=v['sizes_mm'][1],
                heldout_RMSE_ohm=v['heldout_rmse_ohm']);pairrows.append(row)
        for v in r['rows']:
            for k,tissue in enumerate(TISSUES):
                for i,size in enumerate(r['sizes_mm']):
                    matrixrows.append(dict(series=r['series'],subject=r['subject'],h_mm=v['h_mm'],
                        size_mm=size,tissue=tissue,FEM_S_per_m=v['S_absolute'][i][k],
                        unrepresented_R_per_m=v['residual_sensitivity'][i][k],
                        flat_D_upper_per_m=v['D_absolute'][i][0],flat_D_lung_per_m=v['D_absolute'][i][1],
                        transfer_to_upper=v['B'][0][k],transfer_to_lung=v['B'][1][k],
                        fat25_FEM_S_per_m=v['fat_S_absolute'][i][k],
                        fat25_transfer_to_lung=v['fat_B'][1][k]))
            if 'bounded_estimator_derivative' in v:
                for k,tissue in enumerate(TISSUES):
                    response.append(dict(series=r['series'],subject=r['subject'],h_mm=v['h_mm'],tissue=tissue,
                        B_linear_lung=v['B'][1][k],
                        actual_bounded_estimator_lung_step_001=v['bounded_estimator_derivative']['matrices'][0][1][k],
                        actual_bounded_estimator_lung_step_0003=v['bounded_estimator_derivative']['matrices'][1][1][k],
                        step_difference=v['bounded_estimator_derivative']['maximum_step_difference'],
                        joint_h_condition=v['joint_h_diagnostic']['condition'],
                        joint_h_rank=v['joint_h_diagnostic']['numerical_rank'],
                        joint_h_transfer_to_lung=v['joint_h_diagnostic']['transfer_absolute_parameters'][1][k]))
        v=r['rows'][0]
        for k,tissue in enumerate(TISSUES):
            truth.append(dict(series=r['series'],subject=r['subject'],tissue=tissue,
                base_rho=v['truth_rho'][k],pulse_delta_rho=v['true_pulse_delta_rho'][k],
                fat25_rho=v['fat_plus25pct_truth_rho'][k]))
    csvfile('pairs.csv',pairrows);csvfile('sensitivities.csv',matrixrows)
    csvfile('estimator_derivatives.csv',response);csvfile('known_truth.csv',truth)
    geom=[];rays=[]
    for subject in ('nik','georg'):
        g=read(WORK/subject/'geometry.local.json')
        for name,v in g['placements'].items():
            row=dict(subject=subject,placement=name,**{k:v[k] for k in ['rays_total','rays_reaching_lung','median_mm','min_mm','max_mm','iqr_mm']})
            for radius,other in v['normal_radius_comparison'].items():row['median_radius_'+radius]=other['median_mm']
            geom.append(row)
            for offset,ray in zip(np.linspace(-70,70,len(v['rays'])),v['rays']):
                rows=dict(subject=subject,placement=name,nominal_trace_offset_mm=offset,depth_mm=ray['depth_mm'])
                rows.update({name+'_length_mm':x for name,x in zip(TISSUES,ray['before_lung_mm'])})
                rays.append(rows)
    csvfile('geometry_summary.csv',geom);csvfile('depth_profiles.csv',rays)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for ax,r in zip(axes.flat,results):
        rows=sorted(r['rows'],key=lambda x:x['h_mm']);h=[v['h_mm'] for v in rows]
        ax.plot(h,[v['base']['rho'][1] for v in rows],'o-',label='Плоская модель',color='#19628d')
        ax.axhline(rows[0]['truth_rho'][1],color='#bd4b34',ls='--',label='Задано в КТ/FEM')
        ax.axvline(r['geometrical_proxy']['median_mm'],color='#728151',ls=':',label='Медиана глубины по КТ')
        ax.set(title=f"{NAMES[r['series']]} · {NAMES[r['subject']]}",xlabel='Заданная толщина h, мм',ylabel='ρ лёгких, Ом·м',yscale='log',ylim=(.08,130))
        ax.grid(alpha=.18)
    axes[0,0].legend(fontsize=8)
    fig.savefig(HERE/'baseline_vs_h.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
    for ax,subject in zip(axes,('nik','georg')):
        g=read(WORK/subject/'geometry.local.json')
        for key,label in [('bmstu_lateral','Боковое размещение МГТУ'),('back_right','Справа на спине'),('back_left','Слева на спине')]:
            v=g['placements'][key]
            ax.plot(np.linspace(-70,70,len(v['rays'])),[x['depth_mm'] for x in v['rays']],label=label)
        ax.set(title=NAMES[subject],xlabel='Координата вдоль выбранной линии, мм',ylabel='Кожа → первое лёгкое, мм')
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    fig.savefig(HERE/'depth_profiles.png',dpi=180);plt.close(fig)

    best=[min(r['rows'],key=lambda v:v['base']['rmse']) for r in results]
    B=np.asarray([v['B'][1] for v in best])
    fig,ax=plt.subplots(figsize=(9,4.4),constrained_layout=True)
    im=ax.imshow(B,cmap='coolwarm',vmin=-max(1.,np.max(abs(B))),vmax=max(1.,np.max(abs(B))),aspect='auto')
    ax.set_xticks(range(5),LABELS);ax.set_yticks(range(4),[f"{NAMES[r['series']]} · {NAMES[r['subject']]}" for r in results])
    ax.set_title('Что линейная обратная задача приписывает Δρ лёгких\nh выбран по лучшей подгонке базового сигнала')
    for i,j in itertools.product(range(4),range(5)):ax.text(j,i,f'{B[i,j]:.4f}',ha='center',va='center',fontsize=10)
    fig.colorbar(im,ax=ax,label='Коэффициент B: Ом·м / Ом·м')
    fig.savefig(HERE/'tissue_transfer.png',dpi=180);plt.close(fig)

    counts=dict(datasets=len(results),full_size_h_cases=len(allrows),pair_cases=len(pairrows),
        underlying_unique_pairs=sum(len({tuple(v['sizes_mm']) for v in r['pairs']}) for r in results),FEM_reference_states=16,
        newly_computed_FEM_states=0,back_geometry_candidates=4,back_FEM_states=0)
    write(HERE/'verification.json',dict(**verification,counts=counts,
        sources_checked=len(sources),no_raw_CT_or_recordings_exported=True))
    write(HERE/'source_hashes.json',dict(inputs=sources,
        code={p.name:sha(p) for p in HERE.glob('*.py')},
        local_result_files={str(p.relative_to(ROOT)):sha(p) for p in WORK.glob('*.local.json')}))
    print('counts',counts)
    for r,v in zip(results,best):
        print(r['series'],r['subject'],'h',v['h_mm'],'true/fit',v['truth_rho'][1],v['base']['rho'][1],
              'signal error%',v['base']['relative_signal_error']*100,'pulse true/fit',v['true_pulse_delta_rho'][1],v['nonlinear_pulse_delta_q'][1])


if __name__=='__main__':
    run()
