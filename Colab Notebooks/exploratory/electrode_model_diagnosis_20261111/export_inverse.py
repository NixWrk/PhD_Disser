"""Readable tables and plots of numerical candidates, with failure flags."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import HERE,PIPE,WORK,MATERIALS,read,write,sha

MAIN={
 'full_FEM_separate':'FEM · жир отдельно',
 'full_FEM_merged':'FEM · мягкие ткани + жир',
 'full_flat':'Двуслойная плоская',
 'sequential_flat_rho60_CT':'60 мм → плоская',
 'sequential_FEM_fat_fixed_rho60_CT':'60 мм → FEM · жир задан',
 'sequential_FEM_fat_merged_rho60_CT':'60 мм → FEM · мягкие ткани + жир'}


def csvwrite(name,rows):
    with (HERE/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run():
    summary=[];tissues=[];wave_rows=[];sources=[];numerical=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    for series in ['bmstu','scorpion']:
        for subject in ['nik','georg']:
            path=WORK/series/subject/'inverse_checked.local.json';d=read(path);sources.append(path)
            assert not d['missing_baselines'] and d['pending_pulse_checks']==0
            plan=read(PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}/plan.local.json')
            for r in d['results']:
                checks=[c for c in r['exact_pulse_checks'] if c['checked']]
                largest=max([c['relative_linearization_error'] for c in checks],default=None)
                name=r['method'];fixed60=name.startswith('sequential')
                limits=bool(r['bound_parameters']);rank=r['sensitivity_numerical_rank'];free=r['free_parameter_count']
                flags=[]
                if limits:flags.append('baseline_at_search_boundary')
                if rank<free:flags.append('rank_deficient')
                if not r['full_baseline_local_stationarity_passed']:flags.append('baseline_stationarity_failed')
                if not r['pulse_curve_within_technical_bounds']:flags.append('pulse_outside_technical_bounds')
                if largest is not None and largest>.05:flags.append('linearization_error_above_5pct_diagnostic')
                status=';'.join(flags) or 'numerically_checked_not_physiologically_validated'
                delta=np.asarray(r['exact_delta_rho_all']);rho=np.asarray(r['rho'])
                summary.append(dict(series=series,subject=subject,method=name,
                    rho_first_ohm_m=rho[0],rho_lung_ohm_m=rho[1],rho_fat_ohm_m=rho[4] if len(rho)==5 else None,
                    delta_first_peak_to_peak_ohm_m=float(np.ptp(delta[0])),delta_lung_peak_to_peak_ohm_m=float(np.ptp(delta[1])),
                    RMSE_all_sizes_ohm=r['RMSE_all_sizes_ohm'],RMSE_fitted_sizes_ohm=r['RMSE_fitted_sizes_ohm'],
                    pulse_linear_RMSE_mOhm=r['linear_pulse_RMSE_mOhm'],rank=rank,free_parameters=free,
                    condition_column_normalized=r['sensitivity_condition_column_normalized'],
                    at_boundary_parameters=';'.join(map(str,r['bound_parameters'])),
                    local_stationarity_passed=r['full_baseline_local_stationarity_passed'],
                    pulse_within_bounds=r['pulse_curve_within_technical_bounds'],direct_checks=len(checks),
                    max_direct_linearization_error=largest,status=status))
                for k in range(len(rho)):
                    if len(rho)==2:material=['upper_effective','lung'][k]
                    else:material=MATERIALS[k]
                    role='estimated'
                    if fixed60:
                        role='estimated_from_other_sizes' if k==1 else ('apparent_60mm_hypothesis' if k==0 or (k==4 and 'merged' in name) else 'fixed_scenario')
                    elif name=='full_FEM_separate' and k in [2,3]:role='fixed_scenario'
                    elif name=='full_FEM_merged':role='common_effective_parameter' if k in [0,4] else ('estimated' if k==1 else 'fixed_scenario')
                    tissues.append(dict(series=series,subject=subject,method=name,tissue=material,parameter_role=role,
                        rho_ohm_m=rho[k],delta_min_ohm_m=float(delta[k].min()),delta_max_ohm_m=float(delta[k].max()),
                        delta_peak_to_peak_ohm_m=float(np.ptp(delta[k])),status=status))
                    for i,phase in enumerate(plan['phase_rr']):wave_rows.append(dict(series=series,subject=subject,method=name,tissue=material,
                        phase_RR=phase,delta_rho_ohm_m=delta[k,i],rho_at_phase_ohm_m=rho[k]+delta[k,i],status=status))
                numerical.append(dict(series=series,subject=subject,method=name,
                    max_projection_Z_error_ohm=r.get('max_projection_Z_error_ohm'),max_projection_J_error_ohm=r.get('max_projection_J_error_ohm'),
                    maximum_scaled_projected_gradient=max(r['normalized_projected_baseline_gradient']),
                    full_stationarity_passed=r['full_baseline_local_stationarity_passed'],direct_checks=len(checks),
                    maximum_relative_linearization_error=largest))
            fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True)
            for pos,(name,label) in enumerate(MAIN.items()):
                r=next(r for r in d['results'] if r['method']==name)
                for k,(color,marker,offset) in enumerate([('#2166ac','o',-.13),('#ca6d19','s',.13)]):
                    bound=k in r['bound_parameters'];axes[0].scatter(r['rho'][k],pos+offset,color=color,marker='<' if bound else marker,s=65,
                        edgecolor='crimson' if bound else color,linewidths=1.4)
                    value=float(np.ptp(np.array(r['exact_delta_rho_all'])[k]));bad=bool(r['bound_parameters']) or not r['pulse_curve_within_technical_bounds']
                    if value>0:axes[1].scatter(value,pos+offset,facecolor='none' if bad else color,edgecolor='crimson' if bad else color,marker=marker,s=65)
            axes[0].set_yticks(range(len(MAIN)),list(MAIN.values()));axes[0].invert_yaxis()
            for ax in axes:ax.set_xscale('log');ax.grid(alpha=.25,axis='x');ax.set_ylim(len(MAIN)-.4,-.6)
            axes[0].set(xlabel='Базовое ρ, Ом·м',xlim=(.08,130),xticks=[.1,1,10,100],xticklabels=['0,1','1','10','100'])
            axes[1].set_xlabel('Размах расчётного пульсового Δρ, Ом·м')
            title=('Ник' if subject=='nik' else 'Георгий')+' · '+('МГТУ / реокардиомонитор' if series=='bmstu' else 'Scorpion')
            fig.suptitle(title+' · сравнение способов восстановления\nСиний: мягкие ткани / эффективный первый параметр; оранжевый: лёгкие',fontsize=12)
            fig.text(.5,.02,'Красный контур: достигнут предел поиска или пульсовая кривая вышла за допустимый интервал.\nВсе точки — расчётные кандидаты; физиологическая точность не установлена.',ha='center',fontsize=9)
            fig.tight_layout(rect=[0,.12,1,.88]);fig.savefig(HERE/f'{series}_{subject}_inverse_methods.png',dpi=180);plt.close(fig)
    csvwrite('inverse_method_comparison.csv',summary);csvwrite('tissue_estimates_and_pulses.csv',tissues)
    csvwrite('estimated_tissue_waveforms.csv',wave_rows);csvwrite('inverse_numerical_checks.csv',numerical)
    write(WORK/'inverse_export.local.json',dict(method_cases=len(summary),tissue_rows=len(tissues),wave_rows=len(wave_rows),
        sources=[dict(path=str(p),sha256=sha(p)) for p in sources],producer_sha256=sha(__file__)))
    print('inverse methods',len(summary),'tissue parameters',len(tissues),flush=True)


if __name__=='__main__':run()
