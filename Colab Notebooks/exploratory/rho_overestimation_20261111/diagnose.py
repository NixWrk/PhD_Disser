"""Separate numerical, identifiability and model-mismatch causes of large rho.

Reuses frozen full FEM results; new numerical experiments use the canonical
finite-disk two-layer model. No placements, tissue masks or old fits are changed.
"""
import csv
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares, minimize_scalar

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FLAT=HERE.parent/'flat_ct_comparison_20261111'
sys.path.insert(0,str(FLAT))
from geometry import read,sha,write,PIPE
import study as flat

WORK=PIPE/'output/exploratory/rho_overestimation_20261111'
NAMES={'bmstu':'МГТУ','scorpion':'Scorpion','nik':'Ник','georg':'Георгий'}
SOURCES={}


def load(path):
    p=Path(path);SOURCES[str(p.relative_to(ROOT))]=sha(p);return read(p)


def table(name,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def conditional_flat(m,y,lung):
    """Bounded one-dimensional upper-rho fit with all sampled minima refined."""
    y=np.asarray(y)
    def at(t):
        q=np.array([np.exp(t),lung]);z,j=m.evaluate(q)
        return float(np.sum((z-y)**2)),q,z,j
    grid=np.linspace(np.log(.1),np.log(100),81);costs=[at(t)[0] for t in grid]
    candidates=[at(grid[0]),at(grid[-1])]
    for i in range(1,len(grid)-1):
        if costs[i]<=costs[i-1] and costs[i]<=costs[i+1]:
            r=minimize_scalar(lambda t:at(t)[0],bounds=grid[i-1:i+2:2],method='bounded',options={'xatol':1e-12})
            candidates.append(at(r.x))
    cost,q,z,j=min(candidates,key=lambda x:x[0]);e=y-z
    a=j[:,0];v=j[:,1]-a*(a@j[:,1])/(a@a)
    return dict(rho_upper=float(q[0]),fixed_lung=float(lung),rmse=float(np.sqrt(cost/len(y))),
        joint_log_sensitivity_norm=float(np.linalg.norm(j[:,1])),
        independent_log_sensitivity_norm=float(np.linalg.norm(v)),
        objective_derivative_log_lung=float(-2*(j[:,1]@e)),
        residual_dot_independent_lung=float(v@e),
        upper_at_bound=bool(q[0]<.100001 or q[0]>99.999),prediction=z.tolist(),Jlog=j.tolist())


def sensitivity(rho,j,active):
    rho=np.asarray(rho);j=np.asarray(j);a=j[:,[k for k in active if k!=1]]
    v=j[:,1]-a@np.linalg.pinv(a)@j[:,1]
    norm=float(np.linalg.norm(v));raw=float(np.linalg.norm(j[:,1]))
    identified=norm>1e-10*max(raw,1.)
    return dict(lung_Jlog_norm_ohm=raw,independent_lung_Jlog_norm_ohm=norm,
        independent_fraction=norm/raw if raw else None,
        local_lung_column_independent=bool(identified),
        lung_absolute_noise_gain=rho[1]/norm if identified else None,
        lung_error_for_1mohm_l2=rho[1]*.001/norm if identified else None,
        active_rank=int(np.linalg.matrix_rank(j[:,active])),parameters=len(active))


def source_arrays(answer):
    return np.array([r['Z_ohm'] for r in answer['rows']]),np.array([r['J_logrho_ohm'] for r in answer['rows']])


def run():
    WORK.mkdir(parents=True,exist_ok=True)
    controls=[];truth=np.array([5.,12.]);target=flat.model(20.).evaluate(truth)[0]
    plus=truth*np.exp([.01,-.02]);minus=truth*np.exp([-.01,.02])
    zplus=flat.model(20.).evaluate(plus)[0];zminus=flat.model(20.).evaluate(minus)[0]
    for h in [5.,10.,18.,19.,20.,21.,22.,30.,40.,60.,80.]:
        fitted=flat.fit(flat.model(h),target)
        fp=flat.fit(flat.model(h),zplus);fm=flat.fit(flat.model(h),zminus)
        controls.append(dict(true_h_mm=20.,used_h_mm=h,true_rho_upper=5.,true_rho_lung=12.,
            estimated_rho_upper=fitted['rho'][0],estimated_rho_lung=fitted['rho'][1],
            rmse_ohm=fitted['rmse'],signal_error_pct=100*fitted['relative_signal_error'],
            lung_at_bound=fitted['boundary'][1],true_pulse_lung=float(plus[1]-minus[1]),
            estimated_pulse_lung=float(fp['rho'][1]-fm['rho'][1]),
            pulse_phase_at_bound=bool(fp['boundary'][1] or fm['boundary'][1])))
    exact=next(c for c in controls if c['used_h_mm']==20.)
    np.testing.assert_allclose([exact['estimated_rho_upper'],exact['estimated_rho_lung']],truth,rtol=1e-8)
    np.testing.assert_allclose(exact['estimated_pulse_lung'],exact['true_pulse_lung'],rtol=1e-8)
    m=flat.model(20.);z=m.evaluate([5.,5.])[0]
    np.testing.assert_allclose(m.evaluate([15.,15.])[0],3*z,rtol=1e-12,atol=1e-10)
    point=8*5/(3*np.pi*(flat.SIZES/1000))
    unit_check=dict(homogeneous_rho=5.,minimum_finite_to_point_ratio=float(min(z/point)),
        maximum_finite_to_point_ratio=float(max(z/point)),homogeneous_scale_3_passed=True)
    table('thickness_only_control.csv',controls)

    profiles=[];push=[];real=[];oldprofiles=[];holdout=[];same_model=[];conditional_full=[]
    for series,subject in itertools.product(('bmstu','scorpion'),('nik','georg')):
        folder=PIPE/f'output/exploratory/{series}_inverse_20261111/{subject}'
        p=load(folder/'plan.local.json');baselines=load(folder/'baselines.local.json')
        current=load(flat.WORK/f'{series}_{subject}.local.json')
        reference=load(folder/'synthetic.local.json')
        scenarios={s['name']:s for s in reference['scenarios'] if not s['coarse']}
        y=np.asarray(scenarios['base']['Z_ohm']);lung=scenarios['base']['truth_rho_ohm_m'][1]
        idx=[int(np.flatnonzero(flat.SIZES==x)[0]) for x in p['sizes_mm']]
        for row in flat_selected(current):
            mode='CT_depth_proxy' if row['h_is_CT_median_proxy'] else 'best_signal_h'
            model=flat.Selected(flat.model(row['h_mm']),idx)
            nodes=np.unique(np.r_[np.geomspace(.1,100,31),lung,row['base']['rho'][1],12.,50.])
            for value in nodes:
                result=conditional_flat(model,y,value)
                profiles.append(dict(series=series,subject=subject,h_mode=mode,h_mm=row['h_mm'],
                    true_lung=lung,**{k:v for k,v in result.items() if k not in ['prediction','Jlog']}))
            conditional=conditional_flat(model,y,lung)
            step=1e-4
            cplus=conditional_flat(model,y,lung*np.exp(step))['rmse']**2*len(y)
            cminus=conditional_flat(model,y,lung*np.exp(-step))['rmse']**2*len(y)
            finite_difference=(cplus-cminus)/(2*step)
            derivative=conditional['objective_derivative_log_lung']
            np.testing.assert_allclose(finite_difference,derivative,rtol=1e-4,atol=1e-3)
            push.append(dict(series=series,subject=subject,h_mode=mode,h_mm=row['h_mm'],
                true_lung=lung,final_fitted_lung=row['base']['rho'][1],
                rmse_at_true_lung=conditional['rmse'],rmse_at_fitted_lung=row['base']['rmse'],
                direction_from_true_lung='increase' if derivative<0 else 'decrease',
                profiled_objective_derivative=derivative,profiled_objective_derivative_FD=finite_difference,
                residual_projection_score=conditional['residual_dot_independent_lung'],
                independent_lung_sensitivity=conditional['independent_log_sensitivity_norm'],
                upper_at_true_lung=conditional['rho_upper'],upper_bound_at_true_lung=conditional['upper_at_bound']))
        for item in baselines:
            b=item['best'];a=load(Path(b['full_answer']));z,j=source_arrays(a)
            np.testing.assert_allclose(z,b['full_prediction_ohm'],atol=1e-10)
            active={'separate':[0,1,4],'five':[0,1,2,3,4]}.get(item['model'])
            if active is None:
                j=j.copy();j[:,0]+=j[:,4];active=[0,1]
            rho=np.asarray(b['rho_ohm_m'])
            real.append(dict(series=series,subject=subject,model=item['model'],
                rho_soft=rho[0],rho_lung=rho[1],rho_bone=rho[2],rho_heart=rho[3],rho_fat=rho[4],
                rmse_ohm=b['full_RMSE_ohm'],projected_fit_accepted=b['projection_accepted'],
                gradient_scaled_max=max(abs(np.asarray(b['projected_gradient_scaled']))),
                **sensitivity(rho,j,active)))
            profile=load(folder/f"profile_{item['model']}.local.json")
            for r in profile['rows']:
                if r['parameter_index']==1:
                    oldprofiles.append(dict(series=series,subject=subject,model=item['model'],
                        fixed_lung=r['fixed_rho_ohm_m'],rmse_ohm=r['RMSE_ohm'],
                        rho_soft=r['rho_ohm_m'][0],rho_fat=r['rho_ohm_m'][4],
                        forward_source='saved_local_Galerkin_profile_not_every_point_full_FEM_checked'))
            hp=folder/f"holdout_{item['model']}.local.json"
            if hp.exists():
                for r in load(hp)['rows']:
                    if 'fitted_rho_ohm_m' in r:
                        rr=r['fitted_rho_ohm_m']
                        holdout.append(dict(series=series,subject=subject,model=item['model'],
                            excluded_size_mm=r['excluded_size_mm'],rho_lung=rr[1],rho_soft=rr[0],rho_fat=rr[4],
                            lung_upper_bound=rr[1]>99.999,lung_lower_bound=rr[1]<.100001,
                            heldout_error_ohm=r['error_ohm']))
        up=folder/'baseline_uncertainty.local.json'
        if up.exists():
            for r in load(up)['scenarios']:
                if r['baseline_source']!='lung_fixed_12_local_profile_full_FEM_checked':continue
                a=load(Path(r['source']));z,j=source_arrays(a);rho=a['rho_ohm_m'];active={'separate':[0,1,4],'five':[0,1,2,3,4]}.get(r['model'])
                if active is None:j=j.copy();j[:,0]+=j[:,4];active=[0,1]
                conditional_full.append(dict(series=series,subject=subject,model=r['model'],
                    fixed_lung=rho[1],rho_soft=rho[0],rho_fat=rho[4],
                    full_rmse_ohm=float(np.sqrt(np.mean((z-p['measured_Z_ohm'])**2))),
                    **sensitivity(rho,j,active)))
        recovered=load(folder/'synthetic_controlled.local.json')
        for r in recovered['recovery']:
            if r['scenario']!='base':continue
            b=r['best'];truth_rho=np.asarray(scenarios['base']['truth_rho_ohm_m'])
            same_model.append(dict(series=series,subject=subject,model=r['model'],
                true_lung=truth_rho[1],estimated_lung=b['rho_ohm_m'][1],
                true_soft=truth_rho[0],estimated_soft=b['rho_ohm_m'][0],
                true_fat=truth_rho[4],estimated_fat=b['rho_ohm_m'][4],
                full_rmse_ohm=b['full_RMSE_ohm']))
    for name,rows in [('flat_lung_profiles.csv',profiles),('residual_direction.csv',push),
        ('real_FEM_baselines.csv',real),('real_FEM_profiles.csv',oldprofiles),('holdout_diagnostic.csv',holdout),
        ('same_FEM_recovery.csv',same_model),('full_FEM_fixed_lung12.csv',conditional_full)]:table(name,rows)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
    axes[0].plot([r['used_h_mm'] for r in controls],[r['estimated_rho_lung'] for r in controls],'o-',color='#1d6b91')
    axes[0].axhline(12,ls='--',color='#bd5033',label='Заданное ρ лёгких = 12 Ом·м')
    axes[0].axvline(20,ls=':',color='#687d4e',label='Истинная h = 20 мм')
    axes[0].set(xlabel='Толщина, заданная при восстановлении, мм',ylabel='Восстановленное ρ лёгких, Ом·м',title='Меняется только заданная h')
    axes[0].legend(fontsize=8)
    for series in ('bmstu','scorpion'):
        rows=sorted([r for r in oldprofiles if r['series']==series and r['subject']=='georg' and r['model']=='separate'],key=lambda r:r['fixed_lung'])
        minimum=min(r['rmse_ohm'] for r in rows)
        axes[1].plot([r['fixed_lung'] for r in rows],[1000*(r['rmse_ohm']-minimum) for r in rows],'.-',label=NAMES[series])
    axes[1].set(xlabel='Фиксированное ρ лёгких, Ом·м',ylabel='Превышение минимальной RMSE, мОм',title='Георгий: профиль ошибки на реальных данных\nПроекционный FEM-расчёт',xscale='log',yscale='symlog',ylim=(-.1,1e3))
    axes[1].legend()
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(HERE/'causes.png',dpi=180);plt.close(fig)
    write(WORK/'results.local.json',dict(status='exploratory_hypothesis_not_validated',
        controls=controls,flat_profiles=profiles,residual_direction=push,real_FEM=real,
        full_FEM_fixed_lung12=conditional_full,same_model_recovery=same_model,unit_check=unit_check,
        no_new_FEM_calculations=True,model_mismatch_origins_not_fully_separated=True))
    write(HERE/'verification.json',dict(same_model_exact_recovery_passed=True,unit_check=unit_check,
        inputs=len(SOURCES),flat_profile_cases=len(profiles),tissue_model_baselines=len(real),
        FEM_fixed12_full_checks=len(conditional_full),status='numerical_checks_not_physiological_validation'))
    SOURCES[str((FLAT/'study.py').relative_to(ROOT))]=sha(FLAT/'study.py')
    SOURCES[str((ROOT/'Colab Notebooks/scorpion_v2/lateral_pilot.py').relative_to(ROOT))]=sha(ROOT/'Colab Notebooks/scorpion_v2/lateral_pilot.py')
    write(HERE/'source_hashes.json',dict(inputs=SOURCES,code_sha256=sha(__file__),
        output_sha256=sha(WORK/'results.local.json')))
    print('completed',len(profiles),'flat profile points',len(real),'full FEM baselines',flush=True)
    print('thickness control',controls,flush=True)


def flat_selected(result):
    return [r for r in result['rows'] if r['h_is_CT_median_proxy'] or r['h_mm']==result['best_h_mm']]


if __name__=='__main__':run()
