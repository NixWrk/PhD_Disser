"""Planar inverse comparisons using original 8-s right-back baselines only.

Run from any directory:
  python -B fit_layers.py --archive PATH_TO_ORIGINAL_ZIP
Only flat_fits.csv and flat_fields.csv beside this script are written.
Dependencies: NumPy, SciPy, the pure sibling layers.py, CT geometry.csv and
the original pulse_levels/inspiration_windows tables. The optional ZIP is
verified with the original pure text parser. No FEM, MATLAB, fitted FEM
parameters, fitted gains, waveform processing or pulse-based selection.

Keys: fits=(participant,posture,geometry_variant,family,lung_upper_ohm_m);
fields=the same key plus size_mm. Primary geometry is ap_w10_volume.
The primary ceiling is 17 ohm m; 12 and 30 are sensitivity scenarios.

Sequential families first fit a SINGLE wall parameter to Z60 at fixed lung
rho0=9.315252924705511 ohm m with their own analytical layered model. This
reference is an assumption, not this participant's measured lung property.
Freeze that parameter, then minimize SUM of squared RAW-ohm residuals at
100 and 140, equally weighted. Only after freezing the solution predict 200
and recompute 60. Neither model/geometry selection nor calibration uses Z200.
All sizes and both postures use one CT, explicitly not posture-specific.

two_layer_effective: one unknown equivalent w; composition NOT estimated.
two_layer_series_q: w(size)=s*(1-f(size)+q*f(size)).
two_layer_parallel_q: w(size)=s/(1-f(size)+f(size)/q).
three_layer_fat_soft_q: rhos=(q*s,s,lung), h=(CT fat,CT nonfat-soft),
  a declared reordered-layer/gap-drop reduction, not anatomical continuity.
three_layer_finite_lung_shared_wall: rhos=(w,lung,w), h=(CT wall,CT first
  continuous lung chord); only TWO material parameters, primary geometry only.
historical_halfspace60_then_two_layer: w=Z60/G60 (homogeneous first stage),
  then the same analytical two-layer field; primary CT only, all three caps.
No separate size-specific material scale is fitted. The 2-layer mixture
uses physical CT wall depth, replaces bone/heart gaps by the equivalent mix,
and takes f=fat/(fat+residual nonfat soft); this homogenization is conditional.

The lower lung constraint is rho_lung>=s for q-fixed wall families and >=w
for equivalent-wall/finite-lung families. The latter is an explicit proxy,
not a measurement of nonfat tissue. Upper/lower bounds apply to the LUNG
material, including the MIDDLE material of finite-lung geometry. Stage-one
reference violating this inequality is retained and flagged. Technical
fat domain .05..250 ohm m is numerical, not a physiological prior. Nonfat
and equivalent-wall scales are limited to .05..30: larger scales cannot
satisfy the required lung>=wall/nonfat and lung<=30 constraints. Every
patient forward evaluation, profile and numerical derivative passes a lung
guard enforcing .05..30 ohm m, including the MIDDLE finite-lung material.
The common permitted profile is [actual lower,30], never a larger lung range.
At parameter boundaries use three-point one-sided logarithmic differences;
rejected weak-direction steps do not evaluate or export an out-of-range rho.

Free f cannot be determined with s from one Z60: at fixed h and rho0 only
w is observable. With fixed q, every f in [0,1] gives a solution family:
series s=w/(1-f+q*f); parallel s=w*(1-f+f/q). Examples are exported on the
effective-wall rows; their f and tissue rho are hypothetical, not recovered.

Separate diagnostic_three_layer_free uses primary CT and cap17 only. Fit
three independent positive rhos on 60/100/140 with multistart constrained
optimization (lung>=nonfat, fat .05..250). Preserve starts, boundaries, FD-log
Jacobian singular values/rank/condition, weakest direction profile and an
explicit +/-1-milliohm deterministic perturbation scenario (not a noise CI).
Three measurements and full local rank do not establish physiological
identifiability, global uniqueness or correctness of the layer reduction.

All negative/boundary/infeasible outcomes are kept. Canonical text hashes
normalize CRLF to LF for checkout portability; raw hashes are supplementary
provenance. CT rows join on participant,size_mm,geometry_variant -> variant;
only used h/f and relevant gap/censor diagnostics are copied into fields.
Rho units ohm m, Z/residual ohm, SSE ohm^2,
thickness mm. Positive residual means predicted minus measured.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode=True
import numpy as np
import scipy
from scipy.optimize import brentq, minimize, minimize_scalar
from layers import PlanarModel

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[2]
GEOMETRY=HERE.parent/'ct/geometry.csv'
BASELINES=STUDY/'pulse_levels_20261119.csv'
WINDOWS=STUDY/'inspiration_windows_20261119.csv'
LAYERS=HERE/'layers.py'
PRIMARY='ap_w10_volume'
Q=8.337213039021787
R0=9.315252924705511
RHO_MIN=.05
FAT_MAX=250.
WALL_MAX=30.
LUNG_MAX=30.
CAPS=(17.,12.,30.)
SIZES=(60,100,140,200)
FD=1e-4
MATCH_TOL_OHM=1e-4
GEOMETRY_LF_HASH='77230a80346103178fa121aaba3f471a5721c47ccebe2eb3b64d2d173f52a59c'
LAYERS_LF_HASH='9c10860815256d9c7cb03631e53431be489ce67feec6610cfb4054c0b0d297ca'
FAMILIES=('two_layer_effective','two_layer_series_q','two_layer_parallel_q','three_layer_fat_soft_q')
EXTRA=('three_layer_finite_lung_shared_wall','historical_halfspace60_then_two_layer')
PATIENT_LUNG_QC=dict(evaluations=0,minimum=float('inf'),maximum=0.)


def patient_z(model,rhos,lung_index):
    """The sole patient-data forward entry point; guard before model.z()."""
    r=np.asarray(rhos,dtype=float).copy();lung=float(r[lung_index])
    # Permit only a few ulps from exp(log(bound)); no physical clipping.
    if not np.isfinite(lung) or lung<RHO_MIN-8*np.spacing(RHO_MIN) or lung>LUNG_MAX+8*np.spacing(LUNG_MAX):
        raise ValueError('Patient lung rho outside the absolute .05..30 ohm m domain')
    r[lung_index]=min(LUNG_MAX,max(RHO_MIN,lung))
    PATIENT_LUNG_QC['evaluations']+=1
    PATIENT_LUNG_QC['minimum']=min(PATIENT_LUNG_QC['minimum'],float(r[lung_index]))
    PATIENT_LUNG_QC['maximum']=max(PATIENT_LUNG_QC['maximum'],float(r[lung_index]))
    return model.z(r)


def log_derivative(fun,value,lower,upper):
    """Second-order FD within actual scalar bounds, including at rho=30."""
    if lower==upper:return np.zeros_like(np.asarray(fun(lower))),'fixed_no_feasible_variation'
    if lower>upper:raise ValueError('No feasible scalar interval for derivative')
    x=float(np.log(np.clip(value,lower,upper)));a,b=np.log([lower,upper])
    ev=lambda v:np.asarray(fun(float(np.clip(np.exp(v),lower,upper))))
    if x-a>=FD and b-x>=FD:return (ev(x+FD)-ev(x-FD))/(2*FD),'central'
    if b-x>=x-a:
        h=min(FD,(b-x)/2)
        return (-3*ev(x)+4*ev(x+h)-ev(x+2*h))/(2*h),'forward_three_point'
    h=min(FD,(x-a)/2)
    return (3*ev(x)-4*ev(x-h)+ev(x-2*h))/(2*h),'backward_three_point'


def guard_self_check():
    for r,index in (((1.,30.01),1),((1.,30.01,1.),1),((1.,1.,30.01),2)):
        try:patient_z(None,r,index)
        except ValueError:pass
        else:raise AssertionError('Lung guard did not reject before the forward solver')
    seen=[]
    def square(x):
        assert x<=30;seen.append(x);return x*x
    d,mode=log_derivative(square,30,.05,30)
    assert mode=='backward_three_point' and abs(float(d)-1800)<1e-4 and max(seen)<=30
    return True


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical_text_sha(data):return hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()
def text_sha(path):return canonical_text_sha(path.read_bytes())
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def jpack(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def number(row,name):return float(row[name])
def write(path,rows):
    names=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names,lineterminator='\n');w.writeheader()
        for r in rows:
            w.writerow({k:format(float(v),'.14g') if isinstance(v,(float,np.floating)) else v for k,v in r.items()})


def observations(archive):
    rows=[r for r in read(BASELINES) if r['pair']=='back_arm' and r['window']=='inspiration_candidate']
    obs={(r['participant'],r['posture'],int(r['size_mm'])):r for r in rows}
    assert len(obs)==16
    expected={(u,p,s) for u in ('U1','U2') for p in ('seated','lying') for s in SIZES}
    assert set(obs)==expected
    old={(r['participant'],r['posture'],int(r['size_mm'])):r for r in read(WINDOWS) if r['pair']=='back_arm'}
    for k,r in obs.items():
        assert float(r['stop_s'])-float(r['start_s'])==8
        assert all(float(r[v])==float(old[k][v]) for v in ('start_s','stop_s'))
    verified=False
    if archive:
        sys.path.insert(0,str(STUDY))
        from analyze_recordings_20261119 import iter_exports
        n=0
        for (u,p,pair,s),data in iter_exports(archive):
            if pair!='back_arm':continue
            r=obs[u,p,s];a,b=(round(float(r[v])*1000) for v in ('start_s','stop_s'))
            measured=float(np.median(data[a:b,3]));assert b-a==8000
            assert abs(measured-float(r['ch1_median_Z_ohm']))<=5.1e-7
            n+=1
        assert n==16;verified=True
    return obs,verified


def geometries():
    rows=read(GEOMETRY);by={}
    for r in rows:
        assert r['side']=='right' and r['tetrahedral_mesh_or_FEM_field_opened']=='False'
        assert r['projected_FEM_contacts_used']=='False'
        assert abs(float(r['q_fat_to_soft_gabriel100_proxy'])-Q)<1e-12
        u,s,v=r['participant'],int(r['size_mm']),r['variant']
        assert (u,s,v) not in by;by[u,s,v]=r
        assert 0<=float(r['f_fat'])<=1
    variants=sorted({r['variant'] for r in rows})
    assert PRIMARY in variants
    for u in ('U1','U2'):
        for v in variants:assert all((u,s,v) in by for s in SIZES)
    assert sum(r['primary']=='True' for r in rows)==8
    return by,variants


@lru_cache(None)
def prepared(size,thickness,accurate=False):
    m=PlanarModel(size,diameter_mm=5.,quad_order=24 if accurate else 16,tail_decay=30 if accurate else 24)
    return m.prepare(thickness)


class Scenario:
    def __init__(self,u,variant,family,geo):
        self.u,self.variant,self.family=u,variant,family
        self.g={s:geo[u,s,variant] for s in SIZES}
        self.qwall=family in ('two_layer_series_q','two_layer_parallel_q','three_layer_fat_soft_q')
    def thickness(self,s):
        g=self.g[s]
        if self.family=='three_layer_fat_soft_q':return number(g,'h_fat_mm'),number(g,'h_soft_mm')
        if self.family=='three_layer_finite_lung_shared_wall':return number(g,'h_mm'),number(g,'lung_h_mm')
        return (number(g,'h_mm'),)
    def rhos(self,s,wall,lung):
        f=number(self.g[s],'f_fat')
        if self.family=='three_layer_fat_soft_q':return (Q*wall,wall,lung)
        if self.family=='three_layer_finite_lung_shared_wall':return (wall,lung,wall)
        if self.family=='two_layer_series_q':return (wall*(1-f+Q*f),lung)
        if self.family=='two_layer_parallel_q':return (wall/(1-f+f/Q),lung)
        return (wall,lung)
    def z(self,s,wall,lung,accurate=False):
        return patient_z(prepared(s,self.thickness(s),accurate),self.rhos(s,wall,lung),
                         2 if self.family=='three_layer_fat_soft_q' else 1)
    def vector(self,sizes,wall,lung):return np.array([self.z(s,wall,lung) for s in sizes])


def scalar_minimum(fun,lo,hi,n=41):
    if not lo<=hi:raise ValueError('Empty parameter interval')
    if lo==hi:return lo,float(fun(lo)),[lo],[float(fun(lo))],True
    xx=np.geomspace(lo,hi,n);yy=np.array([fun(x) for x in xx]);trials=[(float(x),float(y),True) for x,y in zip(xx,yy)]
    for i in range(1,n-1):
        if yy[i]<=yy[i-1] and yy[i]<=yy[i+1]:
            opt=minimize_scalar(fun,bounds=(xx[i-1],xx[i+1]),method='bounded',options={'xatol':1e-10,'maxiter':250})
            trials.append((float(opt.x),float(opt.fun),bool(opt.success)))
    x,y,ok=min(trials,key=lambda x:x[1])
    return x,y,xx.tolist(),yy.tolist(),ok


def calibrate(scenario,z60):
    if scenario.family=='historical_halfspace60_then_two_layer':
        gain=PlanarModel(60).homogeneous_factor_m_inv
        assert abs(gain-14.2929994315885)<1e-10
        w=z60/gain
        return w,dict(stage1_method='homogeneous_halfspace_Z60_over_G60',stage1_status='closed_form',
            stage1_predicted_Z60_ohm=z60,stage1_residual_Z60_ohm=0.,stage1_root_count=1,
            stage1_root_scales_ohm_m=jpack([w]),stage1_at_technical_bound=False,
            stage1_scale_lower_ohm_m=RHO_MIN,stage1_scale_upper_ohm_m=WALL_MAX,G60_m_inv=gain)
    lo,hi=RHO_MIN,min(WALL_MAX,FAT_MAX/Q) if scenario.qwall else WALL_MAX
    grid=np.geomspace(lo,hi,65);err=[scenario.z(60,x,R0)-z60 for x in grid];roots=[]
    for a,b,fa,fb in zip(grid[:-1],grid[1:],err[:-1],err[1:]):
        if fa==0:roots.append(float(a))
        elif fa*fb<0:roots.append(float(brentq(lambda x:scenario.z(60,x,R0)-z60,a,b,xtol=1e-12)))
    if err[-1]==0:roots.append(float(grid[-1]))
    roots=sorted(set(roots))
    if roots:w=roots[0];status='unique_root' if len(roots)==1 else 'multiple_roots_lowest_scale_predeclared'
    else:
        w,*_=scalar_minimum(lambda x:(scenario.z(60,x,R0)-z60)**2,lo,hi)
        status='Z60_unreachable_within_technical_scale_domain'
    pred=scenario.z(60,w,R0)
    return w,dict(stage1_method='same_layered_family_Z60_at_fixed_lung_rho0',stage1_status=status,
        stage1_predicted_Z60_ohm=pred,stage1_residual_Z60_ohm=pred-z60,stage1_root_count=len(roots),
        stage1_root_scales_ohm_m=jpack(roots),stage1_at_technical_bound=min(w-lo,hi-w)<1e-6,
        stage1_scale_lower_ohm_m=lo,stage1_scale_upper_ohm_m=hi,G60_m_inv=PlanarModel(60).homogeneous_factor_m_inv)


def local_matrix_qc(j):
    _,sv,vt=np.linalg.svd(j,full_matrices=False)
    rank=int(np.linalg.matrix_rank(j,tol=sv[0]*1e-8))
    return dict(logJ_singular_values_ohm=jpack(sv.tolist()),logJ_relative_rank_tolerance=1e-8,
        logJ_rank=rank,logJ_condition=float(sv[0]/sv[-1]) if sv[-1]>0 else float('inf'),
        logJ_weakest_direction=jpack(vt[-1].tolist()))


def source_field(obs,u,pose,s):
    r=obs[u,pose,s]
    return dict(pair='back_arm',channel='BEI1',window='inspiration_candidate',
        start_s=float(r['start_s']),stop_s=float(r['stop_s']),window_evidence=r['window_evidence'],
        measured_Z_ohm=float(r['ch1_median_Z_ohm']),baseline_definition='median_raw_8000_BEI1_samples',
        baseline_shift_1s_max_ohm=float(r['ch1_max_abs_median_shift_1s_ohm']),
        baseline_60_alternating_interference=s==60,source_fs_hz=1000,frequency_hz=100000)


def geometry_field(sc,s):
    """Minimal join plus the quantities this forward family actually uses."""
    row=sc.g[s]
    out=dict(ct_geometry_relative='../ct/geometry.csv',ct_join_key=f'{sc.u}|{s}|{sc.variant}',
             ct_primary=row['primary'],ct_geometry_state=row['geometry_state'])
    if sc.family=='three_layer_fat_soft_q':
        names=('h_fat_mm','h_soft_mm','h_bone_mm','h_heart_mm','h_missing_mm','closure_discrepancy_mm')
        out['ct_reduction']='fat_soft_reordered_gapdrop_not_literal_layers'
    elif sc.family=='three_layer_finite_lung_shared_wall':
        names=('h_mm','lung_h_mm','lung_reentry_fraction','lung_last_exit_censored_columns')
        out['ct_lung_definition']='mean_first_continuous_chord_same_AP_columns'
    else:
        names=('h_mm','f_fat') if sc.family in ('two_layer_series_q','two_layer_parallel_q') else ('h_mm',)
        if 'f_fat' in names:out['ct_f_denominator']='fat_plus_residual_nonfat_soft_only'
    out.update({'ct_'+k:row[k] for k in names})
    return out


def sequential(sc,pose,obs,cap,wall,cal,common_profile,provenance):
    u=sc.u;measured=np.array([float(obs[u,pose,s]['ch1_median_Z_ohm']) for s in (100,140)])
    lower=wall
    base=dict(participant=u,posture=pose,geometry_variant=sc.variant,family=sc.family,lung_upper_ohm_m=cap)
    fit=dict(base,fit_role='historical_mixed_first_stage' if sc.family.startswith('historical') else 'primary_sequential',
        primary_geometry=sc.variant==PRIMARY,primary_cap=cap==17,
        wall_parameter_ohm_m=wall,rho_wall_ohm_m='' if sc.qwall else wall,
        rho_soft_ohm_m=wall if sc.qwall else '',rho_fat_ohm_m=Q*wall if sc.qwall else '',
        q_fat_to_soft=Q if sc.qwall else '',q_is_individually_measured=False,
        rho_lung_reference_stage1_ohm_m=R0,lung_lower_ohm_m=lower,
        lung_lower_definition='nonfat_soft_scale' if sc.qwall else 'equivalent_w_proxy_not_measured_nonfat',
        stage1_reference_below_nonfat_lower=R0<lower,
        target_sizes_mm='100;140',wall_calibration_size_mm=60,heldout_size_mm=200,
        objective='sum_squared_raw_ohm_residuals',residual_weights='1;1',
        size200_used_for_parameter_or_geometry_selection=False,geometry_selected_from_Z=False,
        n_fitted_parameters_stage1=1,n_fitted_parameters_stage2=1,
        same_material_properties_across_sequential_sizes_assumed=True,
        posture_specific_CT=False,CT_layer_reduction_validated=False,
        layer_order='fat;residual_nonfat_soft;lung' if sc.family=='three_layer_fat_soft_q' else 'equivalent_wall;lung;equivalent_wall' if sc.family=='three_layer_finite_lung_shared_wall' else 'equivalent_wall;lung',
        gap_handling='drop_bone_heart_gap_and_reorder_fat_soft' if sc.family=='three_layer_fat_soft_q' else 'full_physical_wall_replaced_by_equivalent_material',
        technical_wall_scale_lower_ohm_m=RHO_MIN,technical_wall_scale_upper_ohm_m=cal['stage1_scale_upper_ohm_m'],
        fat_numerical_upper_ohm_m=FAT_MAX,patient_lung_absolute_max_ohm_m=LUNG_MAX,
        exact_match_tolerance_ohm=MATCH_TOL_OHM,**cal,**provenance)
    if sc.family=='two_layer_effective':
        fs=np.linspace(0,1,5)
        fit.update(free_fraction_identified=False,free_fraction_single_Z60_J_rank=1,
          free_fraction_unknown_count=2,free_fraction_q_assumed=Q,
          free_fraction_series_examples=jpack([dict(f=float(f),rho_soft=wall/(1-f+Q*f),rho_fat=Q*wall/(1-f+Q*f)) for f in fs]),
          free_fraction_parallel_examples=jpack([dict(f=float(f),rho_soft=wall*(1-f+f/Q),rho_fat=Q*wall*(1-f+f/Q)) for f in fs]))
    if common_profile is not None:
        common_rho,common_sse,xx_common,yy_common,_=common_profile
        fit.update(common_profile_minimizer_lung_ohm_m=common_rho,common_profile_min_SSE_ohm2=common_sse,
            common_profile_lower_ohm_m=lower,common_profile_upper_ohm_m=LUNG_MAX,
            common_profile_minimizer_above_scenario_cap=common_rho>cap,
            common_profile_lung_ohm_m=jpack(xx_common),common_profile_SSE_ohm2=jpack(yy_common))
    else:fit.update(common_profile_status='empty_actual_lower_exceeds30')
    if lower>cap:
        fit.update(status='infeasible_lung_lower_exceeds_upper',rho_lung_ohm_m='',train_SSE_ohm2='',optimizer_success=False)
        fields=[]
        for s in SIZES:
            fields.append(dict(base,size_mm=s,status=fit['status'],data_role='no_feasible_prediction',
                predicted_Z_ohm='',residual_Z_ohm='',**source_field(obs,u,pose,s),
                **geometry_field(sc,s),**provenance))
        return fit,fields
    objective=lambda r:float(np.sum((sc.vector((100,140),wall,r)-measured)**2))
    lung,sse,xx,_,ok=scalar_minimum(objective,lower,cap)
    boundary_low=abs(lung-lower)<=max(1e-6,1e-6*lower)
    boundary_high=abs(lung-cap)<=max(1e-6,1e-6*cap)
    status='conditional_boundary_minimum' if boundary_low or boundary_high else 'conditional_interior_minimum'
    if cal['stage1_status'].startswith('Z60_unreachable'):status='conditional_stage1_unreachable_'+status
    if not ok:status='optimizer_warning_'+status
    fit.update(status=status,rho_lung_ohm_m=lung,train_SSE_ohm2=sse,train_RMSE_ohm=float(np.sqrt(sse/2)),
        lung_at_lower_bound=boundary_low,lung_at_upper_bound=boundary_high,optimizer_success=ok,
        lower_bound_SSE_ohm2=objective(lower),upper_bound_SSE_ohm2=objective(cap))
    jw,mode_w=log_derivative(lambda w:sc.vector((60,100,140),w,lung),wall,RHO_MIN,min(cal['stage1_scale_upper_ohm_m'],lung))
    jl,mode_l=log_derivative(lambda r:sc.vector((60,100,140),wall,r),lung,lower,cap)
    j=np.column_stack((jw,jl));fit.update(logJ_wall_FD_mode=mode_w,logJ_lung_FD_mode=mode_l)
    fit.update(local_matrix_qc(j));fields=[]
    for s in SIZES:
        pred=sc.z(s,wall,lung);meas=float(obs[u,pose,s]['ch1_median_Z_ohm'])
        fine=sc.z(s,wall,lung,True)
        rho=sc.rhos(s,wall,lung)
        row=dict(base,size_mm=s,status=status,data_role='stage1_calibration_stage2_backcheck' if s==60 else 'stage2_lung_training' if s in (100,140) else 'heldout_after_fit',
            rho_soft_ohm_m=wall if sc.qwall else '',rho_fat_ohm_m=Q*wall if sc.qwall else '',
            rho_wall_ohm_m=rho[0] if len(rho)==2 else wall if sc.family=='three_layer_finite_lung_shared_wall' else '',
            rho_lung_ohm_m=lung,rhos_top_to_bottom_ohm_m=jpack(list(rho)),thickness_top_to_bottom_mm=jpack(list(sc.thickness(s))),
            predicted_Z_ohm=pred,residual_Z_ohm=pred-meas,residual_Z_percent=100*(pred-meas)/meas,
            prediction_at_stage1_lung_reference_ohm=sc.z(s,wall,R0),
            fine_quadrature_Z_difference_ohm=abs(pred-fine),
            numerical_resolution_check_passed=abs(pred-fine)<1e-6,
            logJ_lung_ohm=float(log_derivative(lambda r:sc.z(s,wall,r),lung,lower,cap)[0]),
            logJ_lung_FD_mode=mode_l,
            **source_field(obs,u,pose,s),**geometry_field(sc,s),**provenance)
        if s in (100,140):
            zz=[sc.z(s,wall,r) for r in xx]
            zlo,zhi=min(zz),max(zz)
            row.update(allowed_lung_grid_Z_min_ohm=zlo,allowed_lung_grid_Z_max_ohm=zhi,
                target_reachable_on_allowed_profile=zlo-MATCH_TOL_OHM<=meas<=zhi+MATCH_TOL_OHM,
                profile_range_definition='41_log_nodes_not_analytical_global_bound')
        fields.append(row)
    back,held=fields[0],fields[-1]
    fit.update(backcheck60_Z_ohm=back['predicted_Z_ohm'],backcheck60_residual_ohm=back['residual_Z_ohm'],
        holdout200_Z_ohm=held['predicted_Z_ohm'],holdout200_residual_ohm=held['residual_Z_ohm'],holdout200_residual_percent=held['residual_Z_percent'],
        all_training_targets_reachable_on_allowed_profiles=all(r['target_reachable_on_allowed_profile'] for r in fields[1:3]),
        exact_two_target_match_within_numerical_tolerance=max(abs(r['residual_Z_ohm']) for r in fields[1:3])<=MATCH_TOL_OHM,
        max_field_quadrature_difference_ohm=max(r['fine_quadrature_Z_difference_ohm'] for r in fields))
    return fit,fields


def diagnostic_free(u,pose,geo,obs,provenance):
    cap=17.;sizes=(60,100,140);sc=Scenario(u,PRIMARY,'three_layer_fat_soft_q',geo)
    pp={s:prepared(s,sc.thickness(s)) for s in SIZES}
    target=np.array([float(obs[u,pose,s]['ch1_median_Z_ohm']) for s in sizes])
    def pred(logr):
        r=np.exp(logr);return np.array([patient_z(pp[s],r,2) for s in sizes])
    def jac(logr):
        cols=[];rho=np.exp(logr)
        for j in range(3):
            def fun(value):
                r=rho.copy();r[j]=value
                return np.array([patient_z(pp[s],r,2) for s in sizes])
            col,_=log_derivative(fun,rho[j],RHO_MIN,FAT_MAX if j==0 else cap);cols.append(col)
        return np.column_stack(cols)
    def loss(logr):return float(np.sum((pred(logr)-target)**2))
    def grad(logr):return 2*jac(logr).T@(pred(logr)-target)
    bounds=[(np.log(.05),np.log(250)),(np.log(.05),np.log(cap)),(np.log(.05),np.log(cap))]
    constraint={'type':'ineq','fun':lambda x:x[2]-x[1],'jac':lambda x:np.array([0.,-1.,1.])}
    starts=((5,1,9),(20,2.5,12),(50,5,16),(2,.2,4),(100,10,16),(5,5,5),(150,.5,16))
    runs=[]
    for start in starts:
        r=minimize(loss,np.log(start),jac=grad,bounds=bounds,constraints=constraint,method='SLSQP',
            options={'ftol':1e-11,'maxiter':400})
        feasible=r.x[2]>=r.x[1]-1e-7
        runs.append(dict(start_rhos=list(start),rhos=np.exp(r.x).tolist(),SSE_ohm2=float(r.fun),success=bool(r.success),
            feasible=bool(feasible),iterations=int(r.nit),message=str(r.message)))
    valid=[r for r in runs if r['feasible']]
    best=min(valid,key=lambda x:x['SSE_ohm2']);rho=np.array(best['rhos']);logr=np.log(rho)
    jj=jac(logr);qc=local_matrix_qc(jj)
    atbound=bool(any(min(x-a,b-x)<1e-5 for x,(a,b) in zip(logr,bounds)))
    atcoupled=bool(rho[2]-rho[1]<1e-5)
    near=[r for r in valid if r['SSE_ohm2']<=best['SSE_ohm2']+1e-6]
    weak=np.array(json.loads(qc['logJ_weakest_direction']));profile=[]
    for step in (-1.,-.5,0.,.5,1.):
        x=logr+step*weak
        feasible=all(a<=z<=b for z,(a,b) in zip(x,bounds)) and x[2]>=x[1]
        profile.append(dict(log_step=step,feasible=bool(feasible),rhos=np.exp(x).tolist() if feasible else None,
            SSE_ohm2=loss(x) if feasible else None,rejection_reason='' if feasible else 'outside_declared_bounds_or_lung_below_nonfat'))
    ampl=np.sum(abs(np.linalg.pinv(jj)),axis=1)*.001
    base=dict(participant=u,posture=pose,geometry_variant=PRIMARY,family='diagnostic_three_layer_free',lung_upper_ohm_m=cap)
    status='diagnostic_only_'+('rank_deficient' if qc['logJ_rank']<3 else 'ill_conditioned' if qc['logJ_condition']>1000 else 'locally_full_rank')
    if atbound or atcoupled:status+='_boundary'
    fit=dict(base,fit_role='independent_three_unknown_diagnostic_not_primary',primary_geometry=True,primary_cap=True,
        status=status,rho_fat_ohm_m=rho[0],rho_soft_ohm_m=rho[1],rho_lung_ohm_m=rho[2],rho_wall_ohm_m='',
        q_fat_to_soft=rho[0]/rho[1],q_fixed=False,lung_lower_ohm_m=rho[1],lung_lower_definition='fitted_nonfat_soft',
        fitted_fat_below_nonfat=rho[0]<rho[1],
        target_sizes_mm='60;100;140',heldout_size_mm=200,train_SSE_ohm2=best['SSE_ohm2'],train_RMSE_ohm=np.sqrt(best['SSE_ohm2']/3),
        n_fitted_parameters=3,fat_bounds_ohm_m='.05;250',soft_bounds_ohm_m='.05;17',lung_bounds_ohm_m='rho_soft;17',
        numerical_domain_is_not_physiological_prior=True,objective='sum_squared_raw_ohm_residuals',residual_weights='1;1;1',
        optimizer_success=best['success'],at_technical_parameter_bound=atbound,lung_at_lower_bound=atcoupled,
        lung_at_upper_bound=abs(rho[2]-cap)<1e-5,multistart_runs=jpack(runs),multistart_success_count=sum(r['success'] for r in runs),
        near_optimum_solutions_count=len(near),near_optimum_fat_span_ohm_m=max(r['rhos'][0] for r in near)-min(r['rhos'][0] for r in near),
        weak_log_direction_profile=jpack(profile),
        perturbation_scenario_Z_ohm=.001,perturbation_is_measured_noise=False,
        first_order_1mohm_logrho_amplification=jpack(ampl.tolist()),
        size200_used_for_parameter_or_geometry_selection=False,CT_layer_reduction_validated=False,
        same_material_properties_across_sequential_sizes_assumed=True,posture_specific_CT=False,**qc,**provenance)
    fields=[]
    for s in SIZES:
        z=patient_z(pp[s],rho,2);measurement=source_field(obs,u,pose,s)
        fields.append(dict(base,size_mm=s,status=status,data_role='three_unknown_training' if s in sizes else 'heldout_after_fit',
            predicted_Z_ohm=z,residual_Z_ohm=z-measurement['measured_Z_ohm'],
            residual_Z_percent=100*(z-measurement['measured_Z_ohm'])/measurement['measured_Z_ohm'],
            rho_fat_ohm_m=rho[0],rho_soft_ohm_m=rho[1],rho_lung_ohm_m=rho[2],
            rhos_top_to_bottom_ohm_m=jpack(rho.tolist()),thickness_top_to_bottom_mm=jpack(list(sc.thickness(s))),
            fine_quadrature_Z_difference_ohm=abs(z-patient_z(prepared(s,sc.thickness(s),True),rho,2)),
            **measurement,**geometry_field(sc,s),**provenance))
    fit.update(holdout200_Z_ohm=fields[-1]['predicted_Z_ohm'],holdout200_residual_ohm=fields[-1]['residual_Z_ohm'],
        holdout200_residual_percent=fields[-1]['residual_Z_percent'],
        max_field_quadrature_difference_ohm=max(r['fine_quadrature_Z_difference_ohm'] for r in fields))
    return fit,fields


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--archive',type=Path);args=ap.parse_args()
    assert guard_self_check()
    assert text_sha(GEOMETRY)==GEOMETRY_LF_HASH,'CT geometry content changed; review provenance before recalculation'
    assert text_sha(LAYERS)==LAYERS_LF_HASH,'Forward model content changed; review numerical contract before recalculation'
    sources={'geometry':GEOMETRY,'layers':LAYERS,'baseline':BASELINES,'windows':WINDOWS,'fit_code':Path(__file__)}
    provenance={k+'_text_lf_sha256':text_sha(p) for k,p in sources.items()}
    provenance.update({k+'_raw_sha256':sha(p) for k,p in sources.items()})
    provenance['input_text_hash_normalization']='CRLF_to_LF_only'
    obs,verified=observations(args.archive);geo,variants=geometries()
    provenance.update(raw_archive_median_verification=verified,numpy_version=np.__version__,scipy_version=scipy.__version__,
        FD_log_step=FD,quad_order=16,tail_decay=24,numerical_comparison_quad_order=24,numerical_comparison_tail_decay=30)
    fits=[];fields=[]
    for u in ('U1','U2'):
        for pose in ('seated','lying'):
            z60=float(obs[u,pose,60]['ch1_median_Z_ohm'])
            target=np.array([float(obs[u,pose,s]['ch1_median_Z_ohm']) for s in (100,140)])
            for v in variants:
                for family in FAMILIES+(EXTRA if v==PRIMARY else ()):
                    sc=Scenario(u,v,family,geo);wall,cal=calibrate(sc,z60)
                    common_profile=scalar_minimum(lambda lung:float(np.sum((sc.vector((100,140),wall,lung)-target)**2)),wall,LUNG_MAX,n=65) if wall<=LUNG_MAX else None
                    for cap in CAPS:
                        fit,ff=sequential(sc,pose,obs,cap,wall,cal,common_profile,provenance);fits.append(fit);fields.extend(ff)
            fit,ff=diagnostic_free(u,pose,geo,obs,provenance);fits.append(fit);fields.extend(ff)
            print(u,pose,'complete',flush=True)
    fk=('participant','posture','geometry_variant','family','lung_upper_ohm_m')
    assert len({tuple(r[k] for k in fk) for r in fits})==len(fits)
    assert len({tuple(r[k] for k in fk+('size_mm',)) for r in fields})==len(fields)
    assert len(fields)==4*len(fits)
    assert PATIENT_LUNG_QC['minimum']>=RHO_MIN and PATIENT_LUNG_QC['maximum']<=LUNG_MAX
    for row in fits+fields:
        if row.get('rho_lung_ohm_m','')!='':assert RHO_MIN<=row['rho_lung_ohm_m']<=LUNG_MAX
        if row.get('common_profile_lung_ohm_m'):
            assert all(row['common_profile_lower_ohm_m']<=x<=LUNG_MAX for x in json.loads(row['common_profile_lung_ohm_m']))
        row.update(patient_lung_guard_verified=True,patient_lung_max_evaluated_ohm_m=PATIENT_LUNG_QC['maximum'],
            patient_lung_min_evaluated_ohm_m=PATIENT_LUNG_QC['minimum'],patient_forward_evaluations=PATIENT_LUNG_QC['evaluations'])
    for name,path in sources.items():assert text_sha(path)==provenance[name+'_text_lf_sha256'],'An input content changed during this calculation'
    write(HERE/'flat_fits.csv',fits);write(HERE/'flat_fields.csv',fields)
    selected=[r for r in fits if r['primary_geometry'] and r['primary_cap']]
    print(jpack(dict(fit_rows=len(fits),field_rows=len(fields),fits_sha256=sha(HERE/'flat_fits.csv'),fields_sha256=sha(HERE/'flat_fields.csv'))))
    for r in selected:
        print(jpack({k:r.get(k) for k in ('participant','posture','family','rho_wall_ohm_m','rho_soft_ohm_m','rho_fat_ohm_m','rho_lung_ohm_m','status','train_SSE_ohm2','backcheck60_residual_ohm','holdout200_residual_ohm','logJ_condition')}))


if __name__=='__main__':main()
