"""Secondary bounded check of the existing planar model; no raw data or MATLAB.

Run: python -B flat_check.py
Writes ONLY flat_check.csv beside this file (12 wide rows).
Reads the previously independently verified 16 original8 BEI1/back_arm medians.
Uses flat_rho.model/evaluate without changing their implementation or geometry.
w=Z60/(finite-disk halfspace coefficient), then w is held fixed. Only lung r
is fitted on 100/140, equally weighted residuals in ohms, over [w,12/17/30].
60 is a back-check; 200 is calculated after fitting and NEVER in the objective.
An exact endpoint is compared with the bounded optimizer and sampled stationary
points. A boundary is a constraint-active result, not an identified tissue rho.

All NEW forward evaluations, including derivative checks, obey w <= r <= 30.
The historical sequential solution is READ ONLY; its r~3 or r=100 is NOT rerun.
At r0=9.315252924705511, historical layer60_fixedlung fields can be reproduced
at THEIR stored wall rho (reference test only, never the current fitted wall).
Historical halfspace60 fields are reproduced with the current halfspace wall.
The script never calls flat_rho.fit, whose old search interval reaches 100.

Geometry: CT median depth per size, flat two-layer halfspace, 5-mm disks,
A-M-N-B at (-L/2,-L/4,L/4,L/2), uniform source current and mean sensing voltage.
No explicit fat, bone or heart, finite torso boundary, curved surface or CEM
contact impedance. CT depth reduction is unvalidated, one CT serves both poses.
The 3D branch instead uses five CT regions, CEM contacts and w fitted at r0 on
60 mm. Consequently its w and forward geometry both differ from this check.
Sequential sizes require baseline stationarity; breathing labels are candidates.
No pulse parameters, recovery, physiological validation, or stroke-volume claim.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
INSPIRATION = HERE.parents[1]
sys.path.insert(0, str(INSPIRATION))
import numpy as np
import scipy
from scipy.optimize import minimize_scalar, brentq
import flat_rho as flat

UPPER = (12.,17.,30.)


def main():
    source = flat.read(INSPIRATION/'flat_fields.csv')
    fits = flat.read(INSPIRATION/'flat_fits.csv')
    old = {(r['participant'],r['posture'],r['model'],int(r['size_mm'])):r for r in source}
    previous = {(r['participant'],r['posture']):r for r in fits if r['model']=='sequential60_then100140'}
    measured_fem = {(r['participant'],r['posture'],int(r['size_mm'])):r for r in
        flat.read(INSPIRATION/'fem60_fields.csv') if r['scenario']=='common_absolute'}
    depths = {(r['subject'],int(r['size_mm'])):r for r in flat.read(flat.STUDY/'posterior_depth.csv')
              if r['placement']=='back_right'}
    paths = dict(flat_code=Path(flat.__file__),disk_code=flat.SCORPION/'lateral_pilot.py',
        depth=flat.STUDY/'posterior_depth.csv',flat_fields=INSPIRATION/'flat_fields.csv',
        flat_fits=INSPIRATION/'flat_fits.csv',fem60_fields=INSPIRATION/'fem60_fields.csv',
        windows=flat.STUDY/'inspiration_windows_20261119.csv',reference_fields=flat.SMALL/'tissue_fields.csv')
    hashes = {name+'_sha256':flat.sha(p) for name,p in paths.items()}
    r0s={float(r['rho_ohm_m']) for r in flat.read(paths['reference_fields']) if r['role']=='primary'
         and r['scenario']=='gabriel100_proxy' and r['frequency_hz']=='100000' and r['tissue']=='lung'}
    assert len(r0s)==1
    r0=r0s.pop();rows=[]
    for u in ('U1','U2'):
        h={s:float(depths[flat.SUBJECT[u],s]['median_mm']) for s in flat.SIZES}
        models={s:flat.model(s,h[s]) for s in flat.SIZES}
        for posture in ('seated','lying'):
            base={s:old[u,posture,'halfspace60',s] for s in flat.SIZES}
            zobs={s:float(base[s]['measured_Z_ohm']) for s in flat.SIZES}
            w=zobs[60]/(models[60].base[0]/np.pi)
            assert 0<w<r0<12
            for s in flat.SIZES:
                b=base[s];f=measured_fem[u,posture,s]
                assert b['pair']=='back_arm' and b['channel']=='BEI1' and b['frequency_hz']=='100000'
                assert float(b['stop_s'])-float(b['start_s'])==8
                assert b['depth_sha256']==hashes['depth_sha256'] and b['disk_code_sha256']==hashes['disk_code_sha256']
                assert b['code_sha256']==hashes['flat_code_sha256']
                np.testing.assert_allclose([h[s],w,zobs[s],float(b['start_s']),float(b['stop_s'])],
                    [float(b['h_ct_median_mm']),float(b['rho_wall_ohm_m']),float(f['measured_Z_ohm']),
                     float(f['own_observation_window_start_s']),float(f['own_observation_window_stop_s'])],rtol=0,atol=1e-10)
            evaluated=[]
            def forward(sizes,r,wall=w):
                # Guards include all reference tests and finite differences.
                assert w<=r<=30 and wall>0, (w,r,wall)
                evaluated.append(float(r))
                return flat.evaluate([models[s] for s in sizes],[wall,r])
            zhalf,jhalf=forward(flat.SIZES,w)
            ref_zerr=ref_jerr=0.
            for s,z,j in zip(flat.SIZES,zhalf,jhalf):
                ref_zerr=max(ref_zerr,abs(z-float(base[s]['predicted_Z_ohm'])))
                ref_jerr=max(ref_jerr,float(np.max(np.abs(j-np.array([float(base[s]['j_wall_ohm']),float(base[s]['j_lung_ohm'])])))))
            # Available r0 reference has its own historical wall calibration.
            fixed_wall=float(old[u,posture,'layer60_fixedlung',60]['rho_wall_ohm_m'])
            zr,jr=forward(flat.SIZES,r0,fixed_wall)
            rzerr=rjerr=0.
            for s,z,j in zip(flat.SIZES,zr,jr):
                q=old[u,posture,'layer60_fixedlung',s]
                np.testing.assert_allclose([float(q['rho_wall_ohm_m']),float(q['rho_lung_ohm_m'])],[fixed_wall,r0],atol=1e-10,rtol=0)
                rzerr=max(rzerr,abs(z-float(q['predicted_Z_ohm'])))
                rjerr=max(rjerr,float(np.max(np.abs(j-np.array([float(q['j_wall_ohm']),float(q['j_lung_ohm'])])))))
            assert max(ref_zerr,ref_jerr,rzerr,rjerr)<1e-8
            zr0,jr0=forward(flat.SIZES,r0)
            measured=np.array([zobs[100],zobs[140]])
            def objective(r):
                z,j=forward((100,140),float(r));e=z-measured
                return float(e@e),float(2*e@j[:,1]/r)
            prev=previous[u,posture]
            np.testing.assert_allclose(w,float(prev['rho_wall_ohm_m']),rtol=0,atol=1e-10)
            for upper in UPPER:
                nstart=len(evaluated)
                grid=np.linspace(w,upper,65);profile=np.array([objective(r) for r in grid])
                candidate=[w,upper];roots=[]
                for a,b,da,db in zip(grid[:-1],grid[1:],profile[:-1,1],profile[1:,1]):
                    if da*db<0:roots.append(brentq(lambda r:objective(r)[1],a,b,xtol=1e-12))
                opt=minimize_scalar(lambda r:objective(r)[0],bounds=(w,upper),method='bounded',
                                    options=dict(xatol=1e-11,maxiter=300))
                assert opt.success
                candidate.extend(roots+[float(opt.x)])
                r=min(candidate,key=lambda r:objective(r)[0]);sse,gradient=objective(r)
                status='lower_bound_active' if r==w else 'upper_bound_active' if r==upper else 'interior_stationary_candidate'
                assert sse<=profile[:,0].min()+1e-9 and sse<=opt.fun+1e-9
                if r==w:assert gradient>=-1e-8
                elif r==upper:assert gradient<=1e-8
                z,j=forward(flat.SIZES,r)
                np.testing.assert_allclose(j.sum(axis=1),z,rtol=1e-12,atol=1e-10)
                # One-sided log derivatives at either boundary, never outside.
                step=1e-4
                if r*np.exp(step)>upper:
                    fd=(3*z-4*forward(flat.SIZES,r*np.exp(-step))[0]+forward(flat.SIZES,r*np.exp(-2*step))[0])/(2*step)
                elif r*np.exp(-step)<w:
                    fd=(-3*z+4*forward(flat.SIZES,r*np.exp(step))[0]-forward(flat.SIZES,r*np.exp(2*step))[0])/(2*step)
                else:fd=(forward(flat.SIZES,r*np.exp(step))[0]-forward(flat.SIZES,r*np.exp(-step))[0])/(2*step)
                fd_error=float(np.max(np.abs(fd-j[:,1])))
                np.testing.assert_allclose(fd,j[:,1],rtol=2e-6,atol=1e-7)
                convergence=0.
                for s,zz,jj in zip(flat.SIZES,z,j):
                    for m in (flat.model(s,h[s],terms=1024),flat.model(s,h[s],radial=6,angular=24)):
                        # Same allowed parameter as final state; no extrapolation.
                        za,ja=m.evaluate([w,r])
                        convergence=max(convergence,abs(za[0]-zz),float(np.max(np.abs(ja[0]-jj))))
                assert convergence<1e-4
                row=dict(participant=u,posture=posture,model='halfspace60_bounded_lung',range_id=f'w_to_{upper:g}',
                    rho_wall_ohm_m=w,rho_lung_ohm_m=r,lower_lung_ohm_m=w,upper_lung_ohm_m=upper,
                    status=status,constraint_is_physiological_validation=False,
                    train_sizes_mm='100;140',train_SSE_ohm2=sse,train_RMSE_ohm=np.sqrt(sse/2),
                    dSSE_dr_at_solution_ohm2_per_ohm_m=gradient,
                    lower_SSE_ohm2=profile[0,0],upper_SSE_ohm2=profile[-1,0],
                    lower_dSSE_dr=profile[0,1],upper_dSSE_dr=profile[-1,1],
                    profile_dSSE_dr_min=float(profile[:,1].min()),profile_dSSE_dr_max=float(profile[:,1].max()),
                    profile_n=65,profile_r_ohm_m=flat.pack(f'{x:.12g}' for x in grid),
                    profile_SSE_ohm2=flat.pack(f'{x:.12g}' for x in profile[:,0]),
                    sampled_stationary_count=len(roots),optimizer_success=bool(opt.success),
                    optimizer_nfev=opt.nfev,global_minimum_mathematically_proven=False,
                    new_fit_min_r_evaluated=min(evaluated[nstart:]),new_fit_max_r_evaluated=max(evaluated[nstart:]),
                    previous_sequential_lung_read_only_ohm_m=float(prev['rho_lung_ohm_m']),
                    previous_sequential_RMSE_read_only_ohm=float(prev['baseline_training_RMSE_ohm']),
                    previous_sequential_recomputed=False,
                    reference_lung_r0_ohm_m=r0,r0_train_RMSE_ohm=np.sqrt(np.mean((zr0[1:3]-measured)**2)),
                    r0_validation_wall_from_historical_layer60_ohm_m=fixed_wall,
                    r0_old_field_max_Z_difference_ohm=rzerr,r0_old_field_max_J_difference_ohm=rjerr,
                    halfspace_old_field_max_Z_difference_ohm=ref_zerr,halfspace_old_field_max_J_difference_ohm=ref_jerr,
                    numerical_logJ_fd_max_error_ohm=fd_error,numerical_series_quadrature_max_error_ohm=convergence,
                    nominal_disk_diameter_mm=5,contact_order='A-M-N-B',
                    geometry='two_flat_layers_CT_median_depth_per_size',contact_model='uniform_current_area_averaged_voltage_not_CEM',
                    frequency_hz=100000,baseline_window='original8',pair='back_arm',channel='BEI1',
                    role_60='wall_calibration_then_backcheck',role_200='held_size_prediction_after_fit',
                    held_200_used_in_objective=False,simultaneous_size_records=False,shared_baseline_assumed=True,
                    CT_depth_reduction_validated=False,posture_specific_CT=False,physiological_validation=False,
                    numpy_version=np.__version__,scipy_version=scipy.__version__,code_sha256=flat.sha(__file__),**hashes)
                for s,zz,jj,zz0 in zip(flat.SIZES,z,j,zr0):
                    row.update({f'measured_Z{s}_ohm':zobs[s],f'predicted_Z{s}_ohm':zz,f'error_Z{s}_ohm':zz-zobs[s],
                        f'j_wall{s}_ohm':jj[0],f'j_lung{s}_ohm':jj[1],f'predicted_Z{s}_at_r0_ohm':zz0,
                        f'h{s}_mm':h[s],f'start{s}_s':float(base[s]['start_s']),f'stop{s}_s':float(base[s]['stop_s'])})
                rows.append(row)
            assert min(evaluated)>=w and max(evaluated)<=30
    assert len(rows)==12 and len({(r['participant'],r['posture'],r['upper_lung_ohm_m']) for r in rows})==12
    for name,path in paths.items():assert flat.sha(path)==hashes[name+'_sha256'],f'Input changed: {name}'
    flat.write(HERE/'flat_check.csv',rows)
    for r in rows:
        print(r['participant'],r['posture'],r['range_id'],r['status'],
              'w/r/RMSE/e60/e200',*[f'{r[k]:.9f}' for k in ('rho_wall_ohm_m','rho_lung_ohm_m','train_RMSE_ohm','error_Z60_ohm','error_Z200_ohm')])
    print('PASS: 12 rows; all new r in [w,30]; 16 original8 observations; historical halfspace/r0 fields and numerical checks.')


if __name__=='__main__':main()
