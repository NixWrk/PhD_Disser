"""Prepare conditional Scorpion TT+lateral stroke-volume calculation; no CT targets.

Run with python -B. All writes stay below this file's directory. Existing
canonical signal filters, disk Green function and CEM material blocks are reused.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import sys, json, hashlib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'exploratory'
OUT.mkdir(exist_ok=True)
sys.path[:0] = [str(ROOT/'Colab Notebooks/scorpion_v2'), str(ROOT/'MATLAB_TRKG4_real_subjects/tools')]
from lateral_pilot import DiskModel, candidate_windows
from scorpion_qc import bei_filter, pair_match, PARAMS
from scorpion_pulse_resistivity import cycle_data
from scorpion_apparent_resistivity import read_impedance
from scorpion_protocol import channel_assignment

FEM = ROOT/'Experiments/scorpion_20261022/derived/exploratory/fem_smart_20261026'
PHASE = np.linspace(0, 1, 200, endpoint=False)
PINS = {}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def pin(path, expected=None):
    path=Path(path).resolve()
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f'Input hash changed: {path}')
    PINS[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = digest
    return path

def dump(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray): return convert(obj.tolist())
        if isinstance(obj, (np.integer, np.floating)): return convert(obj.item())
        if isinstance(obj, float) and not np.isfinite(obj): return None
        if isinstance(obj, dict): return {k:convert(v) for k,v in obj.items()}
        if isinstance(obj, (list,tuple)): return [convert(v) for v in obj]
        return obj
    Path(path).write_text(json.dumps(convert(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def load_record(subject, rid, size):
    georg=subject=='georg'
    exp=ROOT/('Experiments/scorpion_v2_georg' if georg else 'Experiments/scorpion_20261022')
    sf=exp/('derived/scorpion_review/summary.local.json' if georg else 'derived/exploratory/session_3340/summary.local.json')
    summary=read(pin(sf))
    record=next(r for r in summary['records'] if r['record_id']==rid and r.get('fs_hz_scenario',1000)==1000)
    af=exp/('annotations/scorpion_review/annotations_candidates.local.json' if georg else 'annotations/session_1140/candidate_annotations.local.json')
    ann=next(r for r in read(pin(af))['records'] if r['record_id']==rid and r.get('fs_hz_scenario',1000)==1000)
    assert ann['status']=='pending_manual_review'
    assert ann['source_sha256']==record['source_sha256']
    pin(ROOT/'Colab Notebooks/scorpion_v2/scorpion_qc.py',summary['code_sha256' if georg else 'filter_source_sha256'])
    if not georg:
        pin(af,summary['annotations_sha256'])
    rawfile=pin(exp/record['source_relative_path'],record['source_sha256'])
    cache=pin(sf.parent/(record['key']+'.npz' if georg else rid+'.local.npz'),record.get('arrays_sha256'))
    a=np.load(cache)
    fs=record.get('fs_hz_scenario',record.get('fs'))
    n=record.get('rows',record.get('n'))
    if georg:
        roles=channel_assignment(rid)['physical_channel_roles']
        tt=next(int(k) for k,v in roles.items() if v=='ttrkg')
        lat=next(int(k) for k,v in roles.items() if v.startswith('lateral'))
        bounds=candidate_windows(ann['breathing'],fs,n)['inhale']
        ec=record['selected_ecg_channel_candidate']
        rawprefix,pulseprefix,qprefix,eprefix,e50='bei_raw_','bei_pulse_band_','qrs_samples_','ecg_filtered_','ecg_filtered_50Hz_only_'
        ratefile=exp/'derived/scorpion_bin_review/working_sampling_rates.local.json'
        if ratefile.is_file():
            rate=next(r for r in read(pin(ratefile))['records'] if r['record_id']==rid)
            assert rate['working_sample_rate_hz']==fs
        else:
            rate=dict(working_sample_rate_hz=fs,raw_BIN_audit_available=False,
                basis='author default and saved summary; historical BIN support described in AGENTS/10.20, not repeated')
    else:
        tt,lat=record['physical_channel_roles']['ttrkg'],record['physical_channel_roles']['lateral']
        ec=record['ecg_reference'];bounds=record['windows']['inhale']
        assert bounds==ann['inner_windows_samples_half_open']['inhale']
        rawprefix,pulseprefix,qprefix,eprefix,e50='raw_','pulse_','qrs_','ecg_','ecg_notch50_'
        rate=summary['sampling']
        matches=exp/'derived/scorpion_bin_review/txt_binary_matches.local.json'
        if matches.is_file(): pin(matches,summary['matches_sha256'])
        else: rate=dict(**rate,raw_BIN_audit_available=False,missing_audit_expected_sha256=summary['matches_sha256'])
    peaks=a[qprefix+str(ec)]
    qc={};series={};all_cycles={}
    for role,ch in [('ttrkg',tt),('lateral',lat)]:
        raw=read_impedance(rawfile,ch)
        assert len(raw)==n and np.array_equal(raw,a[rawprefix+str(ch)])
        pulse=a[pulseprefix+str(ch)]
        err=float(np.max(abs(bei_filter(raw,fs)[2]-pulse)))
        assert err<1e-10
        retained,rejected,plateaus=cycle_data(pulse,raw,peaks,bounds,fs)
        assert len(retained)>=4
        waves=np.array([r['centered_Z_ohm'] for r in retained])
        # Same candidate-QRS origin in both channels, no fitted sign, delay or gain.
        wave=np.median(waves,axis=0); wave-=wave[0]
        all_cycles[role]=retained
        series[role]=dict(Z0_ohm=float(np.median(raw[bounds[0]:bounds[1]])),
            delta_Z_from_QRS_ohm=wave, cycles=retained,
            n_cycles=len(retained),rr_median_s=float(np.median([r['rr_s'] for r in retained])),
            rr_min_s=min(r['rr_s'] for r in retained),rr_max_s=max(r['rr_s'] for r in retained))
        qc[role]=dict(filter_reproduction_max_error_ohm=err,rejected_cycles=rejected,
                      raw_extreme_plateaus=plateaus)
    # Preserve raw ECG and both existing filtered variants over the selected window.
    x=np.arange(bounds[0],bounds[1]);ch=str(ec)
    pd.DataFrame(dict(sample=x,time_s=x/fs,ecg_raw_mV=a['ecg_raw_'+ch][x],
        ecg_filtered_mV=a[eprefix+ch][x],ecg_50Hz_comparison_mV=a[e50+ch][x],
        Z_t_raw_ohm=a[rawprefix+str(tt)][x],Z_b_raw_ohm=a[rawprefix+str(lat)][x],
        Z_t_pulse_ohm=a[pulseprefix+str(tt)][x],Z_b_pulse_ohm=a[pulseprefix+str(lat)][x]
        )).to_csv(OUT/(rid+'_window.csv'),index=False)
    frame=pd.read_csv(rawfile,sep='\t',decimal=',',usecols=range(11))
    count=frame['COUNT'].to_numpy(int)
    steps=(np.diff(count)+256)%256
    return dict(subject=subject,record_id=rid,size_mm=size,fs_hz=fs,fs_status=rate,
        source_relative_path=str(rawfile.relative_to(ROOT)),source_sha256=record['source_sha256'],
        cache_sha256=PINS[str(cache.relative_to(ROOT))],annotation_status=ann['status'],
        window_samples_half_open=bounds,window_s=np.array(bounds)/fs,
        ttrkg_channel=tt,lateral_channel=lat,ecg_channel=ec,
        shared_export_rows=True,hardware_channel_delay_measured=False,
        count_step_counts={str(k):int((steps==k).sum()) for k in np.unique(steps)},
        qrs_pair_match=pair_match(a[qprefix+'1'],a[qprefix+'2'],fs),
        candidate_QRS_samples=peaks[(peaks>=bounds[0])&(peaks<bounds[1])],
        confirmed_R_waves=False,PR_measured=False,mechanical_systole_measured=False,
        signal=series,qc=qc)

def fit(model,z,bounds):
    lo,hi=np.log(bounds[:,0]),np.log(bounds[:,1])
    results=[]
    for s in ([2,10],[10,5],[3,4]):
        start=np.clip(np.log(s),lo+1e-8,hi-1e-8)
        f=least_squares(lambda x:model.evaluate(np.exp(x))[0]-z,start,
            jac=lambda x:model.evaluate(np.exp(x))[1],bounds=(lo,hi),
            ftol=1e-11,xtol=1e-11,gtol=1e-11,max_nfev=400)
        results.append(f)
    f=min(results,key=lambda v:np.linalg.norm(v.fun))
    rho=np.exp(f.x);pred,J=model.evaluate(rho);sv=np.linalg.svd(J,compute_uv=False)
    return rho,pred,J,dict(rmse_ohm=float(np.sqrt(np.mean(f.fun**2))),
        relative_residual=float(np.linalg.norm(f.fun)/np.linalg.norm(z)),
        rho_boundary_indices=np.flatnonzero(np.minimum(abs(f.x-lo),abs(f.x-hi))<1e-3).tolist(),
        condition=float(sv[0]/sv[-1]),singular_values=sv,success=bool(f.success),
        multistart_rmse=[float(np.sqrt(np.mean(r.fun**2))) for r in results])

def main():
    pin(__file__)
    for f in ['lateral_pilot.py','scorpion_protocol.py','session_20261022.py']:
        pin(ROOT/'Colab Notebooks/scorpion_v2'/f)
    for f in ['scorpion_pulse_resistivity.py','scorpion_apparent_resistivity.py']:
        pin(ROOT/'MATLAB_TRKG4_real_subjects/tools'/f)
    registry=read(pin(ROOT/'MATLAB_TRKG4_real_subjects/configs/tissue_literature_v2.json'))
    bounds=np.array([registry['screening_profiles']['100000']['compartments'][k]['rho_bounds_ohm_m'] for k in ('soft','lung_unspecified')])
    subjects={};scenarios=[];baseline_rows=[];phase_rows=[];jobs=[];source_checks=[]
    configs={'nik':[('001',140),('005',100),('006',60)],
             'georg':[('003',140),('007',120),('008',100),('009',80),('010',60)]}
    for subject,items in configs.items():
        records=[load_record(subject,'SCV2-'+('N' if subject=='nik' else 'G')+'-'+n,size) for n,size in items]
        subjects[subject]=dict(records=records,primary_record_id=records[0]['record_id'])
        z=np.array([r['signal']['lateral']['Z0_ohm'] for r in records])
        dz=np.array([r['signal']['lateral']['delta_Z_from_QRS_ohm'] for r in records])
        plan=read(pin(FEM/subject/'heart_pilot/plan.local.json'))
        ref=read(pin(plan['reference_materials']))
        sphere=plan['geometry']['sphere']
        # Checked historic own-CT blocks; hashes bind all reused numerical arrays.
        mats=[]
        for v in ['sphere_v095_q4096','sphere_v100_q4096','sphere_v105_q4096']:
            p=FEM/subject/'heart_pilot'/('assemble_'+v)
            report=read(pin(p/'report.local.json'))
            mat=pin(p/'parts.mat',report['parts_sha256'])
            assert report['homogeneous_error']<1e-12 and report['heterogeneous_error']<1e-12
            mats.append(dict(variant=v,parts_file=str(mat),sha256=PINS[str(mat.relative_to(ROOT))]))
        pin(plan['mesh_mat'],plan['mesh_sha256'])
        br=read(pin(FEM/subject/'heart_pilot/solve_sphere_v100_q4096/report.local.json'))
        pin(plan['cem_mat'],br['identity']['cem_sha256'])
        pin(plan['baseline_prepared'],br['identity']['baseline_prepared_sha256'])
        subjects[subject]['sphere']=sphere
        source_checks.append(dict(subject=subject,model_source=str(FEM/subject),mesh_sha256=plan['mesh_sha256'],
            sphere=sphere,global_mesh_convergence_proven=False,shape_CT_phase_not_known=True))
        for h in [20,60,120]:
            model=DiskModel([r['size_mm'] for r in records],h,diameter_mm=5,radial=4,angular=16,terms=256)
            rho,pred,J,qc=fit(model,z,bounds)
            dl=np.linalg.lstsq(J,dz,rcond=1e-12)[0]
            fitted=J@dl
            with np.errstate(over='ignore'):
                rho_time=rho[:,None]*np.exp(dl)
            # Direct finite-disk checks at every phase, whenever values remain finite.
            exact=np.array([model.evaluate(rt)[0] if np.isfinite(rt).all() and (rt>0).all() else [np.nan]*len(z) for rt in rho_time.T]).T
            errors=exact-pred[:,None]-fitted
            sid=f'{subject}_h{h}'
            item=dict(id=sid,subject=subject,h_mm=h,rho_ohm_m=rho,baseline_predicted_ohm=pred,
                baseline_observed_ohm=z,jacobian_logrho=J,baseline_fit=qc,
                dlogrho=dl,rho_time_ohm_m=rho_time,
                pulse_residual_rmse_mohm=float(1000*np.sqrt(np.mean((fitted-dz)**2))),
                max_abs_dlogrho=float(abs(dl).max()),
                disk_nonlinearity_rmse_mohm=float(1000*np.sqrt(np.nanmean(errors**2))),
                disk_nonlinearity_max_mohm=float(1000*np.nanmax(abs(errors))))
            scenarios.append(item)
            for i,r in enumerate(records):
                baseline_rows.append(dict(scenario=sid,subject=subject,h_mm=h,record_id=r['record_id'],size_mm=r['size_mm'],
                    measured_Z_b_ohm=z[i],model_Z_b_ohm=pred[i],residual_ohm=pred[i]-z[i],
                    rho_soft_ohm_m=rho[0],rho_lung_ohm_m=rho[1],**{k:v for k,v in qc.items() if not isinstance(v,(list,np.ndarray))}))
            for i,p in enumerate(PHASE):
                phase_rows.append(dict(scenario=sid,phase_rr=p,rho_soft_ohm_m=rho_time[0,i],rho_lung_ohm_m=rho_time[1,i],
                    delta_rho_soft_ohm_m=rho_time[0,i]-rho[0],delta_rho_lung_ohm_m=rho_time[1,i]-rho[1],
                    dlogrho_soft=dl[0,i],dlogrho_lung=dl[1,i]))
            for heart_name,rhoH in [('blood_scenario',1.35),('myocardial_endpoint',ref['inhale_rho_ohm_m'][3])]:
                # Explicit three-compartment reduction: fat shares effective soft rho.
                rhos=[rho[0],rho[1],ref['inhale_rho_ohm_m'][2],rhoH,rho[0]]
                jobs.append(dict(id=sid+'_'+heart_name,subject=subject,tissue_scenario=sid,
                    rho_ohm_m=rhos,heart_rho_source='author blood scenario 1.35' if rhoH==1.35 else 'Gabriel 100kHz Heart Muscle endpoint; not individual effective rho',
                    fixed_heart_rho_in_cycle=True,soft_fat_equal_rho_closure=True,
                    cem_file=plan['cem_mat'],cem_sha256=br['identity']['cem_sha256'],material_blocks=mats,
                    case_id='L140_TT2x2',sphere=sphere))
            print(subject,'h',h,'rho',rho,'lateral RMSE',qc['rmse_ohm'],'max dlogrho',abs(dl).max(),flush=True)
    # Mandatory legacy geometry contract is recorded as a failed validation gate;
    # latest author instruction explicitly permits conditional exploratory numbers.
    try:
        import georg_model_contract
        georg_model_contract.resolve(require_converged=True)
        legacy_gate=dict(passed=True)
    except Exception as e:
        legacy_gate=dict(passed=False,message=str(e),scope='legacy shared geometry pointer; never promoted to validated FEM',
            proceeding_basis='explicit author instruction 2026-11-09 for conditional preliminary calculations')
    pin(ROOT/'MATLAB_TRKG4_real_subjects/output/georg_current_model.local.json')
    result=dict(schema='scorpion_sv_preparation_20261109',subjects=subjects,tissue_scenarios=scenarios,
        phase_rr=PHASE,filters=PARAMS,source_checks=source_checks,georg_legacy_validation_gate=legacy_gate,
        lateral_rho_bounds_ohm_m=bounds,h_values_mm=[20,60,120],h_is_scenario_not_measured=True,
        sequential_record_reproducibility_is_assumed=True,lateral_heart_sensitivity_assumed_zero=True,
        prior_report_edited=False,EIT_used=False)
    dump(OUT/'prepared.json',result)
    dump(OUT/'forward_jobs.json',dict(root=str(ROOT),output=str(OUT/'fem'),jobs=jobs,threads=2))
    pd.DataFrame(baseline_rows).to_csv(OUT/'lateral_baseline.csv',index=False)
    pd.DataFrame(phase_rows).to_csv(OUT/'tissue_phase_series.csv',index=False)
    dump(OUT/'input_hashes.json',PINS)

if __name__=='__main__': main()
