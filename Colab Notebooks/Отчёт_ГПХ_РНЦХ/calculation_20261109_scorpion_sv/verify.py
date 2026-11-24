"""Independent arithmetic/provenance checks of the completed numerical artifacts."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import HERE, OUT, ROOT, read, dump

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    checks=[]
    def check(name,condition,**evidence):
        checks.append(dict(name=name,passed=bool(condition),**evidence))
        if not condition:raise AssertionError(name)
    pins=read(OUT/'input_hashes.json')
    for file,expected in pins.items():
        p=Path(file);p=p if p.is_absolute() else ROOT/p
        check('unchanged_input:'+file,sha(p)==expected)
    d=pd.read_csv(HERE/'main_results.csv')
    good=(d.V_start_ml>0)&(d.V_end_ml>0)
    sphere=(2*np.pi/3)*(d.loc[good,'r_start_mm']**3-d.loc[good,'r_end_mm']**3)/1000
    err=float(abs(sphere-d.loc[good,'A0_ml']).max())
    check('radius_mm_to_half_volume_ml',err<1e-8,max_error_ml=err)
    check('signed_volume_decrease',np.allclose(d.D_H_ml,d.V_start_ml-d.V_end_ml,rtol=0,atol=1e-9))
    check('A0_half_volume',np.allclose(d.A0_ml,d.D_H_ml/2,rtol=0,atol=1e-10))
    corrected=d[d.A1_ml.notna()]
    check('k_from_scenario_times',np.allclose(corrected.k,corrected.Ts_s/(corrected.RR_s-corrected.PR_s),rtol=0,atol=1e-12))
    check('A1_from_same_electrical_A0',np.allclose(corrected.A1_ml,corrected.A0_ml/(1-corrected.k),rtol=0,atol=1e-8))
    check('A1_valid_domain',((corrected.k>=0)&(corrected.k<1)).all())
    check('no_A1_on_partial_CT',d[d.window.str.startswith('CT_partial')].A1_ml.isna().all())
    missing=d.CT_DL_ml.isna()
    check('no_CT_errors_when_reference_missing',d.loc[missing,'A0_minus_CT_DL_ml'].isna().all() and d.loc[missing,'A1_minus_CT_DL_ml'].isna().all())
    for scenario in ['A0','A1']:
        for chamber in ['DL','DR']:
            rows=d[d[scenario+'_ml'].notna()&d['CT_'+chamber+'_ml'].notna()]
            check('difference_'+scenario+'_'+chamber,np.allclose(rows[scenario+'_minus_CT_'+chamber+'_ml'],rows[scenario+'_ml']-rows['CT_'+chamber+'_ml'],atol=1e-9))
    f=pd.read_csv(OUT/'fem_forward.csv');c=pd.read_csv(OUT/'direct_property_checks.csv')
    check('all_direct_solves_complete',len(f)==36 and len(c)==8)
    check('CEM_system_residual',f.system_relative_residual.max()<1e-7,maximum=float(f.system_relative_residual.max()))
    check('CEM_reciprocity',f.reciprocity_ohm.max()<1e-7,maximum_ohm=float(f.reciprocity_ohm.max()))
    check('finite_direct_numbers',np.isfinite(f[['volume_ml','Z_t_ohm','Z_b_ohm']]).all().all())
    q=read(HERE/'results.json')
    check('electrical_freeze_before_CT',sha(OUT/'electrical_phase_series.csv')==q['electrical_results_sha256'] and q['CT_targets_used_for_electrical_estimation'] is False)
    op=pd.read_csv(OUT/'electrical_operators.csv')
    check('baseline_failure_is_exposed',not op.baseline_inside_direct_volume_span.any())
    check('extrapolation_is_exposed',d[d.window=='main'].status.str.contains('beyond_direct_volume_span').all())
    heldout=pd.read_csv(OUT/'lateral_pulse_heldout.csv')
    check('all_lateral_heldout_checks',len(heldout)==48 and np.isfinite(heldout[['A0_ml','A1_ml','withheld_pulse_RMSE_mohm']]).all().all())
    # Independently recalculate four geometric intervals directly from original CT JSON.
    dataset=read(ROOT/'Colab Notebooks/Отчёт_ГПХ_РНЦХ/execution_20261026/single_phase/ct_dataset/dataset.json')
    rows=dataset['rows'];raw=pd.DataFrame(rows)
    for subject,cycle,start,end in [('nix',0,14,43),('nix',1,1,21),('georg',0,23,63),('georg',1,3,23)]:
        frame=raw[(raw.subject_id==subject)&(raw.cycle_index==cycle)]
        a=frame[frame.phase_percent==start].iloc[0];b=frame[frame.phase_percent==end].iloc[0]
        dh=a.whole_heart_volume_mL-b.whole_heart_volume_mL
        dl=a.LV_volume_mL-b.LV_volume_mL;dr=a.RV_volume_mL-b.RV_volume_mL
        aa=b.LA_volume_mL+b.RA_volume_mL-a.LA_volume_mL-a.RA_volume_mL
        ref=pd.read_csv(HERE/'ct_reference/maximal_joint_decrease.csv')
        r=ref[(ref.subject_id==subject)&(ref.cycle_index==cycle)].iloc[0]
        check(f'independent_CT_{subject}_{cycle}',np.allclose([dh/2,dl,dr,aa,aa/(dl+dr)],[r.A0_mL,r.DL_mL,r.DR_mL,r.A_mL,r.k_CT],atol=1e-9))
    # Artifact inventory includes derived aggregates and code, not original medical arrays.
    files=[p for p in HERE.rglob('*') if p.is_file() and not any(k in p.parts for k in ['prefs','temp'])
           and p.name not in ['verification.json','artifact_manifest.json','STATUS.md']]
    dump(HERE/'artifact_manifest.json',[dict(path=p.relative_to(HERE).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)])
    dump(HERE/'verification.json',dict(status='passed',checks=checks,n_checks=len(checks),
        scope='arithmetic, origin hashes, local direct CEM controls; not physiological validation'))
    print(len(checks),'checks passed; max sphere formula error',err,'mL')

if __name__=='__main__':main()
