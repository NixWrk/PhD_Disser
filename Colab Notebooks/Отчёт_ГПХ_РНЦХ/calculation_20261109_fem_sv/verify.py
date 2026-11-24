"""Check numerical identities, input provenance and explicit rejection statuses."""
import json,math
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_fem import HERE,ROOT,OUT,read,write,sha,relative
CHECKS=[]
def check(name,ok,detail=None):
    CHECKS.append(dict(name=name,passed=bool(ok),detail=detail))
def main():
    cfg=read(OUT/'jobs.json');sig=read(OUT/'signals.json');result=read(HERE/'results.json')
    phase=pd.read_csv(HERE/'phase_trajectories.csv');table=pd.read_csv(HERE/'main_results.csv')
    check('all_four_scenarios_complete',result['complete_job_count']==4)
    check('electrical_result_frozen_before_CT_comparison',sha(OUT/'electrical_frozen.json')==result['electrical_frozen_sha256'])
    for src in read(OUT/'source_inventory.json'):
        check('input_sha:'+src['path'],sha(ROOT/src['path'])==src['sha256'])
    checksmax=[]
    for job in cfg['jobs']:
        p=OUT/'fem'/(job['id']+'.json')
        if not p.exists():check('result_exists:'+job['id'],False);continue
        d=read(p);check('jobs_sha:'+job['id'],d['identity']['jobs_sha256']==sha(OUT/'jobs.json'))
        check('driver_sha:'+job['id'],d['identity']['driver_sha256']==sha(HERE/'run_fem.m'))
        check('canonical_kernel_sha:'+job['id'],d['identity']['kernel_sha256']==sha(ROOT/'MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m'))
        check('fit_uses_own_cases:'+job['id'],[b['case_id'] for b in d['fit']['baseline']]==job['case_ids'])
        rho=np.array(d['fit']['rho_ohm_m']);check('positive_rho:'+job['id'],np.all(rho>0))
        check('fat_is_separate_fixed_material:'+job['id'],rho[4]==23.040605218284004 and rho[0]!=rho[4])
        records=sig['subjects'][job['subject']]['records'];yb=np.array([r['signal']['lateral']['delta_Z_from_QRS_ohm'] for r in records])
        jb=np.array([b['J_b_logrho'][:2] for b in d['fit']['baseline']]);dl=np.linalg.pinv(jb)@yb
        check('delta_rho_comes_from_FEM_Jb:'+job['id'],np.allclose(dl,d['dlogrho_FEM'],rtol=1e-9,atol=1e-12))
        for i,r in enumerate(records):
            pp=phase[(phase.job_id==job['id'])&(phase.record_id==r['record_id'])].sort_values('phase_rr')
            b=d['fit']['baseline'][i];v0=job['sphere']['volume_ml'];lo=d['volume_variants'][0]['rows'][i];hi=d['volume_variants'][1]['rows'][i]
            kv=(hi['Z_t_ohm']-lo['Z_t_ohm'])/(.1*v0);jt=np.array(b['J_t_logrho'][:2]);zt=np.array(r['signal']['ttrkg']['delta_Z_from_QRS_ohm'])
            pred=jt@dl+kv*(pp.V_ml.to_numpy()-v0)
            check('original_TT_linear_equation:'+job['id']+r['record_id'],np.allclose(pred,zt,atol=1e-10,rtol=1e-9))
        allrows=list(d['fit']['baseline'])
        for variant in d['volume_variants']:allrows+=variant['rows']
        for pc in d['property_controls']:allrows+=pc['rows']
        for hist in d['fit']['history']:allrows+=hist['rows']
        for b in allrows:
            qc=b['system_checks'];checksmax.append([qc['system_relative_residual'],qc['reciprocity_ohm']])
            check('CEM_QC:'+job['id'],qc['system_relative_residual']<1e-7 and qc['reciprocity_ohm']<1e-7)
        check('sphere_units:'+job['id'],math.isclose(job['sphere']['volume_ml'],4*math.pi*job['sphere']['radius_mm']**3/3000,rel_tol=1e-12))
    for i,r in table.iterrows():
        check('DH_and_A0:'+str(i),math.isclose(r.D_H_ml,r.V_start_ml-r.V_end_ml,abs_tol=1e-8) and math.isclose(r.A0_ml,r.D_H_ml/2,abs_tol=1e-8))
        if pd.notna(r.r_start_mm) and pd.notna(r.r_end_mm):
            check('radius_volume_formula:'+str(i),math.isclose(r.A0_ml,(2*math.pi/3)*(r.r_start_mm**3-r.r_end_mm**3)/1000,abs_tol=1e-7))
        if pd.notna(r.A1_ml):
            check('A1_domain_and_formula:'+str(i),0<=r.k<1 and math.isclose(r.A1_ml,r.A0_ml/(1-r.k),abs_tol=1e-7))
        if r.window.startswith('CT_partial'):
            check('no_A1_on_partial_CT:'+str(i),pd.isna(r.A1_ml) and r.A1_status=='not_applied_to_partial_CT_interval')
        if r.V_start_ml<=0 or r.V_end_ml<=0:check('nonpositive_volume_rejected:'+str(i),'nonpositive_volume' in r.status)
        if r.D_H_ml<0:check('negative_ejection_preserved:'+str(i),'negative_ejection_estimate' in r.status)
    near=pd.read_csv(HERE/'k_near_one_sensitivity.csv');check('invalid_k_rejected',near[near.k>=1].multiplier.isna().all())
    ct=pd.read_csv(HERE/'ct_geometry_atrial_check.csv')
    check('CT_balance_identity',np.allclose(ct.D_H_mL,ct.DL_mL+ct.DR_mL-ct.A_mL-ct.residual_change_end_minus_start_mL,atol=1e-9))
    for s in read(OUT/'ct_reference_sources.json'):check('CT_reference_sha:'+s['path'],sha(ROOT/s['path'])==s['sha256'])
    primary=(HERE/'run_fem.m').read_text(encoding='utf-8')+(HERE/'analyze_fem.py').read_text(encoding='utf-8')
    check('no_DiskModel_in_main_code','DiskModel' not in primary and 'tissue_scenarios' not in primary)
    check('global_QC_not_promoted',all(not read(OUT/'fem'/(j['id']+'.json'))['global_mesh_convergence_proven'] for j in cfg['jobs'] if (OUT/'fem'/(j['id']+'.json')).exists()))
    ep=HERE/'extended_volume_checks.csv'
    if ep.exists():
        ext=pd.read_csv(ep);ei=pd.read_csv(HERE/'extended_interval_results.csv')
        check('extended_both_subjects',set(ext.subject)=={'nik','georg'})
        check('extended_24_direct_checks',len(ext)==24)
        check('extended_canonical_assembly_QC',(ext.homogeneous_error<1e-12).all() and (ext.heterogeneous_error<1e-12).all())
        check('extended_CEM_QC',(ext.CEM_relative_residual<1e-7).all() and (ext.CEM_reciprocity_ohm<1e-7).all())
        check('extended_A0_formula',np.allclose(ei.A0_piecewise_direct_ml,(ei.V_start_piecewise_direct_ml-ei.V_end_piecewise_direct_ml)/2,atol=1e-8))
        check('extended_A1_formula',np.allclose(ei.A1_piecewise_direct_ml,ei.A0_piecewise_direct_ml/(1-ei.k),atol=1e-8))
        for sub in ['nik','georg']:
            for f in (OUT/'extended_volume'/sub).glob('checked_*/result.json'):
                d=read(f);check('extended_driver_sha:'+f.parent.name,d['identity']['driver_sha256']==sha(HERE/'run_extended.m'))
                check('extended_fit_binding:'+sub,d['identity']['fit_sha256']==sha(OUT/'fem'/(sub+'_F2_H1.35.json')))
                check('extended_input_fraction_sha:'+f.parent.name,d['variant']['sha256']==sha(d['variant']['file']))
    failed=[c for c in CHECKS if not c['passed']]
    report=dict(status='passed_numerical_reproducibility_not_physiological_validation' if not failed else 'failed',
        check_count=len(CHECKS),failed=failed,max_CEM_relative_residual=max(v[0] for v in checksmax),max_CEM_reciprocity_ohm=max(v[1] for v in checksmax),checks=CHECKS)
    write(HERE/'verification.json',report)
    if not failed:
        # Bind all reuse-critical inputs without changing completed physics outputs.
        paths=[OUT/'signals.json',OUT/'jobs.json',HERE/'run_fem.m',ROOT/'MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m']
        for j in cfg['jobs']:
            paths.append(Path(j['cem_file']));paths.extend(Path(b['parts_file']) for b in j['material_blocks'])
        binding=[dict(path=str(p.resolve()),sha256=sha(p)) for p in dict.fromkeys(paths)]
        bound=OUT/'verified_input_binding.json'
        if bound.exists():assert read(bound)==binding,'Bound input changed; do not silently replace binding'
        else:write(bound,binding)
    manifest=[]
    for p in sorted(HERE.rglob('*')):
        if not p.is_file() or 'exploratory' in p.relative_to(HERE).parts or p.name=='artifact_manifest.json' or '__pycache__' in p.parts:continue
        manifest.append(dict(path=str(p.relative_to(HERE)).replace('\\','/'),size=p.stat().st_size,sha256=sha(p)))
    write(HERE/'artifact_manifest.json',manifest)
    print(report['status'],len(CHECKS),'checks;',len(failed),'failures')
    if failed:raise SystemExit(1)
if __name__=='__main__':main()
