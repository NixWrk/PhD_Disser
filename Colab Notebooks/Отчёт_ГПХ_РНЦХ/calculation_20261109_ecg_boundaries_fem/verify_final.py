"""Проверка передачи данных в окончательный аудит; frozen JSON не изменяется."""
import csv
import numpy as np
from ecg_pipeline import HERE, PARENT, PARENT_SHA, read, sha, write

EXPECTED='c8f9ad78fadbb656b00b4bf9bd05f3b0914d692b83e895e4494db06f6bbc4407'
SOURCE='5c519a25fd8dfacba496253cebf572e2d12549e325f01aa73201c86ae4a64d6e'

def main():
    checks=[]
    def check(name,condition):checks.append(dict(name=name,passed=bool(condition)))
    def close(name,x,y):check(name,np.allclose(x,y,atol=1e-10,rtol=1e-12))
    a=read(HERE/'numeric_audit.json');source=read(HERE/'ecg_endpoint_inputs.json')
    parent=read(PARENT/'numeric_audit.json');base={s['participant_code']:s for s in parent['subjects']}
    check('final immutable SHA',sha(HERE/'numeric_audit.json')==EXPECTED)
    check('final author input SHA',sha(HERE/'ecg_endpoint_inputs.json')==SOURCE==a['input_sha256'])
    check('parent unchanged',sha(PARENT/'numeric_audit.json')==PARENT_SHA)
    check('source QC reflected',a['input_status']==source['status']=='algorithmic_visual_QC')
    allpaths=set()
    with (HERE/'interval_results.csv').open(encoding='utf-8-sig',newline='') as f:csvrows=list(csv.DictReader(f))
    for s in a['subjects']:
        code=s['participant_code'];b=base[code];inp=next(x for x in source['subjects'] if x['participant_code']==code)
        check(code+' absolute base unchanged',s['absolute']==b['absolute'])
        check(code+' Jacobians unchanged',s['sensitivity']==b['sensitivity'])
        close(code+' absolute rho unchanged',s['inputs']['rho0_ohm_m'],b['inputs']['rho0_ohm_m'])
        check(code+' no invented direct SV',s['extended']['A0_ml'] is None and s['extended']['A1_ml'] is None)
        check(code+' no mechanical claim',not s['interval']['mechanical_ejection_interval_measured'])
        for key in ['RR_s','Ts_s','TPR_s']:close(code+' timing '+key,s['interval'][key],inp[key])
        for j,p in enumerate(s['phases']):
            close(code+' input lateral '+str(j),p['deltaZb_ohm'],inp['deltaZb_ohm'][j])
            close(code+' input TT '+str(j),p['deltaZT_ohm'],inp['deltaZT_ohm'][j])
            close(code+' lateral identity '+str(j),np.array(s['sensitivity']['Jb_free'])@p['dlogrho_soft_lung'],p['deltaZb_ohm'])
            close(code+' TT identity '+str(j),np.array(s['sensitivity']['Jt_free'])@p['dlogrho_soft_lung']+s['sensitivity']['KV_TT_ohm_per_ml']*p['deltaV_ml'],p['deltaZT_ohm'])
        for scenario,interval in [('QRS_onset_to_T_end',s['interval']),('R_peak_to_T_end',s['secondary_R_peak_to_T_end']['interval'])]:
            row=next(r for r in csvrows if r['participant']==code and r['scenario']==scenario)
            for key in ['A0_ml','A1_ml','V_start_ml','V_end_ml','k']:close(code+' CSV '+scenario+' '+key,float(row[key]),interval[key])
        for ep in s['extended']['endpoints']:
            check(code+' no extrapolation '+ep['endpoint'],ep['extrapolation_performed'] is False)
            for n in ep['curve']:
                allpaths.add((n['evidence']['path'],n['evidence']['sha256']))
            for r in ep['crossings']:
                left=next(n for n in ep['curve'] if n['V_ml']==r['left_V_ml'])
                right=next(n for n in ep['curve'] if n['V_ml']==r['right_V_ml'])
                w=r['right_weight'];close(code+' interpolated level',(1-w)*left['Z_t_ohm']+w*right['Z_t_ohm'],ep['target_ohm'])
                close(code+' interpolated volume',(1-w)*left['V_ml']+w*right['V_ml'],r['V_ml'])
                check(code+' exact root not falsely claimed',r['exact_FEM_residual_at_root_ohm'] is None)
        for ranges in s['algorithm_sensitivity']['ranges']:
            rows=[r['calculation']['interval'] for r in s['algorithm_sensitivity']['rows'] if r['calculation']['scenario_id']==ranges['scenario_id']]
            for key in ['A0_ml','A1_ml','k']:close(code+' range '+ranges['scenario_id']+' '+key,[min(r[key] for r in rows),max(r[key] for r in rows)],ranges[key])
        if code=='У2':check('У2 nonphysical rejection retained',s['interval']['V_end_ml']<0 and s['phases'][1]['R_mm'] is None and not s['interval']['SV_accepted'])
    check('22 node sources',len(allpaths)==22)
    for path,digest in allpaths:check('direct source '+path,sha(path)==digest)
    failed=[c for c in checks if not c['passed']]
    write(HERE/'final_verification.json',dict(immutable_audit_sha256=EXPECTED,input_sha256=SOURCE,check_count=len(checks),failed_count=len(failed),checks=checks,scope='packaging_and_identity_checks_not_physiological_validation'))
    print(len(checks),'проверок передачи;',len(failed),'расхождений')
    if failed:raise SystemExit(1)
    names=['numeric_audit.json','numeric_audit.sha256','parameters.json','parameters.csv','interval_results.csv','endpoint_results.csv',
        'algorithm_sensitivity.csv','algorithm_ranges.csv','direct_nodes.csv','direct_roots.csv','RESULTS.md','HANDOFF.md','README.md',
        'У1_direct.png','У2_direct.png','ecg_pipeline.py','run_ecg_nodes.m','assemble_ecg_fractions.m','import_endpoint_contract.py',
        'continue_nodes.py','freeze_audit.py','write_results.py','verify_run.py','verify_final.py','final_verification.json']
    write(HERE/'FILE_MANIFEST.json',dict(immutable_audit_sha256=EXPECTED,files=[dict(path=n,sha256=sha(HERE/n),bytes=(HERE/n).stat().st_size) for n in names]))

if __name__=='__main__':main()
