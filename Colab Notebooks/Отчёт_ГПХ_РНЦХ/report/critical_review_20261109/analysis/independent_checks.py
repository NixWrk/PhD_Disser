"""Read-only arithmetic review. No FEM, imports from project code or raw-data export."""
from pathlib import Path
import json, hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
NEW = BASE / 'calculation_20261109_ecg_boundaries_fem'
read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
a = read(NEW/'numeric_audit.json')
data = read(NEW/'ecg_endpoint_inputs.json')
checks = []

def compare(name, computed, saved, tolerance=1e-8):
    err = float(np.max(np.abs(np.asarray(computed)-np.asarray(saved))))
    checks.append(dict(name=name, max_abs_difference=err, tolerance=tolerance, passed=err<=tolerance))

results = []
for s in a['subjects']:
    code = s['participant_code']
    inp = next(d for d in data['subjects'] if d['participant_code']==code)
    j = np.array(s['sensitivity']['Jb_free'])
    t = np.array(s['sensitivity']['Jt_free'])
    kv = s['sensitivity']['KV_TT_ohm_per_ml']
    kb = np.array(s['sensitivity']['KV_both_lateral_ohm_per_ml'])
    y = np.array(inp['deltaZb_ohm'])
    z = np.array(inp['deltaZT_ohm'])
    v0 = s['inputs']['V0_ml']
    rho0 = np.array(s['inputs']['rho0_ohm_m'][:2])
    eta = np.linalg.solve(j, y.T).T
    dv = (z-eta@t)/kv
    v = v0+dv
    rho = rho0*np.exp(eta)
    dh = v[0]-v[1]
    k = inp['Ts_s']/(inp['RR_s']-inp['TPR_s'])
    sv0, svk = dh/2, dh/(2*(1-k))
    compare(code+' eta',eta,[p['dlogrho_soft_lung'] for p in s['phases']])
    compare(code+' V',v,[p['V_ml'] for p in s['phases']])
    compare(code+' rho',rho,[p['rho_soft_lung_ohm_m'] for p in s['phases']])
    compare(code+' interval',[dh,k,sv0,svk],[s['interval'][x] for x in ['DH_ml','k','A0_ml','A1_ml']])
    compare(code+' baseline RMSE',np.sqrt(np.mean((np.array(s['absolute']['Zb_FEM_ohm'])-s['absolute']['Zb_measured_ohm'])**2)),s['absolute']['RMSE_b_ohm'])
    compare(code+' condition',np.linalg.cond(j),s['sensitivity']['condition_Jb'])
    # Include the omitted lateral volume response in the same local equations.
    joint = np.block([[j,kb[:,None]],[t[None,:],np.array([[kv]])]])
    joint_x = np.linalg.solve(joint,np.column_stack([y,z]).T).T
    joint_v = v0+joint_x[:,2]
    effective_kv = float(kv-t@np.linalg.solve(j,kb))
    # Derivatives of half-volume change with respect to endpoint contrasts, ml/ohm.
    gain = np.r_[-t@np.linalg.inv(j),1.0]/(2*kv)
    roots=[]
    direct_errors=[]
    for ep in s['extended']['endpoints']:
        nodes=sorted(ep['curve'],key=lambda x:x['V_ml'])
        target=s['absolute']['F0_FEM_ohm']+z[0 if ep['endpoint']=='QRS_onset' else 1]
        compare(code+' target '+ep['endpoint'],target,ep['target_ohm'])
        found=[]
        for left,right in zip(nodes[:-1],nodes[1:]):
            yl,yr=left['Z_t_ohm']-target,right['Z_t_ohm']-target
            if yl*yr<0:
                found.append(left['V_ml']-yl*(right['V_ml']-left['V_ml'])/(yr-yl))
        saved=[x['V_ml'] for x in ep['crossings']]
        if found or saved:compare(code+' roots '+ep['endpoint'],found,saved)
        else:checks.append(dict(name=code+' no root '+ep['endpoint'],passed=True))
        roots.append(dict(endpoint=ep['endpoint'],roots_ml=found,min_model_ohm=min(n['Z_t_ohm'] for n in nodes),max_model_ohm=max(n['Z_t_ohm'] for n in nodes),target_ohm=target))
        for n in nodes:
            p=Path(n['evidence']['path'])
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            checks.append(dict(name=code+' direct node hash '+ep['endpoint']+' '+str(n['V_ml']),passed=digest==n['evidence']['sha256']))
    records=[r for r in data['records'] if r['participant_code']==code]
    contrasts=[]
    for r in records:
        c=r['channels']['ttrkg']['deltaZ_ohm']
        contrasts.append(c['QRS_onset']-c['T_end'])
        for channel in r['channels'].values():
            vals=channel['per_cycle_centered']
            for endpoint,delta in channel['deltaZ_ohm'].items():
                compare(code+' endpoint aggregation '+r['record_number']+' '+endpoint,
                    np.median([x[endpoint] for x in vals])-np.median([x['R_peak'] for x in vals]),delta)
    alt_v=v0+(np.array([records[1]['channels']['ttrkg']['deltaZ_ohm'][ep] for ep in ['QRS_onset','T_end']])-eta@t)/kv
    # This replacement is interpretable only for identical TT montage (У1).
    variants=[]
    for setting in records[0]['algorithm_sensitivity']:
        mate=next(q for q in records[1]['algorithm_sensitivity'] if q['qrs_threshold_fraction']==setting['qrs_threshold_fraction'] and q['pt_smoothing_ms']==setting['pt_smoothing_ms'])
        yy=np.array([[q['channels']['lateral']['deltaZ_ohm'][ep] for q in [setting,mate]] for ep in ['QRS_onset','T_end']])
        zz=np.array([setting['channels']['ttrkg']['deltaZ_ohm'][ep] for ep in ['QRS_onset','T_end']])
        vv=v0+(zz-np.linalg.solve(j,yy.T).T@t)/kv
        kk=setting['QT_s']/(inp['RR_s']-setting['PRpeak_s'])
        variants.append([(vv[0]-vv[1])/2,(vv[0]-vv[1])/(2*(1-kk))])
    ranges=np.array(variants)
    saved_range=next(x for x in s['algorithm_sensitivity']['ranges'] if x['scenario_id']=='QRS_onset_to_T_end')
    compare(code+' 9 settings ranges',np.c_[ranges.min(axis=0),ranges.max(axis=0)],[saved_range['A0_ml'],saved_range['A1_ml']])
    results.append(dict(participant=code,V_ml=v.tolist(),eta=eta.tolist(),rho_ohm_m=rho.tolist(),DH_ml=dh,SV0_ml=sv0,SVk_ml=svk,
      joint_linear_dV_ml=joint_x[:,2].tolist(),joint_linear_V_ml=joint_v.tolist(),joint_linear_SV0_ml=float((joint_v[0]-joint_v[1])/2),
      joint_linear_SVk_ml=float((joint_v[0]-joint_v[1])/(2*(1-k))),original_KV_ohm_ml=kv,effective_KV_after_lateral_coupling_ohm_ml=effective_kv,
      omitted_lateral_volume_deltaZ_ohm=(dv[:,None]*kb).tolist(),
      SV0_derivatives_ml_per_ohm_contrast_lateral140_lateral60_TT=gain.tolist(),
      SV0_change_for_1_milliohm_contrast_error_ml=(gain*.001).tolist(),
      TT_endpoint_contrasts_ohm=contrasts,TT_contrast_difference_ohm=contrasts[1]-contrasts[0],
      alternate_TT_U1_only_SV0_ml=float((alt_v[0]-alt_v[1])/2) if code=='У1' else None,
      alternate_TT_U1_only_SVk_ml=float((alt_v[0]-alt_v[1])/(2*(1-k))) if code=='У1' else None,
      direct_checks=roots,lateral_nonlinearity=s['lateral_nonlinearity_at_fixed_V0']))

out=dict(scope='Independent arithmetic on saved inputs, not FEM rerun or physiological validation',checks=checks,failures=[c for c in checks if not c['passed']],subjects=results)
(HERE/'independent_checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps(dict(checks=len(checks),failures=len(out['failures']),subjects=[{k:v for k,v in s.items() if k not in ['lateral_nonlinearity','direct_checks']} for s in results]),ensure_ascii=False,indent=2))
