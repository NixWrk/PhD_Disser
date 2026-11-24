"""Синтетическая проверка арифметики; новые данные добровольцев не имитируются."""
import copy, json, math
import numpy as np
from ecg_pipeline import HERE, OUT, PARENT, PARENT_SHA, calculate_endpoints, crossings, parent, sha, write

checks=[]
def check(name,ok):
    checks.append(dict(name=name,passed=bool(ok)))
    if not ok:raise AssertionError(name)

base=dict(sensitivity=dict(Jb_free=[[2.,1.],[1.,3.]],Jt_free=[4.,5.],KV_TT_ohm_per_ml=-.002),
    inputs=dict(V0_ml=600.,rho0_ohm_m=[2.,8.,48.,1.35,23.]))
eta=np.array([[-.01,.02],[.03,-.04]]);dv=np.array([20.,-40.]);J=np.array(base['sensitivity']['Jb_free'])
data=dict(endpoint_names=['QRS_onset','T_end'],deltaZb_ohm=(eta@J.T).tolist(),
    deltaZT_ohm=(eta@np.array([4.,5.])-.002*dv).tolist(),RR_s=.9,Ts_s=.36,TPR_s=.14)
out=calculate_endpoints(base,data,'synthetic_only')
check('Endpoint×lateral orientation',np.allclose([e['dlogrho_soft_lung'] for e in out['endpoints']],eta,atol=1e-13))
check('Known synthetic delta volumes',np.allclose([e['deltaV_ml'] for e in out['endpoints']],dv,atol=1e-10))
check('Known A0',abs(out['interval']['A0_ml']-30)<1e-10)
check('Known k and A1',abs(out['interval']['A1_ml']-57)<1e-10)
for e in out['endpoints']:
    check('Sphere units '+e['endpoint'],abs(4*math.pi*e['R_mm']**3/3000-e['V_ml'])<1e-9)
missing=copy.deepcopy(data);missing['TPR_s']=None
result=calculate_endpoints(base,missing,'synthetic_missing_PR')
check('Missing PR preserves A0',result['interval']['A0_ml']==out['interval']['A0_ml'] and result['interval']['A1_ml'] is None)
bad=copy.deepcopy(data);bad['Ts_s']=.85
check('k≥1 is not corrected',calculate_endpoints(base,bad,'synthetic_k_limit')['interval']['A1_ml'] is None)
negative=copy.deepcopy(data);negative['deltaZT_ohm'][1]=float(eta[1]@np.array([4.,5.])-.002*(-650))
result=calculate_endpoints(base,negative,'synthetic_negative')
check('Negative volume stays rejected',result['endpoints'][1]['V_ml']<0 and result['endpoints'][1]['R_mm'] is None and result['interval']['value_status'].startswith('rejected'))
curve=[dict(V_ml=10.,Z_t_ohm=2.),dict(V_ml=20.,Z_t_ohm=0.),dict(V_ml=30.,Z_t_ohm=2.)]
roots=crossings(curve,1.)
check('Multiple roots preserved',[r['V_ml'] for r in roots]==[15.,25.])
check('No extrapolation',crossings(curve,3.)==[])
check('Interpolation residual',all(abs(r['interpolation_residual_ohm'])<1e-14 for r in roots))
parent()
check('Frozen parent remains unchanged',sha(PARENT/'numeric_audit.json')==PARENT_SHA)
template=json.loads((HERE/'ecg_endpoints.template.json').read_text('utf-8'))
check('No fictitious new timing',all(s['Ts_s'] is None and s['RR_s'] is None and s['TPR_s'] is None for s in template['subjects']))
write(OUT/'pipeline_verification.json',dict(scope='synthetic_software_checks_not_new_patient_results',
    checks=checks,check_count=len(checks),failed_count=sum(not c['passed'] for c in checks)))
print('Проверок:',len(checks),'расхождений:',sum(not c['passed'] for c in checks))
