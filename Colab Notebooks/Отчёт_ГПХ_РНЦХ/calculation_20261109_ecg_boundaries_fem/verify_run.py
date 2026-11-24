"""Независимая сверка реального пересчёта и прямых ответов; исходники read-only."""
import argparse,math
import numpy as np
from ecg_pipeline import ROOT,HERE,PARENT,PARENT_SHA,read,write,sha,runpath

def main():
    p=argparse.ArgumentParser();p.add_argument('run_id');args=p.parse_args();run=runpath(args.run_id)
    a=read(run/('results.json' if (run/'results.json').exists() else 'electrical.json'));checks=[]
    def check(name,condition):checks.append(dict(name=name,passed=bool(condition)))
    def close(name,x,y,tol=1e-8):check(name,np.allclose(x,y,atol=tol,rtol=1e-10))
    check('Frozen parent unchanged',sha(PARENT/'numeric_audit.json')==PARENT_SHA)
    author=read(run/'author_source.json');check('Author snapshot intact',sha(author['path'])==author['sha256'])
    for s in a['subjects']:
        J=np.array(s['sensitivity']['Jb_free']);T=np.array(s['sensitivity']['Jt_free']);kv=s['sensitivity']['KV_TT_ohm_per_ml'];rho0=np.array(s['inputs']['rho0_ohm_m'])
        det=J[0,0]*J[1,1]-J[0,1]*J[1,0];code=s['participant_code']
        check(code+' rank two',abs(det)>0)
        for c in s['scenarios']:
            volumes=[]
            for e in c['endpoints']:
                b=e['deltaZb_ohm'];u=np.array([(b[0]*J[1,1]-b[1]*J[0,1])/det,(J[0,0]*b[1]-J[1,0]*b[0])/det])
                label=code+' '+c['scenario_id']+' '+e['endpoint']
                close(label+' eta',u,e['dlogrho_soft_lung'])
                close(label+' rho',rho0[:2]*np.exp(u),e['rho_all_ohm_m'][:2])
                v=s['inputs']['V0_ml']+(e['deltaZT_ohm']-T@u)/kv;volumes.append(v);close(label+' volume',v,e['V_ml'])
                if v>0:close(label+' radius units',4*math.pi*e['R_mm']**3/3000,v)
                else:check(label+' nonpositive rejected',e['R_mm'] is None)
            i=c['interval'];close(code+' DH',volumes[0]-volumes[1],i['DH_ml']);close(code+' A0',(volumes[0]-volumes[1])/2,i['A0_ml'])
            if i['TPR_s'] is not None:
                k=i['Ts_s']/(i['RR_s']-i['TPR_s']);close(code+' k',k,i['k'])
                if k<1:close(code+' A1',i['A0_ml']/(1-k),i['A1_ml'])
            check(code+' no mechanical claim',not i['mechanical_ejection_interval_measured'] and not i['SV_accepted'])
            if 'extended' in c:
                ex=c['extended'];check(code+' no extrapolation',not ex['extrapolation_performed'])
                for ep in ex['endpoints']:
                    if 'target_ohm' in ep:
                        inp=next(e for e in c['endpoints'] if e['endpoint']==ep['endpoint'])
                        close(code+' direct target',s['absolute']['F0_FEM_ohm']+inp['deltaZT_ohm'],ep['target_ohm'])
                    for n in ep['curve']:
                        check(code+' CEM residual',n['system_checks']['system_relative_residual']<1e-7)
                        check(code+' source response intact',sha(n['evidence']['path'])==n['evidence']['sha256'])
                    for r in ep['crossings']:
                        if 'right_weight' in r:check(code+' root inside bracket',0<r['right_weight']<1 and r['left_V_ml']<r['V_ml']<r['right_V_ml'])
                if any(not e['crossings'] for e in ex['endpoints']):check(code+' missing root not invented',ex['unique_result'] is None)
    failed=[c for c in checks if not c['passed']]
    write(run/'verification.json',dict(check_count=len(checks),failed_count=len(failed),checks=checks,
        scope='arithmetic_and_numerical_checks_not_clinical_validation'))
    print(len(checks),'проверок;',len(failed),'расхождений')
    if failed:raise SystemExit(1)

if __name__=='__main__':main()
