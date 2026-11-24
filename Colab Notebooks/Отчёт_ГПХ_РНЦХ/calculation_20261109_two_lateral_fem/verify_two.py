"""Независимые арифметические, структурные и файловые проверки готового пакета."""
import copy,csv,itertools,json,math,sys
import numpy as np
from prepare_two_lateral import HERE,ROOT,OUT,read,write,sha

def main():
    final='--final' in sys.argv;p=HERE/('numeric_audit.json' if final else 'numeric_audit_draft.json');a=read(p);checks=[]
    def test(name,condition,detail=None):checks.append(dict(name=name,passed=bool(condition),detail=detail))
    def close(name,x,y,atol=1e-8,rtol=1e-9):
        xx=np.asarray(x,float);yy=np.asarray(y,float)
        test(name,np.allclose(xx,yy,atol=atol,rtol=rtol),dict(max_error=float(np.max(abs(xx-yy))) if xx.size else 0.,atol=atol,rtol=rtol))
    try:
        import jsonschema
        schema=read(HERE/'numeric_audit.schema.json');candidate=copy.deepcopy(a);candidate['status']='final'
        jsonschema.validate(candidate,schema);test('JSON schema',True)
    except ModuleNotFoundError:
        schema=read(HERE/'numeric_audit.schema.json')
        test('Required root fields',set(schema['required']).issubset(a))
        for s in a['subjects']:test(s['participant_code']+' required fields',set(schema['properties']['subjects']['items']['required']).issubset(s))
    test('Two participants',{s['participant_code'] for s in a['subjects']}=={'У1','У2'})
    for stage in ['prior_baseline','two_record_baseline']:
        rows=a['all_pairs'][stage];test(stage+' all 13 pairs',len(rows)==13)
        for code,n in [('У1',3),('У2',10)]:
            q=[r for r in rows if r['participant']==code];test(stage+' '+code+' count',len(q)==n)
            selected=next(r for r in q if r['selected']);test(stage+' '+code+' selected rank',selected['rank']==2)
            test(stage+' '+code+' minimum normalised condition',selected['condition_normalized']<=min(r['condition_normalized'] for r in q)+1e-9)
    for s in a['subjects']:
        code=s['participant_code'];d=read(ROOT/s['evidence']['result']);records=s['multi_size_inputs'];J=np.array(s['sensitivity']['Jb_free']);T=np.array(s['sensitivity']['Jt_free'])
        test(code+' independent two-record objective',len(d['job']['record_ids'])==len(d['job']['observed_lateral_ohm'])==2 and d['fit_used_lateral_record_count']==2)
        test(code+' technical bounds',d['job']['lower_rho_ohm_m']==[.1,.1] and d['job']['upper_rho_ohm_m']==[100,100])
        test(code+' driver hash',d['identity']['driver_sha256']==sha(HERE/'run_two_lateral.m'))
        test(code+' kernel hash',d['identity']['kernel_sha256']==sha(ROOT/'MATLAB_TRKG4_real_subjects/src/trkg4_lateral_cem_response.m'))
        for idx,r in enumerate(records):
            close(code+' measured base '+str(idx),r['Zb_median_ohm'],d['job']['observed_lateral_ohm'][idx])
            close(code+' J row '+str(idx),J[idx],d['fit']['baseline'][idx]['J_b_logrho'][:2])
            test(code+' raw hash '+str(idx),sha(ROOT/r['evidence']['raw_source'])==r['evidence']['raw_sha256'])
        measured=np.array(s['absolute']['Zb_measured_ohm']);pred=np.array(s['absolute']['Zb_FEM_ohm']);v0=s['inputs']['V0_ml'];rho0=np.array(s['inputs']['rho0_ohm_m'])
        close(code+' RMSE',np.sqrt(np.mean((pred-measured)**2)),s['absolute']['RMSE_b_ohm'])
        close(code+' base conductivity',1/rho0,s['inputs']['sigma0_S_m'])
        close(code+' V0 radius',4*math.pi*s['inputs']['R0_mm']**3/3000,v0)
        relative=J/measured[:,None];norms=np.linalg.norm(relative,axis=0);N=s['sensitivity']['normalization']
        close(code+' row scale',1/measured,N['row_scales_inverse_ohm']);close(code+' column norms',norms,N['column_norms'])
        close(code+' normalized matrix',relative/norms,N['normalized_matrix']);close(code+' raw condition',np.linalg.cond(J),s['sensitivity']['condition_Jb'])
        close(code+' normalized condition',np.linalg.cond(relative/norms),N['metrics']['condition_normalized'])
        kt=(d['volume_variants'][1]['rows'][0]['Z_t_ohm']-d['volume_variants'][0]['rows'][0]['Z_t_ohm'])/(.1*v0)
        close(code+' volume sensitivity',kt,s['sensitivity']['KV_TT_ohm_per_ml'],1e-12)
        for ph in s['phases']:
            label=code+' phase '+str(ph['phase_rr']);b=np.array(ph['deltaZ_both_lateral_ohm']);det=J[0,0]*J[1,1]-J[0,1]*J[1,0]
            # Explicit determinant formula independent of numpy.linalg.solve/pinv.
            u=np.array([(b[0]*J[1,1]-J[0,1]*b[1])/det,(J[0,0]*b[1]-b[0]*J[1,0])/det])
            close(label+' dlog rho',u,ph['dlogrho_soft_lung'],1e-11)
            rho=rho0.copy();rho[:2]*=np.exp(u)
            close(label+' rho',rho,ph['rho_all_ohm_m']);close(label+' sigma',1/rho,ph['sigma_all_S_m'])
            close(label+' delta rho',rho[:2]-rho0[:2],ph['delta_rho_soft_lung_ohm_m'])
            dv=(ph['deltaZ_TT_ohm']-sum(T*u))/kt
            close(label+' volume',v0+dv,ph['V_ml']);close(label+' delta V',dv,ph['deltaV_ml'])
            if ph['V_ml']>0:close(label+' radius',4*math.pi*ph['R_mm']**3/3000,ph['V_ml'])
            else:test(label+' nonpositive radius absent',ph['R_mm'] is None)
        iv=s['interval'];close(code+' DH',s['phases'][0]['V_ml']-s['phases'][1]['V_ml'],iv['DH_ml'])
        close(code+' A0',iv['DH_ml']/2,iv['A0_ml']);k=iv['Ts_s']/(iv['RR_s']-iv['PR_s'])
        close(code+' k',k,iv['k']);close(code+' A1',iv['A0_ml']/(1-k),iv['A1_ml'])
        test(code+' time status',iv['Ts_PR_scenarios_not_measured'] and not iv['SV_accepted'])
        for node in s['extended']['nodes']:
            qc=node['system_checks'];test(code+' node CEM residual '+str(node['volume_factor'])+'/'+str(node['phase_rr']),qc['system_relative_residual']<1e-7)
            test(code+' node reciprocity '+str(node['volume_factor'])+'/'+str(node['phase_rr']),qc['reciprocity_ohm']<1e-7)
        for ep in s['extended']['endpoints']:
            for root in ep['crossings']:
                if 'right_weight' in root:
                    w=root['right_weight'];left=root['left'];right=root['right'];test(code+' no extrapolation',0<w<1)
                    close(code+' interpolated volume',(1-w)*left['V_ml']+w*right['V_ml'],root['V_ml'])
                    close(code+' interpolated target',(1-w)*left['F_TT_ohm']+w*right['F_TT_ohm'],ep['target_F0_plus_deltaZ_ohm'],1e-10)
                    test(code+' exact FEM root not claimed',root['exact_FEM_residual_at_root_ohm'] is None)
            if not ep['crossings']:test(code+' no root is not extrapolated',not ep['extrapolation_performed'])
        if any(not p['crossings'] for p in s['extended']['endpoints']):
            test(code+' no invented direct A0',s['extended']['A0_ml'] is None and s['extended']['A1_ml'] is None)
        for block in d['job']['material_blocks']:
            test(code+' material identity '+block['parts_file'],sha(block['parts_file'])==block['sha256'])
        test(code+' CEM identity',sha(d['job']['cem_file'])==d['job']['cem_sha256'])
    with (HERE/'phase_trajectories.csv').open(encoding='utf-8-sig') as f:trajectories=list(csv.DictReader(f))
    for r in a['ct_partial_intervals']:
        name=r['participant_code']+' CT interval '+str(r['start_phase_rr'])+'–'+str(r['end_phase_rr'])
        t=[x for x in trajectories if x['participant']==r['participant_code']];x=np.array([float(q['phase_rr']) for q in t]);v=np.array([float(q['V_ml']) for q in t])
        start,end=r['start_phase_rr'],r['end_phase_rr'];vs,ve=np.interp([start,end],x,v)
        close(name+' A0',(vs-ve)/2,r['A0_ml']);close(name+' start/end',[vs,ve],[r['V_start_ml'],r['V_end_ml']])
        minv=min(vs,ve,min(v[(x>=start)&(x<=end)]));close(name+' interior minimum',minv,r['V_min_interval_ml'])
        test(name+' no A1 for partial interval',r['A1_ml'] is None)
        test(name+' rejection when interior nonpositive',(minv>0) or r['value_status']=='rejected_raw_algebra_nonpositive_volume')
        test(name+' CT not synchronous',r['comparison_status']=='same_RR_fraction_different_sessions_not_synchronous_validation')
    for source in a['evidence']['sources']:
        test('source unchanged '+source['path'],sha(ROOT/source['path'])==source['sha256'])
    test('original frozen audit unchanged',sha(HERE.parent/'methodology_sv_20261109/work/numeric_audit_frozen.json')=='9bf329926c1ff7d365c43ef95860433e6987c6624dc49938c8f2b9002fa0c116')
    test('schema contract unchanged',sha(HERE/'numeric_audit.schema.json')=='fc09e6ec749edf97d331cf193702972668f5f8dee8b352af97aced1a810c883c')
    failed=[c for c in checks if not c['passed']]
    write(HERE/'verification.json',dict(audit_file=p.name,audit_sha256=sha(p),check_count=len(checks),failed_count=len(failed),failures=failed,checks=checks,
        scope='Арифметика, происхождение и численный контроль; не клиническая валидация и не доказательство точности УО'))
    print('Проверок:',len(checks),'неуспешных:',len(failed));print(json.dumps(failed,ensure_ascii=False))
    if failed:raise SystemExit(1)
if __name__=='__main__':main()
