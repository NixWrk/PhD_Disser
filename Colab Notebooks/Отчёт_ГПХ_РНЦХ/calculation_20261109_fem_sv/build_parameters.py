"""Actual physical, temporal and numerical parameters; no guessed measured values."""
import json
import numpy as np
import pandas as pd
from prepare_fem import HERE,ROOT,OUT,read,sha,write,relative
ROWS=[]
def add(study,sub,session,model,category,name,definition,unit,value,interval,source,status,mode,purpose):
    src=source if isinstance(source,list) else [source]
    ROWS.append(dict(study=study,subject=sub,session=session,model=model,category=category,parameter=name,definition=definition,
        unit=unit,value=value,range_or_nodes=interval,source=[relative(s) for s in src],source_sha256=[sha(s) for s in src],
        status=status,mode=mode,purpose=purpose))
def main():
    sig=read(OUT/'signals.json');cfg=read(OUT/'jobs.json')
    for job in cfg['jobs']:
        sub=job['subject'];session='Scorpion_2026-10-22' if sub=='nik' else 'SCV2-G-01_2026-10-05'
        file=OUT/'fem'/(job['id']+'.json')
        if not file.exists():continue
        result=read(file);rho=result['fit']['rho_ohm_m'];id=job['id']
        def a(cat,n,d,u,v,r,src,s,m,p):add(id,sub,session,'individual_CT_FEM_sphere_fixed_center',cat,n,d,u,v,r,src,s,m,p)
        for i,name in enumerate(['soft_background','lung','bone','heart','fat']):
            status='estimated_conditional' if i<2 else ('author_scenario' if i==3 and rho[i]==1.35 else 'literature_not_individual')
            interval=[job['lower_rho_ohm_m'][i],job['upper_rho_ohm_m'][i]] if i<2 else [rho[i]]
            a('physical','rho_'+name,'Resistivity of separate material label at 100 kHz','ohm m',rho[i],interval,file,status,'fitted' if i<2 else 'fixed','K=sum(K_material/rho); absolute Z and pulse Jacobians')
        d=np.array(result['dlogrho_FEM'])
        for i,name in enumerate(['soft_background','lung']):
            dr=rho[i]*np.expm1(d[i]);a('physical','delta_rho_'+name,'rho(phi)-rho0; reference candidate QRS phase 0','ohm m',dict(min=float(dr.min()),max=float(dr.max())),
               '200 phase nodes, spacing .005 RR; FEM Jb least squares',file,'estimated_conditional','fitted','Joint material change in original TT physical equation')
        for name in ['bone','fat','heart']:
            a('physical','delta_rho_'+name,'Fixed property during cycle; zero is a hypothesis, not measured','ohm m',0,[0],OUT/'jobs.json','assumption','fixed','Closure; background and lung remain pulsatile')
        a('physical','frequency','Excitation frequency of exported impedance','Hz',100000,[100000],OUT/'signals.json','measured_export_interpretation','fixed','No transfer from another frequency')
        a('physical','material_merging','Left/right lung share one rho; fat and bone remain distinct; old heart background replaced by soft','none',
          'one lung compartment; no fat=soft equality',None,OUT/'jobs.json','model_definition','fixed','Consistent lateral and TT definitions')
        a('geometry','h','No single thickness enters heterogeneous CT FEM','mm',None,'not applicable',OUT/'jobs.json','not_applicable','fixed','h only in separate two-layer comparison')
        for key,unit in [('radius_mm','mm'),('volume_ml','mL'),('centre_lps_mm','mm LPS')]:
            a('geometry',key,'Equivalent sphere from single static whole-heart mask; ECG phase unknown',unit,job['sphere'][key],
              [0.95,1,1.05] if key=='volume_ml' else None,OUT/'jobs.json','CT_derived','fixed' if key!='volume_ml' else 'checked','Geometric anchor, not target phase volumes')
        a('geometry','sphere_motion','Center fixed; no translations in inversion','mm',[0,0,0],[[0,0,0]],OUT/'jobs.json','assumption','fixed','Separate stored ±5 mm diagnostic is not imposed motion')
        a('numerical','volume_check_factors','Three directly evaluated sphere volumes; center/background frozen','V/V0',[.95,1,1.05],[.95,1,1.05],file,'computed','checked','Central secant and one-sided slopes; no assumed validity outside nodes')
        for key,value in [('quadrature_points',4096),('ground_node_one_based',1),('threads',2),('max_evaluations',12),('max_iterations',10),
                          ('function_tolerance',1e-7),('step_tolerance',1e-6),('optimality_tolerance',1e-5)]:
            a('numerical',key,'Actual solver setting','dimensionless',value,[value],HERE/'run_fem.m','specified','fixed','Reproduction')
        a('numerical','objective','Equal absolute residual weights of same-person selected lateral records','ohm',
          'sum squared Zb_model-Zb_measured, log-rho variables',None,HERE/'run_fem.m','specified','fixed','No TT/CT target in baseline tissue fit; no gain or offset')
        a('numerical','evaluated_rho_nodes','All adaptive FEM nodes visited by this bounded optimizer','ohm m',
          [h['rho_ohm_m'][:2] for h in result['fit']['history']],
          'adaptive log-rho steps, no uniform grid step',file,'computed','checked','Retain local search coverage; not global uniqueness')
        a('numerical','QC','Historical integration QC preserved; global mesh convergence unproven','none',
          dict(global_mesh_convergence=False,validation=False,exitflag=result['fit']['exitflag']),None,file,'computed_unvalidated','checked','Research-only status')
        for rec in sig['subjects'][sub]['records']:
            def rr(n,d,u,v,r,status='measured_derived',mode='fixed',purpose='Phase registration and reproducibility'):
                add(id,sub,rec['record_id'],'signals_'+rec['case_id'],'temporal',n,d,u,v,r,OUT/'signals.json',status,mode,purpose)
            rr('selected_window','Half-open candidate deep-inspiration hold; pending_manual_review','s',rec['window_s'],rec['window_samples_half_open'],'candidate_annotation')
            rr('RR','Median selected candidate-QRS interval','s',rec['signal']['ttrkg']['rr_median_s'],[rec['signal']['ttrkg'].get('rr_min_s'),rec['signal']['ttrkg'].get('rr_max_s')])
            rr('cycles','Accepted cycles for TT ensemble','count',rec['signal']['ttrkg']['n_cycles'],None)
            rr('sample_rate','Working interpretation; raw BIN audit absent','Hz',rec['fs_hz'],[rec['fs_hz']],'working_metadata')
            rr('hardware_delay','Common export rows; physical channel delay unmeasured','s',None,None,'not_measured')
            rr('filters','Existing canonical signal preprocessing reused unchanged','Hz and order',sig['filters'],None,'specified')
            rr('Ts','Scenario duration, not valve timing','RR fraction',.30,[.25,.30,.35],'assumption','checked')
            rr('PR','P-to-R definition per author fragment; P not measured','s',.16,[.12,.16,.20],'assumption','checked')
            rr('phase_boundaries','Origin candidate QRS, not confirmed R','RR', [.10,.40],[[.08,.38],[.10,.35],[.10,.40],[.10,.45],[.12,.42]],'assumption','checked')
            rr('timing_errors','Independent perturbations in RR, Ts, PR','s',0,[-.02,0,.02],'sensitivity_scenario','checked')
            rr('A1','k=Ts/(RR-PR), 1/(1-k), accepted only 0<=k<1','none','author-provided RFBR fragment; original not independently found',None,'unverified_time_hypothesis')
            R=rec['signal']['ttrkg']['rr_median_s'];k=.3*R/(R-.16)
            rr('k_nominal','Computed from scenario Ts=0.3RR and PR=0.16 s','dimensionless',k,None,'computed_from_assumptions')
            rr('atrial_multiplier','1/(1-k), not fitted to CT','dimensionless',1/(1-k),None,'computed_from_assumptions')
    # The comparison and extended checks have their own explicit passports.
    cp=OUT/'two_layer_comparison.json'
    if cp.exists():
        c=read(cp)
        for item in c['results']:
            sub=item['subject'];id=f"{sub}_two_layer_h{item['h_mm']}"
            for name,unit,value,nodes in [('h','mm',item['h_mm'],[20,60,120]),('rho','ohm m',item['rho_ohm_m'],c['ranges']),
                ('geometry','mm and quadrature',c['geometry'],None),('delta_logrho','dimensionless',dict(min=np.min(item['dlogrho']),max=np.max(item['dlogrho'])), '200 RR phase nodes'),
                ('frequency','Hz',100000,[100000]),('Z_TT_and_A0_A1','not applicable',None,None)]:
                add(id,sub,'same_selected_Scorpion_records','two_layer_comparison','physical',name,
                  'Separate comparison; effective upper layer not identical to FEM background',unit,value,nodes,cp,
                  'assumption' if name in ['h','geometry'] else 'computed_conditional','checked','Comparison only; never input to FEM inverse')
    for sub in ['nik','georg']:
        plan=OUT/'extended_volume'/sub/'plan.local.json'
        if not plan.exists():continue
        d=read(plan)
        for name,unit,value,nodes in [('volume_factors','V/V0',d['factors'],d['factors']),('quadrature','points',4096,[1024,4096]),
            ('fixed_geometry','none','same mesh, center and frozen-background rule',None),
            ('property_phases','RR fraction',[0,.1,.4],[0,.1,.4]),('root_rule','none','piecewise linear intersections, all roots retained; no CT',None)]:
            add(sub+'_extended_H1.35',sub,'same_selected_140mm_record','individual_CT_FEM_sphere','numerical',name,
              'Extended direct check; q1024 fractions saved but new electrical solves use q4096',unit,value,nodes,plan,'specified_or_computed','checked','Test volume linearization outside initial ±5%')
    write(HERE/'parameters.json',ROWS)
    flat=[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in ROWS]
    pd.DataFrame(flat).to_csv(HERE/'parameters.csv',index=False,encoding='utf-8-sig')
    print('Actual run parameter rows:',len(ROWS))
if __name__=='__main__':main()
