"""Retrospective checks. Never selects an operator or changes an H2 window."""
import json
import numpy as np
from numpy.linalg import norm
from prepare import OLD,OUT,RAW,HERE,H2,NB,source,sample,getdata,write,rows,digest
from evaluate import SEP,JUL,REGIONS,mat,read_h5,difference,rel,variants

def record_sources(paths):
    paths.update([OLD/f'{layout}_{j:02}.mat' for layout in ('A','A2','B') for j in ([1,4] if layout=='B' else [1,2,3])])
    paths.update([OLD/'signals.mat',*(OLD/f'plan{p}.mat' for p in ['A','A2','B']),
                  SEP/'e04fat/fat.mat',SEP/'arc/model06.mat',SEP/'arc/model08.mat',
                  SEP/'arc/bench08.mat',SEP/'arc/bench06.mat',JUL/'measurement_audit_v1/operators.mat',
                  JUL/'patient_inspiration_candidate_04/conditional_fit.mat',JUL/'patient_v2/conditional_fit.mat'])
    for n in ('patient_v1','patient_v2','patient_v3','patient_inspiration_candidate_04','patient_belt_minus20_v1'):
        paths.update([JUL/n/'eit_model.mat',JUL/n/'patient_check.local.json'])
    for f in ('replay_sensitivity.m','replay_assemble.m','e04/e04_fat.m','e04/e04_fit.m'):
        paths.add(NB/'exploratory/eit_september_20261214'/f)
    paths.update([SEP/'arc/CompartmentReconstruction/cr_compartments_from_mat_idx.m',
                  SEP/'arc/PrepareSTLModel/pstl_attach_electrodes.m',RAW/'SHA256SUMS.txt',H2/'SHA256SUMS.txt'])
    write(OUT/'sources.csv',[dict(path=str(p.relative_to(NB)),sha256=digest(p)) for p in sorted(paths)
                             if not p.is_relative_to(OUT)])
def history(win,dat,old):
    idx={(r['source_key'],r['condition']):r for r in win}
    paths=set()
    meta=mat(OUT/'archive_electrodes.mat')
    assert all(meta['sameMesh']) and np.all(meta['z']==.01) and np.all(meta['current']==0) and np.all(meta['measure'])
    assert not np.any(meta['mismatch'][2:]) and np.all(meta['mismatch'][:2].sum(1)>0)
    out=[]
    def add(k,c,name,path,frame,uses,geometry,sig,S,V,ok,names,reason,variant='primary'):
        paths.add(path)
        r=idx[k,c]
        u=read_h5(r['window_id'],variant)
        y=sample(r,dat).mean(1)
        assert S.shape==(208,len(sig)) and np.all(sig>0)
        assert rel(S[u['partner0']],S)<1e-5
        a=dict(S=S,J_rho=-S*sig**2,J_log_rho=-S*sig,W=1/abs(V))
        comparable=tuple(names)==REGIONS
        ch=difference(a,u) if comparable else {k:'' for k in difference(u,u)}
        out.append(dict(window_id=r['window_id'],model=name,reference=u['meta']['operator_id'],
                        fit_records=uses,fit_in_test=int(k in uses),frame=frame,geometry=geometry,
                        converged=ok,reason=reason,base_pct=rel(V,y),reference_pct=rel(u['V_pred'],y),
                        order='|'.join(names),rho='|'.join('%.10g'%s for s in 1/sig),
                        file_hash=digest(path),**ch))
    for n in range(8):
        t=f'step{n}' if n else 'frc'
        k='A08' if n else 'A06'
        c=f's{n}' if n else 'FRC'
        geo=k+('_854' if n else '_204')
        files=[('E03',SEP/f'arc/state_{t}.mat')]
        files+= [('E04_'+p,SEP/f'e04/{p}/{t}.mat') for p in ('split_exact','fat_exact','fat_box','fat_cold',
                                                             'united_exact','united_box','united_cold','united_old')]
        files+= [(f'E05_{p}_{j}',SEP/f'e05/{p}/s{n}_f{j:02d}.mat') for p in ('free','box') for j in (5,10,15,20,25,30,40)]
        for label,path in files:
            z=mat(path)
            a=z['f']
            y=z['y'] if label=='E03' else a['y']
            frame=int(np.argmin(norm(dat[k]-y[:,None],axis=0)))+1
            assert np.array_equal(dat[k][:,frame-1],y)
            assert frame==a.get('frame',frame)
            names=a['names']
            if list(names)==['background','blood','bones','lungs','fat']:
                names=REGIONS
                why='local_fit_and_contacts'
            elif len(names)==4: why='no_fat_column'
            else: why='split_lungs_no_fat'
            add(k,c,label,path,frame,k,geo,a['sigma'],a['S'],a['V_pred'],a['converged'],names,why)
    for k,c,which in [('A01','FRC',1),('A02','s7',2)]:
        for code,var in [('A2','primary'),('A','even')]:
            path=OLD/f'fit{code}{which}.mat'
            a=mat(path)['f']
            prev=next(r for r in old if r['source_key']==k)
            assert np.allclose(sample(prev,dat).mean(1),a['y'],atol=1e-15,rtol=0)
            for record in (['A01','A04','A06'] if which==1 else ['A02','A05','A08']):
                z='same_height' if var=='primary' else 'even_same'
                add(record,c,'old_'+code,path,prev['first_frame']+'-'+prev['last_frame'],k,code+'_0',
                    a['sigma'],a['S'],a['V_pred'],a['converged'],REGIONS,'old_source_window_or_fit',z)
    order=[0,3,2,1,4]
    for name,p,k,lo,hi in [('v1',JUL/'patient_v1/reference_prediction.mat','B02',722,880),
                            ('v2',OUT/'arch_v2.mat','B02',721,881),
                            ('v3',JUL/'patient_v3/reference_prediction.mat','B02',721,881),
                            ('04_fit',OUT/'arch04.mat','B04',601,741)]:
        a=mat(p)
        assert np.allclose(dat[k][:,lo-1:hi].mean(1),a['Vref'],atol=1e-15,rtol=0)
        for record in ['B02','B04']:
            add(record,'upper',name,p,f'{lo}-{hi}',k if k=='B02' else 'B02+B04','B_0',a['sigma'][order],
                a['S'][:,order],a['Vpred'],a.get('converged','see_archive'),REGIONS,'old_source_window_or_fit')
    for folder,layout,variant in [('stl_effective_fit_q64_v1','patient_v3','primary'),
                                  ('stl_effective_fit_belt_minus20_v1','patient_belt_minus20_v1','minus20')]:
        p=JUL/folder/'STL.mat'
        a=mat(p)
        paths.add(p.parent/'effective_fit.local.json')
        info=json.loads((p.parent/'effective_fit.local.json').read_text(encoding='utf-8-sig'))
        assert info['current_A']==.007234 and info['frequency_Hz']==79505
        assert info['names']==['soft_background','lung','bone','heart','fat']
        assert a['identity']['eit_model_sha256']==digest(JUL/layout/'eit_model.mat')
        for r in win:
            if r['series']=='EIT_JUL_L':
                add(r['source_key'],r['condition'],'STL_'+variant,p,'721-881','B02',layout,a['sigma'][order],
                    a['S_eit'][:,order],a['V_eit'],a['row']['converged'],REGIONS,'old_upper_STL_and_refit',variant)
    write(OUT/'history.csv',out)
    record_sources(paths)
    print('Archived vs primary',len(out),'rows')
def respiratory(win,dat):
    m={r['window_id']:r for r in win}
    out=[]
    for row in rows(OUT/'state.csv'):
        p,q=row['from_window'],row['to_window']
        var=row['variant']
        a=read_h5(p,var)
        b=read_h5(q,var)
        lower=read_h5(a['meta']['fit_window'],var)
        upper=read_h5(b['meta']['fit_window'],var)
        dy=sample(m[q],dat).mean(1)-sample(m[p],dat).mean(1)
        dv=b['V_pred']-a['V_pred']
        dx=np.log(b['rho']/a['rho'])
        assert np.array_equal(upper['rho'],b['rho']) and np.array_equal(lower['rho'],a['rho'])
        data=dict(from_window=p,to_window=q,variant=var,fit_on_records=row['fit_on_records'],
                  exact_pct=rel(dv,dy),delta_log_norm=norm(dx))
        for label,op in [('low',a),('high',b),('low_frozen',lower),('high_frozen',upper)]:
            v=op['J_log_rho']@dx
            data[label+'_error_pct']=rel(v,dy)
            data[label+'_vs_fem_pct']=rel(v,dv)
        out.append(data)
    write(OUT/'respiratory.csv',out)
if __name__=='__main__':
    win,dat,old=getdata()
    history(win,dat,old)
    respiratory(win,dat)
