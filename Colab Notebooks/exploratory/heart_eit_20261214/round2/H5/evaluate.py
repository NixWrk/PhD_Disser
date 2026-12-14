"""Fixed primary operators, equal-input alternatives and same-state transfer tests."""
import numpy as np
from numpy.linalg import norm
from prepare import (HERE,NB,OLD,OUT,H2,RAW,getdata,write,source,key,sample,digest,loadmat)
from read_h5 import read_h5, REGIONS

SEP=NB/'.notebook-runs/eit_september_20261214'
JUL=NB/'Отчёт_ГПХ_РНЦХ/pulmovista_check_20261028/local'
def mat(p):
    return loadmat(p,simplify_cells=True)
def rel(x,y):
    return 100*norm(x-y)/norm(y)
def channels():
    d=mat(OLD/'signals.mat')
    I,M,P=d['I'],d['M'],d['partner']
    assert np.array_equal(P[P],np.arange(208)) and np.all(P!=np.arange(208))
    assert np.allclose(I[P],-.007234*M,rtol=0,atol=1e-16)
    rec=[]
    for i in range(208):
        a,b=divmod(i,13)
        m=(a+b+2)%16
        drive=np.zeros(16)
        meas=np.zeros(16)
        drive[a],drive[(a+1)%16]=-.007234,.007234
        meas[m],meas[(m+1)%16]=1,-1
        assert np.allclose(I[i],drive,atol=1e-16,rtol=0) and np.array_equal(M[i],meas)
        rec.append(dict(channel0=i,drive0=a,sense0=m,Iplus1=(a+1)%16+1,Iminus1=a+1,
                        Vplus1=m+1,Vminus1=(m+1)%16+1,partner0=P[i],pair0=min(i,P[i])))
    for path in (SEP/'arc/bench06.mat',SEP/'arc/bench08.mat'):
        op=mat(path)['op']
        a=op['M'].toarray().reshape((208,16,16))
        assert np.array_equal(a[np.arange(208),np.arange(208)//13],M)
        assert np.array_equal(op['I'][:,np.arange(208)//13].T,I)
    for variant in ('reader','nominal','lower'):
        op=mat(JUL/'measurement_audit_v1/operators.mat')
        assert np.array_equal(op[variant+'_M'],M)
        assert np.array_equal(np.sign(op[variant+'_I']),np.sign(I))
    write(HERE/'channels.csv',rec)
    return P
def variants(r):
    if r['series']=='EIT_JUL_L':
        return dict(primary=('B',1),minus20=('B',4))
    z={0:1,-10:2,10:3}[int(r['placement_mm'])]
    return dict(primary=('A2',z),same_height=('A2',1),even=('A',z),even_same=('A',1))

def opid(r,variant):
    layout,i=variants(r)[variant]
    return f'{layout}_{i:02d}_{key(r)}'
def fitid(r):
    layout='A2' if r['series']=='EIT_SEP1_M' else 'B'
    return f'{layout}_01_{key(r)}'
def cols(x,y):
    return 100*np.linalg.norm(x-y,axis=0)/np.linalg.norm(y,axis=0)
def difference(a,b):
    J=a['J_log_rho']
    R=b['J_log_rho']
    cos=np.sum(J*R,axis=0)/(np.linalg.norm(J,axis=0)*np.linalg.norm(R,axis=0))
    return dict(S_pct=rel(a['S'],b['S']),J_rho_pct=rel(a['J_rho'],b['J_rho']),
                J_log_pct=rel(J,R),WJ_log_pct=rel(a['W'][:,None]*J,b['W'][:,None]*R),
                **dict(zip(('J_'+k+'_pct' for k in REGIONS),cols(J,R))),
                **dict(zip(('angle_'+k+'_deg' for k in REGIONS),np.degrees(np.arccos(np.clip(cos,-1,1))))))
def index(win,dat):
    src={key(r):r for r in win if r['source_key']==source(r)}
    o=[]
    for r in win:
        for var,(layout,j) in variants(r).items():
            id=opid(r,var)
            s=src[key(r)]
            fit=fitid(r)
            target=r['source_key']==source(r)
            plan=mat(OLD/f'plan{layout}.mat')
            o.append({**{k:r[k] for k in ('window_id','method','series','record','condition','first_frame','last_frame',
                       'start_s','end_s','status','fs_Hz','freq_kHz','n_pair','n_ma_window')},
                      'variant':var,'operator_id':id,'fit_id':fit,'fit_window':s['window_id'],
                      'fit_uses_record':int(target),'geometry_uses_record':int(layout=='A2' and r['record']=='01'),
                      'bounds_use_full_data':1,'anatomy':'SEP06_fat' if layout!='B' else 'JUL_v3',
                      'layout':layout,'dz_mm':int(plan['par'][j-1,0]),'fit_method':'E04_exact_box',
                      'current_uA':7234,'contact_ohm_m2':0.01,'width_mm':30,'height_mm':40,
                      'base_fixed':'bone|fat','allow_pulse':'soft_background|heart|lung|fat',
                      'weight':'1/abs(V_pred)','units':'SI','available':1,
                      'sha256':digest(OUT/(id+'.mat')),'fit_sha256':digest(OUT/(fit+'.mat')),
                      'channels_sha256':digest(HERE/'channels.csv')})
    write(HERE/'operators.csv',o)
    D={}
    base=[]
    compare=[]
    for r in win:
        w=r['window_id']
        y=sample(r,dat).mean(1)
        for var in variants(r):
            a=read_h5(w,var)
            D[w,var]=a
            z=a['meta']
            assert np.array_equal(a['y_fit'],sample(src[key(r)],dat).mean(1))
            idx=a['partner0']
            assert rel(a['S'][idx],a['S'])<1e-6 and rel(a['V_pred'][idx],a['V_pred'])<1e-6
            assert np.array_equal(a['rho'],D[w,'primary']['rho'])
            v=a['V_pred']
            base.append(dict(window_id=w,variant=var,operator_id=z['operator_id'],base_pct=rel(v,y),
                             err_mV=1000*norm(y-v),weighted_rms_pct=100*norm((v-y)*a['W'])/np.sqrt(208),
                             reciprocity_floor_pct=rel(y[idx],y)/2,
                             active='|'.join(np.array(REGIONS)[a['bound_base']&~a['fixed_base']]),
                             **dict(zip(REGIONS,a['rho']))))
            compare.append(dict(window_id=w,variant=var,reference='primary',**difference(a,D[w,'primary'])))
    write(OUT/'base.csv',base)
    write(OUT/'variants.csv',compare)
    return D,base
def contrast(a,b,x,y):
    dy=y.mean(1)-x.mean(1)
    dv=b['V_pred']-a['V_pred']
    assert norm(dy)>0
    halves=[rel(dv,t.mean(1)-s.mean(1)) for s in np.array_split(x,2,axis=1) for t in np.array_split(y,2,axis=1)]
    idx=a['partner0']
    omit=[rel(np.delete(dv,[i,k]),np.delete(dy,[i,k])) for i,k in enumerate(idx) if i<k]
    return dict(dy_mV=1000*norm(dy),dv_mV=1000*norm(dv),error_pct=rel(dv,dy),
                halves_min=min(halves),halves_max=max(halves),omit_min=min(omit),omit_max=max(omit),
                floor_pct=rel(dy[idx],dy)/2,**difference(b,a))
def transfer(win,dat,D):
    data=[]
    for r in win:
        for t in win:
            if key(t)!=key(r) or t==r: continue
            if t['source_key']==source(t): continue
            if r['source_key']!=source(r) and r['record']>t['record']: continue
            direct=r['source_key']==source(r)
            pairs=[(u,u) for u in variants(r)]
            if r['series']=='EIT_JUL_L': pairs.extend([('primary','minus20'),('minus20','primary')])
            for i,j in pairs:
                a,b=D[r['window_id'],i],D[t['window_id'],j]
                data.append(dict(series=r['series'],condition=r['condition'],from_record=r['record'],to_record=t['record'],
                     from_window=r['window_id'],to_window=t['window_id'],from_variant=i,to_variant=j,
                     direct=int(direct),**contrast(a,b,sample(r,dat),sample(t,dat))))
    write(OUT/'transfer.csv',data)
    # Across states, both fits come from the source recording(s). No parameter is fitted on test.
    cross=[]
    for r in win:
        if r['condition'] not in ('s7','upper'): continue
        for t in win:
            if (t['series'],t['placement_mm'])!=(r['series'],r['placement_mm']): continue
            if r['condition']=='upper' and (t['record']!=r['record'] or t['condition']!='lower'): continue
            if t['condition'] not in ('s1','s2','s3','s4','s5','s6','FRC','lower'): continue
            for v in variants(r):
                cross.append(dict(from_window=t['window_id'],to_window=r['window_id'],variant=v,
                       fit_on_records=int(source(r)==r['source_key']),
                       **contrast(D[t['window_id'],v],D[r['window_id'],v],sample(t,dat),sample(r,dat))))
    write(OUT/'state.csv',cross)
    return data
if __name__=='__main__':
    win,dat,old=getdata()
    channels()
    D,base=index(win,dat)
    tests=transfer(win,dat,D)
    print(len(D),'window/variant rows',len({q['meta']['operator_id'] for q in D.values()}),'matrices',len(tests),'comparisons')
