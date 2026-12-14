"""Read-only end-to-end checks for the released data. Run with python -B."""
import json
import numpy as np
from numpy.linalg import norm
from prepare import OLD,NB,OUT,HERE,H2,PIN,rows,digest,getdata,sample,check,key,source
from evaluate import read_h5,mat,variants,opid,fitid
def near(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10)
def test_h5():
    for path in (OUT,HERE):
        if (path/'SHA256SUMS.txt').exists(): check(path)
    if (HERE/'RESULT.json').exists():
        assert json.loads((HERE/'RESULT.json').read_text(encoding='utf-8-sig'))['inputs']=={'H2':PIN}
    win,dat,old=getdata()
    for r in rows(OUT/'sources.csv'):
        assert digest(NB/r['path'])==r['sha256']
    m={r['window_id']:r for r in win}
    tab=rows(HERE/'operators.csv')
    b={(r['window_id'],r['variant']):r for r in rows(OUT/'base.csv')}
    assert len(tab)==len(b)==110 and len({r['operator_id'] for r in tab})==54
    assert len({r['fit_id'] for r in tab})==11 and len(m)==31
    d={}
    for rec in tab:
        w,v=rec['window_id'],rec['variant']
        r=m[w]
        for field in ('method','series','record','condition','first_frame','last_frame','status','n_pair','n_ma_window'):
            assert r[field]==rec[field]
        assert rec['operator_id']==opid(r,v) and rec['fit_id']==fitid(r)
        s=m[rec['fit_window']]
        assert s['source_key']==source(r) and key(s)==key(r)
        assert int(rec['fit_uses_record'])==(s['record']==r['record'])
        a=read_h5(w,v)
        d[w,v]=a
        j=np.arange(208)
        np.testing.assert_array_equal(a['drive0'],j//13)
        np.testing.assert_array_equal(a['sense0'],(j//13+j%13+2)%16)
        np.testing.assert_array_equal(a['partner0'][a['partner0']],j)
        np.testing.assert_array_equal(a['sense0'][a['partner0']],a['drive0'])
        assert len(set(a['pair0']))==104 and np.all(a['partner0']!=j)
        assert a['z_contact']==.01 and int(rec['current_uA'])==7234
        near(a['J_rho']*a['rho'],a['J_log_rho'])
        near(a['J_log_sigma'],-a['J_log_rho'])
        near(a['J_log_sigma'],a['S']/a['rho'])
        near(a['W']*abs(a['V_pred']),1)
        assert np.all(a['rho']>=a['bounds'][:,0]-1e-8) and np.all(a['rho']<=a['bounds'][:,1]+1e-8)
        near(a['y_fit'],sample(s,dat).mean(1))
        near(a['rho'],read_h5(w)['rho'])
        assert np.array_equal(a['pulse_allowed'],[1,1,0,1,1])
        layout,i=variants(r)[v]
        plan=mat(OLD/f'plan{layout}.mat')
        previous=mat(OLD/f'{layout}_{i:02}.mat')
        assert previous['valid'] and np.all(previous['ncomp']==1) and np.all(previous['area']>0)
        near(previous['par'],plan['par'][i-1])
        near(a['centres_m'],plan['el'][:,:,i-1])
        near(a['centres_m'][:,2],(-.13449 if layout=='B' else -.186004677944713)+float(rec['dz_mm'])/1000)
        y=sample(r,dat).mean(1)
        near(100*norm(y-a['V_pred'])/norm(y),float(b[w,v]['base_pct']))
    for s in 'AB':
        a=mat(OUT/f'{s}_verify.mat')
        assert max(a['errV'],a['errS'])<1e-8
        near(norm(a['fd']-a['pred'])/norm(a['fd']),a['errFD'])
        assert a['errFD']<1e-5
    t=rows(OUT/'transfer.csv')
    assert len(t)==116 and len(rows(OUT/'blocks.csv'))==116
    for r in t:
        p,q=r['from_window'],r['to_window']
        i,j=r['from_variant'],r['to_variant']
        a,z=d[p,i],d[q,j]
        near(a['rho'],z['rho'])
        assert z['meta']['fit_uses_record']=='0'
        assert (r['direct']=='1')==(a['meta']['fit_uses_record']=='1')
        dy=sample(m[q],dat).mean(1)-sample(m[p],dat).mean(1)
        near(float(r['error_pct']),100*norm(dy-z['V_pred']+a['V_pred'])/norm(dy))
        near(float(r['J_log_pct']),100*norm((a['S']-z['S'])*a['sigma'])/norm(a['S']*a['sigma']))
    groups={(r['series'],r['from_variant'],r['to_variant'],r['direct']):r for r in rows(HERE/'ranges.csv')}
    for s,is_direct,n,win_n,robust in [('EIT_SEP1_M','1',16,11,4),('EIT_SEP1_M','0',8,8,8),('EIT_JUL_L','1',4,0,0)]:
        a=groups[s,'primary','primary',is_direct]
        assert tuple(int(a[k]) for k in ('n','better_zero','better_all_blocks'))==(n,win_n,robust)
    assert len(rows(OUT/'history.csv'))==218 and len(rows(OUT/'respiratory.csv'))==88
    assert len(rows(OUT/'previous.csv'))==8
    try:
        read_h5('EIT_JUL_L_03')
    except KeyError:
        pass
    else:
        raise AssertionError('missing window must fail')
    print('H5 OK. H2 pinned, 31 windows, 110 keys, 54 operators, 11 fits, 116 transfers, 218 historical checks, 88 contrasts.')
if __name__=='__main__': test_h5()
