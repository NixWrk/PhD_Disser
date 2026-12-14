"""Additional checks for the five primary windows. Use saved coefficients."""
import analysis_h4 as calc
import read_h4 as read
from collections import defaultdict
import numpy as np
import sys
def run(check=False):
    h7,ws,volts,cuts,blocks,ops=calc.get_inputs()
    old={(r['window_id'],r['split_id']):r for r in calc.load(calc.R/'H7/pairs.csv')
         if r['scope']=='H2' and r['detector']=='BP3' and r['status']=='primary' and r['split_id']!='ALL'}
    main={k:r for w in ('pred','unit') for sig in ('band','raw') for k,r in read.main_cases(signal=sig,weight=w).items()}
    buckets=defaultdict(list)
    for r in read.pairs(main):
        buckets[r['case_id'],r['split_id']].append(r)
    grouped=[]
    for r in read.groups(main):
        c,k=r['case_id'],r['split_id']
        a=main[c]
        b=old[a['window_id'],k]
        assert all(r[j]==b[j] for j in ('first_frame','last_frame','n'))
        p=buckets[c,k]
        x=lambda j: np.array([float(i[j]) for i in p])
        coef=lambda m: np.column_stack([x(t+m) if t+m in p[0] else np.zeros(len(p)) for t in calc.REG])
        op=ops[a['window_id'],'primary']
        tr,te,drop=cuts[k]
        v=volts[next(w['source_key'] for w in ws if w['window_id']==a['window_id'])]
        y=h7.delta(h7.band(v) if a['signal']=='band' else v,
                   np.c_[x('minimum'),x('maximum')].astype(int))
        J=op['J_log_rho']
        W=op['W'] if a['weight']=='pred' else np.ones(208)
        # Recompute every coefficient by an independent QR decomposition.
        for m,cols in list(calc.MODELS.items())+[('probe',calc.MODELS['11'])]:
            ix=te if m=='probe' else tr
            q,d=np.linalg.qr(J[ix][:,cols]*W[ix,None])
            z=np.linalg.solve(d,q.T@(y[:,ix]*W[ix]).T).T
            np.testing.assert_allclose(z,coef(m)[:,cols],rtol=3e-10,atol=2e-13)
        each={'obs':calc.sq(y[:,te]),'rev':calc.sq(y[:,drop])}
        for m in calc.MODELS:
            diff=y-coef(m)@J.T
            each[m]=calc.sq(diff[:,te])
            each['rev'+m]=calc.sq(diff[:,drop])
            np.testing.assert_allclose(each[m],x('e'+m),rtol=1.e-10,atol=1.e-22)
        for t in 'HF':
            locked=coef('11')
            locked[:,calc.REG.index(t)]=0
            each['drop'+t]=calc.sq(y[:,te]-locked@J[te].T)
        bp='bp_' if a['signal']=='band' else ''
        grouped.append(dict(case_id=c,split_id=k,n=len(p),old_op=b['operator'],
                            old_H_pct=b[bp+'heart_pct'],old_H13_pct=b[bp+'test_heart_pct'],
                            H_pct=r['H11_pct'],H13_pct=r['Hprobe_pct'],
                            **{'ss_'+f:u.sum() for f,u in each.items()}))
    table=[]
    for cid,a in main.items():
        gr=[r for r in grouped if r['case_id']==cid]
        assert len(gr)==16
        totals={k:np.array([r[k] for r in gr]) for k in gr[0] if k.startswith('ss_')}
        e=lambda key:100*np.sqrt(totals['ss_'+key].sum()/totals['ss_obs'].sum())
        combined=lambda m:100*np.sqrt((totals['ss_'+m]+totals['ss_rev'+m]).sum()/
                                       (totals['ss_obs']+totals['ss_rev']).sum())
        def omit(key):
            t=totals['ss_'+key]
            obs=totals['ss_obs']
            return 100*np.sqrt((t.sum()-t)/(obs.sum()-obs))
        row=dict(case_id=cid,series=a['series'],record=a['record'],signal=a['signal'],weight=a['weight'],
                 E11=e('11'),both11=combined('11'))
        np.testing.assert_allclose(row['E11'],float(a['E11']),rtol=1.e-11)
        for t,m in [('H','01'),('F','10')]:
            gains=omit(m)-omit('11')
            row.update({t+'locked':e('drop'+t)-e('11'),t+'refit':e(m)-e('11'),
                        t+'compensated':e('drop'+t)-e(m),t+'both':combined(m)-combined('11'),
                        t+'omit_min':gains.min(),t+'omit_max':gains.max(),
                        t+'omit_argmin':gr[gains.argmin()]['split_id'],t+'omit_argmax':gr[gains.argmax()]['split_id']})
        table.append(row)
    calc.render(calc.HERE,'diagnostics.csv',table,check)
    calc.render(calc.HERE,'crosswalk.csv',grouped,check)
if __name__=='__main__':
    run('--check' in sys.argv)

