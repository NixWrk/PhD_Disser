"""Tests of attribution, including known zero-fat input with a changed operator."""
import unittest
import numpy as np
from h4 import (RUN, E, A, B, NOV, F, N, X, SOURCES, HERE, js, read, mat, groups, channels, band,
                solve, projection, norm, predict, rms, october, november, save, anchor)
from limits import bounds, classify


def counterexamples():
    rows=[]
    for generator in (october,november):
        for label,raw,J,_,_ in generator():
            if label['pair']!='both':
                continue
            from scipy.signal import detrend
            y=band(detrend(raw),1000,(.7,3))[:,800:-800]
            n=y.shape[1]
            for peak,ms in [(0,0),(.001,0),(.001,50),(.001,-50)]:
                t=np.arange(n)
                f=peak*np.interp(t-ms,t,y[0])/np.max(abs(y[0]))
                x=np.zeros((5,n))
                x[4]=f
                x[:2]=np.linalg.solve(J[:,:2],y-J[:,3,None]*f)
                err=norm(J@x[[0,1,3,4]]-y)/norm(y)
                assert err<1e-10
                rho=np.array(anchor)[:,None]*np.exp(x)
                inside=all(lo<=min(vals) and max(vals)<=hi for vals,(lo,hi) in zip(rho,bounds()))
                if inside:
                    for col in (rho.min(1),rho.max(1)):
                        classify(col,mode='primary',frequency_hz=100000,device='Scorpion')
                rows.append(dict(label,peak_f_log_pct=100*peak,delay_ms=ms,
                                 standard_bounds=inside,rel_error=err,peak_s_log_pct=100*max(abs(x[0])),
                                 peak_l_log_pct=100*max(abs(x[1])),soft_tt_mohm=1000*J[0,0]*rms(x[0]),
                                 lung_tt_mohm=1000*J[0,1]*rms(x[1]),fat_tt_mohm=1000*J[0,3]*rms(f)))
    save('equivalent.csv',rows)


def synthetic():
    # Synthetic signals on real spatial operators, no physiological amplitude model.
    layouts={}
    from h4 import eit_cases
    for case,layout,vv,lo,end,S,sigma,v,idx,shape,bound in eit_cases():
        if case in ('A02_high','A04_high','B08_step7','B06_frc') and layout in ('stl','lower','e04','free20'):
            layouts[case,layout]=(-S[:,idx]*sigma[idx],v,band(vv,20,(.7,3))[:,lo:end])
    blocks=list(groups(*channels()))
    rows=[]
    for (case,source),(k,v,data) in layouts.items():
        w=1/abs(v[:,None])
        truth=solve(w*k[:,:3],w*data)
        y=k[:,:3]@truth
        for (c,target),(j,u,_) in layouts.items():
            if c!=case:
                continue
            weight=1/abs(u[:,None])
            yy=weight*y
            a=weight*j
            x=solve(a,yy)
            e0=100*norm(yy-predict(a[:,:3],yy,blocks))/norm(yy)
            e1=100*norm(yy-predict(a,yy,blocks))/norm(yy)
            if source==target:
                np.testing.assert_allclose(x[:3],truth,atol=1e-10)
                assert max(abs(x[3]))<1e-10 and max(e0,e1)<1e-8
            rows.append(dict(case=case,generate=source,invert=target,true_f_log_pct=0,
                             recovered_f_rms_log_pct=100*rms(x[3]),
                             zero_pct=e0,free_pct=e1,gain_pp=e0-e1))
    save('synthetic.csv',rows)


class Attribution(unittest.TestCase):
    def test_synthetic_free(self):
        rng=np.random.default_rng(42)
        blocks=list(groups(*channels()))
        self.assertEqual(len(blocks),16)
        np.testing.assert_array_equal(sum(t.astype(int) for t,_ in blocks),np.ones(208))
        for test,train in blocks:
            self.assertEqual((test.sum(),train.sum()),(13,182))
        for k in ('stl_effective_fit_q64_v1','stl_effective_fit_belt_minus20_v1'):
            a=mat(A/k/'STL.mat')
            j=(-a['S_eit']*a['sigma']/abs(a['V_eit'][:,None]))[:,[0,3,1,4]]
            x=.002*rng.normal(size=(4,31))
            np.testing.assert_allclose(solve(j,j@x),x,atol=1e-13)
            np.testing.assert_allclose(predict(j,j@x,blocks),j@x,atol=1e-13)
            frac, exchange=projection(j)
            np.testing.assert_allclose(solve(j[:,:3],j@x),x[:3]+exchange[:,None]*x[3],atol=1e-13)
            self.assertTrue(0<frac<1)

    def test_delay(self):
        from h4 import lag
        y=np.sin(2*np.pi*1.25*np.arange(8000)/1000)
        self.assertAlmostEqual(lag(np.array([y,np.roll(y,50)]),1000,(.8,1.7))[1],50,places=2)

    def test_independent_inputs(self):
        rows=read(HERE/'channels.csv')
        self.assertEqual(len(rows),22)
        self.assertEqual({r['person'] for r in rows if r['day']=='11-19'},{'A'})
        self.assertEqual(sum(r['breath']=='protocol' for r in rows),6)
        results=read(HERE/'eit.csv')
        self.assertEqual({r['case'][:3] for r in results},{'A02','A04','B06','B08'})
        self.assertEqual(len([r for r in results if r['test']=='base']),44)
        for r in results:
            self.assertAlmostEqual(float(r['zero_pct'])-float(r['free_pct']),float(r['gain_pp']),places=5)

    def test_zero_and_shifted(self):
        counterexamples()
        synthetic()
        rows=read(HERE/'equivalent.csv')
        self.assertEqual(len(rows),88)
        for r in rows:
            if r['record']=='04.1':
                self.assertEqual(r['standard_bounds'],'True')


if __name__=='__main__':
    unittest.main(verbosity=2)

