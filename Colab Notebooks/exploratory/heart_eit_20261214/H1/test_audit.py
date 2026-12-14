"""Run with python -B -m unittest -v test_audit from H1. No private inputs."""
import unittest
import numpy as np
import audit


class TestAudit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1401)
        self.f = dict(sigma=np.array([.4,.2,.02,.1,.05]),S=rng.normal(size=(208,5)),
                      V_pred=rng.uniform(.25,2,size=208))
        self.dx = rng.normal(0,.01,(4,8))
        self.dx[1] = -np.arange(1,9)/100
        self.dv = (self.f['S'][:,[0,1,3,4]] * self.f['sigma'][[0,1,3,4]])@self.dx

    def test_median_first(self):
        r = audit.fit(self.f,self.dv)
        np.testing.assert_allclose(r['c'],self.dx,atol=1e-14)
        self.assertAlmostEqual(r['pct'],100*np.expm1(.045))
        self.assertGreater(abs(np.median(r['each'])-r['pct']),1e-4)
        self.assertAlmostEqual(r['delta']/5,r['pct']/100)

    def test_weights_and_scale(self):
        z = audit.controls(self.f,self.dv,np.ones(208),2*self.f['V_pred'])
        self.assertLess(z['noise_low'],z['pct'])
        self.assertLess(z['pct'],z['noise_high'])
        f2 = dict(self.f,S=1000*self.f['S'],V_pred=1000*self.f['V_pred'])
        self.assertAlmostEqual(z['pct'],audit.fit(f2,1000*self.dv)['pct'])
        self.assertAlmostEqual(z['pct'],z['pct_plain'])
        self.assertAlmostEqual(z['pct'],z['pct_plus_gain'])

    def test_cross_projection(self):
        other = dict(self.f,sigma=self.f['sigma']*np.array([.7,.5,1,.8,.9]))
        z = audit.compare_matrices(self.f,other,self.dv)
        self.assertAlmostEqual(z['synthetic_heart'],2.01)
        self.assertAlmostEqual(z['synthetic_soft'],0)
        self.assertAlmostEqual(z['median_ratio'],2)
        self.assertAlmostEqual(z['pct_ref'],z['pct_other_sigma_only'])

    def test_rank_and_frame_checks(self):
        f = dict(self.f,S=self.f['S'].copy())
        f['S'][:,3]=f['S'][:,1]
        with self.assertRaises(AssertionError):
            audit.fit(f,self.dv)
        with self.assertRaises(AssertionError):
            audit.differences(self.dv,np.array([[1,4],[4,7]]),1,8)
        pair = np.array([[1,3],[5,7]])
        np.testing.assert_allclose(audit.differences(self.dv,pair,1,8),
                                   self.dv[:,[2,6]]-self.dv[:,[0,4]])

    def test_matched_time_rule(self):
        v = np.tile(1+.02*np.sin(2*np.pi*np.arange(160)/20),(208,1))
        p = audit.extrema(v,1,160)
        self.assertTrue(np.all(audit.differences(v,p,1,160)<0))


if __name__ == '__main__':
    unittest.main()
