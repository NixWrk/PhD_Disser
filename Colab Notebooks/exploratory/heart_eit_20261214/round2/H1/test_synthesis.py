"""Run with python -B -W error -m unittest -v test_synthesis ."""
import unittest
import synthesis as h
import numpy as np


class SynthesisTests(unittest.TestCase):
    def test_log_before_inverse(self):
        x=np.log([1.,4.])
        self.assertAlmostEqual(h.summary(x,2),2)
        self.assertAlmostEqual(float(np.median(h.changes(x,2))),3)
        self.assertAlmostEqual(h.summary(x,100),100)
        self.assertEqual(h.flip([-1,1,1,0],[1,-1,0,-1]),2)

    def test_base_matters(self):
        x=np.log([1.02,1.05,1.06])
        q=h.delta_stats(x,4,x,2)
        self.assertEqual(q['d_summary_pp'],0)
        self.assertAlmostEqual(q['d_summary_abs'],-.1)
        self.assertNotEqual(q['d_abs_min'],q['d_abs_max'])

    def test_orientation_rank_and_weight(self):
        f={'S':np.eye(5),'sigma':np.array([.5,.4,.3,.2,.1]),'V_pred':np.arange(1.,6.)}
        op=h.from_mat(f,'','')
        J=op['J']
        np.testing.assert_allclose(J[1],[0,-.4,0,0])
        x=np.array([[.2,.3,.1,-.2]])
        y=x@J.T
        for W in [op['W'],np.ones(5),7*op['W']]:
            np.testing.assert_allclose(h.solve(y,J,W,[0,1,2,3]),x)
        with self.assertRaises(AssertionError):
            h.solve(y,J,op['W'],[1,1])

    @staticmethod
    def mark(i,j,ordinal=1):
        return dict(split_id='T01',minimum=i,maximum=j,first_frame=2,last_frame=31,
                    pair_id=str(ordinal),bp3_ordinal=ordinal)

    def test_frame_join(self):
        a,b=self.mark(10,14),self.mark(20,25,2)
        self.assertEqual(h.link([a,b],[b,a],'exact'),([a,b],[a,b]))
        with self.assertRaises(AssertionError):
            h.link([a],[self.mark(9,14)],'exact')
        with self.assertRaises(AssertionError):
            h.ordered([a,a])
        self.assertEqual(len(h.link([a,b],[dict(a,last_frame=30),self.mark(21,25,2)],'TRAIN')[0]),1)
        with self.assertRaises(AssertionError):
            h.link([a],[dict(a,split_id='T02')],'TRAIN')
        self.assertEqual(h.link([a],[self.mark(10,15)],'common5')[1][0]['maximum'],15)

    def test_voltage_error(self):
        self.assertAlmostEqual(h.error([1.,99.],[0.,1.]),10)
        self.assertAlmostEqual(h.error([1.,99.],[1.,99.]),100)
        with self.assertRaises(AssertionError):
            h.error([0.],[1.])

    def test_anchor_and_cost(self):
        primary=[q for q in h.read(h.HERE/'cost.csv') if q['status']=='primary']
        self.assertEqual(len(primary),5)
        for q in primary:
            self.assertAlmostEqual(float(q['delta']),.046488*float(q['pct']))
            self.assertLess(float(q['T08_182'])*float(q['T08_13']),0)
            rows=[r for r in h.read(h.HERE/'exclusion.csv') if r['h4_case']==q['case_id']]
            self.assertEqual(set(r['zero'] for r in rows),set('SHLF'))
            for z in rows:
                if z['zero'] in 'HF':
                    self.assertAlmostEqual(float(z['refit_E']),float(q['E01' if z['zero']=='H' else 'E10']))
                if z['zero']=='L':
                    self.assertGreater(float(z['price_refit']),0)

    def test_no_invented_operators(self):
        for r in h.read(h.HERE/'operators.csv'):
            if r['window_id'].startswith(h.SEP) and '_08_' not in r['window_id']:
                self.assertEqual(r['operator'],'H5')
        tr=h.read(h.HERE/'transfer.csv')
        self.assertEqual(len(tr),75)
        for z in tr:
            self.assertEqual(z['window_id'][:10],z['fit_window'][:10])
            self.assertAlmostEqual(float(z['delta_H']),float(z['pct_H'])*float(z['H'])/100)

    def test_transfer_sensitivity(self):
        alt=[z for z in h.read(h.HERE/'transfer.csv') if z['applied'].endswith('_s4')
             and z['weight'] in ('fixed','own')]
        for w in ('fixed','own'):
            group=[q for q in alt if q['weight']==w]
            self.assertEqual(sum(int(q['n']) for q in group),336)
            for q in group:
                self.assertGreater(float(q['d_pp_min']),0)
                self.assertLess(float(q['d_abs_max']),0)
        main=[z for z in h.read(h.HERE/'operators.csv') if '_s5_' not in z['window_id']]
        self.assertEqual(len(main),89)
        for q in main:
            self.assertLess(float(q['t08_probe']),0)
            self.assertGreater(float(q['t08_fit']),0)

    def test_disjoint_targets(self):
        rows=h.read(h.HERE/'limits.csv')
        self.assertEqual(len(rows),13)
        self.assertEqual(rows[0]['unit'],'ml')
        self.assertAlmostEqual(float(rows[0]['worst_lower']),3.0933904266)
        for r in rows[1:]:
            self.assertEqual(r['unit'],'mOhm')
            if r['series']==h.SEP and '_deep_' in r['key']:
                self.assertEqual(r['worst_lower'],'')
                self.assertGreater(float(r['floor_mean_mohm']),50)


if __name__=='__main__':
    unittest.main()
