"""Checks on the released aggregates. No personal files or MATLAB required."""
import unittest
from collections import defaultdict
import numpy as np
from analyze import HERE, LEVELS, MODES, NAMES, read, means


def numbers(row):
    return {k:(v if k in ('record','mode','active','outside','stop','tissue') or not v
               else float(v)) for k,v in row.items()}


def key(r):
    return r['mode'], r['step'], r['fat_set']


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=[numbers(r) for r in read(HERE,'sweep')]
        cls.index={key(r):r for r in cls.rows}

    def test_grid(self):
        want={(m,i,v) for m in MODES for i in range(8) for v in LEVELS}
        self.assertEqual(len(self.rows),112)
        self.assertEqual(set(self.index),want)
        for (m,i,v),r in self.index.items():
            self.assertEqual(r['record'],'08' if i else '06')
            self.assertEqual(r['n'],[15,8,7,7,8,8,7,8][int(i)])
            self.assertEqual(r['heart_pos'],r['n'])
            self.assertEqual(r['fat'],v)
            self.assertEqual((r['bone'],r['dbone'],r['dfat_zero']),(50,0,0))
            self.assertAlmostEqual(r['heart_pct'],100*r['dheart']/r['heart'])
            self.assertLess(r['pulse_pct'],r['zero_pulse_pct'])
            self.assertLess(r['omitted_pct'],r['zero_omitted_pct'])

    def test_tissues(self):
        data=[numbers(r) for r in read(HERE,'tissues')]
        self.assertEqual(len(data),560)
        self.assertEqual({(key(r),r['tissue']) for r in data},
                         {(k,name) for k in self.index for name in NAMES})
        for r in data:
            t=r['tissue']
            s=self.index[key(r)]
            self.assertEqual(bool(r['fixed']), t in ('fat','bone'))
            self.assertEqual(bool(r['delta_fixed']), t=='bone')
            self.assertEqual(r['rho'],s[t])
            self.assertEqual(r['delta'],s['d'+t])
            self.assertEqual(r['zero_delta'],s['d'+t+'_zero'])
            if t!='bone':
                self.assertLessEqual(r['q25'],r['delta'])
                self.assertLessEqual(r['delta'],r['q75'])

    def test_heart(self):
        for s in map(numbers,read(HERE,'heart')):
            group=[self.index[s['mode'],s['step'],v] for v in LEVELS]
            self.assertEqual(s['pairs_positive_all'],s['n'])
            for k in ('heart','dheart','heart_pct','dheart_zero','omitted_pct','pulse_pct','base_pct'):
                self.assertAlmostEqual(np.ptp([r[k] for r in group]),s[k+'_swing'])
                self.assertAlmostEqual(group[0][k],s[k+'_5'])
                self.assertAlmostEqual(group[-1][k],s[k+'_40'])
            if s['mode']=='box':
                self.assertLess(s['heart_pct_swing'],0.152)
                for k in ('pulse_pct','base_pct','omitted_pct','objective'):
                    self.assertTrue(np.all(np.diff([r[k] for r in group])>0))

    def test_bounds_and_free(self):
        count=0
        for (m,i,v),r in self.index.items():
            if m!='box':
                continue
            free=self.index['free',i,v]
            self.assertEqual(r['outside'],'')
            self.assertEqual(r['active'],free['outside'])
            if r['active']:
                count+=1
                self.assertAlmostEqual(r['lung'],17)
            else:
                for k in ('soft','heart','lung','dheart','base_pct','pulse_pct'):
                    self.assertAlmostEqual(r[k],free[k],places=6)
        self.assertEqual(count,9)

    def test_means(self):
        saved=list(map(numbers,read(HERE,'means')))
        self.assertEqual(len(saved),14)
        for r,s in zip(saved,means(self.rows)):
            self.assertEqual(r['mode'],s['mode'])
            for k in s.keys()-{'mode'}:
                self.assertAlmostEqual(float(r[k]),s[k])

    def test_forward(self):
        rows=list(map(numbers,read(HERE,'forward')))
        self.assertEqual(len(rows),56)
        self.assertEqual(sum(r['n'] for r in rows),476)
        grouped=defaultdict(list)
        for r in rows:
            self.assertAlmostEqual(self.index['box',r['step'],r['fat_set']]['pulse_pct'],r['linear_pct'])
            self.assertAlmostEqual(r['nonlinear_pct']-r['linear_pct'],r['shift_pp'])
            self.assertLess(abs(r['shift_pp']),0.117)
            grouped[r['step']].append(r['nonlinear_pct'])
        self.assertEqual(len(grouped),8)
        self.assertTrue(all(np.all(np.diff(g)>0) for g in grouped.values()))


if __name__=='__main__':
    unittest.main()
