"""Synthetic controls and consistency checks on published aggregates."""
import csv
import unittest

import numpy as np
from scipy.signal import butter, freqz_sos

from h7 import FS, HERE, CASES, diff, eligible, harmonics, match, mov, select, separate


def rows(name):
    with (HERE/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


class CheckH7(unittest.TestCase):
    def test_matlab_window(self):
        x = np.arange(60.)
        y = mov(x)
        np.testing.assert_array_equal(y[[0, 10, 59]], [4.5, 9.5, 54.])
        np.testing.assert_allclose(mov(np.c_[x, -x]), np.c_[y, -y])

    def test_known_transfer(self):
        t = np.arange(FS*120)/FS
        f = np.array([.25, 1.2])
        x = 3*np.cos(2*np.pi*t*f[0]) + np.cos(2*np.pi*t*f[1])
        def gain(fc):
            sos = butter(4, fc, fs=FS, output='sos')
            return abs(freqz_sos(sos, worN=f, fs=FS)[1])**2
        for method in ('MA','BP'):
            p, low = separate(x, method)
            core = slice(200, -200)
            raw, h, l = harmonics(t[core], f, np.c_[x, p, low][core]).T
            if method == 'MA':
                expected = np.exp(2j*np.pi*f[:, None]*np.arange(-10,10)/FS).mean(1)
                hp = 1-expected
            else:
                expected = gain(.7)
                hp = (1-expected)*gain(4)
            np.testing.assert_allclose(h/raw, hp, atol=1e-8)
            np.testing.assert_allclose(l/raw, expected, atol=1e-8)

    def test_extrema(self):
        mn, mx = np.array([3,12,25]), np.array([18,30])
        pp = select((mn, mx), 0, 30)
        np.testing.assert_array_equal(pp, [[3,18],[12,18]])
        np.testing.assert_array_equal(select((mn, mx, -np.arange(31)), 0, 30), [[12,18]])
        np.testing.assert_array_equal(diff(-np.arange(31), pp), [-15, -6])
        i, j = match(pp, pp+1)
        np.testing.assert_array_equal(i, j)
        self.assertEqual(len(match(pp, pp+5)[0]), 1)
        np.testing.assert_array_equal(eligible(np.array([[0,6],[4,6],[5,18],[6,25]]),0,30), [[5,18]])

    def test_summary(self):
        self.assertEqual({r['code']:int(r['frames']) for r in rows('inventory')}, CASES)
        self.assertEqual(sum(int(r['n']) for r in rows('e05') if r['test']=='selection'
                             and r['method']=='GMA' and r['mode']=='box' and r['signal']=='raw'), 68)
        self.assertTrue(all(int(r['nonordered'])==0 for r in rows('sensitivity')))
        for r in rows('pairs'):
            if r['method']=='DU':
                self.assertEqual(r['unique_max'], r['n'])
            self.assertLessEqual(int(r['matched']), int(r['n']))
        self.assertEqual(len(rows('ensemble')), len(rows('spectral')))


if __name__ == '__main__':
    unittest.main()
