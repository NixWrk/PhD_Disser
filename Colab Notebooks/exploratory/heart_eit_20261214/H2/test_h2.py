"""Проверки на искусственных массивах, архивных сводках и таблицах H2."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import unittest
import numpy as np
from h2 import windows, contrast, summary, read, HERE, WORK, N


class TestH2(unittest.TestCase):
    def test_edges(self):
        v=np.ones((61,208))
        self.assertEqual(windows(v[:-1]),[])
        self.assertEqual(windows(v),[(10,51)])
        self.assertEqual(summary(v)['half_pct'],0)
        t=np.ones((400,208))
        t[200:]*=1.2
        w=windows(t)
        self.assertEqual(len(w),2)
        self.assertLess(w[0][1],200)
        self.assertGreater(w[1][0],200)

    def test_exclusions(self):
        for rec in ('03','07','09','10','11','12','13','14','15','16'):
            with self.assertRaises(KeyError):
                read(Path('unused'),'A'+rec)
        self.assertEqual(set(N['B']),{'01','02','03','04'})

    def test_scale_and_shape(self):
        x=np.array([1.,2.,3.])
        self.assertAlmostEqual(contrast(x,1.3*x)['shape_pct'],0)
        self.assertAlmostEqual(contrast(x,1.3*x)['vector_pct'],30)
        self.assertGreater(contrast(x,x[::-1])['shape_pct'],0)
        self.assertAlmostEqual(contrast(x,x[::-1])['sum_pct'],0)

    def test_history(self):
        def git(*args):
            return subprocess.check_output(['git','--no-lazy-fetch',*args],cwd=HERE.parents[3]).strip()
        self.assertEqual(git('rev-list','--count','9d97f39^1..9d97f39^2'),b'116')
        self.assertEqual(git('diff','--name-only','9d97f39^1','9d97f39^2','--','breath geometry'),b'')
        self.assertEqual(len(git('ls-tree','-r','--name-only','9d97f39^2').splitlines()),185)
        mp=HERE.parents[2]/'monai_physio'
        v=json.loads((mp/'mp10_volume_error_summary_2026-10-07.json').read_bytes())
        for name,expected in v['source_aggregates_sha256'].items():
            self.assertEqual(hashlib.sha256((mp/name).read_bytes()).hexdigest(),expected)
        t=v['tcia_one_case_inhale_input']
        self.assertAlmostEqual(100*abs(t['predicted_volume_reduction_ml']/t['observed_volume_reduction_ml']-1),
                               t['volume_reduction_error_percent_observed_reduction'])
        for r in v['dirlab_volume_rows']:
            self.assertAlmostEqual(100*abs(r['predicted_T00_to_T50_volume_reduction_ml']/
                                           r['observed_T00_to_T50_volume_reduction_ml']-1),
                                   r['volume_reduction_error_percent_observed_reduction'])

    def test_tables(self):
        def rows(name):
            with (HERE/(name+'.csv')).open(encoding='utf8') as f:
                return list(csv.DictReader(f))
        w=rows('windows')
        self.assertEqual(len(w),29)
        for r in w+rows('selection')+rows('thresholds'):
            tag=r.get('key',r.get('tag'))[:3]
            self.assertGreaterEqual(float(r['start_s']),0)
            self.assertLessEqual(float(r['end_s'])*20,N[tag[0]][tag[1:]])
            if 'last_frame' in r:
                self.assertEqual(int(r['first_frame'])-1,round(float(r['start_s'])*20))
                self.assertEqual(int(r['last_frame']),round(float(r['end_s'])*20))
            self.assertGreater(float(r['end_s'])-float(r['start_s']),2)
        self.assertEqual(len(rows('selection')),5)
        for r in rows('selection'):
            sub=[x for x in rows('thresholds') if x['tag']==r['tag'] and
                 float(x['start_s'])<=float(r['start_s']) and float(x['end_s'])>=float(r['end_s'])]
            self.assertEqual(len(sub),3)
        adj=[x for x in rows('pairs') if x['kind']=='adjacent']
        self.assertEqual(len(adj),18)
        self.assertTrue(all(float(x['sum_pct'])>0 for x in adj))
        self.assertEqual(len(rows('transfer_b')),12)
        self.assertEqual(len(rows('calibration')),8)
        self.assertEqual(len(rows('change')),20)

    @unittest.skipUnless((WORK/'inputs.local.json').exists(),'Нет закрытой ведомости')
    def test_local_hashes(self):
        d=json.loads((WORK/'inputs.local.json').read_bytes())
        for s,month in [('A','sept'),('B','july')]:
            path=WORK/(month+'_hash.txt')
            if not path.exists():
                self.skipTest('Нет исходных контрольных сумм')
            self.assertEqual(len(path.read_text(encoding='utf-8-sig').splitlines()),len(N[s]))
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                n,digest,ok=line.split()
                self.assertEqual(ok,'True')
                self.assertEqual(d[s+n]['sha256'],digest.lower())
                self.assertEqual(hashlib.sha256(Path(d[s+n]['path']).read_bytes()).hexdigest(),digest.lower())


if __name__=='__main__':
    unittest.main()
