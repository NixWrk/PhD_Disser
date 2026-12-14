"""Independent checks for archived HEIT-R2-H2 tables. No rewriting."""
import unittest
from collections import Counter, defaultdict
from audit import BASE, HERE, W, OUT, E, FS, JUL, SEP, digest, rows, np, mask, counts


class Cohort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.windows = rows(HERE/'windows.csv')
        cls.pairs = rows(OUT/'pairs.csv')
        cls.win = {w['window_id']:w for w in cls.windows}

    def test_pins(self):
        for p,sha in [
          (BASE/'H2/selection.csv','7a9c4d47b12f1fada24b7a2e6fea573697f09ba088ae398d28ca93c9b1df8892'),
          (W/'H7/events.local.json','3365f952d4b90f25b3851b2cbf7eaf140a892e878b3bc6392ab830cd9de3304e'),
          (BASE/'coordinator/comparison.csv','0847298e46bb525ba5ea24ce301c191bc3fb1cb89ae46047794911706fd217ef'),
          (E/'arc/solo08.mat','748de498b40fd93acf53caded43d6ad03ace5b0113bd4135b195b23fa776d21e'),
          (E/'arc/frames06.mat','faa750c1ae68fa79560f6684b1e97715e0d18214d0284de094a211498b0d824f')]:
            self.assertEqual(digest(p),sha)

    def test_aliases_and_exclusions(self):
        inv = rows(HERE/'aliases.csv')
        self.assertEqual(len(inv),10)
        self.assertEqual(sum(int(r['record_frames']) for r in inv),8740)
        self.assertEqual({r['record'] for r in inv if r['series']==SEP},
                         {'01','02','04','05','06','08'})
        self.assertEqual({r['record'] for r in inv if r['series']==JUL},{'01','02','03','04'})
        for r in inv:
            self.assertEqual(r['H7'],r['H5'])
            self.assertNotEqual(r['H4'],r['H7'])
            self.assertEqual(r['H3'][0],'J' if r['series']==JUL else 'S')
            self.assertEqual(float(r['freq_kHz']),79.505)

    def test_time_and_status(self):
        self.assertEqual(len(self.win),31)
        self.assertEqual(Counter(q['status'] for q in self.windows),
                         dict(primary=5,control=23,diagnostic=3))
        spans = defaultdict(set)
        for q in self.windows:
            a,b = int(q['first_frame']),int(q['last_frame'])
            self.assertEqual(q['method'],'EIT')
            self.assertEqual((a-1)/FS,float(q['start_s']))
            self.assertEqual((b-1)/FS,float(q['last_sample_s']))
            self.assertEqual(b/FS,float(q['end_s']))
            self.assertEqual(b-a+1,int(q['n_frames']))
            s = spans[q['series'],q['record']]
            self.assertTrue(s.isdisjoint(range(a,b+1)))
            s.update(range(a,b+1))
        main = {q['h7_code']:(int(q['first_frame']),int(q['last_frame']),int(q['n_pair']),
                int(q['n_ma_window'])) for q in self.windows if q['status']=='primary'}
        self.assertEqual(main,dict(A02=(947,1095,8,6),A05=(1320,1454,7,6),
                         A08=(1171,1285,5,5),B02=(731,921,11,10),B04=(588,765,11,10)))

    def test_crosswalk(self):
        cross = rows(HERE/'crosswalk.csv')
        self.assertEqual({q['branch'] for q in cross},{'H'+str(i) for i in range(8)})
        self.assertEqual(len(cross),153)
        for q in cross:
            if q['method']!='EIT':
                self.assertEqual(q['branch'],'H6')
                self.assertFalse(q['window_id'] or q['first_frame'] or q['record'])
            elif q['relation']=='exclude':
                self.assertEqual(q['local'],'A06.2')
            else:
                w = self.win[q['window_id']]
                for field in ('method','record','series','condition','record_frames'):
                    self.assertEqual(q[field],w[field])
                span = lambda r:set(range(int(r['first_frame']),int(r['last_frame'])+1))
                self.assertEqual(len(span(w)&span(q)),int(q['overlap_frames']))
        self.assertFalse(any(q['relation']=='equal' for q in cross if q['branch']=='H5'))

    def test_mask_and_asymmetry(self):
        pp = np.array([[10,13],[11,14],[21,31],[21,32],[36,40],[36,41]])
        valid,ok,inner = counts(pp,11,40,1,50)
        self.assertEqual(valid.tolist(),[False,True,True,True,True,False])
        self.assertTrue((valid==ok).all())
        self.assertEqual(inner.tolist(),[False,False,True,False,False,False])
        self.assertFalse(mask(np.array([[1170,1177]]),1171,1285)[0])

    def test_every_shift(self):
        p = defaultdict(list)
        self.assertEqual(len(self.pairs),3599)
        for q in self.pairs:
            i,j = int(q['minimum']),int(q['maximum'])
            self.assertLess(i,j)
            self.assertEqual(int(q['dt_ms']),50*(j-i))
            self.assertLessEqual(int(q['original_first']),i)
            self.assertGreaterEqual(int(q['original_last']),j)
            w = self.win[q['window_id']]
            self.assertEqual(int(q['keep']),int(int(w['first_frame'])<=i<j<=int(w['last_frame'])))
            p[q['window_id'],q['detector']].append((i,j))
        tab = rows(HERE/'pair_counts.csv')
        self.assertEqual(len(tab),4811)
        for r in tab:
            a,b = int(r['first']),int(r['last'])
            pairs = p[r['window_id'],r['detector']]
            use = [j for i,j in pairs if a<=i<j<=b]
            self.assertEqual(len(use),int(r['n']))
            self.assertEqual(len(set(use)),int(r['unique_max']))
            self.assertEqual(sum(a+10<=i<j<=b-10 for i,j in pairs),int(r['n_trim10']))

    def test_review(self):
        data = rows(HERE/'estimates.csv')
        self.assertEqual(len(data),2016)
        for q in rows(BASE/'coordinator/comparison.csv'):
            keys = ('mode','selection','fat_ohm_m')
            candidates = [m for m in data if m['step']=='7' and all(m[x]==q[x] for x in keys)]
            self.assertEqual(len(candidates),1)
            for x in ('ref_frame','n','positive','rho_heart_ohm_m','pct',
                      'delta_logfirst_ohm_m','delta_median_ohm_m'):
                self.assertAlmostEqual(float(candidates[0][x]),float(q[x]),delta=5.1e-9)
        sel = [q for q in self.pairs if q['window_id']=='EIT_SEP1_M_08_s7_1171_1285'
               and q['detector']=='GMA' and q['keep']=='1']
        self.assertEqual([int(q['ordinal']) for q in sel],[4,5,6,7,8])
        self.assertEqual([int(q['dt_ms']) for q in sel],[350,350,350,350,400])

    def test_repeated_levels(self):
        rows1 = rows(HERE/'contrasts.csv')
        self.assertEqual(len(rows1),13)
        by_kind = [q for q in rows1 if q['comparison']=='repeat_level']
        self.assertEqual([round(float(q['vector_distance_pct']),3) for q in by_kind],[1.604,1.401])
        for r in rows1:
            w,v = [self.win[r[k+'_window_id']] for k in ('first','second')]
            self.assertEqual(w['series'],v['series'])
            self.assertEqual(w['placement_mm'],v['placement_mm'])
            if r['comparison']=='within_record':
                self.assertEqual(w['record'],v['record'])
        for q in self.windows:
            self.assertEqual(q['h7_code'],q['source_key'])

    def test_july_and_filter(self):
        data = rows(HERE/'july_check.csv')
        self.assertEqual(len(data),76)
        q = [r for r in data if r['selection']=='H2' and r['detector']=='GMA']
        self.assertEqual([(int(r['n']),round(float(r['pct']),5)) for r in q],
                         [(11,3.12062),(11,3.83970)])
        tab = rows(HERE/'filters.csv')
        self.assertEqual(len(tab),248)
        self.assertTrue(all(float(r['relative_norm_pct'])>0 for r in tab))


if __name__=='__main__':
    unittest.main()

