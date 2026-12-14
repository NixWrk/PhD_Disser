"""HEIT-R2-H7. Run with python -B -m unittest -v test_timing from this folder."""
import timing as t
from collections import defaultdict
import unittest
import numpy as np


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h2,cls.h7,cls.windows,cls.volts,cls.hashes=t.source()
        cls.chan=t.layout(cls.hashes)
        cls.parts=list(t.partitions(cls.chan))
        cls.rows=t.read(t.PRIV/'pairs.csv')
        cls.pp=defaultdict(list)
        for r in cls.rows:
            cls.pp[r['window_id'],r['scope'],r['split_id'],r['detector']].append((
                int(r['ordinal']),int(r['minimum']),int(r['maximum']) if r['maximum'] else '',r['reason']))
        cls.top=[w for w in cls.windows if w['status']=='primary']
        cls.summary=t.read(t.HERE/'pairs.csv')

    def test_primary_GMA(self):
        self.assertEqual(len(self.volts),10)
        self.assertEqual(sum(map(len,self.volts.values())),8740)
        self.assertEqual({k for k in self.volts if k.startswith('A')},
                         {'A01','A02','A04','A05','A06','A08'})
        for w in self.windows:
            for split,*_ in self.parts:
                self.assertEqual(t.original(w),self.pp[w['window_id'],'H2',split,'GMA'])
        x=[r for r in self.summary if r['detector']=='GMA' and r['split_id']=='ALL' and r['status']=='primary']
        self.assertEqual([sum(int(r[k]) for r in x) for k in ['candidates','n','ma_window']],[61,42,37])
        w,=[w for w in self.top if w['source_key']=='A08']
        self.assertEqual(t.original(w)[0],(1,1133,1144,'before_window'))
        self.assertEqual([i for i,*_,r in t.original(w) if not r],[4,5,6,7,8])

    def test_reciprocity_and_export(self):
        d,s,rec=self.chan
        groups=t.read(t.HERE/'groups.csv')
        seen=[]
        for (split,fit,test,drop),row in zip(self.parts,groups,strict=True):
            self.assertEqual(split,row['split_id'])
            for k,ix in [('fit',fit),('test',test),('embargo',drop),('even_fit',fit[(d[fit]+s[fit])%2==0])]:
                np.testing.assert_array_equal([int(n)-1 for n in row[k].split()],ix)
            if split=='ALL':
                continue
            self.assertEqual(set(rec[test]),set(drop))
            self.assertEqual(len(set(np.minimum(fit,rec[fit]))),91)
            np.testing.assert_array_equal(np.sort(np.r_[fit,test,drop]),np.arange(208))
            seen.extend(test)
        self.assertEqual(sorted(seen),list(range(208)))

    def test_excluded_channels_overwritten(self):
        # Reconstruct the exported non-GMA decisions after destroying all 26 held channels.
        d,s,_=self.chan
        n=0
        for split,fit,test,drop in self.parts[1:]:
            for code,v in self.volts.items():
                x=v.copy()
                x[:,np.r_[test,drop]]=np.nan
                sig=t.streams(self.h7,x[:,fit],(d[fit]+s[fit])%2==0)
                for w in self.windows:
                    if w['source_key']!=code:
                        continue
                    bounds={'H2':(int(w['first_frame']),int(w['last_frame']))}
                    if w['status']=='primary':
                        bounds['TRAIN']=t.upper(self.h2,x[:,fit])
                        rows=[r for r in self.summary if r['window_id']==w['window_id'] and
                              r['scope']=='TRAIN' and r['split_id']==split]
                        self.assertEqual(len(rows),5)
                        self.assertEqual({(int(r['first_frame']),int(r['last_frame'])) for r in rows},
                                         {bounds['TRAIN']})
                    for scope,(a,b) in bounds.items():
                        for m,events in t.candidates(self.h7,sig,a,b).items():
                            self.assertEqual(events,self.pp[w['window_id'],scope,split,m])
                            n+=1
        self.assertEqual(n,2880)

    def test_ids_reasons_support(self):
        self.assertEqual(len({r['pair_id'] for r in self.rows}),len(self.rows))
        for r in self.rows:
            self.assertEqual(r['keep']=='1',not r['reason'])
            self.assertEqual(r['marker_excludes_test']=='1',r['split_id']!='ALL' and r['detector']!='GMA')
            self.assertEqual(r['window_excludes_test']=='1',r['scope']=='TRAIN')
            if r['keep']=='1':
                i,j,a,b=[int(r[k]) for k in ('minimum','maximum','first_frame','last_frame')]
                self.assertTrue(a<=i<j<=b and j-i<20)
                self.assertEqual(int(r['dt_ms']),50*(j-i))
                self.assertEqual(int(r['ma_window']),int(i-10>=a and j+9<=b))
        for r in self.summary:
            self.assertEqual(sum(int(r[k]) for k in ('outside','gap','no_max','duplicate')),int(r['rejected']))
            self.assertEqual(int(r['candidates']),int(r['n'])+int(r['rejected']))

    def test_count_alignment(self):
        rows=[r for r in t.read(t.HERE/'overlap.csv') if r['status']=='primary' and r['scope']=='H2'
              and r['reference']=='GMA' and r['alternative']=='BP3' and r['split_id']!='ALL']
        self.assertEqual([sum(int(r[k]) for r in rows) for k in
                          ['matched','lost_ref','extra_alt','exact','within1','j_within1']],[672,0,16,232,657,672])
        win=[r for r in t.read(t.HERE/'windows.csv') if r['split_id']!='ALL']
        self.assertEqual([sum(int(r[k]) for r in win) for k in
                          ['identical','fixed_n','train_n','common_exact']],[35,688,679,679])

    def test_projection_by_lstsq(self):
        # Independent direct least squares on both disjoint channel sets of the three upper operators.
        checked=0
        for w in self.top:
            v=self.volts[w['source_key']]
            f=t.model(w,v,self.hashes)
            if f is None:
                continue
            for scope in ('H2','TRAIN'):
                for split,fit,test,_ in self.parts[1:]:
                    key=(w['window_id'],scope,split,'BP3')
                    r,=[r for r in self.summary if (r['window_id'],r['scope'],r['split_id'],r['detector'])==key]
                    p=[(i,j) for _,i,j,reason in self.pp[key] if not reason]
                    dif=np.array([v[j-1]-v[i-1] for i,j in p])
                    for ix,tag in [(fit,'heart_pct'),(test,'test_heart_pct')]:
                        weights=f['weight'][ix,None]
                        z,_,rank,_=np.linalg.lstsq(weights*f['J'][ix],weights*dif[:,ix].T,rcond=None)
                        self.assertEqual(rank,4)
                        self.assertAlmostEqual(100*np.expm1(-np.median(z[1])),float(r[tag]),places=7)
                    if split=='T08':
                        self.assertTrue(float(r['heart_pct'])>0>float(r['test_heart_pct']))
                    checked+=1
        self.assertEqual(checked,96)

    def test_margin(self):
        x=np.array([[3.,4.],[-4.,3.]])
        a=t.margin(x,[0,1],(np.array([1.,0.]),))
        self.assertEqual((a['min_pct'],a['median_pct'],a['max_pct']),(60,70,80))

    def test_handoff(self):
        for scope,total in [('H2',688),('TRAIN',679)]:
            blocks=list(t.handoff(scope))
            self.assertEqual(len(blocks),80)
            self.assertEqual(sum(len(b['pairs']) for b in blocks),total)
            for b in blocks:
                self.assertEqual(b['markers'],b['fit'])
                self.assertFalse(set(b['markers']) & set(b['test']+b['embargo']))
                self.assertEqual((b['fs_Hz'],b['freq_kHz']),(20,79.505))
                self.assertTrue(all(b['first_frame']<=i<j<=b['last_frame'] for i,j in b['pairs']))
        with self.assertRaises(ValueError):
            list(t.handoff('TRAIN','GMA'))

    def test_safe_shift(self):
        rows=[r for r in t.read(t.HERE/'effects.csv') if r['detector']=='BP3' and r['scope']=='H2'
              and r['status']=='primary' and r['split_id']!='ALL'
              and r['variant'] not in ('support','trim1','trim10','common3')]
        self.assertEqual(len(rows),7*80)
        for r in rows:
            self.assertTrue(not r['heart_pct'] or float(r['heart_pct'])>0)
            a,=[q for q in rows if q['window_id']==r['window_id'] and q['split_id']==r['split_id']
                and q['variant']=='safe']
            self.assertEqual(a['n'],r['n'])
        self.assertEqual(sum(int(r['heart_flips'] or 0) for r in rows),4)
        ex=[r for r in t.read(t.PRIV/'counterexamples.csv') if r['split_id']!='ALL' and r['scope']=='H2']
        self.assertEqual(len(ex),4)
        self.assertTrue(all(r['series']==t.JUL and r['split_id']=='T02' and
                            float(r['heart_pct'])>0>float(r['shift_heart_pct']) for r in ex))


if __name__=='__main__':
    unittest.main()
