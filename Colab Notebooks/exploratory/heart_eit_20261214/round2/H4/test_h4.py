"""HEIT-R2-H4 regression, identity, perturbation and interface tests."""
import unittest
from collections import defaultdict, Counter
import analysis_h4 as h
import read_h4 as r
import numpy as np

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h7,cls.ws,cls.volts,cls.cuts,cls.blocks,cls.ops=h.get_inputs()
        cls.all=r.cases()
        cls.main=r.main_cases()
        cls.g=list(r.groups(cls.main))

    def test_inventory(self):
        self.assertEqual(len(self.ops),110)
        self.assertEqual(len(self.all),1174)
        self.assertEqual(sum(int(x['groups']) for x in self.all.values()),18634)
        self.assertEqual(sum(int(x['n']) for x in self.all.values()),165390)
        self.assertEqual(len(self.g),80)
        for scope,total in [('H2',688),('TRAIN',679)]:
            main=r.main_cases(scope)
            self.assertEqual(sum(int(a['n']) for a in main.values()),total)
            self.assertEqual(len({x['window_id'] for x in main.values()}),5)
        for a in self.all.values():
            self.assertIn(a['record'],('01','02','04','05','06','08'))
            self.assertEqual(a['method'],'EIT')
            if a['status']=='primary':
                expected=('H','H|L') if a['series']=='EIT_SEP1_M' else ('S','S|H|L')
                self.assertEqual(a['active'],expected[int(a['swap']!='low_fit')])
        self.assertEqual(len(set(x['window_id'] for x in self.all.values())),31)

    def test_block_blindness(self):
        h2,api,*_=self.h7.source()
        for w in self.ws:
            if w['status']!='primary':
                continue
            wid=w['window_id']
            op=self.ops[wid,'primary']
            v=self.volts[w['source_key']]
            for k,(tr,te,drop) in self.cuts.items():
                if k=='P_even':
                    continue
                self.assertEqual((len(tr),len(te),len(drop)),(182,13,13))
                vv=v.copy()
                vv[:,np.r_[te,drop]]=0
                a,b=self.h7.upper(h2,vv[:,tr])
                # BP3 only. Parity is unused for this detector.
                sig=self.h7.streams(api,vv[:,tr],np.ones(182,bool))
                for scope in ('TRAIN','H2'):
                    rr,pp=h.get_block(self.blocks,w,scope,k,'BP3','all')
                    q,z=int(rr[0]['first_frame']),int(rr[0]['last_frame'])
                    if scope=='TRAIN':
                        self.assertEqual((a,b),(q,z))
                    found=self.h7.candidates(api,sig,q,z)['BP3']
                    np.testing.assert_array_equal(pp,[(i,j) for _,i,j,e in found if not e])
                original=self.h7.delta(self.h7.band(v),pp)
                tampered=self.h7.delta(self.h7.band(vv),pp)
                self.assertFalse(tampered[:,te].any())
                x,s,_=h.calc(original,op,op['W'],tr,te)
                y,u,_=h.calc(tampered,op,op['W'],tr,te)
                for m in h.MODELS:
                    np.testing.assert_array_equal(x[m],y[m])
                self.assertTrue(np.all(u['obs']==0))
                self.assertTrue(np.all(s['obs']>0))

    def test_matched_events(self):
        for w in self.ws:
            if w['status']!='primary':
                continue
            for k in self.cuts:
                if k=='P_even':
                    continue
                for scope in ('H2','TRAIN'):
                    events=[]
                    for d in self.h7.DETECTORS:
                        rows,_=h.get_block(self.blocks,w,scope,k,d,'common5')
                        events.append(sorted(int(x['bp3_ordinal']) for x in rows))
                    self.assertTrue(all(x==events[0] for x in events))
                    self.assertEqual(len(events[0]),len(set(events[0])))

    def test_known_signal_and_counterexamples(self):
        for a in self.main.values():
            op=self.ops[a['window_id'],'primary']
            for m,cols in h.MODELS.items():
                truth=np.diag([.01,-.02,0,.03,-.04])[cols]
                y=truth@op['J_log_rho'].T
                for tr,te,_ in self.cuts.values():
                    x,_,_=h.calc(y,op,op['W'],tr,te)
                    for key in (m,'11','probe'):
                        np.testing.assert_allclose(x[key],truth,atol=2e-14)
        for null in ['H','F']:
            rows=r.cases(kind='zero'+null)
            exact=[x for x in rows.values() if x['swap']=='match']
            self.assertEqual(len(exact),10)
            self.assertTrue(max(float(x['E11']) for x in exact)<1e-9)
            swaps=[x for x in rows.values() if x['swap']!='match']
            self.assertTrue(any(float(x[null+'1'])>0 for x in swaps))
            self.assertTrue(any(float(x[null+'1'])<0 for x in swaps))

    def test_scores(self):
        for a in self.all.values():
            for prefix in ('','w'):
                q=lambda k:float(a[prefix+k])
                self.assertAlmostEqual(q('I'),q('H1')-q('H0'),places=8)
                self.assertAlmostEqual(q('I'),q('F1')-q('F0'),places=8)
                if a['weight']=='unit':
                    self.assertAlmostEqual(q('E11'),float(a['E11']),places=8)
            for m in h.MODELS:
                self.assertAlmostEqual(float(a['E'+m]),100*float(a['e'+m+'_uV'])/float(a['obs_uV']),places=8)
        self.assertEqual(sum(x['split_id']=='T08' and float(x['H11_pct'])>0>float(x['Hprobe_pct'])
                             and float(x['H1'])<0 and float(x['F1'])<0 for x in self.g),5)
        self.assertEqual(sum(int(a['H_opposite']) for a in self.main.values()),17)
        self.assertEqual(sum(int(a['F_opposite']) for a in self.main.values()),10)

    def test_interface(self):
        with self.assertRaises(KeyError):
            r.cases(record='2')
        with self.assertRaises(KeyError):
            list(r.groups(['../']))
        rows=defaultdict(list)
        counts=Counter()
        for b in r.pairs(self.all):
            cid=b['case_id']
            counts[cid]+=1
            a=self.all[cid]
            if a['kind']!='real':
                self.assertEqual(float(b['truth'+a['kind'][-1]]),0.)
            if cid in self.main:
                self.assertEqual(b['pair_id'],':'.join([a['window_id'],'H2',b['split_id'],'BP3',b['ordinal']]))
                rows[cid].append(b)
        for cid,p in rows.items():
            a=self.main[cid]
            self.assertEqual(len(set(x['pair_id'] for x in p)),len(p))
            for t in 'SHLF':
                med=np.median([float(x[t+'11']) for x in p])
                self.assertAlmostEqual(np.expm1(med)*100,float(a[t+'11_pct']),places=9)
                self.assertAlmostEqual(np.expm1(med)*p[0]['rho_'+t],float(a[t+'11_ohm_m']),places=9)
            self.assertAlmostEqual(float(a['E11']),100*np.sqrt(sum(float(x['e11']) for x in p)/
                                                            sum(float(x['obs']) for x in p)),places=9)
        self.assertEqual(sum(counts.values()),165390)
if __name__=='__main__':
    unittest.main()

