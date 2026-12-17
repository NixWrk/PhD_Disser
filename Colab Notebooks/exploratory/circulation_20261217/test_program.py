"""Regression tests for the portable tables. No data folders, network or field solver."""
from pathlib import Path
from unittest import TestCase, main
from collections import Counter
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.stats import binom
import sample

ROOT=Path(__file__).resolve().parent

def frame(name,**kw):
    return pd.read_csv(ROOT/name,**kw)

class Design(TestCase):
    def test_population(self):
        rows=frame("sample.csv")
        self.assertEqual(len(rows),8)
        for t in rows.itertuples():
            n=np.arange(1,t.n+1)
            # Direct survival sums over all success thresholds, including all smaller samples.
            r=np.arange(0,t.n+1)[:,None]
            admissible=(binom.sf(r-1,n,t.null)<=t.alpha)&(binom.sf(r-1,n,t.alternative)>=t.target_power)
            self.assertFalse(admissible[:,:-1].any())
            self.assertEqual(np.flatnonzero(admissible[:,-1])[0],t.success_at_least)
            self.assertAlmostEqual(binom.sf(t.success_at_least-1,t.n,t.alternative),t.power)
            self.assertAlmostEqual(binom.sf(t.success_at_least-1,t.n,t.null),t.size)
        with self.assertRaises(ValueError):
            sample.minimum(.90,.90)
        with self.assertRaises(ValueError):
            sample.minimum(.90,.97,limit=75)

    def test_scope(self):
        g=frame("coverage.csv")
        s=frame("records.csv",dtype=str,keep_default_na=False)
        self.assertEqual((len(g),len(s),g.lead.nunique()),(78,58,26))
        self.assertFalse(s.duplicated(["person","date","posture","record"]).any())
        self.assertFalse(g.duplicated(["person","lead"]).any())
        self.assertEqual(g[g.records>0].groupby("person").size().to_dict(),{"U1":14,"U2":25,"U3":5})
        self.assertEqual((g.in_sheet.sum(),g.conditional.sum(),g.series_V_single.sum()),(30,1,4))
        for t in g.itertuples():
            rows=s[s.person==t.person][["BEI1","BEI2"]]
            self.assertEqual((rows==t.lead).to_numpy().sum(),t.records)
            self.assertEqual((rows==t.lead+"?").to_numpy().sum(),t.conditional)
        self.assertEqual(set(g[g.person=="U3"].frames),{0})
        self.assertEqual(list(g[g.status=="cut"].lead),["T3"])

    def test_slopes(self):
        s=frame("sensitivity.csv")
        k=["setup","rr","grid","policy","lead","term"]
        self.assertEqual(len(s),2240)
        self.assertFalse(s.duplicated(k).any())
        self.assertTrue((s.groupby(k[:-1]).size()==14).all())
        np.testing.assert_allclose(s.slope*s.step,s.tangent_mohm,rtol=1.e-9)
        r=s.dropna(subset=["rho_ohm_m"])
        self.assertEqual(len(r),640)
        np.testing.assert_allclose(r.slope/r.rho_ohm_m,r.slope_per_ohm_m,rtol=1.e-9)
        a=frame("anchors.csv").set_index(["lead","term"]).sort_index()
        self.assertEqual((len(a),a.flip_anchor.sum()),(56,4))
        self.assertTrue(((a.slope_1*a.slope_2<0)==a.flip_anchor).all())
        b=s[(s.setup=="U1_"+s.lead)&(s.grid==2)]
        for rr in (1,2):
            c=b[(b.rr==rr)&(b.policy=="nearest")].set_index(["lead","term"]).sort_index()
            pd.testing.assert_series_equal(c.slope,a[f"slope_{rr}"],check_names=False)
        q=a.xs("V",level="term")
        self.assertAlmostEqual(q.loc["T4","slope_1"]/q.loc["T4","slope_2"],28.9,places=1)
        self.assertLess(q.loc["T4","slope_2"],q.loc["A","slope_2"])
        other=b[(b.term=="V")&(b.rr==2)&(b.policy=="soft")].set_index("lead")
        self.assertGreater(other.loc["T4","slope_x2"],other.loc["A","slope_x2"])

    def test_time(self):
        d=frame("timing_demo.csv")
        self.assertEqual(len(d),112)
        self.assertFalse(d.duplicated(["rr","setup","observed","lags"]).any())
        common=d[d.lags=="common"]
        self.assertTrue((common["rank"]==common["count"]).all())
        known=d[(d.lags=="known")&(d["count"]>=2)]
        self.assertEqual(len(known),16)
        self.assertTrue((known["rank"]==4).all())
        self.assertLess(known.amplitude_error.max(),1.e-9)
        tick=d[(d.lags=="one_tick")&(d["count"]>=2)]
        self.assertEqual(tick.bounded_edge.sum(),16)
        # Reconstruct the example independently using the cosine addition formula and TRF.
        example=tick[(tick.rr==1)&(tick.observed=="A+R200")].squeeze()
        s=frame("sensitivity.csv")
        sub=s[(s.setup=="U1_A_T4_R200")&(s.rr==1)&(s.grid==2)&(s.policy=="nearest")]
        B=sub.pivot(index="lead",columns="term",values="slope").loc[
             ["A","R200","T4"],["V","z","S","F"]].to_numpy()*[6,.5,-.001,-.001]
        def design(lag):
            t=np.pi*np.arange(80)[:,None]/40
            f=np.pi*np.array([0,0,lag,16])/40
            waves=-.5*(np.cos(t)*np.cos(f)+np.sin(t)*np.sin(f))
            return np.vstack([v*waves for v in B])
        y=design(8)@[.6,.7,.5,.4]
        X=design(9)
        fit=lsq_linear(X[:160],y[:160],bounds=(-1,1),method="trf",tol=1.e-13)
        self.assertTrue(fit.success)
        self.assertAlmostEqual(fit.x[0],-1,places=7)
        err=(X@fit.x-y)**2
        self.assertAlmostEqual(np.sqrt(err[:160].mean()),example.bounded_rms)
        self.assertAlmostEqual(np.sqrt(err[160:].mean()),example.bounded_hidden)

    def test_references(self):
        lib=frame("library.csv",keep_default_na=False)
        choices=frame("selection.psv",sep="|")
        self.assertEqual((len(lib),lib.key.nunique(),(lib.tier==0).sum()),(79,79,68))
        self.assertEqual(Counter(choices.iloc[:,0].str.split().explode()),Counter(lib.key))
        self.assertEqual(lib[lib.doi!=""].doi.duplicated().sum(),4)
        src=frame("catalogue.csv",dtype=str,keep_default_na=False)
        self.assertFalse(src.duplicated(["source","identifier"]).any())
        self.assertEqual(len(src),2193)
        self.assertEqual((src.pubmed_record=="1").sum(),2073)
        self.assertEqual((src.has_abstract=="1").sum(),2056)
        self.assertEqual((src.tags!="").sum(),1028)
        subset=frame("tissue.psv",sep="|").PMID.str.split().explode()
        self.assertEqual((len(subset),subset.nunique()),(65,65))
        target=set(src[src.tags.str.contains("pulse_tissue")].identifier)
        self.assertEqual(len(target),58)
        self.assertTrue(target<=set(subset)<=set(src[src.source=="MED"].identifier))
        labels=Counter(src.queries.str.split().explode())
        for t in frame("queries.csv").itertuples():
            self.assertEqual(labels[t.topic],t.retrieved)
            self.assertEqual(t.retrieved,t.hit_count)
        for t in frame("supplement.csv").itertuples():
            self.assertEqual(labels[t.topic],t.hits)
        tags=Counter(src.tags.str.split().explode().dropna())
        tags["abstract"]=(src.has_abstract=="1").sum()
        self.assertEqual(dict(tags),frame("abstracts.csv").set_index("tag").rows.to_dict())
        follow=frame("spatial.csv",dtype=str)
        ids=set(src.loc[src.source=="MED","identifier"])
        self.assertEqual(set(follow.pmid)-ids,{"38064730","28099167"})
        self.assertEqual(set(follow.pmid)&ids,{"22900831"})
        self.assertTrue(((follow.in_initial_list=="1")==follow.pmid.isin(ids)).all())

if __name__=="__main__":
    main()
