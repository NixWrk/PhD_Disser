"""Tests run without new electrical solutions or hidden observations."""
import copy
from pathlib import Path
from unittest import TestCase, main
from types import SimpleNamespace
import tempfile
import json
import sys
import os

import inverse5 as v
from field5 import (Fields, spec, STEPS, SLOTS, conditions, CHECKS, PILOTS, verify_data,
                    changes, np, read, encode, digest, bridge, sha, CT, ROOT, BASES)
from anchor5 import probes, load_anchor
from domain4 import loadmat


def fake(quantities=None):
    rng = np.random.default_rng(1677)
    a = Fields() if quantities is None else quantities
    solutions, sources = {}, {}
    for key,job in a.jobs.items():
        rr = job["rr"]
        name = job["case"]
        leads = a.cases[name]["leads"]
        coeff = {k:rng.normal(size=len(leads))*100 for k in (*SLOTS,*STEPS)}
        for k in STEPS:
            coeff[k+"2"] = coeff[k]*1.001
        coeff["V"] = rng.normal(size=len(leads))
        solutions[key] = ({"input_sha":digest(key.encode())},None,coeff,None)
        y = rng.normal(size=(8 if rr==1 else 2,len(leads)))
        sources[v.group_id((name,rr,job["level"],job["policy"]))] = dict(leads=leads, y=y.tolist())
    return a,solutions,sources


def matlab_example():
    q = dict(system_relative_residual=1.e-13,reciprocity_ohm=0.,right_hand_sides=2,factorizations=1)
    req = dict(id="U1_A_r1_soft_L2",version="fixture",leads=["A"],tests=[])
    t = [[20.,7.],[7.,30.]]
    j = np.zeros((2,2,25))
    j[0,1,:] = j[1,0,:] = np.arange(25)
    ans = dict(T=t,J=j.tolist(),qc=q,input_sha=digest(encode(req)),id=req["id"],version=req["version"],rows=[])
    ref = dict(leads=["A"],anchor_z=[7.],anchor_j=[7.])
    return req,ans,ref


class Gate(TestCase):
    def test_interaction_requires_all_four_terms(self):
        complete = dict.fromkeys(bridge.TERMS, 1.)
        missing = dict(complete)
        missing[bridge.iv.SHAPE] = None
        valid = dict(interaction_mohm="0",interaction_drift_mohm="0.03",interaction_resolved="0")
        blank = dict.fromkeys(valid, "")
        self.assertEqual(bridge.interaction(valid, complete, 4.), (0., 0))
        self.assertEqual(bridge.interaction(blank, missing, 4.), ("", ""))
        for values, terms, total in ((blank,complete,4.),(valid,missing,4.),(valid,complete,6.),
                                     (dict(blank,interaction_resolved="0"),missing,4.),(blank,{},4.)):
            with self.assertRaises(ValueError):
                bridge.interaction(values, terms, total)

    def test_controller_denies_incomplete(self):
        from unittest.mock import patch
        import autonomous5 as auto
        with patch.object(bridge,"status",return_value=False), self.assertRaises(ValueError):
            bridge.ready()
        with patch.object(auto,"stop",return_value=True), self.assertRaises(ValueError):
            auto.wait_for_iv("test",None)

    def test_packets(self):
        import report5 as rep
        solution,ref = {},{}
        cases = v.placements()
        tasks = {j["id"]:j for j in spec()}
        for key,j in tasks.items():
            n = len(cases[j["case"]]["leads"])
            example = matlab_example()[1]
            mat = np.eye(2*n)*5.
            ans = dict(qc=example["qc"],rows=[])
            ans["qc"]["right_hand_sides"]=2*n
            for step in j["tests"]:
                ans["rows"].append(dict(name=step["name"],qc=ans["qc"],T=mat))
            name=v.group_id(tuple(j[k] for k in ("case","rr","level","policy")))
            ref[name]=dict(anchor_z=[0.]*n,anchor_j=[0.]*n)
            cols={k:np.zeros(n) for k in [*STEPS,*(k+"2" for k in STEPS)]}
            solution[key]=(ans,np.zeros(n),cols,np.zeros((n,9)))
        summary=rep.diagnostics(SimpleNamespace(jobs=tasks,cases=cases),solution,ref)
        self.assertEqual(len(summary["finite.csv"]),90)

    def test_derivative_sign_and_scale(self):
        z,cols,_ = verify_data(*matlab_example())
        self.assertEqual(z[0],7.)
        self.assertEqual(cols["A"][0],3000.)
        self.assertEqual(cols["S"][0],4000.)
        self.assertEqual(cols["V"][0],-750.)
        self.assertAlmostEqual(cols["V2"][0],-10000/24)

    def test_reject_changed_reference(self):
        for k in ("anchor_z","anchor_j"):
            req,ans,ref = matlab_example()
            ref[k][0]+=.001
            with self.assertRaises(AssertionError):
                verify_data(req,ans,ref)

    def test_reject_bad_solver(self):
        for k in ("reciprocity_ohm","system_relative_residual"):
            req,ans,ref = matlab_example()
            ans["qc"][k]=1.e-7
            with self.assertRaises(ValueError):
                verify_data(req,ans,ref)

    def test_shape_modes(self):
        for c,h in STEPS.items():
            for sign in (-1,1):
                a,shift=probes(c,sign*h,550.)
                self.assertAlmostEqual(np.linalg.det(a)*550.,550.+(sign*h if c=="V" else 0.))
                self.assertAlmostEqual(np.linalg.norm(shift),h if c in ("x","y","z") else 0.)
        with self.assertRaises(ValueError):
            probes("future",0,550.)

    def test_no_overlapping_tissue(self):
        self.assertEqual(sorted(i for ix in SLOTS.values() for i in ix),[0,1,2,3,4,5,7,8])
        for scale in (.001,.01):
            group = [t for t in changes() if t["name"].endswith("_"+str(scale))]
            self.assertEqual(len(group),7)
            np.testing.assert_array_equal(np.sum([x["step"] for x in group[:-1]],axis=0),group[-1]["step"])

    def test_sequence(self):
        rows=spec()
        self.assertEqual(len(rows),88)
        self.assertEqual(len({t["id"] for t in rows}),88)
        self.assertTrue(all("T3" not in t["case"] for t in rows))
        self.assertEqual(sum(1+len(t["tests"]) for t in rows),124)
        self.assertEqual(len(PILOTS),3)


class Math(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = fake()
        cls.docs = {v.group_id(k):v.protocol(*k,*cls.fixture) for k in v.TRIALS}

    def test_variants(self):
        self.assertEqual(len(self.docs),28)
        schedule = v.design(self.docs)
        self.assertEqual(len(schedule["tasks"]),308)
        self.assertEqual(len(v.q.validate_plan(schedule)),64)
        self.assertEqual(sum(len(v.protocol_stages(k))*len(v.transfer.times(d))*44 for k,d in self.docs.items()),107360)
        for obj in self.docs.values():
            self.assertEqual(set(v.transfer.validate(json.loads(encode(obj)))), {"lung","heart"})
            self.assertEqual(len(obj["setups"]),11)

    def test_no_future_metadata(self):
        obj=copy.deepcopy(self.docs["1_2_nearest_archive"])
        obj["hidden_phase_predictors"]=True
        with self.assertRaises(ValueError):
            v.transfer.validate(obj)
        obj["hidden_phase_predictors"]=False
        obj["proof"]["single_ct"]=v.transfer.anchor_digest(2)
        with self.assertRaises(ValueError):
            v.transfer.validate(obj)

    def test_hidden(self):
        obj=copy.deepcopy(self.docs["2_2_nearest_archive"])
        case="U1_A_T4_R100"
        a=v.estimate(obj,case,0,v.STAGES)
        row=obj["setups"][case]["channels"]["A"]
        row["observations"][0]["y"]-=100.
        row["J"]={k:0. for k in row["J"]}
        b=v.estimate(obj,case,0,v.STAGES)
        for (stage,keep),r in a.items():
            other=b[stage,keep]
            if "A" in keep:
                self.assertEqual(other["status"],"empty")
            else:
                self.assertEqual({k:v for k,v in r.items() if k!="hidden"},
                                 {k:v for k,v in other.items() if k!="hidden"})

    def test_complete_table(self):
        group = "2_2_nearest_archive"
        doc = self.docs[group]
        allrows = []
        for setup in doc["setups"]:
            data = v.products(doc,setup,v.STAGES)
            decoded = json.loads(encode(data))
            v.validate(decoded,doc,setup,v.STAGES)
            allrows.extend(data["rows"])
        self.assertEqual(len(allrows),44*26*2)
        with tempfile.TemporaryDirectory() as tmp:
            check = v.reports(Path(tmp),group,doc,allrows)
            self.assertEqual(len(check),5)
        self.assertTrue(all(t["status"] in ("ok","empty") for t in allrows))

    def test_queue_and_reuse(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)
            (data/"iv").mkdir()
            fields,sol,obs=self.fixture
            p=data/"iv/electrical.json"
            v.write(p,encode(obs))
            v.write(data/"iv/verified.json",encode(dict(tables={p.name:sha(p)})))
            with patch.object(v,"PRIVATE",data),patch.object(v,"OUT",data/"inverse"), \
                    patch.object(v,"TRIALS",[(2,2,"nearest","tissue_half")]):
                result=v.solve(fields,sol)
                self.assertEqual(result["rows"],1232)
                self.assertEqual(v.solve(fields,sol),result)
                self.assertEqual(result["numerical"],0)

    def test_grid(self):
        for rr in (1,2):
            data=loadmat(ROOT/BASES[rr]/"basis.mat")
            self.assertEqual(data["delta"].shape[1:],(2,5))
            self.assertTrue((data["delta"].sum(2)==0.).all())
            self.assertEqual(data["probes"].shape[1:],(33,2))
            self.assertTrue((data["probes"][:,0]==0.).all())
            self.assertTrue(np.all(np.max(abs(data["probes"][:,1:]),axis=0)>0.))

    def test_anchors_match_iv_on_union(self):
        # Audit only. A changed support must not change any occupied tetrahedron.
        def support(path):
            s=loadmat(path/"support.mat")
            pattern=s["G"].tocsr()
            self.assertTrue((np.diff(pattern.indptr)==4).all())
            keys=np.sort(s["nodes"].ravel()[pattern.indices.reshape(-1,3,4)[:,0]],axis=1)
            self.assertEqual(len(np.unique(keys,axis=0)),len(keys))
            return [tuple(map(int,k)) for k in keys]
        plan=read(bridge.INPUT/"plan.json")
        old=bridge.IV/"private/domain"/plan["domain"]
        keys=support(old)
        from domain4 import packet, FULL, RR, RHO
        for rr in (1,2):
            mask=loadmat(old/(packet(rr,RR[rr][0],FULL)+".mat"))
            straight=mask["dsigma"][:,2:4]
            loc=ROOT/BASES[rr]
            test=loadmat(loc/"basis.mat")["delta"]@np.reciprocal(np.array(RHO[4:]))
            expected={k:v for k,v in zip(keys,straight,strict=True) if abs(v).max()>1.e-13}
            calculated={k:v for k,v in zip(support(loc),test,strict=True) if abs(v).max()>1.e-13}
            self.assertTrue(set(expected)==set(calculated))
            self.assertLess(max(abs(v-expected[k]).max() for k,v in calculated.items()),1.e-13)


if __name__=="__main__":
    main(verbosity=2)
