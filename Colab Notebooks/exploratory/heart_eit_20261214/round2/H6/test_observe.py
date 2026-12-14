"""Independent checks against exported unrounded operators, not rounded report values."""
import csv
import json
import unittest
from itertools import product

import numpy as np

from inverse import projection, interval, diameter
from sources import HERE, PRIVATE, SERIES, limits


def read(key):
    return json.loads((PRIVATE/(key+".json")).read_text(encoding="utf-8"))


class TestObservable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ops = read("operators")
        cls.rec = {r["key"]: r for r in read("records")}
        with (HERE/"observable.csv").open(encoding="utf-8-sig") as file:
            cls.rows = list(csv.DictReader(file))
        cls.meta = {r["private_key"]: r for r in cls.rows if float(r["tolerance_mohm"]) == 0}

    def test_roles_and_windows(self):
        self.assertEqual(len(self.rows), 784)
        self.assertEqual(len(self.ops), 196)
        self.assertEqual(self.ops.keys(), self.meta.keys())
        self.assertEqual(len(self.rec), 12)
        self.assertEqual(len(read("beats")), 89)
        for series, channel, counts in [(SERIES["У1"], 1, [9,7]),(SERIES["У3"], 2, [5,2])]:
            group = [r for r in self.rec.values() if r["series"] == series]
            self.assertEqual(sorted(r["file"] for r in group), ["01","04","04","05","06","07"])
            self.assertEqual([r["n"] for r in group if r["state"]=="deep"], counts)
            for r in group:
                pk = np.array(r["qrs_ms"])
                self.assertEqual(r["T_channel"], channel)
                self.assertTrue(pk[0]>=r["first_ms"] and pk[-1]<r["stop_ms"] and np.all(np.diff(pk)>0))
                np.testing.assert_allclose(np.mean(r["contrasts_mohm"],axis=0),r["mean_mohm"])
                self.assertEqual(len(pk), r["n"]+1)

    def test_all_beat_witnesses(self):
        beats = read("beats")
        counts = {s:0 for s in SERIES.values()}
        for key,r in self.meta.items():
            if not r["n_exact_beats"]:
                continue
            op = self.ops[key]
            J, box = np.array(op["design"]), np.array(op["box"])
            rec = self.rec[r["key"]]
            group = [v for v in beats if v["key"]==r["key"]]
            self.assertEqual([v["index"] for v in group],list(range(rec["n"])))
            passed = [v for v in group if v["exact"] is not None]
            self.assertEqual(len(passed),int(r["n_exact_beats"]))
            self.assertEqual(len(passed),int(r["n_full_beats"]))
            counts[r["series"]] += len(passed)
            for v in passed:
                pair = v["exact"]
                y = rec["contrasts_mohm"][v["index"]]
                for side in ("low","high"):
                    x = np.array(pair["x_"+side])
                    self.assertTrue(np.all(x>=box[:,0]-1e-10) and np.all(x<=box[:,1]+1e-10))
                    np.testing.assert_allclose(1000*J@x,y,rtol=0,atol=1.e-7)
                self.assertAlmostEqual(pair["x_high"][3]-pair["x_low"][3],.01)
                if r["series"]==SERIES["У3"]:
                    self.assertIn(r["file"],("01","05"))
        self.assertEqual(counts,{"EIT_JUL_L":48,"EIT_SEP1_M":4})

    def test_svd_independent_pseudoinverse(self):
        for op in self.ops.values():
            A, D = np.array(op["design"]), np.array(op["scale"])
            B = A*D
            P = np.linalg.pinv(B)@B
            for field in ("projection_c","projection_parameter"):
                p = op[field]
                f, row, null = map(np.array,(p["f"],p["row"],p["null"]))
                np.testing.assert_allclose(P@f,row,rtol=0,atol=5e-12)
                np.testing.assert_allclose(f-row,null,atol=1e-14)
                np.testing.assert_allclose(B@null,0,atol=1e-13)
                self.assertLess(abs(row@null),1e-13)
                self.assertEqual(np.linalg.matrix_rank(B),p["rank"])

    def test_all_certificates_and_intervals(self):
        limits_all = np.array(limits.bounds("primary"))
        for key, op in self.ops.items():
            r = self.meta[key]
            A, W, box = map(np.array,(op["design"],op["mix"],op["box"]))
            np.testing.assert_allclose(W@op["source_matrix"], A, atol=1e-12)
            h = 3 if r["target"]=="H" else 4
            self.assertEqual(A.shape[1],5 if r["shape"]=="sphere" else 4)
            self.assertAlmostEqual(op["target_coefficient"],op["source_matrix"][0][h])
            previous = {}
            for eps in (0.,.01,1.,5.):
                runs = op["runs"][str(eps)]
                is_data = r["key"] in self.rec
                expected = is_data and float(r["floor_mohm"])<=eps+1e-7
                self.assertEqual(runs["conditional"] is not None,expected)
                for mode, pair in runs.items():
                    if pair is None:
                        continue
                    if mode == "conditional":
                        np.testing.assert_allclose(pair["y_mohm"],W@self.rec[r["key"]]["mean_mohm"])
                        self.assertLessEqual(pair["width"],runs["structural"]["width"]+1.e-10)
                    self.assertGreaterEqual(pair["width"],previous.get(mode,0)-1e-10)
                    previous[mode] = pair["width"]
                    for side in ("low","high"):
                        x = np.array(pair["x_"+side])
                        self.assertTrue(np.all(x>=box[:,0]-1e-10) and np.all(x<=box[:,1]+1e-10))
                        err = abs(1000*A@x-pair["y_mohm"])
                        self.assertTrue(np.all(err<=eps*abs(W).sum(axis=1)+1e-7))
                        self.assertAlmostEqual(pair["c_"+side+"_ohm"],x[h]*op["target_coefficient"])
                        rho = np.array(pair["rho_"+side])
                        self.assertTrue(np.all(rho>=limits_all[:,0]-1e-10) and np.all(rho<=limits_all[:,1]+1e-10))
                        np.testing.assert_allclose(np.log(rho/op["rho"])[[0,1,4,3]],x[:4],atol=1e-14)
                        if r["deep_bound"]=="1":
                            self.assertGreaterEqual(rho[1],limits.anchor[1]-1e-10)

    def test_deep_holds_and_dual_bound(self):
        seen = []
        for key,r in self.meta.items():
            if (r["state"],r["method"],r["reference"],r["deep_bound"],r["scale"]) != (
                    "deep","pair","anchor4096","1","uniform"):
                continue
            op = self.ops[key]
            J = np.array(op["design"])
            y = np.array(self.rec[r["key"]]["mean_mohm"])
            u = np.array([-J[1,0]/J[0,0],1.])
            vertex = np.array(list(product(*op["box"])))
            values = 1000*vertex@J.T@u
            dual = max(0.,min(values)-u@y,u@y-max(values))/abs(u).sum()
            self.assertAlmostEqual(dual,float(r["floor_mohm"]),places=7)
            seen.append(dual)
            run = op["runs"]["0.0"]
            self.assertAlmostEqual(run["structural"]["width"],.01)
            if r["series"]==SERIES["У1"]:
                self.assertAlmostEqual(run["conditional"]["width"],.01)
            else:
                self.assertIsNone(run["conditional"])
                self.assertIsNone(op["runs"]["5.0"]["conditional"])
        np.testing.assert_allclose(sorted(seen),[0,0,58.244041826,72.785653568],atol=1e-7,rtol=0)

    def test_coefficients_and_geometry(self):
        for key,r in self.meta.items():
            if r["state"]!="deep" or r["method"] not in ("printed_example","derived_example","soft"):
                continue
            op = self.ops[key]
            k = -op["mix"][0][1]
            if r["method"]=="soft":
                if r["shape"]=="ct":
                    self.assertAlmostEqual(op["design"][0][0],0.)
                else:
                    self.assertLess(float(r["single_H_or_V_fraction"]),0)
            else:
                self.assertAlmostEqual(k,5/6 if r["method"]=="printed_example" else 6/5)
            self.assertAlmostEqual(float(r["single_noise"]),np.hypot(1,k))
            self.assertAlmostEqual(float(r["single_SNR"]),abs(float(r["single_H_or_V_fraction"]))/np.hypot(1,k))

    def test_design_precision_via_inverse(self):
        # If d_h = span_h and the maximising signs of the inverse row yield an
        # admissible d, the infinity bound is sharp without linear programming.
        verified = 0
        for key,r in self.meta.items():
            if r["state"]!="scenario":
                continue
            op = self.ops[key]
            self.assertEqual(r["status"],"design_only")
            A = np.array(op["design"])
            if A.shape==(4,4):
                inverse = np.linalg.inv(1000*A)
                spans = np.diff(op["box"],axis=1).ravel()
                epsilon = spans[3]/(2*abs(inverse[3]).sum())
                delta = inverse@np.sign(inverse[3])*2*epsilon
                self.assertTrue(np.all(abs(delta)<=spans+1e-10))
                self.assertAlmostEqual(epsilon,float(r["full_width_from_mohm"]),places=9)
                verified += 1
            elif r["method"]=="ideal":
                self.assertAlmostEqual(float(r["fraction_null"]),0.)
                self.assertGreater(float(r["full_width_from_mohm"]),1.)
            else:
                self.assertAlmostEqual(float(r["diameter_parameter"]),.01)
        self.assertEqual(verified,4)

    def test_zero_sensitivity_and_scaled_examples(self):
        A = np.array([[1.,0.],[2.,0.]])
        D = np.array([.01,1.])
        box = np.c_[-D,D]
        self.assertIsNone(projection(A,D,np.zeros(2))["row_ratio"])
        e = np.array([0.,1.])
        self.assertAlmostEqual(projection(A,D,e)["null_ratio"],1)
        self.assertAlmostEqual(diameter(A,D,box,e,0,np.ones(2))["width"],2)
        result = interval(np.eye(2),D,box,e,np.array([0.,1.]),.1,np.ones(2))
        self.assertAlmostEqual(result["width"],.0002)


if __name__=="__main__":
    unittest.main()
