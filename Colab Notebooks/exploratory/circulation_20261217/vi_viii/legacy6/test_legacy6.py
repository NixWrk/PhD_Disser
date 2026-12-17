"""Проверка сохранённых ответов и отказов адаптера. Ни одного запуска поля."""
import csv
from collections import Counter
import json
import unittest
import numpy as np
from .history import HERE, audit, comparison
from .replay import _arm, request6, p
from .verify import incoming


class Legacy(unittest.TestCase):
    def test_limit(self):
        self.assertEqual(comparison("s","c","l",1,"p",.02,0.)["passed"],1)
        self.assertEqual(comparison("s","c","l",1,"p",.020001,0.)["passed"],0)
        self.assertEqual(comparison("s","c","l",1,"p",5.,-10.)["limit_ohm"],.07)

    def test_two_triangles(self):
        x=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float)
        ids,m=_arm(x,np.array([[1,2,3],[1,3,4]]))
        np.testing.assert_array_equal(ids,[1,2,3,4])
        self.assertAlmostEqual(m.sum(),1.e-4)
        np.testing.assert_allclose(x.T@m.sum(1)/m.sum(),[.5,.5,0])
        self.assertTrue(np.linalg.eigvalsh(m).min()>0)

    def test_history(self):
        data=audit()
        self.assertEqual(Counter(x["stage"] for x in data),{"II":7,"III":11,"IV":80,"V":80})
        self.assertTrue(all(x["passed"] for x in data))
        with (HERE/"baseline.csv").open(encoding="utf-8",newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)),[{k:str(v) for k,v in x.items()} for x in data])

    def test_stored(self):
        with (HERE/"geometry.csv").open(encoding="utf-8",newline="") as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len({r["batch"] for r in rows}),8)
        self.assertTrue(all(r["states"]=="9" and float(r["max_area_error_mm2"])<1.e-4 and
                            float(r["max_centre_error_mm"])<1.e-5 for r in rows))
        with (HERE/"control.csv").open(encoding="utf-8",newline="") as stream:
            fail=[r for r in csv.DictReader(stream) if r["passed"]=="0"]
        self.assertEqual([x["lead"] for x in fail],["R100"])
        self.assertAlmostEqual(float(fail[0]["ratio"]),2.0314332954)

    def test_reject(self):
        r=incoming("U1_M_T4_R100_R1_L1_nearest_Q4096")
        for change in (dict(anchor="U2_R1"),dict(confirmed=False),dict(frequency=50000),
                       dict(device="other"),dict(leads=["T4","R200"]),dict(level=2)):
            with self.assertRaises(ValueError):
                request6(dict(r,**change))

    def test_reversed_channel_order(self):
        batch="U1_P_2026-11-19_lying_back_arm_100_R1_L1_nearest_Q1024"
        r=incoming(batch)
        before=p.digest(r)
        q=request6(r)
        self.assertEqual(before,p.digest(r))
        self.assertEqual(q["leads"],["R100","A"])
        self.assertEqual(q["record_id"],r["record_id"])
        self.assertEqual(q["legacy6"]["case"],"U1_A_R100_r1_nearest_L1")
        self.assertEqual(json.loads(p.encode(q)),q)
