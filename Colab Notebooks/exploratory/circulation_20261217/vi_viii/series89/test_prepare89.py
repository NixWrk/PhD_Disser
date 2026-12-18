import unittest
import numpy as np
from prepare89 import check_cells, effects_mohm, audit


def record(i):
    return dict(subject="U1",rr=1,frame=10,set_id="test",record_id=None,lead="test",
                level=2,points=4096,policy="soft",case="x",law="fricke",device="Scorpion",
                frequency_hz=100000,origin="simulation",reference_sha="a"*64,mask=i,
                z_ohm=50.+.01*(i&1)-.02*bool(i&2)+.003*((i&19)==19))


class Factorial(unittest.TestCase):
    def test_interaction(self):
        e=check_cells([record(i) for i in reversed(range(32))])
        ref=np.zeros(32)
        ref[[1,2,19]]=[10,-20,3]
        np.testing.assert_allclose(e,ref,atol=1.e-9)
        np.testing.assert_allclose(effects_mohm([record(i)["z_ohm"] for i in range(16)]),
                                   ref[:16],atol=1.e-9)

    def test_refusals(self):
        for bad in [dict(device="x"),dict(mask=1),dict(record_id="other"),dict(frame=11),
                    dict(z_ohm=float("nan")),dict(reference_sha="b"*64),dict(lead="y")]:
            rows=[record(i) for i in range(32)]
            rows[0].update(bad)
            with self.assertRaises(ValueError):
                check_cells(rows)
        with self.assertRaises(ValueError):
            check_cells([record(i) for i in range(31)])

    def test_vectors(self):
        x=np.arange(128,dtype=float).reshape(32,4)
        np.testing.assert_array_equal(effects_mohm(x).sum(axis=0),1000*(x[-1]-x[0]))


if __name__=="__main__":
    unittest.main()
