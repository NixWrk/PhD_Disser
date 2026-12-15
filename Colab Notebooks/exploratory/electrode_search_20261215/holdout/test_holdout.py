"""No private inputs needed. Synthetic amplitudes below test code, never the study."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from metrics import lag, sign_hit
import predict
from records import IDS, PRIVATE, cycles, read, select
from score import verify


def fixture():
    rng = np.random.default_rng(312)
    labels = {k: {"windows":{"main":{"status":"candidate"}}, "base_arm_ohm":50.} for k in IDS}
    arm = {k+"_"+band: rng.normal(size=(5,200,3)) for k in IDS for band in predict.BANDS}
    return labels, arm


def external_spec():
    return dict(instrument="Scorpion v2", frequency_hz=100000, participant="U2",
                date="2026-10-05", quantity="J_BEI2/J_BEI1", source="synthetic test only",
                independent_of_held_out=True, source_sha256="a"*64,
                ratios=dict(zip(IDS, [-1., 0., 1., 2., -2., .1])))


class HoldoutTest(unittest.TestCase):
    def test_strict_five_and_recovery(self):
        labels, arm = fixture()
        for test in IDS:
            calls = []
            def read_one(key):
                self.assertNotEqual(key,test)
                calls.append(key)
                return {b:-.25*arm[key+"_"+b][:,:,0] for b in predict.BANDS}
            out, info = predict.predict_fold(test,labels,arm,read_one)
            self.assertEqual(calls, [k for k in IDS if k!=test])
            self.assertEqual(list(info["train"]), calls)
            for tag in ("constant","normalized","linear"):
                np.testing.assert_allclose(out["main_"+tag+"_pred"],
                    -.25*np.median(arm[test+"_main"][:,:,0],axis=0),atol=1e-12)
            np.testing.assert_array_equal(out["main_zero_pred"],np.zeros(200))

    def test_not_enough(self):
        labels, arm = fixture()
        labels["016"]["windows"]["main"]["status"] = "too_few"
        for test in ("012","016"):
            out, info = predict.predict_fold(test, labels, arm, self.fail)
            self.assertEqual(out, {})
            self.assertEqual(info["unavailable"], ["016"])
        with self.assertRaises(ValueError):
            cycles(np.zeros(5000), [[i*1000,(i+1)*1000] for i in range(4)])

    def test_marker_rejection_does_not_join_intervals(self):
        r = np.arange(1000,8000,1000)
        trace = np.zeros(9000)
        trace[r] = 1.
        trace[r[2]] = .1
        w = select(np.ones_like(trace), trace, r, r, 1000, 8000)
        self.assertEqual(w["accepted"], [[1000,2000],[4000,5000],[5000,6000],[6000,7000]])
        self.assertEqual(w["status"],"too_few")

    def test_lag_orientation_and_zero(self):
        x = np.zeros(200)
        x[50:52] = [1., -1.]
        y = np.roll(x, 14)
        self.assertEqual(lag(x,y,1000)[0],70)
        self.assertEqual(lag(y,x,1000)[0],-70)
        self.assertIsNone(lag(x*0,y,1000)[0])
        self.assertIsNone(sign_hit(0,-1))

    def test_ratio_validation(self):
        spec = external_spec()
        for key,bad in [("quantity","J_BEI1/J_BEI2"), ("participant","U1"), ("frequency_hz",50000),
                        ("independent_of_held_out", False), ("ratios", {"012":1}),
                        ("ratios", {**spec["ratios"], "012":float("nan")})]:
            with self.assertRaises(ValueError):
                predict.validate_external({**spec,key:bad})

    def test_external_seal_without_target_access_and_tamper(self):
        labels, arm = fixture()
        PRIVATE.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp, patch.object(predict,"PRIVATE",Path(tmp)):
            root = Path(tmp)/"labels"
            root.mkdir()
            predict.save(root/"labels.json",dict(records=labels,code=predict.hashes(predict.CODES)))
            predict.archive(root/"arms.npz",arm)
            predict.save(root/"arm_lock.json",predict.hashes(root.glob("*")))
            config = Path(tmp)/"ratios.json"
            predict.save(config,external_spec())
            with patch.object(predict,"fields",side_effect=AssertionError("access to raw file")):
                predict.seal("labels","external",config)
            path, manifest, _, _ = verify("external")
            self.assertEqual(manifest["external"], read(config))
            for k, ratio in external_spec()["ratios"].items():
                data = predict.load_arrays(path/(k+".npz"))
                np.testing.assert_allclose(data["main_external_pred"],
                                           np.median(arm[k+"_main"][:,:,0],axis=0)*ratio)
            with (path/"017.npz").open("ab") as f:
                f.write(b"test")
            with self.assertRaisesRegex(ValueError, "changed forecast"):
                verify("external")


if __name__ == "__main__":
    unittest.main()
