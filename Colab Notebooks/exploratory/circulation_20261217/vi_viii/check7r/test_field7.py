"""Проверка фактического декодера field7 на заданных числах. Из каталога vi_viii."""
import os
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import test_prepare as sample
else:
    import test_prepare as sample


class InterfaceTests(unittest.TestCase):
    def test_field_decoder(self):
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT"):
            os.environ[name] = "1"
        import sys
        sys.path.insert(0, str(sample.c.BASE))
        from field7.runner import decode

        sample.c.PRIVATE.mkdir(exist_ok=True)
        for expanded, shift, points in ((False, 0., 4096), (True, 0., 4096), (True, .005, 1024)):
            with tempfile.TemporaryDirectory(dir=sample.c.PRIVATE) as tmp:
                root = Path(tmp)
                parent, vi, ctx = sample.synthetic(root, expanded, points, shift)
                source = (vi[0], {"rows": [{"T": vi[2]}]}, {"response": vi[1]})
                reference = None
                for group in ("real", "approx"):
                    folder = root/"fixture"/group
                    q, _ = sample.c.read(folder/"request.json")
                    r, rh = sample.c.read(folder/"response.json")
                    # Выход декодера из соседнего модуля читаем без изменения его полей.
                    a = decode(q, r, source, rh, reference)
                    sample.dump(folder/"accepted.json", a)
                    reference = r["rows"][int(expanded)]["T"]
                log, issues = [], []
                real, approx = sample.prepare.package(root, parent, vi, ctx, sample.FRAGMENT,
                                                      sample.EXPECTED, log.append, issues.append)
                self.assertEqual([r["status"] for r in log], ["accepted", "accepted"],
                                 [x for x in issues if x["stage"] != "geometry"])
                rows = list(sample.contrast.contrasts(sample.FRAGMENT, real, approx, "X"))
                self.assertEqual(len(rows), 6)
                self.assertAlmostEqual(next(x for x in rows if x["variant"] == "native_V")
                                       ["error_mohm"], -5.)
