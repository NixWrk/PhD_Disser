"""Fast checks on the de-identified record and negative tests of mesh checks."""
import hashlib
import unittest

import numpy as np

from verify import CEM_SOURCE, ORDER, RESULT, mesh, read, source_identity, stable_record


class ResultTest(unittest.TestCase):
    def test_snapshot(self):
        report = read(RESULT)
        self.assertEqual(report["registry_sha256"],
                         "f7ed7d5fde5538955cd4b5394688c74d9bc2895d72a49fe7a7d658237610715c")
        self.assertFalse(report["solver_run"] or report["independent_anatomical_validation"])
        self.assertEqual(report["version"], "2.18.0")
        expected = {"У1": ("v5", 494051, 2266380, 20, 8, 24),
                    "У2": ("v2", 626347, 2937524, 32, 14, 28),
                    "У3": ("v4", 471982, 2178607, 20, 8, 31)}
        self.assertEqual(set(report["cases"]), set(expected))
        for name, row in report["cases"].items():
            c = row["contacts"]
            self.assertEqual((row["pipeline"], row["nodes"], row["tetrahedra"], c["catalog"],
                              c["scenarios"], row["masks"]["body_xor_voxels"]), expected[name])
            self.assertGreater(row["min_volume_mm3"], 0)
            self.assertGreater(c["area_mm2"][0], 0.88 * np.pi * 2.5**2)
            self.assertLess(c["area_mm2"][1], 1.12 * np.pi * 2.5**2)
            self.assertLess(c["max_centroid_offset_mm"], 1.)
            for size in ("1024", "4096"):
                check = row["fractions"][size]
                self.assertGreaterEqual(check["sampled_cells"], 16)
                self.assertEqual(len(check["volume_ml"]), len(ORDER))
                self.assertAlmostEqual(sum(check["volume_ml"]), row["volume_ml"], places=4)
                self.assertGreater(check["outside_ct_ml"], 0)
            files = row["kernel_check"]["files"]
            self.assertEqual(len(files), row["kernel_check"]["total"])
            self.assertEqual(len(files), 10)
            self.assertEqual(files["trkg4_local_exact_patches.m"]["passport_eol"], "CRLF")
            cem = files[CEM_SOURCE]
            self.assertEqual((cem["passport_eol"], cem["passport_bytes"]), ("mixed_final_CRLF", 1034))
            self.assertEqual(cem["passport_raw_sha256"],
                             "2978a228cb3324ceaa3deea26914238c8b97f2a70643b6492dbef5d78eea9bf8")
            self.assertEqual(cem["lf_sha256"],
                             "ea140968f9ca932136838f4d8162b137044d505f4b4dba70bffc92bf612536db")
            for entry in files.values():
                self.assertRegex(entry["working_raw_sha256"], "^[0-9a-f]{64}$")
        self.assertEqual(sum(r["contacts"]["occurrences"] for r in report["cases"].values()), 416)
        for marker in (":\\", ":/", "source_passport", "subject_alias", "Users/", "Users\\"):
            self.assertNotIn(marker, RESULT.read_text(encoding="utf-8"))

    def test_eol_portability(self):
        lf = b"function y=f(x)\ny=x+1;\nend\n"
        crlf = lf.replace(b"\n", b"\r\n")
        mixed = lf[:-1] + b"\r\n"
        for original in (lf, crlf, mixed):
            expected = hashlib.sha256(original).hexdigest()
            snapshots = []
            for raw in (lf, crlf, mixed):
                entry = source_identity(CEM_SOURCE, raw, expected)
                self.assertEqual(entry["working_raw_sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(entry["lf_sha256"], hashlib.sha256(lf).hexdigest())
                record = {"cases": {"test": {"kernel_check": {"files": {CEM_SOURCE: entry}}}}}
                snapshots.append(stable_record(record))
            self.assertEqual(snapshots[0], snapshots[1])
            self.assertEqual(snapshots[0], snapshots[2])
            for altered in (lf.replace(b"+1", b"-1"), lf[:-1], lf + b" ", lf.replace(b"\n", b"\r")):
                with self.assertRaises(ValueError):
                    source_identity(CEM_SOURCE, altered, expected)

    def test_inverted_element_and_boundary(self):
        data = dict(nodes_mm=np.vstack([np.zeros(3), np.eye(3)]), elems=np.array([[1, 2, 3, 4]]),
                    boundary=np.array([[2, 3, 4], [1, 4, 3], [1, 2, 4], [1, 3, 2]]))
        qc = dict(nodes=4, tetrahedra=1, passed=True, matrix_index_base=1,
                  coordinate_frame="LPS", units="mm", volume_ml=1 / 6000)

        def run():
            spec = {key: dict(shape=list(x.shape), sha256=hashlib.sha256(x.tobytes()).hexdigest())
                    for key, x in data.items()}
            return mesh(data, qc, {"mesh_arrays": spec})

        self.assertAlmostEqual(run()[-1][0], 1 / 6)
        data["boundary"][0] = [2, 4, 3]
        with self.assertRaisesRegex(ValueError, "winding"):
            run()
        data["elems"][0] = [2, 1, 3, 4]
        with self.assertRaisesRegex(ValueError, "tetrahedron volume"):
            run()


if __name__ == "__main__":
    unittest.main()
