"""Проверки математики и протокола VI. Решатель не вызывается."""
from copy import deepcopy
import csv
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from scipy.io import savemat
from scipy.sparse import csc_matrix

import kernel as k
import protocol6 as p


def example():
    return [dict(step_ml=h, target_ml=200+h, reasons=[], exact_ml=[0, 0, 0, 200+h, 0, 0],
                 integrations=[dict(points=q, ml=200+h, drift_mm=0, bone=0, outside=0)
                               for q in p.POINTS]) for h in p.STEPS]


def contacts(n=1):
    return dict(subject="U1", level=1, device="Scorpion", frequency=100000, record_id=None,
                verified=True, shown=True, approved=True, mesh_sha="synthetic",
                leads=[f"test{i}" for i in range(n)],
                ports=np.kron(np.eye(n, dtype=int), [[1, 0], [0, 1], [0, -1], [-1, 0]]).tolist())


def synthetic_pads(terminal):
    pads = dict(terminal=terminal, zc=.01, area_mm2=np.full(len(terminal), 20.))
    for i in range(1, len(terminal)+1):
        pads[f"nodes{i}"] = np.arange(3*i-2, 3*i+1)
        pads[f"mass{i}"] = (np.ones((3, 3))+np.eye(3))/12*.002
    return pads


class Math(unittest.TestCase):
    def test_projection(self):
        from geometry6 import project
        # Один воксель на стыке мягких тканей и кости.
        labels = np.array([0, 2], dtype=np.uint8).reshape(2, 1, 1)
        mask = np.ones((1, 1, 1), dtype=np.uint8)
        trans = np.eye(4)
        trans[0, 3] = .25
        np.testing.assert_allclose(project(mask, trans, labels), [.75, 0, .25, 0, 0, 0])
        trans[0, 3] = -.125
        np.testing.assert_allclose(project(mask, trans, labels), [.875, 0, 0, 0, 0, .125])
        trans[0, 3] = 4
        np.testing.assert_allclose(project(mask, trans, labels), [0, 0, 0, 0, 0, 1])
        trans[0, 3] = .5
        trans[0, 0] = 2.
        np.testing.assert_allclose(project(mask, trans, labels), [1, 0, 1, 0, 0, 0])

    def test_fraction_controls(self):
        from geometry6 import fractions
        base = np.array([[[.5, 0., .5, 0., 0.], [0., 0., .5, 0., .5]]])
        occ = np.array([[[.25, 0., 0.], [0., 0., .25]]])
        out = fractions(base, occ, np.array([.25]))
        np.testing.assert_equal(out[0, :, 3], [.25, .25])
        np.testing.assert_equal(out[0, :, 2], [.5, .5])
        with self.assertRaises(ValueError):
            fractions(base, occ*3, np.array([.75]))
        with self.assertRaises(ValueError):
            fractions(base, occ, np.array([0.]))

    def test_steps_and_conflicts(self):
        for fault in ("bone", "outside"):
            specimen = example()
            specimen[1]["integrations"][0][fault] = 1
            rows, errors = k.describe(specimen, 1024)
            self.assertTrue(errors)
            self.assertIsNone(rows[1]["realized_ml"])
        spec = example()
        spec[3]["exact_ml"][2] = .001
        self.assertIn("voxel_conflict:-6", k.describe(spec, 4096)[1])
        for key, value in (("ml", 202.), ("drift_mm", .5)):
            spec = example()
            spec[0]["integrations"][1][key] = value
            with self.assertRaises(ValueError):
                k.describe(spec, 4096)
        broken = example()
        broken[1]["integrations"][1]["ml"] = 198.9
        broken[0]["integrations"][1]["ml"] = 198.5
        with self.assertRaisesRegex(ValueError, "step_order"):
            k.describe(broken, 4096)

    def test_mesh(self):
        x = np.vstack([np.zeros(3), np.eye(3)])
        r = dict(elem=np.array([[1, 2, 3, 4]]), parent=np.array([1]),
                 original=np.array([[1., 0., 0., 0., 0.]]))
        mesh = dict(nodes_mm=x.copy(), elems=r["elem"].copy(), parent=r["parent"],
                    changed=np.array([1]), frac=r["original"].copy())
        k.compatible(r, mesh, x, 4)
        for key, replacement in (("elems", np.array([[1, 3, 4, 2]])),
                                 ("nodes_mm", x+.5), ("frac", np.roll(r["original"], 1))):
            with self.assertRaises(ValueError):
                k.compatible(r, {**mesh, key: replacement}, x, 4)
        divided = dict(mesh, parent=np.array([1, 1]), elems=np.tile(mesh["elems"], (2, 1)))
        with self.assertRaisesRegex(ValueError, "changed_cardiac_support"):
            k.compatible(r, divided, x, 4)


class Contracts(unittest.TestCase):
    def test_contacts(self):
        spec = contacts(5)
        ports = spec["ports"] + [[0]*10]
        self.assertEqual(k.check_ports(spec["leads"], ports).shape, (21, 10))
        broken = deepcopy(ports)
        broken[1][1] = 0
        broken[0][1] = 1
        for leads, wrong in ((["A"]*5, ports), (spec["leads"], broken),
                             (spec["leads"], ports[1:]), (spec["leads"], np.array(ports)*2)):
            with self.assertRaises(ValueError):
                k.check_ports(leads, wrong)

    def test_grouped_and_passive_pads(self):
        boundary = np.arange(1, 19)
        pads = synthetic_pads([1, 1, 2, 3, 4, 5])
        k.check_pads(pads, boundary, 5)
        for key, value in (("nodes1", pads["nodes2"]), ("nodes3", [0, 8, 9]),
                           ("area_mm2", np.ones(6)), ("mass2", -pads["mass2"]), ("zc", .1),
                           ("terminal", [1, 1, 2, 3, 4, 4])):
            with self.assertRaises(ValueError):
                k.check_pads({**pads, key: value}, boundary, 5)

    def test_session(self):
        rec = "U1/2026-10-22/unmarked/001"
        k.check_session("U1", ["A22", "B140"], rec)
        for subject, leads, record in (("U1", ["B140", "A22"], rec), ("U1", ["A22"], rec),
                                       ("U2", ["A22", "B140"], rec), ("U1", ["A22"], [rec, rec])):
            with self.assertRaises(ValueError):
                k.check_session(subject, leads, record)

    def test_refusals(self):
        record = dict(steps=example(), grids={"1": dict(mesh_sha="synthetic")})
        with patch.object(k, "geometry", return_value=(None, record)):
            for change in (dict(approved=False), dict(shown=False), dict(verified=0),
                           dict(subject="U2"), dict(level=2), dict(mesh_sha="other"),
                           dict(leads=["T3"]), dict(frequency=50000), dict(device="other")):
                packet = k.prepare("U1_R1", 1, "soft", {**contacts(), **change})
                self.assertEqual(packet["status"], "blocked")
                self.assertIsNone(packet["request"])
                self.assertTrue(packet["reasons"])
            for level, rule, q in ((True, "soft", 4096), (0, "nearest", 4096),
                                   (1, "other", 4096), (1, "nearest", 512)):
                self.assertIsNone(k.prepare("U1_R1", level, rule, None, points=q)["request"])
            record["steps"][1]["reasons"] = ["bone"]
            out = k.prepare("U1_R1", 1, "nearest", contacts())
            self.assertEqual(out["reasons"], ["bone:-3"])
            self.assertIsNone(out["steps"][1]["realized_ml"])

    def test_external_origin(self):
        record = dict(info=dict(subject="U3", static=dict(mesh="base")), grids={"0": {}})
        ext = dict(subject="U3", ready=True, level=1, parent_sha="base", variant="fresh")
        self.assertEqual(k.select_grid(record, 1, ext), ext)
        for change in (dict(subject="U1"), dict(level=2), dict(parent_sha="other"),
                       dict(ready=False), dict(variant="inherit")):
            with self.assertRaises(ValueError):
                k.select_grid(record, 1, {**ext, **change})
        with self.assertRaisesRegex(ValueError, "missing_refined_grid"):
            k.select_grid(record, 1, None)

    def test_roundtrip(self):
        # Искусственные метки, контакты и матрицы произвольных чисел.
        # Ни реальный пакет на запуск, ни электрическое решение не создаются.
        p.PRIVATE.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=p.PRIVATE) as tmp:
            folder = Path(tmp)
            n = 24
            mesh, parts, pads = (folder/f for f in ("mesh.mat", "parts.mat", "pads.mat"))
            savemat(mesh, dict(nodes_mm=np.zeros((n, 3)), boundary=np.arange(1, n+1).reshape(-1, 3)))
            savemat(parts, {f"k{i}": csc_matrix((n, n)) for i in range(1, 10)})
            savemat(pads, synthetic_pads(range(1, 9)))
            (folder/"region.mat").write_bytes(b"synthetic geometry")
            grid = dict(mesh=mesh, mesh_sha=p.sha(mesh), parts=parts, parts_sha=p.sha(parts), nodes=n)
            record = dict(steps=example(), grids={"1": grid}, key="test",
                          region_sha=p.sha(folder/"region.mat"))
            for row in record["steps"]:
                row["integrations"][1].update(file="region.mat", sha=record["region_sha"])
            test = dict(contacts(2), path=pads, sha=p.sha(pads), mesh_sha=p.sha(mesh))
            with patch.object(k, "geometry", return_value=(folder, record)):
                packet = k.prepare("U1_R1", 1, "soft", test)
                self.assertEqual(packet["status"], "ready", packet["reasons"])
                self.assertIsNone(k.prepare("U1_R1", 1, "soft", dict(test, sha="wrong"))["request"])
            request = packet["request"]
            answer = dict(id=request["id"], input_sha=p.digest(request), rows=[])
            for h in p.STEPS:
                t = np.eye(4)
                t[0, 1] = t[1, 0] = .1 + h*.001
                t[2, 3] = t[3, 2] = -.1 - h*.002
                qc = dict(system_relative_residual=0, reciprocity_ohm=0, right_hand_sides=4,
                          factorizations=1)
                answer["rows"].append(dict(step_ml=h, T=t.tolist(), qc=qc))
            recovered = k.decode(request, answer)
            for i, row in enumerate(recovered):
                self.assertAlmostEqual(row["dz_mohm"], p.STEPS[i//2]*(1 if i%2 == 0 else -2))
            for fault in ("origin", "missing", "residual", "reciprocity", "phase"):
                bad = deepcopy(answer)
                if fault == "origin":
                    bad["input_sha"] = "other"
                if fault == "missing":
                    bad["rows"].pop()
                if fault == "residual":
                    bad["rows"][0]["qc"]["system_relative_residual"] = 1.e-7
                if fault == "reciprocity":
                    bad["rows"][1]["T"][1][0] += .01
                if fault == "phase":
                    bad["rows"][2]["step_ml"] = -3
                with self.assertRaises(ValueError):
                    k.decode(request, bad)


class Summary(unittest.TestCase):
    def test_aggregate(self):
        with (p.HERE/"dry.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 90)
        for anchor in p.ANCHORS:
            for q in p.POINTS:
                block = [r for r in rows if r["anchor"] == anchor and int(r["points"]) == q]
                self.assertEqual([int(r["step_ml"]) for r in block], list(p.STEPS))
                for row in block:
                    self.assertEqual(row["status"], "geometry_ok")
                    value = float(row["realized_step_ml"])
                    self.assertAlmostEqual(float(row["volume_ml"])-float(block[0]["volume_ml"]), value, 7)
                    for rule in p.POLICIES:
                        total = sum(float(row[f"{rule}_delta_{name}_ml"]) for name in ("soft", "lung", "fat"))
                        self.assertAlmostEqual(total+value, 0., 7)
                    self.assertEqual(float(row["bone_ml"])+float(row["outside_ml"]), 0.)


if __name__ == "__main__":
    unittest.main()
