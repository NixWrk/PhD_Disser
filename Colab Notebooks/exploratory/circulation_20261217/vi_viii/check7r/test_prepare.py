"""Синтетические проверки СКТ3.5. Матрицы заданы числами, без физических расчётов."""
import csv
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import catalog as c, contrast, field, prepare
else:
    import catalog as c
    import contrast
    import field
    import prepare

PAIRS, STATES = c.catalog()
ANCHOR = "U1_R2"
PAIR = ANCHOR + "_11_21"
EXPECTED = STATES[ANCHOR]
FRAGMENT = [p for p in PAIRS.values() if p["anchor"] == ANCHOR]
DRIVER, INDEX, PARENTS = (c.digest(bytes([n])) for n in range(3))


def dump(path, obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
    path.write_bytes(raw.encode())
    return c.digest(raw.encode())


def t_matrix(z):
    return [[20., z], [z, 21.]]


def synthetic(folder, expanded=False, points=4096, shift=0.):
    """Фрагмент из трёх фаз. Вторая пара начинается в 11 %, локальный ноль в 1 %."""
    domain = "expanded" if expanded else "strict"
    parent = dict(batch_id="fixture", subject="U1", anchor=ANCHOR, level=2, points=points,
                  set_id="fixture_set", policy="soft", source="original", role="main",
                  leads=["X"], record_id=None, request_sha="q6", accepted_sha="a6")
    files = {f: {"sha": f} for f in ("mesh", "parts", "pads", "region", "step0")}
    q6 = dict(parent, files=files, id="parent", nodes=10, rho=field.RHO,
              ports=[[1, 0], [0, 1], [0, -1], [-1, 0]])
    parent["request_sha"] = field.json_sha(q6)
    vi = (q6, "r6", t_matrix(1.))
    index, scope = {}, {}
    zero = "new_zero" if expanded else "step0"
    region = "expanded_region" if expanded else "region"
    levels = {"U1_R2_1": 0, "U1_R2_11": 5, "U1_R2_21": 8, PAIR+"__native_0": 5,
              PAIR+"__native_VTRD": 8, PAIR+"__native_V": 3,
              PAIR+"__ellipsoid_0": 20, PAIR+"__ellipsoid_VTRD": 25}
    qc = dict(system_relative_residual=0., reciprocity_ohm=0., factorizations=1,
              right_hand_sides=2, shared=True, iterations=1, identity=0., operator=1)
    for group in ("real", "approx"):
        home = folder/parent["batch_id"]/group
        home.mkdir(parents=True, exist_ok=True)
        meta = dict({k: parent[k] for k in field.LINK}, domain=domain, status=c.STATUS, source="original")
        bind = dict(batch_id="fixture", group=group, domain=domain, base_region_sha="region",
                    region_sha=region, base_cells=1, zero_sha="step0", local_zero_sha=zero,
                    parent_id="parent", parent_request_sha=parent["request_sha"], parent_accepted_sha="a6",
                    parent_response_sha="r6", driver_sha=DRIVER, index_sha=INDEX, source="original")
        q = dict(parent, study="VII", device="Scorpion", frequency=100000, kernel=field.KERNEL,
                 status=c.STATUS, rho=field.RHO, confirmed=True, column=1, block=group, rr=2,
                 parents_sha=PARENTS, ports=q6["ports"], nodes=10,
                 files=dict(files, region={"sha": region}), steps=[])
        q.update(bind, mesh_sha="mesh", parts_sha="parts", pads_sha="pads")
        geo = dict(subject="U1", rr=2, status=c.STATUS, region={"sha": region},
                   anchor=ANCHOR, group=group, level=2, points=points, mesh_sha="mesh",
                   cells=1+int(expanded), base_region={"sha": "region"}, extra_zero_fraction=0.,
                   base_region_sha="region", base_cells=1, zero_sha="step0", new_zero_sha=zero,
                   steps=[], rejected=[])
        index[field.geometry_key(parent, files, group)] = geo
        a = dict(bind, rows=[], mesh_sha="mesh", parts_sha="parts", pads_sha="pads",
                 identity=0., reciprocity=0., residual=0., max_common=0., zero_shift_ohm=abs(shift))
        a.update(meta, parents_sha=PARENTS)
        r = dict(shared=True, rows=[], group_sha=DRIVER)
        rejected = []
        for key, spec in EXPECTED[group].items():
            if key not in levels:
                rejected.append(dict(group=group, key=key, stage="geometry", reason="fixture",
                                     batch_id="fixture"))
                reasons = [spec["screen"]] if spec["screen"] != "clear" else ["fixture"]
                geo["rejected"].append(dict(spec, key=key, reasons=reasons))
                continue
            volume = spec["target_ml"]
            step = dict(key=key, actual_ml=volume, volume_ml=volume, **spec)
            stamp = zero if step["zero"] else c.digest(key.encode())
            if not step["zero"] or group == "real":
                geo["steps"].append(dict(step, sha=stamp, extra_hits=0))
            if expanded and step["zero"]:
                q["steps"].append(dict(step, zero=False, key="VI_control"))
                q["files"]["step0"] = {"sha": zero}
                r["rows"].append(dict(key="VI_control", volume_ml=volume, T=t_matrix(1.), qc=qc))
            q["files"]["step"+str(len(q["steps"]))] = {"sha": stamp}
            q["steps"].append(step)
            z = 1.+shift+levels[key]/1000
            r["rows"].append(dict(key=key, volume_ml=volume, T=t_matrix(z), qc=qc))
            a["rows"].append(dict(step, **meta, group=group, lead="X", rr=2, phase=step["pct"],
                                  z_ohm=z, dz_mohm=levels[key], parent_id="parent"))
        q["id"] = r["id"] = a["request_id"] = field.request_id(q)
        for row in a["rows"]:
            row["request_id"] = q["id"]
        a["request_sha"] = r["input_sha"] = dump(home/"request.json", q)
        a["response_sha"] = dump(home/"response.json", r)
        dump(home/"accepted.json", a)
        dump(home/"rejected.json", rejected)
        scope["fixture", group] = (a["request_sha"], field.json_sha(rejected))
    ctx = dict(index=(index, INDEX), driver=DRIVER, domain=domain, scope=scope,
               parents_sha=PARENTS, preview=False)
    return parent, vi, ctx


class CatalogTests(unittest.TestCase):
    def test_graph(self):
        self.assertEqual(len(PAIRS), 88)
        self.assertEqual(sum(p["short_140"] for p in PAIRS.values()), 29)
        self.assertEqual(sum(p["steps"] == 1 for p in PAIRS.values()), 23)
        graph = list(contrast.dependencies(PAIRS))
        self.assertEqual(sum(r["n_shared"] for r in graph), 1056)
        self.assertEqual(PAIRS["U1_R2_01_11"]["a"], "U1_R2_1")
        self.assertEqual(sum(len(s["real"]) for s in STATES.values()), 27)
        self.assertEqual(len({(p["a"], p["b"]) for p in PAIRS.values()}), 88)

    def test_both_ends(self):
        rows = [r for p in PAIRS.values() for r in c.controls(p)]
        self.assertEqual(len(rows), 3344)
        self.assertEqual(sum(r["screen"] == "bone" for r in rows), 128)
        self.assertEqual(sum(r["scheduled"] for r in rows if r["kind"] == "model"), 760)
        self.assertEqual(sum(r["allowed"] for r in rows if r["variant"] == "sphere_VT"), 55)
        self.assertEqual(sum(r["scheduled"] for r in rows if r["variant"] == "sphere_VT"), 16)
        hit = next(r for r in rows if r["pair"] == "U1_R1_14_23" and r["variant"] == "sphere_VT")
        self.assertEqual((hit["base_screen"], hit["screen"], hit["allowed"]), ("bone", "clear", 0))
        self.assertFalse(any(r["scheduled"] and PAIRS[r["pair"]]["steps"] > 1 for r in rows))

    def test_duplicate_and_nonfinite(self):
        with self.assertRaises(ValueError):
            c.unique([("a", 1), ("a", 2)])
        for bad in (float("nan"), float("inf"), True, "2"):
            with self.assertRaises(ValueError):
                c.number(bad)

    def test_boundary_and_zero(self):
        self.assertEqual(contrast.error_metrics(0., -2.)["opposite"], 0)
        self.assertEqual(contrast.error_metrics(-1., 1.)["overlap"], 1)
        self.assertEqual(contrast.error_metrics(-1., 1.001)["overlap"], 0)
        self.assertEqual(contrast.error_metrics(1., -1.)["boundary"], 1)

    def test_quadrature_mesh_and_gap(self):
        rows = {k: dict(kind="model", real_mohm=2., **contrast.error_metrics(2., v))
                for k, v in zip(c.GRID, [4., 4.5, 5., 5.5])}
        data = contrast.numerical(rows)
        self.assertEqual((data["error_mesh_mohm"], data["error_quad_mohm"]), (1., .5))
        self.assertEqual((data["above_spread"], data["threshold_clear"]), (1, 0))
        rows.pop((1, 1024))
        data = contrast.numerical(rows)
        self.assertEqual(data["decision"], "incomplete")
        self.assertNotIn("above_spread", data)

    def test_unstable_sign(self):
        rows = {k: dict(kind="model", real_mohm=0., **contrast.error_metrics(0., v))
                for k, v in zip(c.GRID, [.001, -.001, .001, -.001])}
        data = contrast.numerical(rows)
        self.assertEqual((data["error_sign_stable"], data["decision"]), (0, "unresolved"))


class ResponseTests(unittest.TestCase):
    def setUp(self):
        c.PRIVATE.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=c.PRIVATE)
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.parent, self.vi, self.ctx = synthetic(self.path)
        self.home = self.path/"fixture"/"approx"

    def load(self, group="approx"):
        return prepare.load_group(self.path/"fixture"/group, self.parent, self.vi, group,
                                  self.ctx, EXPECTED[group], lambda x: None)

    def change(self, edit):
        path = self.home/"accepted.json"
        a = c.read(path)[0]
        edit(a)
        dump(path, a)

    def test_controlled_differences(self):
        real, approx = (self.load(g)[1] for g in ("real", "approx"))
        self.assertEqual(field.common_zero(real, approx), 0.)
        rows = list(contrast.contrasts(FRAGMENT, real["states"], approx["states"], "X"))
        self.assertEqual(len(rows), 6)
        d = {r["variant"]: r for r in rows if r["pair"] == PAIR}
        self.assertAlmostEqual(d["real"]["real_mohm"], 3.)
        self.assertAlmostEqual(d["native_V"]["model_mohm"], -2.)
        self.assertAlmostEqual(d["native_V"]["error_mohm"], -5.)
        self.assertEqual(d["native_V"]["opposite"], 1)
        self.assertEqual(d["native_V"]["overlap"], 0)
        self.assertAlmostEqual(d["native_VTRD"]["error_mohm"], 0.)
        self.assertAlmostEqual(d["ellipsoid_VTRD"]["model_mohm"], 5.)
        self.assertEqual(d["ellipsoid_VTRD"]["overlap"], 1)
        self.assertNotIn("sphere_VT", d)
        del approx["states"][PAIR+"__ellipsoid_0"]
        self.assertEqual(len(list(contrast.contrasts(FRAGMENT, real["states"], approx["states"], "X"))), 5)
        del real["states"]["U1_R2_11"]
        remaining = list(contrast.contrasts(FRAGMENT, real["states"], approx["states"], "X"))
        self.assertEqual([x["pair"] for x in remaining], ["U1_R2_01_21"])

    def test_repeat_output(self):
        counts = prepare.Counter()
        groups = {(ANCHOR, "fixture_set", "soft"): {(2, 4096): self.parent}}
        with ExitStack() as stack, patch.object(field, "parent_files", return_value=self.vi):
            prepare.analyze(stack, self.path, groups, PAIRS, STATES, self.path, self.ctx, counts)
        self.assertEqual(counts["repeat_incomplete"], 6)
        with (self.path/"responses.csv").open(encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 6)

    def test_geometry_common_and_mixed(self):
        grids, series = {}, {}
        for level, points in c.GRID:
            p, vi, ctx = synthetic(self.path, False, points)
            p["level"] = level
            home = self.path/f"L{level}Q{points}"
            home.mkdir()
            p["folder"] = str(home)
            p["request_sha"] = dump(home/"request.json", vi[0])
            series[level, points] = p
            for block in ctx["index"][0].values():
                block["level"] = level
                grids[field.geometry_key(p, vi[0]["files"], block["group"])] = block
        scope = dict(index=(grids, INDEX), domain="strict", geometry="final")
        counters = prepare.Counter()
        args = (scope, STATES, PAIRS, {(ANCHOR, "set", "soft"): series}, lambda x: None, counters)
        prepare.geometry.coverage(*args)
        self.assertEqual(counters["unique_pairs_complete"], 3)
        self.assertEqual(counters["unique_models_complete"], 2)
        next(iter(grids.values()))["region"] = {"sha": "other_region"}
        with self.assertRaisesRegex(ValueError, "strict_origin"):
            prepare.geometry.coverage(*args)

    def test_expanded_diagnostic(self):
        self.parent, self.vi, self.ctx = synthetic(self.path, True, 1024, .005)
        record, data = self.load()
        self.assertAlmostEqual(record["zero_shift_ohm"], .005)
        self.assertNotIn("VI_control", data["states"])
        self.assertAlmostEqual(data["states"][PAIR+"__native_V"]["X"]["dz_mohm"], 3)
        self.parent, self.vi, self.ctx = synthetic(self.path, True, 4096, .005)
        with self.assertRaisesRegex(ValueError, "zero_shift"):
            self.load()

    def test_common_matrix_including_diagonal(self):
        a, b = self.load("real")[1], self.load()[1]
        a["zero"][0][0] += 1e-6
        with self.assertRaisesRegex(ValueError, "different_zero"):
            field.common_zero(a, b)
        a["binding"] = ()
        with self.assertRaisesRegex(ValueError, "different_origin"):
            field.common_zero(a, b)

    def test_bad_rows(self):
        for key, bad in (("rr", 1), ("zero", True), ("lead", "Y"), ("pct", 99),
                         ("phase", 98), ("dz_mohm", .005), ("z_ohm", 100), ("level", 1),
                         ("set_id", "other"), ("pair", None), ("batch_id", "new")):
            with self.subTest(key=key):
                synthetic(self.path)
                self.change(lambda a: a["rows"][-1].update({key: bad}))
                with self.assertRaises((KeyError, ValueError)):
                    self.load()

    def test_metadata(self):
        for name, value in (("residual", 1e-7), ("identity", -1e-9), ("parent_id", "x"),
                            ("index_sha", "x"), ("pads_sha", "x"), ("region_sha", "x"),
                            ("domain", "expanded"), ("request_sha", "x"), ("response_sha", "x")):
            synthetic(self.path)
            self.change(lambda a: a.update({name: value}))
            with self.assertRaises(ValueError):
                self.load()

    def test_identity_conflict(self):
        real, approx = self.load("real")[1]["states"], self.load()[1]["states"]
        approx[PAIR+"__native_0"]["X"]["z_ohm"] += .001
        with self.assertRaisesRegex(ValueError, "native_identity"):
            contrast.check_duplicates(FRAGMENT, real, approx, ["X"])

    def test_duplicate_or_missing(self):
        self.change(lambda a: a["rows"].append(a["rows"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate_key"):
            self.load()
        synthetic(self.path)
        self.change(lambda a: a["rows"].pop())
        with self.assertRaises(KeyError):
            self.load()

    def test_refused_even_before_answer(self):
        (self.home/"accepted.json").unlink()
        geo = self.ctx["index"][0][field.geometry_key(self.parent, self.vi[0]["files"], "approx")]
        geo["steps"][0]["sha"] = "other"
        with self.assertRaisesRegex(ValueError, "state_sha"):
            self.load()

    def test_multichannel_and_reciprocity(self):
        t = [[20., .01, 0., 0.], [.01, 21., 0., 0.],
             [0., 0., 30., -.03], [0., 0., -.03, 31.]]
        qc = dict(system_relative_residual=0., reciprocity_ohm=0., factorizations=1,
                  right_hand_sides=4, shared=True, iterations=1, identity=0., operator=1)
        row = dict(T=t, qc=qc)
        mat = field.matrix(row, 4)
        self.assertEqual([mat[2*i+1][2*i] for i in range(2)], [.01, -.03])
        t[2][1] += 1e-6
        with self.assertRaisesRegex(ValueError, "matrix"):
            field.matrix(row, 4)

    def test_scope_and_protocol(self):
        q = c.read(self.home/"request.json")[0]
        for name, bad in (("frequency", 50000), ("device", "other"),
                          ("record_id", "other"), ("confirmed", False)):
            changed = dict(q, **{name: bad})
            changed["id"] = field.request_id(changed)
            with self.assertRaises(ValueError):
                field.protocol(changed, self.parent)
        self.ctx["preview"] = True
        with self.assertRaisesRegex(ValueError, "preview_response"):
            self.load()

    def test_pending_vs_rejected(self):
        (self.home/"accepted.json").unlink()
        self.assertEqual(self.load()[0]["status"], "pending")
        rejection = [dict(batch_id="fixture", group="approx", key=None, stage="field", reason="qc")]
        dump(self.home/"rejected.json", rejection)
        self.assertEqual(self.load()[0]["status"], "rejected")
        del self.ctx["scope"]["fixture", "approx"]
        self.assertEqual(self.load()[0]["status"], "outside_plan")

    def test_bad_approx_preserves_real(self):
        self.change(lambda a: a.update(max_common=1e-7))
        log, issues = [], []
        real, approx = prepare.package(self.path, self.parent, self.vi, self.ctx, FRAGMENT,
                                       EXPECTED, log.append, issues.append)
        self.assertTrue(real)
        self.assertFalse(approx)
        self.assertEqual(log[-1]["status"], "invalid")
        self.assertEqual(issues[-1]["reason"], "field_quality")


if __name__ == "__main__":
    unittest.main()
