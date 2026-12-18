"""Испытание импорта field7. Синтетические матрицы на диске только внутри private."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch, Mock

if __package__:
    from . import phases as ph, source as src, intervals as iv, evaluate as ev
else:
    import phases as ph
    import source as src
    import intervals as iv
    import evaluate as ev

from check7r import test_prepare as sample


def model(meta):
    h = {p: p[0] for p in iv.NODES}
    return src.Packet(meta, ("X",), {"X": h}, h, {})


def synth(folder, expanded):
    """Три фазы, два правила, два уровня сетки, две квадратуры."""
    template, _, ctx = sample.synthetic(folder, expanded)
    home = folder/"fixture"/"real"
    originals = [json.loads((home/name).read_bytes())
                 for name in ("request.json", "response.json", "accepted.json")]
    item = next(v for k, v in ctx["index"][0].items() if k[-1] == "real")
    ctx.update(origin=folder/"parents", root=folder, scope={})
    parents, packets, answers = {}, {}, {}
    for i, (level, points, policy) in enumerate(sorted(ph.REPEATS)):
        k = f"synthetic{i}"
        q, r, a = deepcopy(originals)
        dest = folder/k/"real"
        dest.mkdir(parents=True)
        origin = ctx["origin"]/k
        origin.mkdir(parents=True)
        p = dict(template, batch_id=k, folder=str(origin), level=level, points=points,
                 role="main" if (level, points) == (2, 4096) else "numerical_control", policy=policy)
        meta = {f: p[f] for f in ph.field.LINK}
        a.update(meta)
        q.update(meta, column=1 if policy == "soft" else 2)
        q6 = dict(q, study="VI", steps=[0], files=dict(q["files"], region={"sha": "region"},
                                                           step0={"sha": "step0"}))
        q6["id"] = ph.field.request_id(q6)
        qh = sample.dump(origin/"request.json", q6)
        rh = sample.dump(origin/"response.json", dict(id=q6["id"], input_sha=qh,
                         rows=[dict(r["rows"][0], step_ml=0)]))
        ah = sample.dump(origin/"accepted.json", dict(input=qh, response=rh, residual=0.,
                         reciprocity=0., rows=[dict(step_ml=0, lead="X", z_ohm=1., dz_mohm=0.)]))
        p.update(request_sha=qh, accepted_sha=ah)
        for obj in (q, a):
            obj.update(batch_id=k, parent_request_sha=qh, parent_accepted_sha=ah,
                       parent_response_sha=rh, parent_id=q6["id"])
        q["id"] = r["id"] = a["request_id"] = ph.field.request_id(q)
        for row in a["rows"]:
            row.update(meta, parent_id=q6["id"], request_id=q["id"])
        a["request_sha"] = r["input_sha"] = sample.dump(dest/"request.json", q)
        a["response_sha"] = sample.dump(dest/"response.json", r)
        answers[k] = sample.dump(dest/"accepted.json", a)
        ctx["scope"][k, "real"] = (a["request_sha"], ph.field.json_sha([]))
        ctx["index"][0][ph.field.geometry_key(p, q6["files"], "real")] = item
        parents[k] = p
        packets[k] = model(dict({f: str(v) for f,v in meta.items()}, request_sha=qh, record_id=""))
    unit = dict(set_id=template["set_id"], anchor=template["anchor"], ids=list(parents))
    checks = [dict(policy=policy, a=list(u), b=list(v), ratio=0., spread_mohm=0.)
              for policy in ("nearest", "soft") for u,v in ph.EDGES]
    cp = dict(passed=True, domain=ctx["domain"], answers=answers, checks=checks)
    return unit, cp, packets, parents, ctx, sample.EXPECTED["real"]


class Phases(unittest.TestCase):
    def make(self, expanded=True):
        private = src.HERE/"private"
        private.mkdir(exist_ok=True)
        box = tempfile.TemporaryDirectory(dir=private)
        self.addCleanup(box.cleanup)
        return synth(Path(box.name), expanded)

    def test_strict_and_expanded(self):
        for expanded in (False, True):
            unit, cp, packets, parents, ctx, expected = args = self.make(expanded)
            ph.check_requests(unit, packets, parents, ctx, expected)
            states = ph.load_unit(*args)
            self.assertEqual(len(states), 8)
            log = Mock()
            for k, series in states.items():
                self.assertEqual(set(series), set(expected))
                ph.evaluate_packet(log, packets[k], series, sample.FRAGMENT)
            self.assertEqual(log.trial.call_count, 8*3*2)
            for call in log.trial.call_args_list:
                if call.kwargs["pair"] == sample.PAIR:
                    self.assertAlmostEqual(call.args[5]["X"], 3.)
                    self.assertTrue(iv.contains(call.args[6]["X",].intervals, 3.))

    def test_gates(self):
        unit, cp, packets, parents, ctx, expected = self.make()
        for change in (dict(passed=False), dict(domain="strict"), dict(checks=cp["checks"][:-1]),
                       dict(checks=[dict(cp["checks"][0], ratio=1.00001)]+cp["checks"][1:])):
            with self.assertRaises(ValueError):
                ph.load_unit(unit, dict(cp, **change), packets, parents, ctx, expected)
        with self.assertRaises(ValueError):
            ph.load_unit(dict(unit, ids=unit["ids"][:-1]), cp, packets, parents, ctx, expected)
        block = {k: {"x": dict(z_ohm=10., dz_mohm=0.)} for k in ph.REPEATS}
        ph.verify_grid(block, cp["checks"])
        block[1, 1024, "soft"]["x"]["z_ohm"] = 10.1
        with self.assertRaisesRegex(ValueError, "grid_mismatch"):
            ph.verify_grid(block, cp["checks"])

    def test_mismatch_and_tamper(self):
        unit, cp, packets, parents, ctx, expected = args = self.make()
        k = unit["ids"][0]
        parents[k]["record_id"] = "different"
        with self.assertRaisesRegex(ValueError, "session"):
            ph.load_unit(*args)
        parents[k]["record_id"] = None
        cp["answers"][k] = "0"*64
        with self.assertRaisesRegex(ValueError, "changed_receipt"):
            ph.load_unit(*args)
        file = ctx["root"]/k/"real"/"response.json"
        file.write_bytes(file.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "sha"):
            ph.load_unit(*args)

    def test_truth_and_rr(self):
        unit, cp, packets, parents, ctx, expected = args = self.make()
        series = ph.load_unit(*args)
        k = unit["ids"][0]
        p = sample.FRAGMENT[-1]
        log = Mock()
        ph.evaluate_packet(log, packets[k], series[k], [dict(p, dH_ml=3.), dict(p, dH_ml=70.)])
        a, b = log.trial.call_args_list[1::2]
        self.assertEqual(a.args[6], b.args[6])
        self.assertTrue(ev.score(b.args[6]["X",], b.args[7])["outside"])
        self.assertFalse(ev.score(b.args[6]["X",], b.args[7])["covered"])
        with self.assertRaisesRegex(ValueError, "different_rr"):
            ph.evaluate_packet(log, packets[k], series[k], [dict(p, rr=1)])
        series[k][p["b"]]["X"]["batch_id"] = "another"
        with self.assertRaisesRegex(ValueError, "mixed_observation"):
            ph.evaluate_packet(log, packets[k], series[k], [p])

    def test_all_pairs(self):
        pairs, states = ph.catalog.catalog()
        totals = ph.applicability(pairs)
        self.assertEqual(totals["all/all"]["total"], 88)
        self.assertEqual(totals["all/all"]["outside"], 77)
        self.assertEqual(totals["all/adjacent"]["outside"], 17)
        self.assertEqual(sum(len(s["real"]) for s in states.values()), 27)
        log = Mock()
        for anchor, group in states.items():
            packet = model(dict(batch_id="fixture", anchor=anchor, subject=anchor[:2]))
            series = {key: {"X": dict(key=key, lead="X", batch_id="fixture", anchor=anchor,
                        rr=int(anchor[-1]), group="real", variant="native", z_ohm=1.+i/1000, dz_mohm=i)}
                      for i,key in enumerate(group["real"])}
            ph.evaluate_packet(log, packet, series, [p for p in pairs.values() if p["anchor"] == anchor])
        self.assertEqual(log.trial.call_count, 176)

    def test_names_and_digests(self):
        for stage, name, groups in (("real", "parents", ("real",)), ("final", "final", ("real", "approx"))):
            note = dict(parents_sha="ph", count=0, program=src.sha(src.BASE/"real7"/"prepare.py"),
                        status=src.STATUS, release=src.PHASES, methods=ph.geometry.METHODS,
                        serial=ph.geometry.SERIAL, files={"expanded": "indexsha", "index": "other"})
            with patch.object(ph.catalog, "families", return_value=({}, "ph")) as fam, \
                 patch.object(src, "checked"), \
                 patch.object(ph.catalog, "read", return_value=(note, ph.geometry.BASE_RECEIPT)), \
                 patch.object(ph.field, "geometries", return_value=({("k", g): {} for g in groups}, "indexsha")):
                data = ph.named_index(stage, "expanded", {})
                self.assertEqual(data["path"].parts[-2:], (stage, "expanded.json"))
                self.assertEqual(fam.call_args.args[0].name, name+".json")
                note["files"]["expanded"] = "changed"
                with self.assertRaisesRegex(ValueError, "index_sha"):
                    ph.named_index(stage, "expanded", {})


if __name__ == "__main__":
    unittest.main()
