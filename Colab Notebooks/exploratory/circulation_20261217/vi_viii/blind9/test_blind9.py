"""Синтетика без каталогов участников, чтения очереди и запуска решателей."""
import csv
import gzip
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))
from blind9 import accepted, blind, run
from inverse9 import intervals as iv, evaluate as ev, source as src, phases as ph


class Example:
    """Условные значения в мОм. Последнее состояние противоречит таблице VII."""
    def __init__(self, session="", unit=1):
        self.unit = unit
        self.proof = dict(run="fixture", queue="synthetic", unit=unit)
        meta = dict(subject="S", anchor="S_R1", set_id=f"set{unit}", batch_id=f"batch{unit}",
                    role="main", policy="soft", level="2", points="4096", record_id=session,
                    setup="record_pair" if session else "model_only")
        leads = ("A", "B") if session else ("A", "B", "C")
        signals = {0: (0, 0, 0), 10: (3, 1, 4), 20: (5, 5, 20)}
        values = {k: {(h, z): (h+4*z, h-4*z, 2*h)[i] for h, z in iv.NODES}
                  for i, k in enumerate(leads)}
        self.packet = src.Packet(meta, leads, values, {}, {})
        self.series = {}
        for pct, y in signals.items():
            key = f"S_R1_{pct}"
            self.series[key] = {k: dict(meta, phase=pct, key=key, lead=k, variant="native",
                                       rr=1, pair=None, group="real", status=src.STATUS,
                                       z_ohm=1 + y[i]/1000, dz_mohm=y[i])
                                for i, k in enumerate(leads)}

    def __iter__(self):
        yield self.unit, self.packet, self.series

    @property
    def refs(self):
        h = {0: 0., 10: 2., 20: 8.}
        return {"S_R1": {(a, b): dict(anchor="S_R1", rr=1, start=a, stop=b,
                                      dt_ms=10*(b-a), steps=(b-a)//10, dH_ml=h[b]-h[a])
                         for a, b in combinations(h, 2)}}


def read(out, table):
    with gzip.open(out / "scores" / (table + ".csv.gz"), "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Blind(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture"
        self.x = Example()

    def test_numeric(self):
        with patch.object(Example, "refs", new_callable=unittest.mock.PropertyMock,
                          side_effect=AssertionError("reference_in_fit")):
            lock = run.freeze(self.path, self.x)
        with patch.object(ev, "invert", side_effect=AssertionError("refit")):
            run.score(self.path, lock, lambda *_: self.x)
        cases, hidden, summary = [read(self.path, f) for f in ("cases", "hidden", "summary")]
        self.assertEqual((len(cases), len(hidden)), (42, 54))
        free = {r["opened"]: r for r in summary if r["mode"] == "free" and r["group"] == "all"}
        pair, triple = free["A+B"], free["A+B+C"]
        self.assertEqual([int(pair[k]) for k in ("covered", "excluded", "empty", "outside",
                         "compatible", "hidden_miss")], [1, 2, 0, 1, 1, 2])
        self.assertEqual([int(triple[k]) for k in ("covered", "excluded", "empty")], [1, 0, 2])
        self.assertAlmostEqual(float(triple["coverage"]), 1/3)
        self.assertAlmostEqual(float(pair["mean_width_ml"]), 2.)
        self.assertAlmostEqual(float(triple["mean_width_ml"]), 1.)
        self.assertAlmostEqual(float(pair["mean_gain_ml"]), 1.)
        self.assertEqual(int(pair["both_solved"]), 1)
        self.assertEqual(sum(r["status"] == "empty" for r in cases), 16)
        for r in cases:
            if r["status"] == "empty":
                self.assertEqual((r["width_ml"], r["estimate_ml"], r["covered"]), ("", "", "False"))
        print("Синтетика, свободный z. A+B и A+B+C, покрытие 1/3 и 1/3,",
              "отказы 0 и 2, ширина 2 и 1 мл. Прогноз C совместим в 1/3.")

    def test_projection_by_hand(self):
        fields = blind.models(self.x.packet)
        y = dict(A=3, B=1, C=4)
        free = blind.predict(fields["free"], y)
        self.assertEqual(free["A",].intervals, ((0., 6.),))
        self.assertEqual(free["A", "B"].intervals, ((1., 3.),))
        self.assertEqual(free["A", "B"].held, (("C", ((2., 6.),)),))
        self.assertEqual(free["A", "B", "C"].intervals, ((1.5, 2.5),))
        fixed = blind.predict(fields["fixed"], y)
        self.assertEqual(fixed["A", "B"].intervals, ((2., 2.),))
        self.assertEqual(ev.score(fixed["A", "B"], 2)["width_ml"], 0)

    def test_no_hidden_measurement(self):
        fields = blind.models(self.x.packet)["free"]
        y = dict(A=3, B=1, C=4)
        before = blind.predict(fields, y)
        for lead in y:
            changed = blind.predict(fields, dict(y, **{lead: 100.}))
            for opened in before:
                if lead not in opened:
                    self.assertEqual(changed[opened], before[opened])
                else:
                    self.assertFalse(changed[opened].intervals)

    def test_no_target_or_motion(self):
        run.freeze(self.path, self.x)
        for leads in self.x.series.values():
            for row in leads.values():
                row.update(dH_ml=object(), actual_ml=object(), volume_ml=object(),
                           target_ml=object(), center=object(), z_mm=object(), dt_ms=object())
        self.x.packet.actual = object()
        other = self.path.parent / "other"
        run.freeze(other, self.x)
        with gzip.open(self.path / run.PRED) as f, gzip.open(other / run.PRED) as g:
            self.assertEqual(f.read(), g.read())

    def test_only_open_reaches_fit(self):
        fields = blind.models(self.x.packet)["fixed"]
        with patch.object(ev, "invert", wraps=iv.invert) as solver:
            blind.predict(fields, dict(A=3, B=1, C=4))
        for call, subset in zip(solver.call_args_list, ev.subsets(tuple(fields)), strict=True):
            self.assertEqual(tuple(call.args[0]), subset)
            self.assertEqual(tuple(call.args[1]), subset)

    def test_gap_and_false_hit(self):
        self.x.packet.values["A"] = {p: abs(p[0]) for p in iv.NODES}
        pred = blind.predict(blind.models(self.x.packet)["free"], dict(A=4, B=0, C=0))
        encoded = json.loads(json.dumps(blind.encode(pred)))
        result = ev.score(blind.decode(encoded, self.x.packet.leads)["A",], 0.)
        self.assertEqual(result["intervals_ml"], ((-5., -3.), (3., 5.)))
        self.assertEqual((result["width_ml"], result["span_ml"], result["covered"]), (4, 10, False))

    def test_no_cross_session(self):
        a, b = Example("first", 2), Example("second", 3)
        for k, v in (("record_id", "second"), ("batch_id", "batch3"), ("rr", 2),
                     ("anchor", "S_R2"), ("phase", 20), ("lead", "B"), ("variant", "sphere")):
            with self.subTest(field=k), self.assertRaises(ValueError):
                series = deepcopy(a.series)
                series["S_R1_10"]["A"][k] = v
                list(blind.observations(a.packet, series))
        class Two:
            proof = dict(run="fixture", queue="test")
            refs = a.refs
            def __iter__(self):
                yield from a
                yield from b
        lock = run.freeze(self.path, Two())
        run.score(self.path, lock, lambda *_: Two())
        rows = read(self.path, "cases")
        self.assertEqual([sum(r["unit"] == i for r in rows) for i in ("2", "3")], [18, 18])
        self.assertEqual({r["opened"] for r in rows}, {"A", "B", "A+B"})

    def test_bad_inputs(self):
        for value in (float("nan"), 1.5):
            self.x.series["S_R1_10"]["A"]["z_ohm"] = value
            with self.assertRaises(ValueError):
                list(blind.observations(self.x.packet, self.x.series))
        del self.x.series["S_R1_10"]["A"]
        with self.assertRaisesRegex(ValueError, "incomplete_phase"):
            list(blind.observations(self.x.packet, self.x.series))
        del self.x.packet.values["B"][0, .25]
        with self.assertRaisesRegex(ValueError, "model_nodes"):
            blind.models(self.x.packet)

    def test_seal(self):
        lock = run.freeze(self.path, self.x)
        with self.assertRaises(FileExistsError):
            run.freeze(self.path, self.x)
        with self.assertRaises(ValueError):
            run.score(self.path, "0"*64, lambda *_: self.x)
        with self.assertRaisesRegex(ValueError, "input_changed"):
            run.score(self.path, lock, lambda *_: Example(unit=7))
        with (self.path / run.PRED).open("ab") as f:
            f.write(b"x")
        with self.assertRaises(ValueError):
            run.score(self.path, lock, lambda *_: self.x)
        self.assertFalse((self.path / "scores").exists())

    @unittest.skipUnless((HERE.parent/"retry9"/"references.py").is_file(), "нет retry9")
    def test_retry_adapter(self):
        from retry9 import references
        ids = list("abcdefgh")
        x = self.x
        parents = {}
        cp = dict(answers=dict.fromkeys(ids, "receipt"),
                  checks=[dict(policy=p, a=a, b=b, ratio=0., spread_mohm=0.)
                          for p in ("nearest", "soft") for a, b in ph.EDGES])
        for k, (l, q, p) in zip(ids, sorted(ph.REPEATS), strict=True):
            parents[k] = dict(x.packet.meta, source="retry", request_sha=k,
                              batch_id=k, level=l, points=q, policy=p, record_id=None,
                              leads=list(x.packet.leads))
        setup = dict(person="S", role="model_only", record_id="", leads="A+B+C")
        def packet(p, book):
            meta = {f: str(p[f]) for f in ph.field.LINK}
            meta.update(source="retry", setup="model_only", request_sha=p["request_sha"], record_id="",
                        accepted7_sha="z6")
            return src.Packet(meta, x.packet.leads, x.packet.values, {}, {}), "VI", {}, [], []
        def group(folder, p, vi, *args):
            self.assertEqual(vi, "VI")
            series = {key: {k: dict(r, **p) for k, r in rows.items()}
                      for key, rows in x.series.items()}
            return dict(status="accepted", accepted_sha="receipt"), dict(states=series)
        with patch.object(references, "inventory", autospec=True,
                          return_value=dict(answers=dict.fromkeys(ids, "z6"), setups={"set1": setup})) as inv, \
                patch.object(references, "packet", autospec=True, side_effect=packet), \
                patch.object(ph.check7, "load_group", side_effect=group):
            retry = accepted.Retry(parents)
            inv.assert_called_once_with(parents)
            args = dict(ids=ids), cp, parents, dict(root=self.path), x.series
            result = list(retry.load(*args))
            self.assertEqual(len(result), 8)
            for model, series in result:
                self.assertEqual(len(list(blind.observations(model, series))), 3)
            cp["answers"]["a"] = "foreign"
            with self.assertRaisesRegex(ValueError, "retry_receipt"):
                retry.load(*args)

    def test_gate(self):
        ids = list("abcdefgh")
        unit = dict(group="real", ids=ids, anchor="S_R1", set_id="set")
        job = dict(units=[unit], domain="expanded")
        with self.assertRaisesRegex(ValueError, "pending_real"):
            accepted.checkpoints(self.path.parent, job)
        cp = dict(passed=True, domain="expanded", answers=dict.fromkeys(ids, "sha"),
                  checks=[dict(policy=p, a=a, b=b, ratio=.2, spread_mohm=.1)
                          for p in ("nearest", "soft") for a, b in ph.EDGES])
        checkpoint = self.path.parent / "case0000.json"
        checkpoint.write_text(json.dumps(cp), encoding="utf-8")
        self.assertEqual(len(accepted.checkpoints(self.path.parent, job)), 1)
        parents = {k: dict(batch_id=k, anchor="S_R1", set_id="set", record_id=None,
                           leads=["A"], level=l, points=q, policy=p, source="retry")
                   for k, (l, q, p) in zip(ids, sorted(ph.REPEATS), strict=True)}
        self.assertEqual(accepted.eligibility(unit, cp, parents, {}), "no_vii_model")
        self.assertEqual(accepted.eligibility(unit, dict(cp, passed=False), parents, {}),
                         "grid_not_accepted")
        parents["a"]["record_id"] = "other"
        with self.assertRaisesRegex(ValueError, "mixed_session"):
            accepted.eligibility(unit, cp, parents, {})
        cp["checks"].pop()
        checkpoint.write_text(json.dumps(cp), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing_grid_check"):
            accepted.checkpoints(self.path.parent, job)


if __name__ == "__main__":
    unittest.main()
