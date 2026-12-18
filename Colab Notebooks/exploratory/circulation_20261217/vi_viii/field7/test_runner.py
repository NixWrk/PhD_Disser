"""СКТ3.5. Ответы заданы числами. Никаких обращений к решателю."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from field7 import runner as f
from size.protocol6 import digest, read, sha


def synthetic(domain="expanded", points=1024, group="real"):
    # Первый канал использует T[1, 0]. Второй передаёт отрицательное сопротивление.
    matrix = [[4., 1., 0., 0.], [1., 4., 0., 0.], [0., 0., 4., -1.], [0., 0., -1., 4.]]
    r = dict(study="VI", subject="U1", anchor="U1_R1", level=1, policy="soft", points=points,
             column=1, confirmed=True, status=f.p.STATUS, device="Scorpion", frequency=100000,
             rho=f.k.RHO, root=str(f.p.ROOT), kernel=f.p.CORE_SHA, leads=["T4", "A"],
             ports=f.np.kron(f.np.eye(2), [[1,0],[0,1],[0,-1],[-1,0]]).astype(int).tolist(),
             record_id=None, nodes=100, files={key: {"sha": key} for key in ("mesh","parts","pads","region")})
    r["id"] = digest(r)
    original = {"rows": [dict(T=matrix)]}
    receipt = {"response": digest(original)}
    meta = dict(key="U1_R1_14", pct=14, index=0, zero=True, pair=None, variant="native",
                volume_ml=10., actual_ml=10., target_ml=10.)
    steps = [meta, dict(meta, key="U1_R1_23", pct=23, index=1, zero=False)]
    if group == "approx":
        steps[1].update(key="U1_R1_14_23__sphere_0", variant="sphere_0", pair="U1_R1_14_23")
    if domain == "expanded":
        steps.insert(0, dict(meta, key="VI_control", zero=False, variant="VI_control"))
    q = dict(r, study="VII", group=group, block=group, rr=1, steps=steps,
             batch_id="U1_demo", set_id="U1_sample", role="numerical_control", source="original")
    q.update(dict.fromkeys(f.BIND, "test"))
    q.update(domain=domain, parent_id=r["id"], parent_request_sha=digest(r),
             parent_response_sha=receipt["response"])
    del q["id"]
    q["id"] = digest(q)
    qc = dict(shared=True, iterations=10, operator=1, right_hand_sides=4, factorizations=1,
              system_relative_residual=1e-10, reciprocity_ohm=0., identity=1e-11)
    rows = [dict(key=s["key"], T=copy.deepcopy(matrix), volume_ml=s["volume_ml"], qc=qc.copy())
            for s in steps]
    rows[-1]["T"][0][1] = rows[-1]["T"][1][0] = 1.002
    rows[-1]["T"][2][3] = rows[-1]["T"][3][2] = -1.003
    ans = dict(rows=rows, id=q["id"], input_sha=digest(q), shared=True, group_sha=q["driver_sha"])
    return q, ans, (r, original, receipt)


def decode(q, ans, parent, ref=None):
    return f.decode(q, ans, parent, digest(ans), ref)


class Checks(unittest.TestCase):
    def setUp(self):
        stop = patch.object(f.subprocess, "Popen", side_effect=AssertionError("solver_forbidden"))
        self.addCleanup(stop.stop)
        self.process = stop.start()

    def tearDown(self):
        self.process.assert_not_called()

    def test_polarity_and_delta(self):
        for domain in ("strict", "expanded"):
            for group in f.GROUPS:
                rec = decode(*synthetic(domain, group=group))
                self.assertEqual(len(rec["rows"]), 4)
                self.assertEqual([x["zero"] for x in rec["rows"]], [True, True, False, False])
                f.np.testing.assert_allclose([x["dz_mohm"] for x in rec["rows"]], [0,0,2,-3])
                self.assertEqual(rec["max_common"], 0)

    def test_local_zero(self):
        for q in (1024, 4096):
            req, ans, vi = synthetic(points=q)
            t = ans["rows"][1]["T"]
            t[0][1] = t[1][0] = 1.001
            if q == 4096:
                with self.assertRaisesRegex(ValueError, "zero_shift"):
                    decode(req, ans, vi)
            else:
                r = decode(req, ans, vi)
                self.assertAlmostEqual(r["zero_shift_ohm"], .001)
                self.assertAlmostEqual(r["rows"][2]["dz_mohm"], 1.)
                with self.assertRaisesRegex(ValueError, "group_zero"):
                    decode(req, ans, vi, vi[1]["rows"][0]["T"])

    def test_full_zero_including_off_channel(self):
        req, ans, vi = synthetic()
        t = ans["rows"][0]["T"]
        t[1][3] = t[3][1] = 1.e-7
        with self.assertRaisesRegex(ValueError, "VI_control"):
            decode(req, ans, vi)

    def test_bad_solver(self):
        for k, v in (("factorizations",2), ("right_hand_sides",2), ("iterations",0),
                     ("operator",0), ("shared",False), ("identity",1.e-7), ("identity",-1),
                     ("system_relative_residual",float("nan")), ("reciprocity_ohm",1.e-7)):
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                req, ans, vi = synthetic()
                ans["rows"][-1]["qc"][k] = v
                f.decode(req, ans, vi, "test")
        for field in ("input_sha","id","group_sha","shared"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                req, ans, vi = synthetic()
                ans[field] = None
                decode(req, ans, vi)
        for change in (lambda a: a.pop(), lambda a: a.reverse(),
                       lambda a: a[-1].update(volume_ml=-1),
                       lambda a: a[0]["T"][0].__setitem__(1, -3.0)):
            with self.assertRaises(ValueError):
                req, ans, vi = synthetic()
                change(ans["rows"])
                decode(req, ans, vi)

    def test_approval(self):
        for argv in (["--solve"], ["--parents","p","--index","i","--solve","--approve","x"],
                     ["--resume","a"*20,"--group-id","b"*20,"--solve"],
                     ["--resume","a"*20,"--group-id","b"*20,"--approve","x"],
                     ["--resume","..","--group-id","b"*20]):
            with self.assertRaises(ValueError):
                f.main(argv)

    def test_mask_version(self):
        note = read(f.REAL7/"real"/"receipt.json")
        self.assertEqual(sha(f.REAL7/"real"/"receipt.json"), f.BASE_RECEIPT)
        archived = f.REAL7/"versions"/(note["program"]+".py")
        self.assertEqual(sha(archived), note["program"])
        self.assertEqual(f.mask_stamp(archived.read_bytes()), note["methods"])
        f.verify_methods(note)
        with self.assertRaisesRegex(ValueError, "real7_methods"):
            f.verify_methods(dict(note, methods="0"*64))
        with self.assertRaisesRegex(ValueError, "real7_program"):
            f.verify_methods(dict(note, program="../other"))

    def test_accepted_inputs_and_counts(self):
        # Отдельная проверка чтения реальных долей с повреждением только в памяти.
        from motion7.api7 import validate_counts
        g = read(f.REAL7/"real"/"expanded.json")[0]
        region = f.loadmat(g["region"]["path"])
        q = g["points"]
        counts = f.loadmat(g["steps"][0]["path"])["counts"]
        bone = counts[:, 0, 2].copy()
        self.assertAlmostEqual(validate_counts(counts, region, q, bone),g["steps"][0]["actual_ml"])
        with self.assertRaisesRegex(ValueError, "counts_layout"):
            validate_counts(counts[:-1], region, q)
        with self.assertRaisesRegex(ValueError, "changed_bone"):
            validate_counts(counts, region, q, bone+1)
        counts[0,0,0] += 1
        with self.assertRaisesRegex(ValueError, "partition"):
            validate_counts(counts, region, q)

    def test_protocol(self):
        for field, value in (("frequency",1000), ("device","other"), ("confirmed",False),
                             ("anchor","U2_R1"), ("column",2), ("ports",[[0,0]])):
            req, ans, vi = synthetic()
            req[field] = value
            del req["id"]
            req["id"] = digest(req)
            ans.update(input_sha=digest(req),id=req["id"])
            with self.assertRaises(ValueError):
                decode(req,ans,vi)

    def test_grouping(self):
        q, _, _ = synthetic()
        for k, v in (("policy","nearest"), ("points",4096)):
            self.assertEqual(f.grouped(q), f.grouped(dict(q, **{k:v})))
        for k in ("leads","record_id","anchor","level","domain","source","ports","group","rho"):
            self.assertNotEqual(f.grouped(q), f.grouped(dict(q, **{k:"other"})))
        for key in ("pads","region","mesh","parts"):
            other = copy.deepcopy(q)
            other["files"][key]["sha"] = "other"
            self.assertNotEqual(f.grouped(q), f.grouped(other))

    def test_keys_and_screen(self):
        book = f.inventory()
        self.assertEqual(sum(len(x) for (_,g),x in book.items() if g=="real"),27)
        self.assertEqual(sum(len(x) for (_,g),x in book.items() if g=="approx"),23*38)
        exp = book["U1_R1","approx"]
        key = "U1_R1_14_23__sphere_VT"
        pct, index, pair, variant, status, target = exp[key]
        item = dict(key=key, pct=pct, index=index, pair=pair, variant=variant,
                    target_ml=target, actual_ml=target, drift_mm=0.)
        g = dict(anchor="U1_R1", subject="U1", rr=1, group="approx", status=f.p.STATUS,
                 steps=[item], rejected=[])
        self.assertEqual(status,"clear")
        f.validate_keys(g, exp, True)
        with self.assertRaisesRegex(ValueError, "missing_state"):
            f.validate_keys(g, exp)
        for change in (dict(index=9), dict(pct=24), dict(pair="U1_R2_01_11"),
                       dict(key=pair+"__sphere_0",variant="sphere_0"), dict(drift_mm=.5),
                       dict(actual_ml=target+2), dict(target_ml=target+.1)):
            with self.assertRaises(ValueError):
                f.validate_keys(dict(g, steps=[dict(item,**change)]), exp, True)
        with self.assertRaisesRegex(ValueError, "cycle"):
            f.validate_keys(dict(g, rr=2), exp, True)

    def test_readback_and_pending(self):
        f.PRIVATE.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=f.PRIVATE) as tmp:
            d = Path(tmp)
            q, ans, vi = synthetic()
            f.write_once(d/"request.json", q)
            f.write_once(d/"response.json", ans)
            f.write_once(d/"accepted.json", decode(q,ans,vi))
            ref = f.recheck(d, q, vi)
            self.assertEqual(ref, ans["rows"][1]["T"])
            with self.assertRaisesRegex(ValueError, "immutable_output"):
                f.write_once(d/"request.json", {})
            f.write_once(d/"response.json.pending", {})
            with self.assertRaisesRegex(ValueError, "pending"):
                f.recheck(d, q, vi)

    def test_resume_only_selected(self):
        f.PRIVATE.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=f.PRIVATE) as tmp, patch.object(f, "Inputs") as cls:
            src = cls.return_value
            q, ans, vi = synthetic()
            first = q["batch_id"]
            keys = [first, "U1_other"]
            src.items = dict.fromkeys(keys)
            src.parents = src.index = Path(__file__)
            src.parents_sha = src.index_sha = sha(__file__)
            src.domain, src.preview = "expanded", True
            src.code = b"test"
            src.versions = dict(adapter_sha=sha(f.__file__),driver_sha=f.h(src.code))
            src.parent.return_value = vi
            src.request.side_effect = lambda key, *_: (q if key==first else dict(q, level=2), [])
            root = Path(tmp)
            with patch.object(f, "PRIVATE", root), patch.object(f, "write_once", side_effect=store_test):
                result = f.prepare(src.parents, src.index, keys, "real")
                run = result["run"]
                home = root/run
                doc = read(home/"plan.json")
                b, = [b for b in doc["groups"] if first in b["batch_ids"]]
                src.parent.reset_mock()
                out = f.resume(run, b["id"])
                src.parent.assert_called_once_with(first)
                self.assertEqual(out["accepted"],0)
                for approval in ("bad",result["plan_sha"]):
                    with self.assertRaises(ValueError):
                        f.resume(run, b["id"], True, approval)
                d = home/first/"real"
                store_test(d/"response.json", ans)
                store_test(d/"accepted.json", decode(q,ans,vi))
                self.assertEqual(f.resume(run, b["id"])["accepted"],1)
                (d/"response.json").write_bytes(b"{}")
                with self.assertRaises((ValueError,KeyError)):
                    f.resume(run, b["id"])

    def test_driver(self):
        # Импорт старого генератора разрешён, его процедуру запуска не вызываем.
        code = f.driver().decode()
        self.assertLess(code.index("addpath"), code.index("trkg4_file_sha256(state.plan)"))
        for fragment in ("maxNumCompThreads(1)", "slot=1+mod(counter-1,16)",
                         "old{slot}=D", "solutions{slot}=struct", "found=slot",
                         "fractions(added,:)=region.original(added,:)", "identity<1.e-7",
                         "res<1e-7 && rec<1e-7", "contacts(load(p.files.pads.path)"):
            self.assertIn(fragment, code)
        self.assertNotIn("old{counter}",code)
        import group7
        prior = group7.source7().decode()
        start = "function [G,id]=regionGradient"
        self.assertEqual(code[code.index(start):], prior[prior.index(start):])


def store_test(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else f.encode(value))


if __name__ == "__main__":
    unittest.main()
