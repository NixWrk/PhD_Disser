"""Независимые числа для тестов чтения. Без КТ и записей."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

if __package__:
    from . import check as ix
else:
    import check as ix

from check7r import catalog as c, field
from inverse9 import phases, source as src

HERE = Path(__file__).resolve().parent


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, sort_keys=True, separators=(",", ":"))+"\n").encode()
    path.write_bytes(data)
    return c.digest(data)


def matrix(z):
    return dict(T=[[10., z], [z, 10.]], qc=dict(system_relative_residual=0., reciprocity_ohm=0.,
                factorizations=1, right_hand_sides=2, shared=True, iterations=1, operator=1, identity=0.))


def fixture(folder):
    """Два условных кадра. Обе сетки, обе квадратуры и оба правила."""
    anchor = "TEST_R1"
    expected = {anchor+"_"+str(n): dict(zero=n == 0, pct=n, index=n, variant="native",
                pair=None, target_ml=10.+n, screen="clear") for n in (0, 1)}
    parents, answers, ledger = {}, {}, {}
    ctx = dict(index=({}, "index"), driver="driver", domain="expanded", scope={},
               parents_sha=c.digest(b"parents"), preview=False, adapter_sha="adapter")
    for j, (level, points, policy) in enumerate(sorted(phases.REPEATS)):
        k = f"test{j}"
        meta = dict(batch_id=k, subject="TE", anchor=anchor, policy=policy, level=level,
                    points=points, set_id="TEST", role="main" if (level, points)==(2, 4096)
                    else "numerical_control", source="retry")
        path = folder/"six"/k
        p = dict(meta, folder=str(path), leads=["X"], record_id=None)
        files = {f: {"sha": f} for f in ("mesh", "parts", "pads", "region", "step0")}
        common = dict(device="Scorpion", frequency=100000, confirmed=True, kernel=field.KERNEL,
                      status=c.STATUS, rho=field.RHO, column=1 if policy=="soft" else 2,
                      leads=["X"], record_id=None, ports=[], nodes=4)
        q6 = dict(meta, **common, study="VI", steps=[0], files=files)
        q6["id"] = field.request_id(q6)
        qh = put(path/"request.json", q6)
        rh = put(path/"response.json", dict(id=q6["id"], input_sha=qh, rows=[dict(matrix(1.), step_ml=0)]))
        ah = put(path/"accepted.json", dict(input=qh, response=rh, residual=0., reciprocity=0.,
                 rows=[dict(step_ml=0, lead="X", z_ohm=1., dz_mohm=0.)]))
        p.update(request_sha=qh, accepted_sha=ah)
        parents[k] = p
        binding = dict(meta, group="real", domain="expanded", status=c.STATUS, parents_sha=ctx["parents_sha"],
                       driver_sha="driver", index_sha="index", parent_id=q6["id"],
                       parent_request_sha=qh, parent_response_sha=rh, parent_accepted_sha=ah,
                       mesh_sha="mesh", parts_sha="parts", pads_sha="pads", base_region_sha="region",
                       region_sha="new", local_zero_sha="s0", zero_sha="step0", base_cells=1)
        geo = dict(subject="TE", anchor=anchor, rr=1, status=c.STATUS, region={"sha": "new"},
                   base_region={"sha": "region"}, base_region_sha="region", base_cells=1, cells=2,
                   zero_sha="step0", new_zero_sha="s0", extra_zero_fraction=0., steps=[], rejected=[])
        ctx["index"][0][field.geometry_key(p, files, "real")] = geo
        q = dict(binding, **common, adapter="adapter", study="VII", block="real", rr=1,
                 files=dict(files, region={"sha":"new"}, step0={"sha":"s0"}),
                 steps=[dict(key="VI_control", zero=False, volume_ml=10.)])
        r = dict(shared=True, group_sha="driver", rows=[dict(matrix(1.), key="VI_control", volume_ml=10.)])
        a = dict(binding, rows=[], residual=0., reciprocity=0., identity=0., max_common=0., zero_shift_ohm=0.)
        for n, (key, spec) in enumerate(expected.items()):
            step = dict(spec, key=key, actual_ml=10.+n, volume_ml=10.+n)
            geo["steps"].append(dict(step, sha=f"s{n}"))
            q["steps"].append(step)
            q["files"][f"step{n+1}"] = {"sha": f"s{n}"}
            z = 1.+n*.001
            r["rows"].append(dict(matrix(z), key=key, volume_ml=10.+n))
            a["rows"].append(dict(meta, **step, lead="X", phase=n, rr=1, group="real", domain="expanded",
                                  parent_id=q6["id"], status=c.STATUS, z_ohm=z, dz_mohm=float(n)))
        q["id"] = r["id"] = a["request_id"] = field.request_id(q)
        for row in a["rows"]:
            row["request_id"] = q["id"]
        d = folder/k/"real"
        a["request_sha"] = r["input_sha"] = put(d/"request.json", q)
        a["response_sha"] = put(d/"response.json", r)
        answers[k] = put(d/"accepted.json", a)
        for name in ("request", "response", "accepted"):
            ledger[f"{k}/real/{name}.json"] = src.sha(d/(name+".json"))
        ctx["scope"][k, "real"] = (a["request_sha"], field.json_sha([]))
    checks = [dict(policy=policy, a=u, b=v, ratio=0., spread_mohm=0.)
              for policy in ("nearest", "soft") for u, v in phases.EDGES]
    cp = dict(passed=True, domain="expanded", answers=answers, checks=checks)
    ledger["results/case0000.json"] = put(folder/"case0000.json", cp)
    unit = dict(set_id="TEST", anchor=anchor, ids=list(parents), group="real")
    return unit, parents, ctx, expected, ledger


class Loading(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.enterContext(patch.object(ix, "LEDGER", self.folder))
        self.enterContext(patch.object(ix, "ROOT", self.folder))
        self.args = fixture(self.folder)
        self.unit, self.parents, self.ctx, self.expected, self.index = self.args

    def test_group(self):
        for p in self.parents.values():
            ix.phase_request(p, field.parent_files(p), self.ctx, self.expected)
        series = ix.load_group(0, *self.args)
        self.assertEqual(len(series), 8)
        for rows in series.values():
            self.assertEqual(list(rows), list(self.expected))
            self.assertEqual(rows["TEST_R1_1"]["X"]["dz_mohm"], 1.)
            self.assertNotIn("VI_control", rows)

    def test_queue_pending(self):
        with self.assertRaisesRegex(ValueError, "run_pending"):
            ix.load()

    def test_other_source(self):
        self.parents["test0"]["source"] = "other"
        with self.assertRaisesRegex(ValueError, "foreign_source"):
            ix.load_group(0, *self.args)

    def test_archive_sha(self):
        self.index["test2/real/request.json"] = "wrong"
        with self.assertRaisesRegex(ValueError, "phase_receipt"):
            ix.load_group(0, *self.args)

    def test_response_tampered(self):
        f = self.folder/"test1/real/response.json"
        f.write_bytes(f.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "sha_response"):
            ix.load_group(0, *self.args)

    def test_false_acceptance(self):
        path = self.folder/"case0000.json"
        cp, _ = c.read(path)
        cp["checks"][0]["ratio"] = .9
        self.index["results/case0000.json"] = put(path, cp)
        with self.assertRaisesRegex(ValueError, "grid_mismatch"):
            ix.load_group(0, *self.args)

    def test_completed_and_archive(self):
        sample = {"queue.json":b"queue", "plan.json":b"plan", "parents.json":b"parents"}
        self.index.update({k:c.digest(v) for k,v in sample.items()})
        self.enterContext(patch.object(ix, "QUEUE_SHA", self.index["queue.json"]))
        archive = self.folder/("CT4D_"+ix.QUEUE_SHA[:16]+".zip")
        with ZipFile(archive, "w") as z:
            for name in self.index:
                z.writestr(name, sample[name] if name in sample else
                           (self.folder/name.removeprefix("results/")).read_bytes())
            z.writestr("SHA256.json", json.dumps(self.index))
        digest = src.sha(archive)
        receipt = dict(stored=True, storage_sha=digest, sha256=digest, local=archive.name,
                       files=len(self.index)+1)
        put(self.folder/"finished.json", dict(verified=receipt))
        put(self.folder/"field_archive.json", receipt)
        put(self.folder/"status.json", dict(stage="checked", running=[], done=360, total=360, pending=0))
        self.ctx.update(plan_sha=self.index["plan.json"], parents_sha=self.index["parents.json"])
        ready = (dict.fromkeys(self.parents), {}, {0:self.unit}, self.parents, self.ctx,
                 {"TEST_R1":{"real":self.expected}})
        with patch.object(ix, "prepare", return_value=ready):
            packets, series, audit = ix.load()
        self.assertEqual(packets.keys(), series.keys())
        self.assertEqual(audit["loaded_states"], 16)
        archive.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            ix.completed()


class Grid(unittest.TestCase):
    def test_protocol(self):
        protocol = dict(device="Scorpion", frequency_hz=100000, observation_tolerance_mohm=1.)
        ix.ref.check_protocol(protocol)
        for change in (dict(device="other"), dict(frequency_hz=50000),
                       dict(observation_tolerance_mohm=2.), dict(observation_tolerance_mohm=True)):
            with self.assertRaises(ValueError):
                ix.ref.check_protocol(protocol | change)

    def test_common_steps(self):
        files = {f:{"sha":f} for f in ("mesh","parts","pads","region","step0","step1","step2")}
        q6 = dict(ports=[], nodes=4, geometry="test", files=files, steps=[0,-6,6])
        volumes = {h:10.+h for h in q6["steps"]}
        steps = [dict(dh_ml=h, z_mm=0., shared6=True, volume_ml=volumes[h], actual_ml=h,
                      x_mm=0., y_mm=0., rx_rad=0., ry_rad=0., rz_rad=0., log_strain=0.)
                 for h in q6["steps"]]
        q7 = dict(q6, steps=steps)
        ix.ref.check_steps(q6, volumes, q7)
        for name in ("mesh", "step2"):
            with self.assertRaises(ValueError):
                ix.ref.check_steps(q6, volumes, dict(q7, files=files | {name:{"sha":"wrong"}}))
        with self.assertRaisesRegex(ValueError, "shared_steps"):
            ix.ref.check_steps(q6, volumes, dict(q7, steps=steps[:-1]))

    def test_ratio_threshold(self):
        a = {"row":{"z_ohm":.02}}
        b = {"row":{"z_ohm":0.}}
        self.assertEqual(ix.ratio(a, b), 1.)
        a["row"]["z_ohm"] += 1e-10
        self.assertGreater(ix.ratio(a, b), 1.)
        with self.assertRaises(ValueError):
            ix.ratio(a, {})

    def test_rejection(self):
        block = {p: {"X":dict(z_ohm=float(p[0]), dz_mohm=0.)} for p in phases.REPEATS}
        rows = [dict(policy=t, a=u, b=v, ratio=ix.ratio(block[*u,t], block[*v,t]), spread_mohm=0.)
                for t in ("nearest", "soft") for u,v in phases.EDGES]
        ix.verify_rejection(block, rows)
        with self.assertRaises(ValueError):
            ix.verify_rejection(block, rows[:-1])

    def test_mixed_group(self):
        unit = dict(group="real", set_id="test", anchor="TEST_R1", ids=list(range(8)))
        parents = {k:dict(source="retry" if k else "other") for k in unit["ids"]}
        with self.assertRaisesRegex(ValueError, "retry_scope"):
            ix.selection({"units":[unit]}, parents)

    def test_mesh_sign_and_tolerance(self):
        ids = {x:x for x in phases.REPEATS}
        six = {x:{("A",6):dict(z_ohm=1., dz_mohm=.1)} for x in ids}
        seven = {x:{"X":dict(z_ohm=1.)} for x in ids}
        checks = {((*u,t),(*v,t)):dict(within=True, sign_disagreements=0, ratio=0., max_dz_mohm=0.)
                  for t in ("nearest", "soft") for u,v in phases.EDGES}
        self.assertEqual(ix.reference_grid(ids, six, seven, checks), (0.,0.))
        key = next(iter(ids))
        seven[key]["X"]["z_ohm"] = 2.
        with self.assertRaisesRegex(ValueError, "z6_grid"):
            ix.reference_grid(ids, six, seven, checks)
        seven[key]["X"]["z_ohm"] = 1.
        six[key]["A",6]["dz_mohm"] = -.1
        with self.assertRaisesRegex(ValueError, "grid_sign"):
            ix.reference_grid(ids, six, seven, checks)

    def test_missing_node(self):
        rows = [dict(lead="X", dh_ml=h, z_mm=z, actual_ml=h, direct_mohm=h+z)
                for h,z in src.NODES]
        self.assertEqual(src.grid(rows, ("X",))[0]["X"][-6,0], -6)
        with self.assertRaises(ValueError):
            src.grid(rows[:-1], ("X",))


if __name__ == "__main__":
    unittest.main()
