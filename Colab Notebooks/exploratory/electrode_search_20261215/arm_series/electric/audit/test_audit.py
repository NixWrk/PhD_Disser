"""Numerical, saved-answer and isolated end-to-end tests. No electrical jobs."""

import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_inputs as src
import audit_math as calc
import audit_results as results
import check_second as cli

FROZEN = src.original()
two, one, queue, contrasts, _, _ = src.load_modules()


def fixture_value(task, offset):
    """Artificial 2- or 4-port record. The joint term equals +0.5 mOhm."""
    n = len(task["leads"])
    m = task["mode"]
    step = {
        "base": 0,
        "arm_up": 0.003,
        "heart_down": -0.002,
        "both": 0.0015,
        "soft_up": 0.003,
        "lung_up": -0.004,
        "join_up": 0.005,
        "fat_up": 0.001,
    }[m]
    z = 30 + offset + step
    ports = [[float(100 * (k == j)) for j in range(2 * n)] for k in range(2 * n)]
    for i in range(n):
        ports[2 * i][2 * i + 1] = ports[2 * i + 1][2 * i] = z + i
    return dict(
        subject=task["subject"],
        leads=task["leads"],
        mode=m,
        level=task["level"],
        T=ports,
        J=[[1.0 + j / 10 for j in range(9)] for i in range(n)],
        rho=one.base.properties(m),
        qc=dict(
            system_relative_residual=1e-14, reciprocity_ohm=0.0, factorizations=1, right_hand_sides=2 * n
        ),
    )


def task_files(d, t, info, record):
    stage = d / "try1"
    stage.mkdir(parents=True)
    data = queue.encode(info)
    record.update(variant=t["variant"], input_sha=queue.digest(data))
    row = dict(id=t["id"], payload=record, sha256=queue.digest(queue.encode(record)), version=src.VERSION)
    raw = dict(id=t["id"], **{k: record[k] for k in ("input_sha", "qc", "T", "J")})
    if len(record["leads"]) == 1:
        raw["J"] = record["J"][0]
    for path, content in [
        (stage / "input.json", data),
        (stage / "response.json", queue.encode(raw)),
        (stage / "checked.json", queue.encode(row)),
        (d / "accepted.json", queue.encode(row)),
    ]:
        path.write_bytes(content)


class Arithmetic(unittest.TestCase):
    def test_design(self):
        calc.validate_design(contrasts.design())
        self.assertEqual(len(calc.EXTRA), 5)
        tasks = contrasts.design()
        tasks[0]["leads"] = ["T3", "R100"]
        with self.assertRaises(calc.AuditError):
            calc.validate_design(tasks)

    def test_partial_missing_is_not_zero(self):
        j = dict(
            subject="U1",
            leads="A",
            channel="A",
            metric="J_ohm",
            parameter="heart",
            level=2,
            caution="",
            **calc.comparison("J_ohm", 1, 1, 1),
        )
        waiting, absent = calc.heart_table([j, dict(j, leads="A+T4")])
        self.assertEqual(waiting["step_state"], "pending")
        self.assertEqual(absent["step_state"], "not_designed")
        self.assertIsNone(waiting["heart_step_mohm"])
        self.assertIsNone(absent["step_minus_linear_mohm"])
        step = dict(j, metric="delta_mohm", parameter="heart_down", fresh=-0.99)
        actual = calc.heart_table([j, step])[0]
        self.assertAlmostEqual(actual["step_minus_linear_mohm"], 0.01)

    def test_differential(self):
        for kind in calc.METRICS:
            for a, b, c in [
                (4, 4, 4),
                (0, 0.01, 0),
                (3, 1, 1.1),
                (-3, -2, -1),
                (10, 10.3, 10.01),
                (50.2701, 50.0, 50.2),
                (1e-15, -1e-15, 0),
                (0, 0, 0),
            ]:
                self.assertEqual(calc.comparison(kind, a, b, c), contrasts.comparison(kind, a, b, c))

    def test_limits_and_cancellation(self):
        r = calc.comparison("Z_ohm", 40, 40.5, 40.01)
        self.assertEqual((r["mesh_pass"], r["remap_pass"], r["total_pass"], r["limit_pass"]), (0, 0, 1, 0))
        self.assertEqual(calc.comparison("Z_ohm", 0.02, 0.02, 0)["limit_pass"], 1)
        self.assertEqual(calc.comparison("Z_ohm", 0.02, 0.02, 0)["one_percent_pass"], 0)
        self.assertEqual(calc.comparison("Z_ohm", 50.2701, 50, 50.2)["mesh_pass"], 0)

    def test_zeros_equality_and_nonfinite(self):
        for kind in ("J_ohm", "delta_mohm"):
            self.assertEqual(calc.comparison(kind, 0, 1, 1)["sign_stable"], 0)
            self.assertEqual(calc.comparison(kind, 2, 1.5, 1)["unresolved"], 1)
            self.assertEqual(calc.comparison(kind, -1, -1.2, -1)["unresolved"], 0)
            for x in (math.inf, math.nan):
                with self.assertRaises(calc.AuditError):
                    calc.comparison(kind, x, 1, 1)

    def test_heart_gate_only_last(self):
        def blocked(metric, name, level=2):
            row = dict(
                subject="U1",
                leads="A",
                channel="A",
                metric=metric,
                parameter=name,
                level=level,
                **calc.comparison(metric, 5, -3, 5),
            )
            return bool(calc.blockers([row]))

        for metric, name in (
            ("Z_ohm", "base"),
            ("Z_ohm", "both"),
            ("delta_mohm", "heart_down"),
            ("J_ohm", "heart"),
        ):
            self.assertTrue(blocked(metric, name))
            self.assertFalse(blocked(metric, name, 1))
        for metric, name in (("J_ohm", "fat"), ("delta_mohm", "both"), ("delta_mohm", "arm_up")):
            self.assertFalse(blocked(metric, name))

    def test_no_missing_or_borrowed_modes(self):
        values = {t["id"]: fixture_value(t, 0) for t in two.selected()}
        data = calc.measures(values)
        self.assertAlmostEqual(data["U2", "T3+R200", "R200", "delta_mohm", "both"], 0.5)
        self.assertAlmostEqual(data["U2", "T3+R200", "R200", "delta_mohm", "heart_down"], -2.0)
        values.pop("U2_T3_R200_arm_up")
        with self.assertRaises(calc.AuditError):
            calc.measures(values)

    def test_non_numeric_or_duplicate_cells(self):
        expected = [dict(id="x", previous=1.0), dict(id="y", previous=1.0)]
        for field in ("inf", "NaN", "1.00001"):
            with self.assertRaises(calc.AuditError):
                results.compare_rows(
                    [expected[0], dict(id="y", previous=field)], expected, lambda r: r["id"], "test"
                )
        with self.assertRaises(calc.AuditError):
            results.compare_rows(expected[:1] * 2, expected, lambda r: r["id"], "test")
        with self.assertRaises(calc.AuditError):
            src.decode(b'{"id":"a","id":"b"}')


class Stored(unittest.TestCase):
    def test_published_preview(self):
        # This specific frozen prefix had no rejected or skipped tasks.
        folder = src.HERE / "preview"
        manifest = src.read(folder / "manifest.json")
        self.assertEqual((manifest["n"], manifest["rows"], manifest["ok"]), (93, 468, False))
        initial = {
            t["id"]: src.read(one.first.RUNS / src.FIRST / t["id"] / "accepted.json")["payload"]
            for t in two.selected()
        }
        jobs = FROZEN["tasks"][: manifest["n"]]
        data = {t["id"]: src.read(src.OUT / t["id"] / "accepted.json")["payload"] for t in jobs}
        self.assertEqual(queue.digest(queue.encode(data)), manifest["technical"]["answers_sha256"])
        rows = calc.rebuild(initial, jobs, data)
        self.assertEqual(len(rows), manifest["rows"])
        stats = calc.statistics(rows, False)
        self.assertEqual(stats["1"]["Z_failed"], 12)
        self.assertEqual(stats["2"]["Z_failed"], 0)
        self.assertFalse(calc.blockers(rows))
        products = cli.package(rows, stats, True)
        for name, digest in manifest["files"].items():
            self.assertEqual(src.sha(folder / name), digest)
            self.assertEqual((folder / name).read_bytes(), products[name])

    def test_initial_pairs_readonly(self):
        tasks = FROZEN["tasks"][:8]
        base = {}
        answers = {}
        for t in tasks:
            folder = src.OUT / t["id"]
            self.assertEqual(src.read(src.OUT / "status.json")["jobs"][t["id"]], "ok")
            info = src.read(next(folder.glob("try*/input.json")))
            self.assertEqual(
                {k: v["sha"] for k, v in info["files"].items()},
                FROZEN["inputs"][f"{t['subject']}_L{t['level']}_{t['variant']}"]["files"],
            )
            answers[t["id"]], _ = results.checked_response(t, folder, info, one, queue)
        for t in two.selected():
            d = one.first.RUNS / src.FIRST / t["id"]
            base[t["id"]] = src.read(d / "accepted.json")["payload"]
        rows = calc.rebuild(base, tasks, answers)
        controls = results.controls_II(rows, base, True)
        replay = results.cross_check_subset(contrasts, FROZEN, base, answers, rows)
        self.assertEqual(replay, dict(rows=80, max_difference=0.0))
        self.assertEqual([x["rows"] for x in controls.values()], [4, 4])
        self.assertEqual(len(rows), 80)
        for level, failed in [(1, 3), (2, 0)]:
            group = [r for r in rows if r["level"] == level]
            self.assertEqual(calc.summary(group)["Z_base_failed"], failed)

    def test_physical_bases(self):
        src.check_bases(FROZEN["tasks"])
        self.assertEqual(len(calc.BASES), 11)
        self.assertEqual(len(calc.BASE_ONLY), 3)


class ArtificialRun(unittest.TestCase):
    """Never use the solver queue or its output directory for fixture writes."""

    @classmethod
    def setUpClass(cls):
        src.PRIVATE.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=src.PRIVATE)
        cls.addClassCleanup(tmp.cleanup)
        cls.temp = Path(tmp.name)
        cls.out = cls.temp / src.VERSION
        cls.out.mkdir()
        cls.inputs = {
            k: dict(subject=k[:2], level=int(k[4]), variant=k.split("_")[2]) for k in FROZEN["inputs"]
        }
        cls.initial = {t["id"]: fixture_value(t, 0) for t in two.selected()}
        cls.answers, cls.jobs, events = {}, {}, []
        (cls.out / "plan.json").write_bytes(queue.encode(FROZEN))
        for i, t in enumerate(FROZEN["tasks"]):
            key = t["id"]
            offset = 0.1 * t["level"] + (0.03 if t["variant"] == "fresh" else 0)
            v = fixture_value(t, offset)
            task_files(cls.out / key, t, results.info_for(t, cls.inputs, FROZEN), v)
            cls.answers[key] = v
            cls.jobs[key] = "ok"
            events.append(dict(id=key, state="ok", time=i, detail=""))
        (cls.out / "events.jsonl").write_bytes(b"".join(queue.encode(e) for e in events))
        cls.status = dict(version=src.VERSION, jobs=cls.jobs, latest=events[-1])
        (cls.out / "status.json").write_bytes(queue.encode(cls.status))
        with contextlib.redirect_stdout(io.StringIO()):
            contrasts.finish(cls.out, cls.jobs, FROZEN, cls.initial, cls.answers)
        cls.rows = calc.rebuild(cls.initial, FROZEN["tasks"], cls.answers)
        for name, tag in (("control_II.csv", "U1_T4_R100"), ("control_II_U2.csv", "U2_T3_R100")):
            selected = []
            for row in results.load_csv(cls.out / "comparison.csv"):
                if (
                    row["subject"] + "_" + row["leads"].replace("+", "_") == tag
                    and row["metric"] == "Z_ohm"
                    and row["parameter"] == "base"
                ):
                    selected.append(
                        dict(
                            set_id=tag, **{k: row[k] for k in ("level", "channel", *calc.VALUES, *calc.FLAGS)}
                        )
                    )
            (cls.temp / name).write_bytes(cli.table(selected))

    def reports(self):
        return results.verify_reports(
            self.out, self.jobs, FROZEN, self.initial, self.answers, self.rows, contrasts, queue
        )

    def test_full_arithmetic(self):
        self.assertEqual(len(self.rows), 792)
        report = self.reports()
        self.assertLess(report["max_difference"], 1e-10)
        state = results.snapshot(self.out, FROZEN["tasks"])
        self.assertEqual(state, self.status)
        last = calc.statistics(self.rows, True)["2"]
        self.assertEqual((last["heart_J_n"], last["heart_step_n"], last["interaction_n"]), (20, 14, 14))
        self.assertEqual(sum(r["level"] == 2 and calc.mandatory(r) for r in self.rows), 152)
        heart = calc.heart_table(self.rows)
        self.assertEqual(len(heart), 40)
        self.assertEqual(sum(r["step_state"] == "not_designed" for r in heart), 12)
        self.assertEqual(sum(r["step_state"] == "checked" for r in heart), 28)
        example = next(r for r in self.rows if r["level"] == 2 and r["metric"] == "Z_ohm")
        for field, x in (("mesh", 0.07), ("remap", 0.03), ("total", 0.1)):
            self.assertAlmostEqual(example[field], x)

    def test_terminal_failure_despite_complete_output(self):
        low = dict(
            subject="U1",
            leads="A",
            channel="A",
            metric="Z_ohm",
            parameter="base",
            level=2,
            **calc.comparison("Z_ohm", 10.13, 10.2, 10.23),
        )
        self.assertEqual(calc.failures(low), ["total"])
        self.assertTrue(calc.blockers([low]))
        self.assertEqual(
            cli.result_code(
                dict(partial=False, verified=True, complete=True, reasons=["last_transition_failed"])
            ),
            2,
        )

    @contextlib.contextmanager
    def changed(self, path, content):
        old = path.read_bytes()
        try:
            path.write_bytes(content)
            yield
        finally:
            path.write_bytes(old)

    def test_report_tamper(self):
        for file in results.REPORTS:
            path = self.out / file
            if file == "result.md":
                data = path.read_bytes().replace(b"268", b"264")
            elif file == "summary.json":
                s = src.read(path)
                s["levels"]["2"]["Z_failed"] += 1
                data = queue.encode(s)
            else:
                rows = results.load_csv(path)
                rows[-1] = rows[0]
                data = cli.table(rows)
            with self.subTest(file=file), self.changed(path, data), self.assertRaises(calc.AuditError):
                self.reports()

    def test_changes_after_acceptance(self):
        t = FROZEN["tasks"][0]
        d = self.out / t["id"]
        info = results.info_for(t, self.inputs, FROZEN)
        for file in ("try1/input.json", "try1/response.json", "try1/checked.json", "accepted.json"):
            path = d / file
            data = src.read(path)
            if file.endswith("response.json"):
                data["J"][0][7] *= 2
            else:
                data["id"] += "_other"
            with (
                self.subTest(file=file),
                self.changed(path, queue.encode(data)),
                self.assertRaises(calc.AuditError),
            ):
                results.checked_response(t, d, info, one, queue)

    def test_valid_hash_but_bad_physics(self):
        t = FROZEN["tasks"][0]
        info = results.info_for(t, self.inputs, FROZEN)
        for i, k in enumerate(("residual", "symmetry", "passivity", "factorizations", "reciprocity")):
            value = fixture_value(t, 0)
            if k == "residual":
                value["qc"]["system_relative_residual"] = 1e-7
            elif k == "symmetry":
                value["T"][1][0] += 1e-5
            elif k == "passivity":
                value["T"][1][0] = value["T"][0][1] = 101.0
            elif k == "factorizations":
                value["qc"]["factorizations"] = 2
            else:
                value["qc"]["reciprocity_ohm"] = 1e-7
            path = self.temp / ("bad" + str(i))
            task_files(path, t, info, value)
            with self.subTest(case=k), self.assertRaises(calc.AuditError):
                results.checked_response(t, path, info, one, queue)

    def test_variant_and_shape(self):
        t = FROZEN["tasks"][0]
        d = self.out / t["id"]
        info = results.info_for(t, self.inputs, FROZEN)
        with self.assertRaises(calc.AuditError):
            results.checked_response(dict(t, variant="fresh"), d, info, one, queue)
        path = d / "try1/response.json"
        raw = src.read(path)
        raw["J"] = [v for row in raw["J"] for v in row]
        with self.changed(path, queue.encode(raw)), self.assertRaises(calc.AuditError):
            results.checked_response(t, d, info, one, queue)

    def test_marker_and_dependency(self):
        bad = src.read(self.out / "status.json")
        key = FROZEN["tasks"][0]["id"]
        bad["jobs"][key] = "pending"
        with self.changed(self.out / "status.json", queue.encode(bad)), self.assertRaises(calc.AuditError):
            results.snapshot(self.out, FROZEN["tasks"])
        log = self.out / "events.jsonl"
        with self.changed(log, b""), self.assertRaises(calc.AuditError):
            results.snapshot(self.out, FROZEN["tasks"])

    def test_partial_uses_only_complete_triples(self):
        subset = {t["id"]: self.answers[t["id"]] for t in FROZEN["tasks"][:7]}
        rows = calc.rebuild(self.initial, FROZEN["tasks"], subset)
        self.assertEqual(len(rows), 60)
        proof = results.cross_check_subset(contrasts, FROZEN, self.initial, subset, rows)
        self.assertLess(proof["max_difference"], 1e-10)
        with self.assertRaises(calc.AuditError):
            results.cross_check_subset(contrasts, FROZEN, self.initial, subset, rows[:-1])

    def test_last_validation_rejects_replaced_answer(self):
        t = FROZEN["tasks"][0]
        info = results.info_for(t, self.inputs, FROZEN)
        d = self.out / t["id"]
        record = results.checked_response(t, d, info, one, queue)[1]
        path = d / "try1/response.json"
        records = {k: record for k in self.answers}
        with (
            self.changed(path, path.read_bytes() + b" "),
            self.assertRaisesRegex(calc.AuditError, "changed answer"),
        ):
            results.final_check(self.out, self.status, records, {})

    def test_control_variant(self):
        with patch.object(results, "R", self.temp):
            results.controls_II(self.rows, self.initial, True)
            f = self.temp / "control_II.csv"
            rows = results.load_csv(f)
            rows[3]["mesh_pass"] = "9"
            with self.changed(f, cli.table(rows)), self.assertRaises(calc.AuditError):
                results.controls_II(self.rows, self.initial, True)

    def test_incomplete_preflight(self):
        incomplete = dict(self.status, jobs=dict.fromkeys(self.jobs, "pending"))
        destination = self.temp / "preflight"
        with (
            patch.object(cli, "PRIVATE", destination),
            patch.object(results, "snapshot", return_value=incomplete),
            patch.object(src, "provenance", side_effect=AssertionError),
        ):
            response = cli.run(False)
            self.assertEqual(response["exit_code"], 3)
            self.assertFalse(response["ok"])
            self.assertFalse((destination / "checked_II.json").exists())

    def test_isolated_receipt(self):
        # Both path bindings and the entire source supplier point to test data.
        destination = self.temp / "receipts"
        supply = (self.inputs, self.initial, {}, one, queue, contrasts)
        with (
            patch.object(cli, "PRIVATE", destination),
            patch.object(cli, "TABLES", destination / "tables"),
            patch.object(src, "OUT", self.out),
            patch.object(src, "provenance", return_value=supply),
            patch.object(results, "R", self.temp),
        ):
            preview = cli.run(True)
            self.assertEqual(preview["exit_code"], 0, preview["reasons"])
            self.assertFalse(preview["ok"])
            seal = destination / "checked_II.json"
            self.assertFalse(seal.exists())
            full = cli.run(False)
            self.assertTrue(full["ok"], full["reasons"])
            self.assertEqual(src.read(seal)["rows"], 792)
            saved = seal.read_bytes()
            self.assertFalse(cli.run(True)["ok"])
            self.assertEqual(saved, seal.read_bytes())
            with self.changed(self.out / "result.md", b"wrong"):
                self.assertEqual(cli.run(False)["exit_code"], 2)
                self.assertFalse(src.read(seal)["ok"])


if __name__ == "__main__":
    unittest.main()
