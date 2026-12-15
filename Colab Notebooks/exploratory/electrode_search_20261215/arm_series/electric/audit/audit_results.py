"""Queue snapshot, source answers, independent numerical and report checks."""

from collections import Counter
import contextlib
import csv
import io
import math
import re
from unittest.mock import patch

from audit_inputs import R, VERSION, decode, read, sha
from audit_math import VALUES, FLAGS, identity, need, AuditError, summary

TABLE_TOL = 1e-10
REPORTS = ("jobs.csv", "comparison.csv", "result.md", "summary.json")
STATES = {
    "pending",
    "running",
    "waiting",
    "ok",
    "paused",
    "blocked",
    "failed",
    "rejected",
    "invalid",
    "retry",
}
HALTED = {"blocked", "failed", "rejected", "invalid"}


def snapshot(out, tasks):
    """Snapshot only once. If II advances, its later answers belong to a later check."""
    status = read(out / "status.json")
    jobs = status["jobs"]
    keys = {t["id"] for t in tasks}
    need(out.name == status["version"] == VERSION and set(jobs) == keys, "II queue scope/version")
    need(set(jobs.values()) <= STATES, "unknown or excluded queue state")
    marker = status["latest"]
    need(marker["id"] in jobs and marker["state"] == jobs[marker["id"]], "queue marker")
    history = {}
    # The event precedes the atomic status update. Ignore all records after the marker.
    with (out / "events.jsonl").open("rb") as stream:
        for line in stream:
            event = decode(line)
            need(event["id"] in keys and event["state"] in STATES, "queue event outside scope")
            history[event["id"]] = event
            if event == marker:
                break
        else:
            raise AuditError("event not committed")
    for t in tasks:
        k = t["id"]
        if jobs[k] == "pending":
            continue
        need(k in history and history[k]["state"] == jobs[k], "event state " + k)
        if jobs[k] == "ok":
            need(history[k]["detail"] in ("", "verified cache", "recovered"), "invalid success " + k)
            need(all(jobs[d] == "ok" for d in t["after"]), "unaccepted prerequisite " + k)
    return status


def sealed(out, jobs):
    return len(jobs) == 268 and set(jobs.values()) == {"ok"} and all((out / f).is_file() for f in REPORTS)


def info_for(t, inputs, plan):
    entry = inputs[f"{t['subject']}_L{t['level']}_{t['variant']}"]
    return dict(entry, leads=t["leads"], id=t["id"], rho=plan["rho"][t["mode"]])


def checked_response(t, folder, info, one, queue):
    """Recover immutable staging / request / raw record and audit variant separately."""
    import numpy as np

    tag = t["id"]
    try:
        v = one.recover(t, folder, info, VERSION, {})
        need(
            set(v) == {"subject", "level", "mode", "leads", "variant", "rho", "T", "qc", "input_sha", "J"},
            "payload schema " + tag,
        )
        need(v["variant"] == t["variant"] and info["variant"] == t["variant"], "variant " + tag)
        record = read(folder / "accepted.json")
        need(
            record == dict(id=tag, version=VERSION, payload=v, sha256=queue.digest(queue.encode(v))),
            "accepted fields " + tag,
        )
        attempts = sorted(f for f in folder.glob("try*") if f.is_dir())
        need([a.name for a in attempts] in (["try1"], ["try1", "try2"]), "attempt count " + tag)
        active = attempts[-1]
        need(not any((a / "checked.json").exists() for a in attempts[:-1]), "ambiguous attempt " + tag)
        for file in ("accepted.json", active.name + "/checked.json"):
            need((folder / file).read_bytes() == queue.encode(record), "staging " + tag)
        response = active / "response.json"
        raw = read(response)
        n = len(t["leads"])
        count = np.asarray(raw["J"]).shape
        need(
            set(raw) == {"input_sha", "id", "T", "J", "qc"}
            and (count == (n, 9) or (n == 1 and count == (9,))),
            "raw dimensions " + tag,
        )
        need(
            all(type(x) in (float, int) for row in ([raw["J"]] if count == (9,) else raw["J"]) for x in row),
            "raw derivatives " + tag,
        )
        qc = v["qc"]
        need(
            set(qc) == {"system_relative_residual", "reciprocity_ohm", "right_hand_sides", "factorizations"}
            and all(type(x) in (float, int) and math.isfinite(x) for x in qc.values()),
            "QC schema " + tag,
        )
        for matrix in (raw["T"], v["J"]):
            need(
                all(type(x) in (float, int) and math.isfinite(x) for row in matrix for x in row),
                "numeric matrix " + tag,
            )
        tmat = np.asarray(raw["T"], dtype=float)
        reciprocity = float(np.max(np.abs(tmat - tmat.T)))
        need(reciprocity < 1e-7 and np.linalg.eigvalsh(tmat).min() > 0, "matrix " + tag)
        evidence = dict(
            input=v["input_sha"],
            response=sha(response),
            accepted=sha(folder / "accepted.json"),
            payload=record["sha256"],
            attempts=len(attempts),
            symmetry_ohm=reciprocity,
        )
        return v, evidence
    except AuditError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AssertionError, IndexError) as err:
        # Redact source paths, absolute coordinates and numerical arrays in producer errors.
        label = "raw/request/acceptance"
        if isinstance(err, ValueError) and str(err).startswith(tag):
            message = str(err)[len(tag) :].strip()
            if message in ("request", "source", "response", "checked copy", "rejected", "passivity"):
                label = message
        raise AuditError(label + " " + tag) from err


def responses(out, plan, inputs, jobs, one, queue, invalid):
    expected = {key for key, state in jobs.items() if state == "ok"}
    actual = {f.parent.name for f in out.glob("*/accepted.json")}
    need(expected <= actual <= jobs.keys(), "missing or foreign accepted file")
    if len(expected) == len(jobs):
        need(actual == expected and not any(out.glob("*/rejected.json")), "unsealed results")
    answers, records = {}, {}
    for task in plan["tasks"]:
        key = task["id"]
        if key not in expected:
            continue
        info = info_for(task, inputs, plan)
        try:
            answers[key], records[key] = checked_response(task, out / key, info, one, queue)
        except AuditError as exc:
            invalid[key] = str(exc)
    maxima = {
        k: max((a["qc"][k] for a in answers.values()), default=None)
        for k in ("system_relative_residual", "reciprocity_ohm")
    }
    maxima["matrix_asymmetry_ohm"] = max((v["symmetry_ohm"] for v in records.values()), default=None)
    scope = {
        k: dict(Counter(v[k] for v in answers.values())) for k in ("subject", "level", "mode", "variant")
    }
    scope["disputed_U2"] = sum(bool(t["flag"]) for t in plan["tasks"] if t["id"] in answers)
    return (
        answers,
        records,
        dict(
            accepted=len(answers),
            maxima=maxima,
            scope=scope,
            attempts=sum(r["attempts"] for r in records.values()),
            answers_sha256=queue.digest(queue.encode(answers)),
            evidence_sha256=queue.digest(queue.encode(records)),
        ),
    )


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        data = csv.DictReader(stream)
        need(data.fieldnames and len(set(data.fieldnames)) == len(data.fieldnames), "duplicate column")
        return list(data)


def compare_rows(actual, expected, key, label):
    """Compare every field, including empty flags. Reject omissions, duplicates and extra cells."""
    pending = {key(r): r for r in expected}
    need(len(pending) == len(expected) == len(actual), label + " row count")
    worst = 0.0
    for r in actual:
        k = key(r)
        need(k in pending, label + " repeated or incorrect identity")
        ref = pending.pop(k)
        need(set(r) == set(ref), label + " fields")
        for field, x in ref.items():
            if field in VALUES:
                diff = abs(float(r[field]) - x)
                need(math.isfinite(diff) and diff < TABLE_TOL, label + " value " + field)
                worst = max(worst, diff)
            else:
                need(r[field] == str(x), label + " flag or label " + field)
    need(not pending, label + " missing rows")
    return worst


def controls_II(rows, initial, require_all):
    """Both 4-row snapshots, including the L1-fresh to L2-previous link."""
    done = {}
    for filename, tag in (("control_II.csv", "U1_T4_R100"), ("control_II_U2.csv", "U2_T3_R100")):
        s, a, b = tag.split("_")
        saved = load_csv(R / filename)
        keys = {(str(level), ch) for level in (1, 2) for ch in (a, b)}
        need(
            len(saved) == 4
            and {(r["level"], r["channel"]) for r in saved} == keys
            and all(r["set_id"] == tag for r in saved),
            "control scope",
        )
        for i, channel in enumerate((a, b)):
            pair = {r["level"]: r for r in saved if r["channel"] == channel}
            need(
                float(pair["1"]["previous"]) == initial[tag]["T"][2 * i + 1][2 * i]
                and pair["2"]["previous"] == pair["1"]["fresh"],
                "control lineage",
            )
        subset = [
            dict(set_id=tag, level=r["level"], channel=r["channel"], **{k: r[k] for k in VALUES + FLAGS})
            for r in rows
            if r["subject"] == s
            and r["leads"] == a + "+" + b
            and r["metric"] == "Z_ohm"
            and r["parameter"] == "base"
        ]

        def ident(r):
            return str(r["level"]), r["channel"]

        present = {ident(r) for r in subset}
        worst = compare_rows([r for r in saved if ident(r) in present], subset, ident, filename)
        need(not require_all or present == keys, "incomplete control " + tag)
        done[tag] = dict(rows=len(subset), max_difference=worst, sha256=sha(R / filename))
    return done


def replay_report(contrasts, out, jobs, plan, initial, answers):
    """Generate the canonical four products in RAM using the pinned producer."""
    expected = {}

    def intercept(path, raw, replace=False):
        need(
            path.parent == out and path.name in REPORTS and path.name not in expected,
            "unexpected report product",
        )
        expected[path.name] = raw

    with patch.object(contrasts, "write", intercept), contextlib.redirect_stdout(io.StringIO()):
        rc = contrasts.finish(out, jobs, plan, initial, answers)
    need(rc == 0 and set(expected) == set(REPORTS), "incomplete report replay")
    return expected


def cross_check_subset(contrasts, plan, initial, answers, rows):
    """Run the original formulae on only the matched triples, without imputing missing jobs."""
    earlier = contrasts.measures(initial)
    expected = []
    selected = contrasts.selected()
    for level in (1, 2):
        sides = {}
        for variant in ("inherit", "fresh"):
            records = {
                t["source"]: answers[t["id"]]
                for t in plan["tasks"]
                if t["level"] == level and t["variant"] == variant and t["id"] in answers
            }
            ordered = [t for t in selected if t["id"] in records]
            with patch.object(contrasts, "selected", return_value=ordered):
                sides[variant] = contrasts.measures(records)
        for key, c in sides["fresh"].items():
            s, leads, channel, kind, name = key
            ref = contrasts.comparison(kind, earlier[key], sides["inherit"][key], c)
            expected.append(
                dict(
                    subject=s,
                    leads=leads,
                    channel=channel,
                    level=level,
                    metric=kind,
                    parameter=name,
                    caution="posterior_contour" if s == "U2" and "+R" in leads else "",
                    **ref,
                )
            )
        earlier = sides["fresh"]
    actual = [{k: str(v) for k, v in row.items()} for row in rows]
    return dict(rows=len(rows), max_difference=compare_rows(actual, expected, identity, "subset replay"))


def verify_reports(out, jobs, plan, initial, answers, rows, contrasts, queue):
    """Numerical cross-check first, then byte-for-byte replay including report text."""
    need(len(rows) == 792 and len(answers) == 268 and set(jobs) == set(answers), "full scope")
    job_rows = [dict(id=t["id"], state="ok", caution=t["flag"]) for t in plan["tasks"]]
    compare_rows(load_csv(out / "jobs.csv"), job_rows, lambda r: r["id"], "jobs")
    error = compare_rows(load_csv(out / "comparison.csv"), rows, identity, "comparison")
    expected = dict(
        version=VERSION,
        counts={"ok": 268},
        complete=True,
        levels={str(level): summary([r for r in rows if r["level"] == level]) for level in (1, 2)},
    )
    need(read(out / "summary.json") == expected, "summary statistics")
    text = (out / "result.md").read_text(encoding="utf-8")
    need(text.count(VERSION) == 1 and text.count("Принято 268 из 268 заданий.") == 1, "report identity")
    numeric = re.findall(r"^\| L(\d) → L(\d) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|$", text, re.M)
    columns = ("Z_base_failed", "Z_failed", "delta_unresolved", "J_unresolved")
    need(
        numeric
        == [
            (str(level - 1), str(level), *(str(expected["levels"][str(level)][k]) for k in columns))
            for level in (1, 2)
        ],
        "report values",
    )
    products = replay_report(contrasts, out, jobs, plan, initial, answers)
    for name in REPORTS:
        need((out / name).read_bytes() == products[name], "report bytes " + name)
    return dict(max_difference=error, files={name: queue.digest(data) for name, data in products.items()})


def final_check(out, status, records, reports):
    """Reject changes while the full release is being checked."""
    need(read(out / "status.json") == status and sha(out / "plan.json") == VERSION, "queue changed")
    need({f.parent.name for f in out.glob("*/accepted.json")} == set(records), "accepted files changed")
    for tag, stamps in records.items():
        d = out / tag
        tmp = d / f"try{stamps['attempts']}"
        need(
            not (d / "rejected.json").exists()
            and sha(d / "accepted.json") == sha(tmp / "checked.json") == stamps["accepted"]
            and sha(tmp / "input.json") == stamps["input"]
            and sha(tmp / "response.json") == stamps["response"],
            "changed answer " + tag,
        )
    for name, digest in reports["files"].items():
        need(sha(out / name) == digest, "changed report " + name)
