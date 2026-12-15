"""Audit only. Run after II, or use --partial for a non-authorizing snapshot."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import sys
import uuid

import audit_inputs as src
import audit_math as calc
import audit_results as results

VERSION = src.VERSION
PRIVATE = src.PRIVATE
TABLES = src.HERE / "tables"
STATUS = "exploratory_hypothesis_not_validated"


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    with stage.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(stage, path)
    calc.need(path.read_bytes() == data, "audit output readback")


def as_json(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def table(rows):
    if not rows:
        return b""
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        calc.need(row.keys() == rows[0].keys(), "table layout")
        writer.writerow(row)
    return text.getvalue().encode()


def report(stats, partial):
    """Concise anonymous report using the same denominators as the CSVs."""
    header = "Частичная проверка" if partial else "Контроль завершённой серии"
    text = [
        f"# ЭС2.3е. {header} II",
        "",
        "У1 и У2, «Скорпион», 100 кГц. "
        "В таблице приведено число отклонённых сравнений среди доступных. "
        "Один канал может входить в разные физические наборы.",
        "",
        "| Сетки | Исходное Z | Остальные Z | J сердца | Шаг сердца | Все J | Все приращения |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def count(failed, n):
        return f"{failed} из {n}" if n else "нет данных"

    for level in (1, 2):
        h = stats[str(level)]
        counts = h["rows"]
        row = [
            f"L{level - 1} → L{level}",
            count(h["Z_base_failed"], h["Z_base_n"]),
            count(h["Z_modified_failed"], counts.get("Z_ohm", 0) - h["Z_base_n"]),
            count(h["heart_J_unresolved"], h["heart_J_n"]),
            count(h["heart_step_unresolved"], h["heart_step_n"]),
            count(h["J_unresolved"], counts.get("J_ohm", 0)),
            count(h["delta_unresolved"], counts.get("delta_mohm", 0)),
        ]
        text.append("| " + " | ".join(row) + " |")
    text += [
        "",
        "Для Z проверены сгущение, повторное определение долей тканей и сумма. "
        "Предел равен 0,02 Ом + 0,005·|Z в конце сравнения|. "
        "Для производных J и приращений требуется одинаковый ненулевой знак. "
        "Модуль каждой разности должен быть меньше модуля конечного эффекта.",
        "",
    ]
    h = stats["2"]
    chosen = next((r for r in h["groups"] if r["parameter"] == "heart"), None)
    if chosen:
        limits = "–".join(format(chosen[k], ".6f").replace(".", ",") for k in ("min_fresh", "max_fresh"))
        text += [
            f"По {chosen['n']} доступным строкам L2 диапазон производной по ln ρ сердца "
            f"составил {limits} Ом. "
            "Форма сердца фиксирована. Пределы диапазона описывают разные отведения и наборы.",
            "",
        ]
    if partial:
        text += ["Проверка неполная. Итогового допуска к серии III нет.", ""]
    elif any(h[k] for k in ("Z_failed", "heart_J_unresolved", "heart_step_unresolved")):
        text += ["Обязательные критерии последнего перехода нарушены. Переход к III заблокирован.", ""]
    else:
        text += [
            "Обязательные критерии последнего перехода выполнены. "
            "Для пяти сочетаний без собственной опоры в II требуется отдельный контроль в III.",
            "",
        ]
    text += [
        "У1 ТЕПС‑3 исключена. У2 с задней сборкой имеет спорный участок контура. "
        "Неопределённые производные и взаимодействия нельзя переносить в III. "
        "Проверка сеток не устанавливает точность на человеке.",
        "",
    ]
    return "\n".join(text).encode()


def package(rows, stats, partial):
    """Only anonymous numerical comparisons and set IDs leave private storage."""
    annotated = [calc.diagnostic(r) for r in rows]
    groups = [dict(level=level, **r) for level, h in stats.items() for r in h["groups"]]
    bases = []
    for key in (*calc.BASES, *calc.EXTRA):
        subject, *leads = key.split("_")
        a = [
            r
            for r in rows
            if r["subject"] == subject
            and r["leads"] == "+".join(leads)
            and r["level"] == 2
            and calc.mandatory(r)
        ]
        caution = calc.posterior(leads)
        bases.append(
            dict(
                subject=subject,
                leads="+".join(leads),
                posterior=caution,
                disputed_U2=int(bool(caution) and subject == "U2"),
                existing_base=int(key in calc.BASES),
                has_heart_step_design=int(key in calc.BASES and key not in calc.BASE_ONLY),
                needs_separate_base=int(key in calc.EXTRA),
                checked_last=len(a),
                failed_last=sum(bool(calc.failures(r)) for r in a),
            )
        )
    result = {"conclusions.md": report(stats, partial)}
    for name, items in (
        ("comparisons.csv", annotated),
        ("statistics.csv", groups),
        ("scope_III.csv", bases),
        ("heart.csv", calc.heart_table(rows)),
        ("limitations.csv", [r for r in annotated if r["issues"]]),
    ):
        if items:
            result[name] = table([dict(**r, partial=int(partial), status=STATUS) for r in items])
    return result


def outline(partial):
    return dict(
        version=VERSION,
        ok=False,
        partial=partial,
        complete=False,
        verified=False,
        status=STATUS,
        starts_solver=False,
        stage="preflight",
        reasons=[],
        n=0,
        rows=0,
        required=268,
        required_rows=792,
        checks={},
        levels={},
        counts={},
        blockers=[],
        release={},
        invalid_answers={},
        halted_jobs={},
        separate_bases_III=list(calc.EXTRA),
        no_heart_step_II=list(calc.BASE_ONLY),
        criterion=dict(
            Z_ohm="0.02 + 0.005*abs(end) for mesh, remap, total",
            one_percent="diagnostic_total_only",
            response="same nonzero sign; all three errors strictly below abs(fresh)",
            last_transition="L1_fresh_to_L2",
            mandatory=["Z_ohm", "heart_down", "J_heart"],
        ),
    )


def evaluate(receipt, frozen, snapshot, supplied, out):
    """Pure checks and report construction. Technical fixtures cannot publish a receipt."""
    inputs, initial, proof, one, queue, contrasts = supplied
    partial = receipt["partial"]
    jobs = snapshot["jobs"]
    receipt["checks"] = proof
    receipt["stage"] = "recover"
    answers, records, qc = results.responses(
        out, frozen, inputs, jobs, one, queue, receipt["invalid_answers"]
    )
    receipt.update(n=len(answers), technical=qc)
    calc.need(not receipt["invalid_answers"], "invalid_answers")
    receipt["stage"] = "arithmetic"
    rows = calc.rebuild(initial, frozen["tasks"], answers)
    receipt["rows"] = len(rows)
    receipt["levels"] = calc.statistics(rows, full=not partial)
    receipt["blockers"] = calc.blockers(rows)
    receipt["checks"]["snapshots"] = results.controls_II(rows, initial, not partial)
    receipt["checks"]["queue_status_sha256"] = queue.digest(queue.encode(snapshot))
    if partial:
        receipt["checks"]["subset_replay"] = results.cross_check_subset(
            contrasts, frozen, initial, answers, rows
        )
    receipt["stage"] = "reports"
    if receipt["complete"]:
        proof["reports"] = results.verify_reports(out, jobs, frozen, initial, answers, rows, contrasts, queue)
        results.final_check(out, snapshot, records, proof["reports"])
    else:
        calc.need(partial, "reports not sealed")
    receipt["verified"] = True
    if partial:
        receipt["reasons"].append("partial_only")
    if any(v in results.HALTED for v in jobs.values()):
        receipt["reasons"].append("queue_failure")
    if receipt["blockers"]:
        receipt["reasons"].append("last_transition_failed")
    return rows, records


def result_code(receipt):
    if not receipt["verified"] or "queue_failure" in receipt["reasons"]:
        return 2
    if receipt["partial"]:
        return 0
    return 0 if receipt["complete"] and not receipt["reasons"] else 2


def audit(receipt):
    partial = receipt["partial"]
    frozen = src.original()
    out = src.OUT
    status = results.snapshot(out, frozen["tasks"])
    jobs = status["jobs"]
    receipt.update(
        counts=dict(Counter(jobs.values())),
        complete=results.sealed(out, jobs),
        halted_jobs={k: v for k, v in jobs.items() if v in results.HALTED},
    )
    if not partial and not receipt["complete"]:
        failed = any(v in results.HALTED for v in jobs.values())
        receipt["reasons"].append("queue_failure" if failed else "awaiting_all_answers_and_reports")
        return 2 if failed else 3
    receipt["stage"] = "inputs"
    supplied = src.provenance(frozen)
    rows, records = evaluate(receipt, frozen, status, supplied, out)
    receipt["stage"] = "release"
    root = PRIVATE / "partial" if partial else TABLES
    products = package(rows, receipt["levels"], partial)
    for name, data in products.items():
        atomic(root / name, data)
        receipt["release"][name] = hashlib.sha256(data).hexdigest()
    evidence = as_json(records)
    atomic(PRIVATE / ("evidence_partial.json" if partial else "evidence_II.json"), evidence)
    receipt["evidence_file_sha256"] = hashlib.sha256(evidence).hexdigest()
    if not partial:
        results.final_check(out, status, records, receipt["checks"]["reports"])
    receipt["stage"] = "verified"
    return result_code(receipt)


def run(partial):
    receipt = outline(partial)
    target = PRIVATE / ("partial_II.json" if partial else "checked_II.json")
    # Invalidate a prior success before a fresh full verification. Never touch it in partial mode.
    if not partial and target.exists():
        atomic(target, as_json(dict(receipt, reasons=["verification_in_progress"])))
    try:
        code = audit(receipt)
    except Exception as exc:
        receipt["verified"] = False
        safe = str(exc) if isinstance(exc, calc.AuditError) else type(exc).__name__
        receipt["reasons"].append(receipt["stage"] + ": " + safe)
        code = 2
    receipt["ok"] = (
        code == 0
        and not partial
        and receipt["verified"]
        and receipt["complete"]
        and receipt["n"] == 268
        and receipt["rows"] == 792
        and not receipt["reasons"]
    )
    if not partial and code == 0 and not receipt["ok"]:
        code = 2
        receipt["reasons"].append("incomplete_acceptance")
    receipt["exit_code"] = code
    receipt["checked_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["audit_code"] = {
        name: src.sha(src.HERE / name)
        for name in ("check_second.py", "audit_inputs.py", "audit_results.py", "audit_math.py")
    }
    # An early, incomplete poll must not create a final receipt.
    if partial or receipt["complete"] or target.exists():
        atomic(target, as_json(receipt))
    elif code == 2:
        atomic(PRIVATE / "preflight_failure.json", as_json(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial", action="store_true", help="inspect current accepted subset without clearance"
    )
    args = parser.parse_args()
    # Protect the audit outputs, not the solver's queue. No query or launch of MATLAB.
    try:
        sys.path.insert(0, str(src.S))
        src.stamp(
            src.S / "queue_ctl.py",
            "fe222937fac1ae1bba38e0dd6a4db5a1e1c5b24786f919f2c76e564d77523a6d",
            "queue_ctl.py",
        )
        import queue_ctl as queue

        with queue.lock(PRIVATE):
            receipt = run(args.partial)
    except Exception as exc:
        receipt = outline(args.partial)
        receipt.update(exit_code=2, reasons=["audit_io_or_lock: " + type(exc).__name__])
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return receipt["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
