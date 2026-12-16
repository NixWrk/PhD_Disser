"""Reproduce the de-identified tables. Default mode reads and compares only."""
import argparse
import csv
import hashlib
import io
import sys

import audit_ct
import audit_signals
from common import HERE, HIDDEN, EXP, OCT, ROOT, SESSIONS, REGISTRY, read, registry, require
from sampling import links, summarize, thinning


def table(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue()


def coverage(pairs):
    main = {r["record"]: r for r in read(SESSIONS.parent / "holdout/windows.csv")
            if r["window"] == "main"}
    result = []
    for u, date in (("U2", audit_signals.O5), ("U1", audit_signals.N19), ("U2", audit_signals.N19)):
        group = [r for r in pairs if r["participant"] == u and r["date"] == date]
        subset = [r for r in group if r["pulse"] == "candidate"]
        available = [r for r in group if r["cycles"]]
        chest = date == audit_signals.O5
        if chest:
            for r in group:
                w = main[r["record"]]
                require(int(w["full"]) == int(r["cycles"]) + int(w["rejected"]), "full cycles")
        result.append(dict(subject=u, date=date, txt=len(group),
                           samples=sum(int(r["samples"]) for r in group),
                           marked=len(available), ge5=len(subset),
                           samples_in_ge5_windows=sum(audit_signals.interval(
                               r["start_s"], r["stop_s"], int(r["samples"])) for r in subset),
                           cycles_in_ge5_windows=sum(int(r["cycles"]) for r in subset),
                           full_before_rejection=sum(int(r["full"]) for r in main.values()) if chest else "",
                           cycles_guard2=sum(int(r["guard2_cycles"]) for r in group) if chest else "",
                           cycles_whole_files=sum(int(r["whole_cycles"]) for r in group) if not chest else ""))
    return result


def signatures(cases):
    # Pin inventory groups without publishing any per-file medical identifier.
    early = ROOT / "Experiments" / ("scorpion_v2_" + cases["U2"][0]["subject_alias"])
    groups = {
        "static": [REGISTRY, EXP / "scorpion_20261214/ct_fem/result.json"],
        "phases": [HIDDEN / "run/inputs.json", HIDDEN / "cardiac/phases.csv",
                   *[audit_ct.RR / (k + ".csv") for k in ("cardiac_dicom_metadata_by_subject",
                                                         "cardiac_gating_source_data", "chamber_volumes_by_rr")]],
        "oct05": [early / "metadata/inventory.local.json", early / "metadata/session_log.local.csv",
                  early / "PROTOCOL.md"],
        "oct22": [OCT / "record_identity.json", OCT / "metadata/inventory.local.json",
                  OCT / "annotations/session_1140/candidate_annotations.local.json", OCT / "PROTOCOL.md",
                  HIDDEN / "run/signal_qc.csv"],
        "nov19": [ROOT / "Experiments/posterior_20261119" / name
                  for name in ("PROTOCOL.md", "RECORDINGS.md")],
        "pairs": [SESSIONS / name for name in ("pairs.csv", "sources.sha256", "records_check.py")]
                 + [EXP / "critical_review_20261216/observed.csv"],
    }
    text = ""
    for label, paths in groups.items():
        result = hashlib.sha256()
        for path in paths:
            result.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
        text += result.hexdigest() + "  " + label + "\n"
    return text


def build():
    cases = registry()
    signals = audit_signals.collect(cases)
    coverage_rows = coverage(read(SESSIONS / "pairs.csv"))
    roster, frames = audit_ct.collect(cases)
    cycles, omitted, tests, transitions = [], [], [], []
    for group in frames:
        summary, drops = summarize(group)
        cycles.append(summary)
        omitted.extend(drops)
        tests.extend(thinning(group))
        transitions.extend(links(group))
    require(sum(r["n"] for r in cycles) == len(omitted) == 27 and
            sum(r["adjacent"] for r in cycles) == 23 and sum(r["pairs"] for r in cycles) == 88,
            "phase totals")
    require(len(transitions) == 23 and sum(r["comparisons"] for r in tests) == 721, "subsets")
    return {"volunteers.csv": table(roster), "rr.csv": table(cycles),
            "thinning.csv": table(tests), "transitions.csv": table(transitions),
            "deletion.csv": table(omitted), "signals.csv": table(signals),
            "windows.csv": table(coverage_rows), "sources.sha256": signatures(cases)}


def verify(create=False):
    outputs = build()
    for name, value in outputs.items():
        file = HERE / name
        if file.exists() or not create:
            require(file.read_text(encoding="utf-8") == value, "inventory changed")
    for name, value in outputs.items():
        file = HERE / name
        if create and not file.exists():
            with file.open("x", encoding="utf-8", newline="") as out:
                out.write(value)
        require(file.read_text(encoding="utf-8") == value, "output mismatch")
    print("OK: 3 subjects, 27 frames, 4 separate R-R segments, 58 TXT, 31 selected pairs.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true", help="create missing tables only")
    try:
        verify(cli.parse_args().create)
    except Exception as error:
        # Keep medical file names, identifiers and values out of the console.
        trace = error.__traceback__
        while trace.tb_next is not None and trace.tb_next.tb_frame.f_code.co_filename.startswith(str(HERE)):
            trace = trace.tb_next
        print(f"STOP {type(error).__name__} in {trace.tb_frame.f_code.co_name} line {trace.tb_lineno}",
              file=sys.stderr)
        sys.exit(1)
