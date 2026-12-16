"""Check file identities, simultaneous pairs and recorded time windows. No signal fitting."""
from collections import defaultdict
from decimal import Decimal
import importlib.util
from common import HIDDEN, EXP, OCT, ROOT, SESSIONS, js, read, require, sha, unique

O5, O22, N19 = "2026-10-05", "2026-10-22", "2026-11-19"
BEI = {"BEI1ohm_100kHz", "BEI2ohm_100kHz", "EMG1mV", "EMG2mV"}


def interval(start, stop, total, scale=1000):
    left, right = Decimal(str(start)) * scale, Decimal(str(stop)) * scale
    require(0 <= left < right <= total and int(left) == left and int(right) == right,
            "non-integral or invalid window")
    return int(right - left)


def txt(base, r):
    raw = (base / r["raw_relative_path"]).resolve()
    require(raw.is_relative_to(base.resolve()) and raw.suffix.lower() == ".txt"
            and raw.stat().st_size == r["bytes"] and sha(raw) == r["sha256"], "TXT identity")


def oct05(alias):
    base = ROOT / "Experiments" / ("scorpion_v2_" + alias)
    inv = js(base / "metadata/inventory.local.json")
    log = unique(read(base / "metadata/session_log.local.csv"), lambda r: r["record_id"])
    require(inv["experiment_date"] == O5 and inv["instrument"] == "Scorpion v2"
            and inv["instrument_excitation_hz"] == 100000, "05.10 identity")
    files = unique([r for r in inv["files"] if r.get("signal_input_candidate")],
                   lambda r: r["record_id"])
    require(set(files) == set(log) and len(files) == 18, "05.10 coverage")
    result = {}
    for key, r in files.items():
        m, qc = log[key], r["text_qc"]
        require(m["sha256"] == r["sha256"] and int(m["rows"]) == qc["rows"] > 0
                and BEI.issubset(qc["header"]) and not any(qc[k] for k in
                ("bad_width_rows", "bad_numeric_rows", "nonfinite_fields", "count_modulo256_bad_steps")),
                "05.10 quality")
        txt(base, r)
        rid = key[-3:]
        i = int(rid)
        require(rid not in result, "05.10 duplicate")
        if i <= 11:
            roles = (m["channel_1_role"], m["channel_2_role"])
            cross = i in (6, 11)
            require((roles == ("lateral_horizontal", "lateral_vertical") if cross else
                     set(roles) == {"ttrkg", "lateral_vertical" if i == 5 else "lateral_horizontal"}),
                    "05.10 lateral")
            kind = "lateral_cross" if cross else "arms_lateral"
        else:
            # Protocol confirmation supersedes the earlier missing numerical assignment.
            kind = "arms_teps" if i <= 17 else "arms_aeps"
        result[rid] = (kind, qc["rows"])
    require(set(result) == {f"{i:03}" for i in range(1, 19)}, "05.10 trials")
    return result


def oct22(aliases):
    inv = js(OCT / "metadata/inventory.local.json")
    frozen = OCT / "record_identity.json"
    ident = unique(js(frozen)["records"], lambda r: r["record_id"])
    ann = unique(js(OCT / "annotations/session_1140/candidate_annotations.local.json")["records"],
                 lambda r: r["record_id"])
    require(inv["session_date_from_directory"] == O22 and inv["probing_frequency_hz_in_headers"] == 100000
            and inv["frozen_record_identity_sha256"] == sha(frozen), "22.10 provenance")
    data = unique([r for r in inv["files"] if r.get("signal_input_candidate")],
                  lambda r: r["record_id"])
    require(set(ann) == set(ident) == set(data) and len(ident) == 15, "22.10 scope")
    verified = read(HIDDEN / "run/signal_qc.csv")
    require([r["status"] for r in verified] == ["spread", "single", "holdout", "single", "artifact"]
            and [r["n"] for r in verified] == ["9", "", "7", "", ""], "004 QC")
    kinds = ("both", "ttrkg_only", "lateral_only", "switching", "both", "both", "both", "reciprocity")
    sizes = (140, None, 140, 140, 100, 60, 60, 60)
    result = {}
    for key, file in data.items():
        r, a, qc = ident[key], ann[key], file["text_qc"]
        require(file["subject_id"] == r["subject_id"] and r["subject_id"] in aliases
                and file["sha256"] == r["sha256"] == a["source_sha256"]
                and a["fs_hz"] == 1000 and BEI.issubset(qc["fields"])
                and qc["all_fields_finite"] and qc["count_nonunit_steps"] == 0, "22.10 quality")
        txt(OCT, file)
        u, rid = aliases[r["subject_id"]], key[-3:]
        n, idx = qc["rows"], int(rid) - 1
        config = file["montage_context"]
        kind = config["record_kind"]
        require(kind == kinds[idx] and config["lateral_size_mm"] == sizes[idx] and
                config["ttrkg_variant"] == (None if idx == 2 else "1x1" if idx >= 6 else "2x2")
                and (u, rid) not in result, "22.10 connection")
        if kind == "switching":
            sw = a["switching_windows_s"]
            require([v[0] for v in sw] == ["both", "ttrkg_only", "both", "lateral_only", "both"],
                    "004 sections")
            both, last = 0, 0
            for i, (state, start, stop) in enumerate(sw):
                length = interval(start, stop, n)
                require(start >= last, "overlap")
                last = stop
                if u == "U1":
                    require((float(verified[i]["start_s"]), float(verified[i]["end_s"])) ==
                            (start, stop), "004 boundaries")
                if state == "both":
                    both += length
            window = both
        else:
            window = interval(*a["inner_windows_samples_half_open"]["inhale"], n, scale=1)
        result[u, rid] = (kind, n, window)
    require(set(result) == {(u, f"{i:03}") for u, stop in (("U1", 8), ("U3", 7))
                            for i in range(1, stop + 1)}, "22.10 participant")
    return result


def paired_rows():
    # Reuse the frozen inventory checks instead of reimplementing selection.
    spec = importlib.util.spec_from_file_location("records_check", SESSIONS / "records_check.py")
    records = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(records)
    for name, content in records.render().items():
        require((SESSIONS / name).read_text(encoding="utf-8") == content, "paired inventory")
    return read(SESSIONS / "pairs.csv")


def pair_key(r):
    return r["participant"], r["date"], r["posture"], r["record"]


def check_focus(pairs):
    index = unique(pairs, pair_key)
    selected = read(EXP / "critical_review_20261216/observed.csv")
    seen = set()
    for r in selected:
        u, a, lead = r["setup"].split("_")
        key = (u, r["date"], r["position"], r["trial"])
        require(a == "A" and key in index and key not in seen, "focus key")
        p = index[key]
        seen.add(key)
        expected = ("arms", "teps" + lead[1:]) if lead.startswith("T") else ("right" + lead[1:], "arms")
        require((p["bei1"], p["bei2"]) == expected and
                all(r[k] == p[k] for k in ("cycles", "pulse", "start_s", "stop_s")) and
                (lead in ("R100", "R200") or (u == "U2" and lead in ("T3", "T4"))), "focus mismatch")
    require(len(seen) == 10 and sum(r["pulse"] == "candidate" for r in selected) == 9, "focus count")


def aggregate(pairs, first, second):
    require(len(pairs) == 31, "paired scope")
    check_focus(pairs)
    bins = defaultdict(list)
    for rid, (kind, n) in first.items():
        if kind != "arms_teps":
            bins["U2", O5, kind].append((n, None, None))
    for (u, rid), (kind, n, w) in second.items():
        bins[u, O22, "arms_lateral" if kind == "both" else kind].append((n, w, None))
    for r in pairs:
        u, date, posture, rid = pair_key(r)
        n = int(r["samples"])
        if date == O5:
            require(u == "U2" and first[rid] == ("arms_teps", n)
                    and (r["bei1"], r["bei2"]) == ("arms", "teps" + str(int(rid) - 10)), "05.10 TEPS")
            kind = "arms_teps"
        else:
            require(date == N19 and u in ("U1", "U2") and posture in ("seated", "lying")
                    and r["bei1"].startswith("right"), "19.11 sessions")
            kind = "back_arms" if r["bei2"] == "arms" else "bilateral"
            require(kind == "back_arms" or r["bei2"].startswith("left"), "19.11 pair")
        w = interval(r["start_s"], r["stop_s"], n) if r["start_s"] else None
        c = int(r["cycles"]) if r["cycles"] else None
        require((w is None) == (c is None) and (r["pulse"] == "candidate") == (c is not None and c >= 5),
                "candidate threshold")
        bins[u, date, kind].append((n, w, c))
    rows = []
    for (u, d, k), records in sorted(bins.items()):
        selected = k in ("arms_teps", "back_arms", "bilateral")
        timing = any(w is not None for n, w, c in records)
        rows.append(dict(subject=u, date=d, configuration=k, txt=len(records),
                         samples=sum(n for n, w, c in records),
                         windows_txt=sum(w is not None for n, w, c in records) if timing else "",
                         window_samples=sum(w or 0 for n, w, c in records) if timing else "",
                         common_cycles=sum(c or 0 for n, w, c in records) if selected else "",
                         windows_ge5=sum((c or 0) >= 5 for n, w, c in records) if selected else "",
                         cycles_ge5=sum(c for n, w, c in records if (c or 0) >= 5) if selected else ""))
    require(sum(r["txt"] for r in rows) == 58 and
            sum(r["samples"] for r in rows if r["date"] == N19) == 1719833, "session totals")
    return rows


def collect(cases):
    aliases = {k: entry["subject_alias"] for k, (entry, _) in cases.items()}
    return aggregate(paired_rows(), oct05(aliases["U2"]), oct22({aliases[k]: k for k in ("U1", "U3")}))
