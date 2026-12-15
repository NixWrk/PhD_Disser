"""ЭС2.2. Index observed pairs only. No waveform fitting or field calculations."""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ES = HERE.parent
BACK = ES.parent / "back_measurement_20261123"
SC = ES.parent / "scorpion_20261214"
KEY = ("participant", "posture", "pair", "size_mm")
SIZES = ("60", "100", "140", "200")
SOURCES = (ES / "archive.csv", ES / "geometry/distances.csv",
           *(ES / f"holdout/{name}.csv" for name in ("windows", "quality", "timing")),
           *(BACK / f"{name}_20261119.csv" for name in ("bin_intervals", "inspiration_windows", "pulse_levels")),
           SC / "measurement.csv")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def index(rows, *cols):
    result = {}
    for row in rows:
        k = tuple(row[c] for c in cols)
        check(k not in result, ("duplicate", k))
        result[k] = row
    return result


def availability(rows):
    archive, distances, windows, quality, timing, intervals, labels, pulses, levels = rows
    chest = index(archive, "record")
    ct = index(distances, "participant", "tepc")
    win = index(windows, "record", "window")
    q = index(quality, "record", "channel")
    clock = index(timing, "record")
    ids = {f"{i:03d}" for i in range(12, 18)}
    check(set(chest) == {(i,) for i in ids | {"018"}} and
          chest["018",]["geometry"] == "unconfirmed", "archive scope")
    check(set(clock) == {(i,) for i in ids} and len(q) == 12, "holdout scope")
    check(set(ct) == {(u, str(n)) for u in ("U1", "U2") for n in range(2, 8)}, "CT scope")
    out = []
    for rid in sorted(ids):
        n = str(int(rid) - 10)
        a = chest[rid,]
        t = clock[rid,]
        w = win[rid, "main"]
        check(a["lead2"] == "ТЕПС-" + n and a["matched_bin"] == "B10" and
              a["geometry"] == "reconstructed" and ct["U2", n]["record"] == rid and
              ct["U1", n]["record"] == "geometry_only", ("lead mismatch", rid))
        check(t["rows"] == a["rows"] and t["new_ecg"] == "1" and
              w["status"] == "candidate" and int(w["used"]) >= 5 and
              0 <= float(w["start_s"]) < float(w["stop_s"]) <= int(a["rows"])/1000, rid)
        ch = [q[rid, c] for c in ("1", "2")]
        check(all(r["n"] == w["used"] and math.isfinite(float(r["base_ohm"])) for r in ch), rid)
        alt = win[rid, "guard2"]
        out.append(dict(date="2026-10-05", participant="U2", posture="unspecified", record=rid,
                        bei1="arms", bei2="teps" + n, samples=t["rows"],
                        start_s=w["start_s"], stop_s=w["stop_s"], selection="BEI1_main",
                        timing_emg="1", cycles=w["used"], base="cycle_medians",
                        pulse="candidate", flags="|".join(r["flags"] for r in ch),
                        guard2_cycles=alt["used"], whole_cycles=""))
    bins = index(intervals, *KEY)
    windows = index(labels, *KEY)
    pulse = index(pulses, *KEY, "window")
    z = index(levels, *KEY, "channel")
    expected = {(u, p, k, s) for u in ("U1", "U2") for p in ("lying", "seated")
                for k in ("back_arm", "bilateral") for s in SIZES
                if k == "back_arm" or p == "seated" or (u, s) == ("U2", "100")}
    check(set(bins) == set(windows) == expected, "November scope")
    used = set()
    last = -1
    for key in sorted(expected, key=lambda k: int(bins[k]["start_data_index"])):
        u, pose, pair, size = key
        a, w = bins[key], windows[key]
        start, stop = int(a["start_data_index"]), int(a["end_data_index_exclusive"])
        check(start >= last and stop-start == int(a["samples"]) and
              int(a["nominal_fs_hz"]) == 1000 and a["frequency_blocks"] == "1", ("BIN", key))
        last = stop
        whole = pulse[(*key, "whole")]
        r = pulse.get((*key, "inspiration_candidate"))
        check(bool(r) == bool(w["start_s"]) == bool(w["stop_s"]) ==
              (w["interpretation"] != "ambiguous"), ("missing window", key))
        base = status = "missing_window"
        if r:
            used.add(key)
            check(all(float(w[k]) == float(r[k]) for k in ("start_s", "stop_s")) and
                  float(w["stop_s"])-float(w["start_s"]) == 8 and
                  0 <= float(w["start_s"]) < float(w["stop_s"]) <= (stop-start)/1000, key)
            for c in ("1", "2"):
                check(abs(float(r[f"ch{c}_median_Z_ohm"])-float(z[(*key, c)]["z_ohm"])) <= 5.1e-7, key)
            base = "interference" if size == "60" else "candidate"
            status = "candidate" if int(r["common_cycles"]) >= 5 else "insufficient"
        for item in (whole, r):
            if item:
                ok = int(item["common_cycles"]) >= 5
                check(all(bool(item[f"ch{c}_pulse_ptp_median_mohm"]) == ok for c in (1, 2))
                      and not (size == "60" and ok), ("pulse rule", key))
        out.append(dict(date="2026-11-19", participant=u, posture=pose, record=f"{pair}_{size}",
                        bei1="right" + size, bei2="arms" if pair == "back_arm" else "left" + size,
                        samples=a["samples"], start_s=w["start_s"], stop_s=w["stop_s"],
                        selection=w["interpretation"], timing_emg=r["timing_emg"] if r else "",
                        cycles=r["common_cycles"] if r else "", base=base, pulse=status,
                        flags=r["qc"] if r else "", guard2_cycles="", whole_cycles=whole["common_cycles"]))
    check(len(pulse) == len(expected) + len(used) and len(z) == 2*len(used), "unexpected windows")
    index(out, "date", "participant", "posture", "record")
    return out


def render():
    buf = io.StringIO(newline="")
    out = availability([read(p) for p in SOURCES])
    writer = csv.DictWriter(buf, fieldnames=list(out[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    # Normalize line endings for checkouts on Windows and Unix.
    manifest = "".join(hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                       + "  " + p.relative_to(ES.parent).as_posix() + "\n" for p in SOURCES)
    return {"pairs.csv": buf.getvalue(), "sources.sha256": manifest}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    for name, content in render().items():
        path = HERE / name
        if args.create and not path.exists():
            with path.open("x", encoding="utf-8", newline="") as dest:
                dest.write(content)
        check(path.read_text(encoding="utf-8") == content, name)
        print(name, "OK")
