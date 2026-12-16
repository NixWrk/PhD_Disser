"""Z03. Read-only verification of the two Scorpion 100 kHz sources."""
from pathlib import Path
import csv
import hashlib
from io import BytesIO
import json
import os
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
NB = EX.parent
ES = EX / "electrode_search_20261215"
KR = EX / "critical_review_20261216"
SC = EX / "scorpion_20261214"
BACK = EX / "back_measurement_20261123"
SYS = ES / "arm_series/electric"
FS = 1000
sys.dont_write_bytecode = True
sys.path.insert(0, str(BACK))
import verify_exports_20261119 as decoder

LABELS = NB / ".notebook-runs" / ES.name / "holdout/labels_v1"
OCT = "2026-10-05"
NOV = "2026-11-19"
IDS = tuple(f"{i:03d}" for i in range(12, 18))
SOURCES = {}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    SOURCES[path.relative_to(EX).as_posix()] = hashlib.sha256(
        path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(table, *keys):
    out = {}
    for row in table:
        key = tuple(row[k] for k in keys)
        check(key not in out, "duplicate key")
        out[key] = row
    return out


def archive_path():
    file = HERE / "private/archive.txt"
    name = os.environ.get("SCORPION_ZIP")
    if not name and file.is_file():
        name = file.read_text(encoding="utf-8-sig").strip()
    check(name and Path(name).is_file(), "SCORPION_ZIP required")
    return Path(name)


def switched_export(a, text, flags):
    """Oct 22 switch test only. Check status and every field without editing bytes."""
    check(np.all(a[:,8]==1) and not a[:,10:13].any() and set(a[:,9])=={0,1,2},
          "unexpected switch format")
    flags.append(a[:,9].copy())
    check(text.shape==(len(a),11) and np.isfinite(text).all() and
          np.all(np.diff(text[:,0])%256==1), "switch counter")
    emg = [decoder.signed(a,j,3)*.001 for j in (2,5)]
    bei = [decoder.unsigned(a,j,4)*1e-5 for j in (13,17)]
    bph = [decoder.signed(a,j,2)/360 for j in (21,23)]
    ce = [decoder.unsigned(a,j,3)*.001 for j in (25,28)]
    cph = [decoder.signed(a,j,2)/360 for j in (31,33)]
    raw = np.column_stack([a[:,1], *emg, *bei, *bph, *ce, *cph])
    err = np.max(abs(raw-text),axis=0)
    check(err[0]==0 and np.all(err<=decoder.TOLERANCE+1e-9), "switch fields")
    return err


def packet_span(blocks, txt, lo, hi, n, ends=None, flags=None):
    """Use sealed byte offsets, verify all fields against fixed packet scales."""
    check(lo > 0 and hi > lo and blocks[0] == blocks[-1] == 0, "packet span")
    header, _, body = txt.partition(b"\n")
    check(tuple(header.decode("utf-8-sig").split()) == decoder.HEADER, "units")
    flat = bytearray()
    position, controls, last = lo, 0, None
    for block in blocks[1:-1].split(b"\0"):
        p = decoder.cobs_decode(block)
        if p[0] == 0x11:
            check(p.hex() == decoder.SETTINGS_HEX, "settings")
            controls += 1
        else:
            check(p[0] == 16 and len(p) == 37, "unexpected packet")
            flat.extend(p)
            last = position
        position += len(block)+1
    check(controls and last == hi and len(flat) == 37*n, "packet endpoints")
    first, final = ends if ends else (flat[1], flat[-36])
    meta = dict(dict.fromkeys(decoder.KEY, "Z03"), samples=n, first_count=first, last_count=final)
    # The shared reader also checks counter continuity, signed EMG and phase.
    clean = header.decode("utf-8-sig").encode("ascii") + b"\n" + body
    if flags is None:
        err = decoder.compare_export(flat, clean, meta)
    text = np.loadtxt(BytesIO(body.replace(b",", b".")), ndmin=2)
    # Independent unsigned little-endian decoder for BEI and signed BPH.
    a = np.frombuffer(flat, np.uint8).reshape(n, 37)
    if flags is not None:
        err = switched_export(a, text, flags)
    z = a[:, 13:21].copy().view("<u4") / 100000.
    phi = a[:, 21:25].copy().view("<i2") / 360.
    check(np.max(abs(z-text[:, 3:5])) < 5.01e-7 and
          np.max(abs(phi-text[:, 5:7])) < 5.01e-7, "BIN units")
    return text, z, err, controls


def october():
    lock = LABELS / "arm_lock.json"
    provenance = read(ES / "holdout/provenance.json")
    check(sha(lock) == provenance["arm_lock"] ==
          "fd6679e09c72c6af8a99fbce92a0dce5d51db565a42de22c80f9bb8eeda2867e", "label lock")
    check(sha(LABELS / "labels.json") == read(lock)["labels.json"], "changed labels")
    labels = read(LABELS / "labels.json")
    hashes = labels["input_hashes"]
    check(labels["participant"] == "U2" and labels["fs_hz"] == FS and
          set(labels["records"]) == set(IDS) and provenance["session"] == OCT and
          provenance["frequency_hz"] == 100000, "October scope")
    invs = [f for f in (NB.parent/"Experiments").glob("*/metadata/inventory.local.json")
            if sha(f) == hashes[r"metadata\inventory.local.json"]]
    check(len(invs) == 1, "October inventory")
    inv = read(invs[0])
    root = invs[0].parents[1]
    check((inv["instrument"], inv["experiment_date"], inv["instrument_excitation_hz"]) ==
          ("Scorpion v2", OCT, 100000), "October instrument")
    binary, = [root/r["raw_relative_path"] for r in inv["files"] if r["sha256"] == hashes["B10"]]
    check(sha(binary) == hashes["B10"], "B10")
    last = -1
    with binary.open("rb") as f:
        for record in IDS:
            info = labels["records"][record]
            path = root / info["txt"]
            lo, hi = info["first"], info["last"]
            n = info["rows"]
            check(sha(path) == info["sha256"] and info["lead"] == "ТЕПС-"+str(int(record)-10)
                  and bytes.fromhex(info["control"]).hex() == decoder.SETTINGS_HEX
                  and info["bin_stop"]-info["bin_start"] == n and lo > last, "October TXT")
            last = hi
            f.seek(lo-1)
            data = packet_span(f.read(hi-lo+40), path.read_bytes(), lo, hi, n)
            yield ("U2", "unspecified", record), info["windows"]["main"], data


def november():
    path = archive_path()
    check(sha(path) == decoder.ARCHIVE_SHA256, "November ZIP")
    table = BACK / "bin_intervals_20261119.csv"
    rows(table)
    intervals = decoder.read_intervals(table)
    with ZipFile(path) as archive:
        entries = [f for f in archive.infolist() if f.filename.lower().endswith(".txt")]
        by_key = {decoder.identify(f.filename): f for f in entries}
        check(len(by_key) == len(entries) == 25, "November TXT set")
        member, = [f for f in archive.infolist() if f.filename.endswith(decoder.BIN_NAME)]
        raw = archive.read(member)
        check(hashlib.sha256(raw).hexdigest() == decoder.BIN_SHA256, "November BIN")
        for r in intervals:
            u, pose, pair, size = decoder.condition_key(r)
            lo, hi = r["first_byte_offset"], r["last_packet_byte_offset"]
            data = packet_span(raw[lo-1:hi+39], archive.read(by_key[u, pose, pair, size]),
                               lo, hi, r["samples"], (r["first_count"], r["last_count"]))
            yield (u, pose, f"{pair}_{size}"), None, data


def selected(r, win):
    n = int(r["samples"])
    a, b = [round(FS * float(r[k])) for k in ("start_s", "stop_s")]
    check(FS <= a < b <= n-FS, "window")
    if win is None:
        check(r["date"] == NOV and b-a == 8000, "November duration")
        return a, b, np.arange(a, b)
    pairs = win["accepted"]
    check(r["date"] == OCT and [a,b] == [win["start"], win["stop"]] and
          len(pairs) == int(r["cycles"]) >= 5 and all(a <= s < t <= b for s,t in pairs)
          and all(y <= z for (_,y),(z,_) in zip(pairs,pairs[1:])), "cycle boundaries")
    return a, b, np.concatenate([np.arange(s,t) for s,t in pairs])


def metrics(text, z, ch, idx, a, b):
    v, angles, ce, cph = text[:, [ch+2, ch+4, ch+6, ch+8]].T
    y = v[idx]
    x = float(np.median(y))
    phi = np.deg2rad(angles[idx])
    check(x > 0 and abs(np.median(z[idx, ch-1])-x) <= 5.01e-7, "BIN median")
    check(np.max(abs(angles[idx])) < 90, "inverse projection undefined")
    starts = range(0, len(v)-8000+1, 1000)
    grid = [np.median(v[k:k+8000]) for k in starts]
    even = np.median(y[idx % 2 == 0])
    odd = np.median(y[idx % 2 != 0])
    k = (idx % 2 == 0) & np.r_[np.diff(idx) == 1, False]
    adjacent = (v[idx[k]]+v[idx[k]+1])/2
    return dict(n=len(idx), BEI=x, BPH_deg=np.median(angles[idx]),
                CE=np.median(ce[idx]), CPH_deg=np.median(cph[idx]),
                as_real=np.median(y*np.cos(phi)), as_abs=np.median(y/np.cos(phi)),
                d_window=np.median(v[a:b])-x, d_mean=np.mean(y)-x,
                d_shift=max(abs(np.median(v[idx+d])-x) for d in (-1000,1000)),
                half_parity=abs(even-odd)/2, d_adjacent=np.median(adjacent)-x,
                grid_min=min(grid), grid_max=max(grid), raw_min=v.min(), raw_max=v.max(),
                within90=np.percentile(y,95)-np.percentile(y,5))


def audit():
    sessions = index(rows(ES/"sessions/pairs.csv"), "participant","posture","record")
    oct_z = index(rows(ES/"holdout/quality.csv"), "record","channel")
    nov_z = index(rows(SC/"measurement.csv"), "participant","posture","pair","size_mm","channel")
    output, audit_rows = [], []
    for source in (october, november):
        for order, (key, win, (text,z,err,controls)) in enumerate(source(), 1):
            u, pose, name = key
            r = sessions.pop(key)
            check(len(text) == int(r["samples"]), "count")
            if win is None:
                pair, size = name.rsplit("_", 1)
                leads = ["R"+size, "A" if pair == "back_arm" else "L"+size]
                check([r["bei1"],r["bei2"]] == ["right"+size, "arms" if leads[1]=="A"
                                                else "left"+size], "November wiring")
            else:
                leads = ["A", "T"+str(int(name)-10)]
                check([r["bei1"],r["bei2"]] == ["arms","teps"+leads[1][1:]], "October wiring")
            trial = "_".join(key)
            audit_rows.append(dict(trial=trial, date=r["date"], order=order, samples=len(z),
                                   settings=controls, max_BEI=max(err[3:5]), max_BPH=max(err[5:7]),
                                   max_CE=max(err[7:9]), max_CPH=max(err[9:11]), base=r["base"]))
            if not r["start_s"]:
                check(r["base"] == "missing_window" and u == "U2" and
                      (pose,name) in {("seated","bilateral_60"),("lying","bilateral_100")}, "missing")
                continue
            a,b,idx = selected(r, win)
            for ch, lead in enumerate(leads,1):
                m = metrics(text,z,ch,idx,a,b)
                if win is None:
                    old = nov_z.pop((u,pose,pair,size,str(ch)))
                    expected = old["z_ohm"]
                    check(abs(m["BPH_deg"]-float(old["median_angle_deg"])) < 1e-6 and
                          abs(m["as_real"]-m["BEI"]-float(old["conditional_in_phase_minus_median_ohm"])) < 1e-6,
                          "phase mismatch")
                else:
                    expected = oct_z.pop((name,str(ch)))["base_ohm"]
                check(abs(m["BEI"]-float(expected)) < 5.1e-7, "published BEI")
                output.append(dict(trial=trial,subject=u,pose=pose,record=name,ch=ch,lead=lead,
                                   start_s=a/FS,stop_s=b/FS,cycles=int(r["cycles"]),
                                   base=r["base"],pulse=r["pulse"],**m))
    check(not sessions and not oct_z and not nov_z and len(output)==58, "incomplete audit")
    return audit_rows, output
