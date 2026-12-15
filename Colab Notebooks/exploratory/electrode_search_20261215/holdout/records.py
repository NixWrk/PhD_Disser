"""ЭС1.5 В. Verify the October TXT and B10, then define cycles from the arm alone."""
import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
NB = HERE.parents[2]
DATA = NB.parent / "Experiments/scorpion_v2_georg"
PRIVATE = NB / ".notebook-runs/electrode_search_20261215/holdout"
os.environ["MPLCONFIGDIR"] = str(PRIVATE / "mpl")
sys.dont_write_bytecode = True
sys.path.insert(0, str(NB / "scorpion_v2"))
import scorpion_qc as qc
import scorpion_protocol as protocol
from inspect_scorpion_bin import cobs_decode, signed24
from lateral_pilot import PHASE

IDS = tuple(f"{i:03d}" for i in range(12, 18))
FS = 1000
MIN_CYCLES = 5
STATUS = "exploratory_hypothesis_not_validated"
HEADER = ("COUNT", "EMG1mV", "EMG2mV", "BEI1ohm_100kHz", "BEI2ohm_100kHz",
          "BPH1grad_100kHz", "BPH2grad_100kHz", "CE1ohm_100kHz", "CE2ohm_100kHz",
          "CPH1grad_100kHz", "CPH2grad_100kHz")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def one(rows, rid):
    row, = [v for v in rows if v["record_id"] == rid]
    return row


def sources():
    invfile = DATA / "metadata/inventory.local.json"
    inv = read(invfile)
    require((inv["instrument"], inv["experiment_date"], inv["instrument_excitation_hz"]) ==
            ("Scorpion v2", "2026-10-05", 100000), "wrong instrument, date or excitation")
    log = DATA / "metadata/session_log.local.csv"
    with log.open(encoding="utf-8-sig", newline="") as stream:
        sessions = list(csv.DictReader(stream))
    rates = DATA / inv["binary_review"]["working_rates_relative_to_experiment"]
    fs = read(rates)["records"]
    binfile = one(inv["files"], "SCV2-G-B10")
    binary = DATA / binfile["raw_relative_path"]
    require(sha(binary) == binfile["sha256"], "changed B10")
    hint = DATA / "annotations/scorpion_review/four_cycle_display_author_20261013.local.json"
    meta = {str(f.relative_to(DATA)): sha(f) for f in
            [invfile, log, rates, hint, DATA / "PROTOCOL.md", DATA / "RECORDINGS.md"]}
    meta.update(B10=binfile["sha256"], archive_at_import=inv["source_archive_sha256"])
    records = {}
    last = -1
    for key in IDS:
        rid = "SCV2-G-" + key
        raw, rate, session = (one(table, rid) for table in (inv["files"], fs, sessions))
        tag = f"ТЕПС-{int(key)-10}"
        txt = DATA / raw["raw_relative_path"]
        link = rate["bin_match"]
        require(txt.stem == tag and sha(txt) == raw["sha256"] == session["sha256"] ==
                rate["txt_sha256"] == link["txt_sha256"], f"{key} TXT provenance")
        mapping = protocol.channel_assignment(rid)
        require(mapping["physical_channel_roles"] == {"1": "ttrkg", "2": "tepc"} and
                mapping["ttrkg"]["variant"] == "1x1" and
                mapping["status"] == "author_confirmed_2026-10-12", "channel revision")
        require(rate["working_sample_rate_hz"] == rate["sample_period_word_at_offset_2"] == FS
                and not rate["independent_device_protocol_confirmation"], "working clock")
        state, = link["settings_states_in_record"]
        n = int(session["rows"])
        left, right = link["start_data_index"], link["end_data_index_exclusive"]
        require(left >= last and right-left == link["matched_rows"] == n == state["data_packets"]
                and link["bin_id"] == binfile["record_id"] and link["bin_sha256"] == meta["B10"]
                and state["control"]["u16_at_2"] == FS, f"{key} B10 coverage")
        last = right
        records[key] = dict(record_id=rid, lead=tag, txt=raw["raw_relative_path"],
                            sha256=raw["sha256"], rows=n, bin_start=left, bin_stop=right,
                            first=link["first_byte_offset"], last=link["last_packet_byte_offset"],
                            control=state["control"]["decoded_hex"], fs_status=rate["status"])
    author = read(hint)
    require(author["record_id"] == records["016"]["record_id"] and
            author["source_sha256"] == records["016"]["sha256"] and
            author["approximate_inhale_interval_s"] == [22, 30], "016 author window")
    return records, binary, meta


def fields(info, indices):
    """The text export is multiplexed. Only the listed columns become numbers."""
    buf = (DATA / info["txt"]).read_bytes()
    require(hashlib.sha256(buf).hexdigest() == info["sha256"], "changed TXT")
    head, _, body = buf.partition(b"\n")
    require(tuple(head.decode("utf-8-sig").split()) == HEADER, "TXT header or units")
    a = np.loadtxt(BytesIO(body.replace(b",", b".")), usecols=indices, ndmin=2)
    require(a.shape == (info["rows"], len(indices)) and np.isfinite(a).all(), "TXT values")
    return a.T


def check_bin(binary, info, count, ecg, z, channel):
    """Decode just this TXT span and check the requested channel, with no fitted scale."""
    require(channel in (1, 2), "channel")
    lo, hi = info["first"], info["last"]
    with binary.open("rb") as src:
        src.seek(lo-1)
        require(src.read(1) == b"\0", "packet boundary")
        buf = src.read(hi-lo+39)
    require(buf.endswith(b"\0"), "truncated end")
    packets = bytearray()
    position, controls = lo, 0
    for block in buf[:-1].split(b"\0"):
        p = cobs_decode(block)
        if p[0] == 0x11:
            require(p == bytes.fromhex(info["control"]), "control changed")
            controls += 1
        else:
            require(len(p) == 37 and p[0] == 16 and p[8] == 1, "unexpected data packet")
            packets.extend(p)
            last_data = position
        position += len(block)+1
    require(last_data == hi and controls > 0, "packet span or settings")
    a = np.frombuffer(packets, np.uint8).reshape(-1, 37)
    require(np.array_equal(a[:, 1], count) and np.all(np.diff(count) % 256 == 1),
            "COUNT gap or mismatch")
    j, k = 2+3*(channel-1), 13+4*(channel-1)
    u = a[:, j:j+3].astype(np.int32) @ [1, 256, 65536]
    raw_ecg = (u ^ (1 << 23)) - (1 << 23)
    require(raw_ecg[0] == signed24(bytes(a[0, j:j+3])), "signed conversion")
    raw_z = a[:, k:k+4].copy().view("<u4").ravel()
    e = np.max(np.abs(.001*raw_ecg - ecg))
    dz = np.max(np.abs(.00001*raw_z - z))
    require(e <= .005000001 and dz <= .000000501, "TXT differs from packets")
    return dict(bin_controls=controls, max_ecg_error_mv=e, max_bei_error_ohm=dz)


def plateau(slow):
    interior = slow[5*FS:-5*FS]
    low, high = np.quantile(interior, [.10, .95])
    level = low + .75 * (high-low)
    edges = np.flatnonzero(np.diff(np.r_[False, interior > level, False]))
    runs = edges.reshape(-1, 2) + 5*FS
    a, b = max(runs.tolist(), key=lambda ab: ab[1]-ab[0], default=[0, 0])
    return a, b, level


def compare_notches(raw):
    ecg = qc.ecg_filter(raw, FS)[1]
    ecg50 = qc.zero_phase(signal.butter(4, [.5, 40], btype="bandpass", fs=FS, output="sos"),
                          qc.mains_notch(raw, FS, [50]), FS, 3)
    r = qc.qrs_candidates(ecg, FS)
    r50 = qc.qrs_candidates(ecg50, FS)
    return ecg, r, r50, float(np.sqrt(np.mean((ecg-ecg50)**2)))


def select(slow, ecg, r, r50, start, stop):
    """Keep adjacent original QRS candidates only. A bad marker cannot join two beats."""
    peaks = r[(start <= r) & (r < stop)]
    result = dict(start=start, stop=stop, candidates=[], cycles=[], accepted=[], status="too_few")
    if len(peaks) < 2:
        return result
    beats = np.stack([ecg[t-80:t+81] for t in peaks])
    template = np.median(beats, axis=0)
    amplitude = np.ptp(beats, axis=1)
    relative = amplitude / max(np.median(amplitude), 1e-12)
    deriv = np.gradient(slow) * FS
    for t, beat, amp, rel in zip(peaks, beats, amplitude, relative):
        corr = np.corrcoef(beat, template)[0, 1] if min(amp, np.ptp(template)) > 0 else 0.
        dt = int(np.min(abs(r50-t))) if len(r50) else None
        good = .4 <= rel <= 2.5 and corr >= .80 and dt is not None and dt <= 10
        result["candidates"].append(dict(sample=int(t), ptp_mv=amp, relative=rel,
                                         corr=corr, notch_delta_ms=dt, ok=bool(good)))
    items = result["candidates"]
    for first, last in zip(items, items[1:]):
        a, b = first["sample"], last["sample"]
        drift = np.max(abs(deriv[a:b]))
        reasons = []
        if not (first["ok"] and last["ok"]):
            reasons.append("EMG1")
        if not 450 <= b-a <= 1800:
            reasons.append("RR")
        if drift > .15:
            reasons.append("drift")
        result["cycles"].append(dict(pair=[a,b], max_slope_ohm_s=drift, reject=reasons))
        if not reasons:
            result["accepted"].append([a,b])
    if len(result["accepted"]) >= MIN_CYCLES:
        result["status"] = "candidate"
    return result


def arm_selection(binary, key, info):
    count, raw, z = fields(info, (0, 1, 3))
    checks = check_bin(binary, info, count, raw, z, 1)
    slow = qc.bei_filter(z, FS)[0]
    ecg, r, r50, rms_change = compare_notches(raw)
    a, b, level = plateau(slow)
    windows = {"main": [a+FS, b-FS], "guard2": [a+2*FS, b-2*FS]}
    if key == "016":
        windows["author"] = [22000, 30000]
    selections = {name: select(slow, ecg, r, r50, *bounds) for name, bounds in windows.items()}
    row = dict(**info, **checks, plateau=[a,b], level_ohm=level, windows=selections,
               emg1_qrs=r.tolist(), emg1_qrs50=r50.tolist(), ecg_notch_change_rms_mv=rms_change)
    return row, z


def cycles(wave, pairs, delay=0):
    """One demeaned 200-point trace per complete QRS interval, in input units."""
    require(len(pairs) >= MIN_CYCLES, "fewer than five cycles")
    curves = []
    for a, b in pairs:
        require(0 <= a-delay < b-delay < len(wave), "shift outside signal")
        v = np.interp(PHASE*(b-a), np.arange(b-a+1), wave[a-delay:b-delay+1])
        curves.append(v - v.mean())
    return np.stack(curves)
