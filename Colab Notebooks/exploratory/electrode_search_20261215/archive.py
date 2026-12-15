"""ЭС1. Verify the raw Scorpion records. No FEM results enter the analysis."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1] / "scorpion_v2"))
from lateral_pilot import candidate_windows
from scorpion_protocol import channel_assignment

DATA = PROJECT / "Experiments/scorpion_v2_georg"
COORD = PROJECT / "MATLAB_TRKG4_real_subjects/output/exploratory/georg_tepc_manual_20261011"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def obj(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def one(records, key):
    # Some earlier records have several candidate annotations. Do not zip by row.
    x, = [v for v in records if v["record_id"] == key]
    return x


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def geometry(size, number):
    name = f"georg_tepc_{size}.json"
    m = obj(COORD / "normalised" / name)
    log, ctx = m["import_provenance"], m["measurement_context"]
    check(log["original_sha256"] == digest(COORD / "originals" / name), "geometry import")
    check(ctx["recording"]["id"] == number and ctx["experiment"] == DATA.name, "wrong CT")
    check(ctx["units"] == "mm" and ctx["physical_coordinate_frame"] == "LPS", "axes")
    pts = np.array([m["preliminary_electrode_centers_xyz_mm"][key]
                    for key in ["I_plus", "V_plus", "V_minus", "I_minus"]])
    check(pts.shape == (4, 3) and np.isfinite(pts).all() and len(np.unique(pts, axis=0)) == 4,
          "invalid reconstructed centers")
    check(log["selected_coordinates_changed"] is False and
          log["anatomical_accuracy_validated"] is False, "recheck geometry status")
    return ctx["ct_sha256"]


def run():
    meta = DATA / "metadata"
    inv = obj(meta / "inventory.local.json")
    check((inv["instrument"], inv["experiment_date"], inv["instrument_excitation_hz"]) ==
          ("Scorpion v2", "2026-10-05", 100000), "wrong session")
    with (meta / "session_log.local.csv").open(encoding="utf-8-sig", newline="") as src:
        sessions = list(csv.DictReader(src))
    fs = obj(DATA / inv["binary_review"]["working_rates_relative_to_experiment"])["records"]
    marks = obj(DATA / "annotations/scorpion_review/annotations_candidates.local.json")["records"]
    binary = one(inv["files"], "SCV2-G-B10")
    check(digest(DATA / binary["raw_relative_path"]) == binary["sha256"], "BIN")
    arm, results, linked = [], [], set()
    for i in range(12, 19):
        number, key = f"{i:03d}", f"SCV2-G-{i:03d}"
        tag = f"ТЕПС-{i-10}" if i < 18 else "АЕПС-5"
        f, rate, annot, log = [one(table, key) for table in (inv["files"], fs, marks, sessions)]
        raw = DATA / f["raw_relative_path"]
        h = digest(raw)
        match = rate["bin_match"]
        check(raw.stem == tag and h == f["sha256"] == log["sha256"] ==
              rate["txt_sha256"] == annot["source_sha256"] == match["txt_sha256"], key)
        check(match["bin_id"] == binary["record_id"] and
              match["bin_sha256"] == binary["sha256"] and match["counter_equal_all_rows"], "BIN link")
        check(rate["working_sample_rate_hz"] == rate["sample_period_word_at_offset_2"] == 1000 and
              not rate["independent_device_protocol_confirmation"], "working rate changed")
        mapping = channel_assignment(key)
        check(mapping["physical_channel_roles"] == {"1": "ttrkg", "2": "tepc" if i < 18 else "aepc"}
              and mapping["status"] == "author_confirmed_2026-10-12"
              and mapping["ttrkg"]["variant"] == "1x1", "protocol")
        if i < 18:
            linked.add(geometry(i-10, number))
        lines = raw.read_bytes().decode("utf-8-sig").splitlines()
        header = lines[0].split("\t")
        cols = [header.index(f"BEI{k}ohm_100kHz") for k in (1, 2)]
        buf = "\n".join(x for x in lines[1:] if x.strip()).replace(",", ".")
        z = np.loadtxt(io.StringIO(buf), delimiter="\t", usecols=cols)
        n = len(z)
        check(n == match["matched_rows"] == int(log["rows"]) and np.isfinite(z).all(), "row count")
        check(not annot["breathing"]["author_accepted"], "breathing annotations changed")
        windows = candidate_windows(annot["breathing"], 1000, n)
        record = dict(record=number, lead2=tag, rows=n, matched_bin="B10",
                      geometry="reconstructed" if i < 18 else "unconfirmed")
        for state in ("inhale", "exhale"):
            start, end = windows[state]
            values = np.median(z[start:end], axis=0)
            if state == "inhale":
                arm.append(values[0])
            record.update({state+"_start_s":start / 1000, state+"_stop_s":end / 1000,
                           state+"_BEI1_ohm":f"{values[0]:.6f}", state+"_BEI2_ohm":f"{values[1]:.6f}"})
        results.append(record)
    check(len(linked) == 1, "CT mismatch")
    print("TEPC only", sum(x["rows"] for x in results[:6]), "frames. BEI1 span", np.ptp(arm[:6]), "ohm")
    return results


def write_or_check(path, results, create):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    if create and not path.exists():
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(buf.getvalue())
    check(path.read_text(encoding="utf-8") == buf.getvalue(), "summary changed")
    print(path.name, len(results), "rows verified")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    write_or_check(HERE / "archive.csv", run(), cli.parse_args().write)
