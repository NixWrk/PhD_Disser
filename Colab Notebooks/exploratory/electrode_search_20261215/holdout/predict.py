"""Build and lock arm-only labels, then produce read-once whole-record predictions."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

import numpy as np
import scipy
from scipy import signal

from records import (FS, HERE, IDS, NB, PRIVATE, STATUS, arm_selection, cycles, fields,
                     qc, read, require, sha, sources)

BANDS = {"main": (.7, 12), "low05": (.5, 12), "low10": (1., 12),
         "high20": (.7, 20), "paired": (.7, 12)}
TAPS = (0, 50, 100)  # ms at FS=1000
MODELS = ("zero", "constant", "normalized", "linear")
CODES = [HERE/"records.py", HERE/"predict.py"] + [
    NB/"scorpion_v2"/(name+".py") for name in
    ("scorpion_qc", "scorpion_protocol", "lateral_pilot", "inspect_scorpion_bin")]


def now():
    return datetime.now(timezone.utc).isoformat()


def folder(name):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}", name), "invalid private run name")
    path = (PRIVATE / name).resolve()
    require(path.parent == PRIVATE.resolve(), "outside private folder")
    return path


def save(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)
        f.write("\n")


def archive(path, arrays):
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


def hashes(files):
    return {f.name: sha(f) for f in files}


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def pulse(z, band):
    if band == "paired":
        # Equalise the two parities. Pairs are located halfway between samples.
        avg = z[:len(z)//2*2].reshape(-1, 2).mean(axis=1)
        z = np.interp(np.arange(len(z)), .5+2*np.arange(len(avg)), avg)
    if band in ("main", "paired"):
        return 1000*qc.bei_filter(z, FS)[2]
    sos = signal.butter(4, BANDS[band], btype="bandpass", fs=FS, output="sos")
    return 1000*qc.zero_phase(sos, z, FS, 5)


def prepare(name):
    root = folder(name)
    root.mkdir(exist_ok=False, parents=True)
    records, binary, meta = sources()
    annotations, arrays = {}, {}
    for key in IDS:
        row, z = arm_selection(binary, key, records[key])
        annotations[key] = row
        main = row["windows"]["main"]
        if main["status"] != "candidate":
            continue
        a, b = main["start"], main["stop"]
        row["base_arm_ohm"] = float(np.median(z[a:b]))
        for band in BANDS:
            wave = pulse(z, band)
            arrays[key+"_"+band] = np.stack([cycles(wave, main["accepted"], t) for t in TAPS], axis=-1)
    save(root/"labels.json", dict(status=STATUS, marked_utc=now(), fs_hz=FS, participant="U2",
         breathing_source="BEI1", events_source="EMG1", accepted_by_author=False,
         records=annotations, input_hashes=meta, code=hashes(CODES),
         versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__)))
    archive(root/"arms.npz", arrays)
    lock = hashes([root/"labels.json", root/"arms.npz"])
    save(root/"arm_lock.json", lock)
    print("Arm-only lock", sha(root/"arm_lock.json"))
    for key, row in annotations.items():
        print(key, {n: (len(w["accepted"]), w["status"]) for n,w in row["windows"].items()})


def frozen(root):
    lock = read(root/"arm_lock.json")
    require(lock == hashes([root/"labels.json", root/"arms.npz"]), "modified arm signals or labels")
    labels = read(root/"labels.json")
    require(labels["code"] == hashes(CODES), "changed prediction code")
    return labels["records"], load_arrays(root/"arms.npz")


def chest(info, z):
    pairs = info["windows"]["main"]["accepted"]
    return {band: cycles(pulse(z, band), pairs) for band in BANDS}


def design(model, x, base):
    if model == "normalized":
        require(base > 0, "nonpositive arm baseline")
        return x[..., :1] / base
    return x if model == "linear" else x[..., :1]


def fit(model, X, Y):
    if model == "zero":
        return np.zeros(1)
    a, b = np.concatenate(X), np.concatenate(Y)
    coefs, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    require(rank == a.shape[1] and np.isfinite(coefs).all(), "rank loss in " + model)
    return coefs


def forecast(model, train, test, band, arms, records, targets):
    """Fit on record medians, equal weight per record, no intercept or test calibration."""
    require(test not in train and set(targets) == set(train) == set(IDS)-{test}
            and len(train) == 5, "invalid split")
    def matrix(key):
        return design(model, arms[key+"_"+band], records[key]["base_arm_ohm"])
    X = [np.median(matrix(k), axis=0) for k in train]
    Y = [np.median(targets[k][band], axis=0) for k in train]
    weights = fit(model, X, Y)
    test_x = matrix(test)
    pred = np.median(test_x, axis=0) @ weights
    # Inner whole-record residuals describe transfer between the five available leads.
    errors, refits = [], []
    for i in range(len(train)):
        w = fit(model, X[:i]+X[i+1:], Y[:i]+Y[i+1:])
        errors.append(Y[i] - X[i] @ w)
        refits.append(w)
    width = np.max(np.abs(errors), axis=0)
    return dict(pred=pred, beats=test_x @ weights, lo=pred-width, hi=pred+width,
                weights=weights, inner=np.stack(refits))


def predict_fold(test, records, arms, get_target):
    train = tuple(k for k in IDS if k != test)
    refused = [k for k in IDS if records[k]["windows"]["main"]["status"] != "candidate"]
    if refused:
        return {}, dict(test=test, train=train, status="insufficient_cycles", unavailable=refused)
    # No target cache across folds. Each projection calls the reader exactly five times.
    targets = {k: get_target(k) for k in train}
    out = {}
    for band in BANDS:
        for model in MODELS:
            ans = forecast(model, train, test, band, arms, records, targets)
            out.update({f"{band}_{model}_{key}": val for key,val in ans.items()})
    return out, dict(test=test, train=train, status="predicted", target_columns=["BEI2ohm_100kHz"])


def validate_external(spec):
    require((spec["participant"], spec["date"], spec["instrument"], spec["frequency_hz"],
             spec["quantity"]) == ("U2", "2026-10-05", "Scorpion v2", 100000, "J_BEI2/J_BEI1"),
            "wrong scenario, instrument or ratio orientation")
    require(spec["independent_of_held_out"] is True and spec["source"].strip()
            and re.fullmatch(r"[a-fA-F0-9]{64}", spec["source_sha256"]), "ratio provenance")
    ratios = spec["ratios"]
    require(set(ratios) == set(IDS) and all(type(v) in (float, int) and np.isfinite(v)
            for v in ratios.values()), "need six finite signed ratios")
    return ratios


def predict_external(key, records, arms, ratio):
    if records[key]["windows"]["main"]["status"] != "candidate":
        return {}, dict(test=key, train=[], status="insufficient_cycles")
    out = {}
    for band in BANDS:
        beats = arms[key+"_"+band][:,:,0] * ratio
        lo, pred, hi = np.quantile(beats, [.25, .50, .75], axis=0)
        for k, v in dict(pred=pred, beats=beats, lo=lo, hi=hi, weights=[ratio]).items():
            out[f"{band}_external_{k}"] = v
    return out, dict(test=key, train=[], status="predicted", target_columns=[])


def seal(name, run, ratios=None):
    root = folder(name)
    records, arms = frozen(root)
    out = folder(run)
    out.mkdir(exist_ok=False, parents=False)
    spec = None
    if ratios:
        spec = read(ratios)
        values = validate_external(spec)
    def target(key):
        z, = fields(records[key], (4,))
        return chest(records[key], z)
    ledger = []
    for key in IDS:
        if spec is None:
            data, entry = predict_fold(key, records, arms, target)
        else:
            data, entry = predict_external(key, records, arms, values[key])
        path = out/(key+".npz")
        archive(path, data)
        ledger.append(dict(**entry, sha256=sha(path), saved_utc=now()))
    save(out/"sealed.json", dict(status=STATUS, arm_run=name, arm_sha256=sha(root/"arm_lock.json"),
         bands=BANDS, delays_ms=TAPS, models=MODELS if spec is None else ["external"],
         external=spec, folds=ledger, sealed_utc=now()))
    print("Sealed", run, sha(out/"sealed.json"), [item["status"] for item in ledger])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    steps = cli.add_subparsers(dest="step", required=True)
    steps.add_parser("prepare").add_argument("arm_run")
    p = steps.add_parser("seal")
    p.add_argument("arm_run")
    p.add_argument("run")
    p.add_argument("--ratios", type=Path)
    args = cli.parse_args()
    if args.step == "prepare":
        prepare(args.arm_run)
    else:
        seal(args.arm_run, args.run, args.ratios)
