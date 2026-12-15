"""Reveal the six targets only after verifying the complete set of locked predictions."""
import argparse
import csv
from io import StringIO

import numpy as np

from metrics import evaluate, quality, sensitivity
from predict import (BANDS, MODELS, archive, chest, design, folder, frozen, hashes, load_arrays,
                     now, pulse, save, validate_external)
from records import (DATA, FS, HERE, IDS, STATUS, check_bin, fields, qc, read, require,
                     sha, sources)


def verify(run, expected=None):
    path = folder(run)
    seal = path/"sealed.json"
    if expected:
        require(sha(seal) == expected, "different seal")
    manifest = read(seal)
    root = folder(manifest["arm_run"])
    require(sha(root/"arm_lock.json") == manifest["arm_sha256"], "wrong selection")
    require(tuple(item["test"] for item in manifest["folds"]) == IDS, "need all six forecasts")
    ext = manifest["external"]
    if ext is not None:
        validate_external(ext)
    require(manifest["models"] == (["external"] if ext else list(MODELS)), "methods changed")
    for item in manifest["folds"]:
        key = item["test"]
        require(item["train"] == ([] if ext else [i for i in IDS if i != key]), "leak or missing train")
        require(sha(path/(key+".npz")) == item["sha256"], "changed forecast")
    records, arms = frozen(root)
    return path, manifest, records, arms


def csv_text(rows):
    buf = StringIO(newline="")
    out = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                      for k,v in row.items()})
    return buf.getvalue()


def window_rows(records):
    rows = []
    for key, r in records.items():
        for label, w in r["windows"].items():
            pairs = w["accepted"]
            bad = [v for v in w["cycles"] if v["reject"]]
            rows.append(dict(record=key, window=label, start_s=w["start"]/FS, stop_s=w["stop"]/FS,
                             full=len(w["cycles"]), used=len(pairs), rejected=len(bad),
                             bad_qrs=sum(not v["ok"] for v in w["candidates"]),
                             ecg_exclusions=sum("EMG1" in v["reject"] for v in bad),
                             rr_exclusions=sum("RR" in v["reject"] for v in bad),
                             drift_exclusions=sum("drift" in v["reject"] for v in bad),
                             status=w["status"]))
    return rows


def timing(key, r, ecg2, legacy, checks):
    """Chest ECG is an audit *after* freezing. No labels, predictions or weights change."""
    old, = [v for v in legacy if v["record_id"] == r["record_id"] and v["fs_hz_scenario"] == FS]
    require(old["source_sha256"] == r["sha256"], "legacy summary from another file")
    q2 = qc.qrs_candidates(qc.ecg_filter(ecg2, FS)[1], FS)
    used = sorted(set(np.ravel(r["windows"]["main"]["accepted"])))
    delta = [int(q2[np.argmin(abs(q2-v))]-v) for v in used if len(q2)]
    match = [d for d in delta if abs(d) <= 80]
    good = [v for v in r["windows"]["main"]["candidates"] if v["sample"] in used]
    return dict(record=key, rows=r["rows"], old_ecg=old["selected_ecg_channel_candidate"], new_ecg=1,
                emg1_all=len(r["emg1_qrs"]), same_notch_labels=r["emg1_qrs"] == r["emg1_qrs50"],
                notch_rms_change_mv=r["ecg_notch_change_rms_mv"],
                min_arm_ecg_corr=min((v["corr"] for v in good), default=None),
                emg1_used=len(used), emg2_matches_80ms=len(match),
                emg2_minus_emg1_ms=np.median(match) if match else None,
                max_abs_emg_delta_ms=max(map(abs,match), default=None),
                bin_controls=r["bin_controls"], max_emg1_mv=r["max_ecg_error_mv"],
                max_emg2_mv=checks["max_ecg_error_mv"], max_bei1_ohm=r["max_bei_error_ohm"],
                max_bei2_ohm=checks["max_bei_error_ohm"])


def diagnostics(key, pairs, z, ce, cph, main, paired, channel):
    pulses = [pulse(v, "main") for v in (ce, cph, z)]
    return dict(record=key, channel=channel, n=len(pairs),
                **quality(z, pulses[0], pulses[1], main, paired, pulses[2], pairs))


def compute(path, manifest, records, arms):
    raw, binary, meta = sources()
    root = folder(manifest["arm_run"])
    require(meta == read(root/"labels.json")["input_hashes"], "changed archive provenance")
    previous = DATA/"derived/scorpion_review/summary.local.json"
    legacy = read(previous)["records"]
    stats, checks, audit, variants, samples, results = [], [], [], [], [], {}
    for item in manifest["folds"]:
        key = item["test"]
        r = records[key]
        require(all(r[k] == v for k,v in raw[key].items()), "record metadata changed")
        if item["status"] != "predicted":
            continue
        pred = load_arrays(path/(key+".npz"))
        count, e2, z1, z2, ce1, ce2, cph1, cph2 = fields(r, (0,2,3,4,7,8,9,10))
        verify2 = check_bin(binary, r, count, e2, z2, 2)
        audit.append(timing(key, r, e2, legacy, verify2))
        pairs = r["windows"]["main"]["accepted"]
        dt = np.diff(np.asarray(pairs), axis=1).ravel()
        target = chest(r, z2)
        for band, beats in target.items():
            results[key+"_"+band] = beats
        checks.extend([diagnostics(key, pairs, z1, ce1, cph1, arms[key+"_main"][:,:,0],
                                   arms[key+"_paired"][:,:,0], 1),
                       diagnostics(key, pairs, z2, ce2, cph2, target["main"], target["paired"], 2)])
        for model in manifest["models"]:
            for band in BANDS:
                v = {k.removeprefix(band+"_"+model+"_"): x for k,x in pred.items()
                     if k.startswith(band+"_"+model+"_")}
                y = np.median(target[band], axis=0)
                scores = evaluate(v["pred"], y, np.median(dt), v["lo"], v["hi"],
                                  v["beats"], target[band])
                row = dict(record=key, model=model, n=len(dt), rr_ms=np.median(dt))
                if band == "main":
                    x = design(model, arms[key+"_main"], r["base_arm_ohm"])
                    w = v["weights"]
                    np.testing.assert_allclose(np.median(x,axis=0) @ w, v["pred"], atol=1e-10)
                    factor = r["base_arm_ohm"] if model == "normalized" else 1.
                    stats.append(dict(**row, **scores, effective_k=w[0]/factor if len(w)==1 else None,
                                      w0=w[0], w50=w[1] if len(w)>1 else None,
                                      w100=w[2] if len(w)>2 else None,
                                      inner_k_min=v["inner"].min()/factor if len(w)==1 and "inner" in v else None,
                                      inner_k_max=v["inner"].max()/factor if len(w)==1 and "inner" in v else None))
                    samples.append(dict(**row, **sensitivity(x, target[band], w, dt)))
                else:
                    variants.append(dict(**row, filter=band, **scores))
    tables = {"windows":window_rows(records), "timing":audit, "quality":checks,
              "scores":stats, "variants":variants, "resampling":samples}
    return tables, results, sha(previous)


def score(run, expected, check=False):
    path, manifest, records, arms = verify(run, expected)
    opened = now()
    require(manifest["sealed_utc"] <= opened, "invalid clock order")
    dest = path/"score"
    require(not dest.exists(), "use a new run")
    tables, results, old_hash = compute(path, manifest, records, arms)
    dest.mkdir()
    archive(dest/"observations.npz", results)
    for name, rows in tables.items():
        if not rows:
            continue
        txt = csv_text(rows)
        f = dest/(name+".csv")
        with f.open("x", encoding="utf-8", newline="") as stream:
            stream.write(txt)
        if check:
            require(txt == (HERE/f.name).read_text(encoding="utf-8"), f"changed {name}")
    save(dest/"receipt.json", dict(status=STATUS, sealed_sha256=sha(path/"sealed.json"),
        sealed_utc=manifest["sealed_utc"], opened_utc=opened, completed_utc=now(),
        files=hashes(dest.glob("*")), code=hashes([HERE/"metrics.py", HERE/"score.py"]),
        old_ecg_audit_only=old_hash))
    for model in manifest["models"]:
        rows = [r for r in tables["scores"] if r["model"] == model]
        print(model, len(rows), "of 6", "RMSE, mOhm", [round(r["rmse_mohm"],3) for r in rows])
    print("Receipt", sha(dest/"receipt.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run")
    cli.add_argument("--seal-sha256")
    cli.add_argument("--check", action="store_true", help="compare CSV with the reference run")
    args = cli.parse_args()
    score(args.run, args.seal_sha256, args.check)
