"""Two simultaneous Scorpion channels. All subject-level waveforms stay local."""
import argparse
import json
import sys
import platform

import numpy as np
import scipy
from transfer import (CASES, LABELS, HERE, RUN, SESSION, EXPLORE, SOURCES, metrics, pair,
                      require, sha, read, table, subjects, original, load_model, model, port_values)
V2 = EXPLORE.parent / "scorpion_v2"
sys.path.insert(0, str(V2))
from session_20261022 import (load_txt, ecg_filter, bei_filter, suppress_close_candidates,
                              qrs_candidates, FS, ROLES)

ANNOT = SESSION / "annotations/session_1140/candidate_annotations.local.json"
SERIES = SESSION / "derived/exploratory/session_3340"
MATCH = SESSION / "derived/scorpion_bin_review/txt_binary_matches.local.json"
SAMPLES = 256
MAP = {1:0, 2:0, 3:0, 4:0, 5:1, 6:2, 7:3, 8:3}


def records():
    def index(path, field="records"):
        rows = read(path)[field]
        out = {r["record_id"]: r for r in rows}
        require(len(out) == len(rows) == 15, "record count")
        return out
    ids, linked = index(SESSION / "record_identity.json"), index(MATCH, "matches")
    labels, qc = index(ANNOT), index(SERIES / "summary.local.json")
    require(ids.keys() == linked.keys() == labels.keys() == qc.keys(), "record coverage")
    for name in {a["bin_name"] for a in linked.values()}:
        path, = (SESSION / "raw").rglob(name)
        require({a["bin_sha256"] for a in linked.values() if a["bin_name"] == name} == {sha(path)},
                "BIN identity")
    for key, ident in ids.items():
        src = SESSION / ident["raw_relative_path"]
        q, a, link = qc[key], labels[key], linked[key]
        require(sha(src) == ident["sha256"] == q["source_sha256"] == a["source_sha256"] ==
                link["txt_sha256"] and link["counter_equal_all_rows"] and
                link["match_status"].startswith("whole_record_counter_and_two_ECG_fields_match")
                and q["fs"] == FS == a["fs_hz"] == 1000 and
                all(i["control"]["u16_at_2"] == 1000 for i in link["settings_states_in_record"]),
                "provenance")
        txt = load_txt(src)
        require(len(txt) == link["matched_rows"] and (np.diff(txt.COUNT) % 256 == 1).all(), "COUNT")
        saved = SERIES / (key + ".local.npz")
        require(sha(saved) == q["arrays_sha256"], "cached arrays")
        sub = ident["subject_id"]
        with np.load(saved, allow_pickle=False) as pack:
            channels = [ROLES[sub][k] for k in ("ttrkg", "lateral")]
            z = []
            for ch in channels:
                v = txt[f"BEI{ch}ohm_100kHz"].to_numpy()
                np.testing.assert_array_equal(v, pack[f"raw_{ch}"])
                np.testing.assert_array_equal(txt[f"EMG{ch}mV"].to_numpy(), pack[f"ecg_raw_{ch}"])
                z.append(v)
            yield sub, key, a, np.array(z), pack[f"ecg_raw_{channels[0]}"], pack[f"qrs_{channels[0]}"]


def filtered(z):
    return np.array([bei_filter(v, FS)[2] for v in z])*1000


def cycles(z, peaks, start=0):
    rows = []
    for lo, hi in zip(peaks[:-1], peaks[1:]):
        p = np.linspace(lo-start, hi-start, SAMPLES, endpoint=False)
        sig = np.array([np.interp(p, np.arange(len(y)), y) for y in z])
        rows.append(sig - sig.mean(axis=1, keepdims=True))
    return np.array(rows)


def fit(c):
    t, l = c.transpose(1, 0, 2)
    return (t*l).sum() / (l*l).sum()


def rms(y):
    return np.sqrt(np.mean(y*y))


def harmonics(c, k):
    t, l = c.transpose(1, 0, 2)
    y = t-k*l
    def first(x):
        return np.fft.rfft(x, axis=1)[:, 1]*2/SAMPLES
    a, b, d = map(first, (t, l, y))
    ratio = d.mean()/a.mean()
    per_beat = d/a
    return dict(n=len(t), k=k, rms_T_mohm=rms(t), rms_L_mohm=rms(l), rms_out_mohm=rms(y),
                rms_ratio=rms(y)/rms(t), T1_mohm=abs(a.mean()), L1_mohm=abs(b.mean()),
                phase_LT_deg=np.angle(b.mean()/a.mean(), deg=True), out1_mohm=abs(d.mean()),
                out1_ratio=abs(ratio), phase_out_T_deg=np.angle(ratio, deg=True),
                phase_spread_deg=np.median(abs(np.angle(per_beat/ratio, deg=True))),
                corr_T_out=np.corrcoef(t.ravel(), y.ravel())[0, 1],
                noise=np.hypot(1,k), k_local_diagnostic=fit(c))


def evaluate_records(data, sets):
    controls, results, intervals, repeat = [], [], [], []
    for subject, key, a, z, ecg, peaks in data:
        uid, groups, coeffs, inputs, sec = sets[subject]
        no = int(key.split("-")[-1])
        ix = MAP[no]
        lab = LABELS[ix]
        case = CASES[ix]
        ch = ROLES[subject]["ttrkg"]
        rows = [r for r in inputs["observations"] if r["record_id"] == key and r["state"] == "inhale"]
        require(rows and all(r["channel"] == ROLES[subject][r["role"]] for r in rows), "roles")
        zs = port_values(groups["inhale",4096][case]["transfer_matrix_ohm"])
        if no != 4:
            lo, hi = a["inner_windows_samples_half_open"]["inhale"]
            windows = [("T" if no==2 else "L" if no==3 else "both", lo, hi)]
            for r in rows:
                if r["case_id"]:
                    require(r["case_id"] == case and r["source_sha256"] == a["source_sha256"], case)
                    j = 0 if r["role"] == "ttrkg" else 1
                    np.testing.assert_allclose(np.median(z[j,lo:hi]), r["Z_ohm"], rtol=0, atol=1e-6)
        else:
            windows = [(name, int(start*FS), int(stop*FS)) for name,start,stop in a["switching_windows_s"]]
        blocks = []
        if no == 4:
            ec = ecg_filter(ecg, FS)[1]
            extended = suppress_close_candidates(qrs_candidates(ec, FS), ec)
            extra = []
        both = 0
        for seq, (kind, lo, hi) in enumerate(windows):
            part = z[:,lo:hi]
            bas = np.median(part, axis=1)
            step = max(np.ptp(part[:,i:i+FS], axis=1).max() for i in range(0,hi-lo,FS))
            is_both = kind == "both"
            both += int(is_both)
            diag = step>2 or no==8
            tag = dict(uid=uid, rec=f"{no:03}", segment=seq+1, lead=lab)
            controls.append(dict(**tag, kind=kind, start_s=lo/FS, stop_s=hi/FS,
                              status="diagnostic" if diag else "deep" if no==4 else "candidate",
                              T_ohm=bas[0], L_ohm=bas[1], max_1s_span_ohm=step,
                              max_jump_ohm=np.max(np.abs(np.diff(part))),
                              T_error_pct=100*(zs[0]/bas[0]-1) if is_both and no!=8 else "",
                              L_error_pct=100*(zs[1]/bas[1]-1) if is_both and no!=8 else ""))
            if not is_both:
                continue
            if no == 4:
                ef = ecg_filter(ecg[lo:hi],FS)[1]
                p = suppress_close_candidates(qrs_candidates(ef,FS),ef) + lo
            else:
                require(a["ecg_reference_channel_candidate"] == ch, "ECG reference")
                p = peaks[(peaks>=lo) & (peaks<hi)]
            full = filtered(part)
            if no == 4 and both <= 2:
                pad = 2*FS
                ef = ecg_filter(ecg[lo-pad:hi+pad], FS)[1]
                padded = suppress_close_candidates(qrs_candidates(ef,FS),ef) + lo-pad
                landmarks = extended[(extended>=lo)&(extended<hi)]
                np.testing.assert_array_equal(landmarks, padded[(padded>=lo)&(padded<hi)])
                require(len(landmarks)>=3, "too few repeat cycles")
                extra.append((tag, cycles(full, landmarks, lo)))
                np.save(RUN/f"{uid}_{no:03}_{seq+1}_extended.npy", landmarks)
            # Window-level RMS still exists if there is no complete QRS interval.
            intervals.append(dict(**tag, diagnostic=int(diag), n_qrs=len(p),
                                  rms_T_mohm=rms(full[0]), rms_L_mohm=rms(full[1]),
                                  rms_ratio_soft=rms(full[0]-coeffs[lab,"soft"]*full[1])/rms(full[0])))
            if len(p)<2:
                continue
            c = cycles(full,p,lo)
            if no==4 and uid=="У1":
                blocks.append((tag, "early" if both==1 else "late" if both==2 else "artifact", c, c))
            elif no==4 and both>1:
                blocks.append((tag, "artifact" if diag else "later", c, c))
            else:
                cut=len(c)//2
                require(cut>=2, "short paired window")
                split=p[cut]
                # Separate filtering on each side prevents mixing held-out and fitted BEI.
                for name, sl, idx, points in [("early", slice(lo,split), slice(None,cut), p[:cut+1]),
                                              ("late", slice(split,hi), slice(cut,None), p[cut:])]:
                    v=filtered(z[:,sl])
                    blocks.append((tag,name,cycles(v,points,sl.start),c[idx]))
            np.savez_compressed(RUN/f"{uid}_{no:03}_{seq+1}.npz", qrs_samples=p, full_window_cycles=c)
        if no == 4:
            require(len(extra)==2, "repeat windows")
            for tag, c in extra:
                for method in ("raw","soft","lung","fat","shared_log","LS","minimax","mixed"):
                    k=fit(extra[0][1]) if method=="mixed" else coeffs[lab,method]
                    j = pair(groups["inhale",4096][case])
                    outcome = metrics(j, np.array([k]))
                    v = port_values(sec[4096])
                    repeat.append(dict(**tag,method=method,**harmonics(c,k),
                                       model_residual=outcome["residual_norm"],
                                       model_worst=outcome["worst_fraction"],
                                       model_heart=outcome["heart"],
                                       model_volume=1-k*v[1]/v[0]))
        if not blocks:
            continue
        require(blocks[0][1] == "early", "first split")
        kmix=fit(blocks[0][2])
        for tag, split, c, full_window in blocks:
            for method in ("raw","soft","lung","fat","shared_log","LS","minimax","mixed"):
                k=kmix if method=="mixed" else coeffs[lab,method]
                second = harmonics(full_window,k)
                results.append(dict(**tag, split=split, method=method, **harmonics(c,k),
                                    intact_rms_ratio=second["rms_ratio"],
                                    intact_phase_deg=second["phase_out_T_deg"]))
    return controls, results, intervals, repeat


def run(check=False):
    RUN.mkdir(parents=True,exist_ok=True)
    bundles = {"geometry":original(),"model":[],"robustness":[],"leads":[]}
    sets={}
    for uid,folder,audit in subjects():
        g, sec, inp = load_model(folder,audit)
        rows, rob, leads, coeffs = model(uid,g,sec)
        for key, values in zip(("model","robustness","leads"),(rows,rob,leads)):
            bundles[key].extend(values)
        sets[folder.name]=(uid,g,coeffs,inp,sec)
    bases, beats, intervals, repeat=evaluate_records(records(),sets)
    bundles.update(levels=bases, holdout=beats, windows=intervals, repeat=repeat)
    for name, rows in bundles.items():
        table(HERE/(name+".csv"), rows, check)
        print(name,len(rows))
    for file in ("session_20261022.py","scorpion_qc.py","audit_scorpion_session.py"):
        sha(V2/file)
    (RUN/"sources.local.json").write_text(json.dumps(dict(files=SOURCES,
         python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
         ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
