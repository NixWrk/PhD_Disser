"""Two windows from one Scorpion record. No CT volumes or CT waveform here."""

from inputs import np, sys, paths, record, rows, write, sha, WORK, RUN, V2, M, PAIRS, PCT

sys.path.insert(0, str(V2))
from session_20261022 import (
    load_txt,
    ecg_filter,
    bei_filter,
    suppress_close_candidates,
    qrs_candidates,
    FS,
    ROLES,
)
from scorpion_qc import PARAMS, mains_notch, zero_phase
from scipy import signal


def extract():
    f = paths()
    q = record(f["qc"])
    a = record(f["annotation"])
    link = record(f["matches"], "matches")
    assert a["status"] == "pending_manual_review"
    assert sha(f["txt"]) == q["source_sha256"] == link["txt_sha256"] == a["source_sha256"]
    assert link["counter_equal_all_rows"] and link["match_status"].startswith(
        "whole_record_counter_and_two_ECG_fields_match"
    )
    assert q["fs"] == a["fs_hz"] == FS == 1000 and all(
        i["control"]["u16_at_2"] == 1000 for i in link["settings_states_in_record"]
    )
    assert q["physical_channel_roles"] == ROLES[M.name] == dict(ttrkg=1, lateral=2)
    assert q["ecg_reference"] == 1 and PARAMS["bei_pulse_band_hz"] == [0.7, 12.0]
    raw = load_txt(f["txt"])
    assert len(raw) == link["matched_rows"] and (np.diff(raw.COUNT) % 256 == 1).all()
    z = np.array([raw[f"BEI{i}ohm_100kHz"] for i in (1, 2)])
    with np.load(f["pack"], allow_pickle=False) as pack:
        for i in (1, 2):
            np.testing.assert_array_equal(raw[f"EMG{i}mV"], pack[f"ecg_raw_{i}"])
            np.testing.assert_array_equal(z[i - 1], pack[f"raw_{i}"])
    ecg = raw.EMG1mV.to_numpy()
    ef = ecg_filter(ecg, FS)[1]
    ctl = zero_phase(
        signal.butter(4, [0.5, 40], btype="bandpass", fs=FS, output="sos"),
        mains_notch(ecg, FS, [50]),
        FS,
        3,
    )
    peaks = [suppress_close_candidates(qrs_candidates(x, FS), x) for x in (ef, ctl)]
    old = {
        int(r["segment"]): r
        for r in rows(f["H6_repeat"])
        if r["uid"] == "У1" and r["method"] == "raw"
    }
    qc = []
    obs = {}
    for j, (kind, lo, hi) in enumerate(a["switching_windows_s"], 1):
        block = z[:, lo * FS : hi * FS]
        span = np.ptp(block.reshape(2, -1, FS), axis=2).max()
        status = (
            "single"
            if kind != "both"
            else "artifact"
            if span > 2
            else "spread"
            if j == 1
            else "holdout"
        )
        info = dict(
            window=j,
            start_s=lo,
            end_s=hi,
            status=status,
            max_span_ohm=span,
            n="",
            n_50="",
            QRS_diff_max_ms="",
            RR_min_ms="",
            RR_max_ms="",
            T_median_ohm="",
            B_median_ohm="",
            T_rms_mohm="",
            B_rms_mohm="",
        )
        qc.append(info)
        if status in ("single", "artifact"):
            continue
        L = lo * FS
        H = hi * FS
        p, c = [x[(x >= L) & (x < H)] - L for x in peaks]
        y = 1000 * np.array([bei_filter(x, FS)[2] for x in block])

        def interp(pos):
            return np.stack([np.interp(pos, np.arange(H - L), s) for s in y], axis=-1)

        waves = interp(p[:-1, None] + np.diff(p)[:, None] * np.arange(256) / 256)
        waves -= waves.mean(1, keepdims=True)
        rms = np.sqrt((waves**2).mean((0, 1)))
        np.testing.assert_allclose(
            rms, [float(old[j]["rms_" + k + "_mohm"]) for k in ("T", "L")], rtol=1e-9
        )
        assert len(waves) == int(old[j]["n"])
        info.update(
            n=len(waves),
            n_50=len(c) - 1,
            QRS_diff_max_ms=max(abs(p - c)) if len(p) == len(c) else "",
            RR_min_ms=min(np.diff(p)),
            RR_max_ms=max(np.diff(p)),
            T_median_ohm=np.median(block[0]),
            B_median_ohm=np.median(block[1]),
            T_rms_mohm=rms[0],
            B_rms_mohm=rms[1],
        )
        for i in PAIRS:
            for delay in (-20, 0, 20):
                times = p[:-1, None] + np.diff(p)[:, None] * np.array(PCT[i : i + 2]) / 100 + delay
                # Preserve all complete beats without extrapolation across the recording boundary.
                ok = (times.min(1) >= 0) & (times.max(1) <= H - L - 1)
                x = interp(times[ok])
                obs[j, i, delay] = x[:, 1] - x[:, 0]
                if delay == 0:
                    assert ok.all()
    assert [r["status"] for r in qc] == ["spread", "single", "holdout", "single", "artifact"]
    write(RUN / "signal_qc.csv", qc)
    # No individual cycles in the public output.
    np.savez(WORK / "contrasts.npz", **{"_".join(map(str, k)): v for k, v in obs.items()})
    return obs


if __name__ == "__main__":
    extract()
