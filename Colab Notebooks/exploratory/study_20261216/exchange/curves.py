"""Descriptive geometry of saved curves and published sensitivity columns."""

from collections import defaultdict
from io import BytesIO
from math import hypot, sqrt

import numpy as np

from exchange import require, close
from inputs import PINS, STATUS, meta, read, table, unique

TRIALS = tuple(f"{i:03d}" for i in range(12, 18))
BANDS = ("main", "low05", "low10", "high20")
TISSUES = ("arms", "joint", "rest_soft", "soft", "fat", "lung", "heart")


def provenance():
    src, lock, receipt, labels = map(meta, ("provenance", "lock", "receipt", "labels"))
    require(
        (src["participant"], src["instrument"], src["frequency_hz"], src["session"])
        == ("U2", "Scorpion v2", 100000, "2026-10-05"),
        "instrument or session",
    )
    require(
        src["status"] == labels["status"] == receipt["status"] == STATUS
        and labels["participant"] == "U2"
        and labels["accepted_by_author"] is False
        and labels["fs_hz"] == 1000
        and labels["breathing_source"] == "BEI1"
        and labels["events_source"] == "EMG1",
        "annotation status",
    )
    require(
        src["arm_lock"] == PINS["lock"][1]
        and src["receipt_sha256"] == PINS["receipt"][1]
        and src["sealed_sha256"] == receipt["sealed_sha256"]
        and lock["labels.json"] == PINS["labels"][1]
        and lock["arms.npz"] == PINS["arms"][1]
        and receipt["files"]["observations.npz"] == PINS["chest"][1]
        and receipt["files"]["windows.csv"] == src["csv"]["windows.csv"] == PINS["windows"][1],
        "archive provenance",
    )
    require(sorted(labels["records"]) == list(TRIALS), "trial set")
    return labels["records"]


def rank_floor(x, y):
    """Distance to an arbitrary common time course, RMS per vector of two channels.

    For a 2-by-n matrix, squared singular values are the two Gram eigenvalues.
    Use the ratio determinant / larger eigenvalue for the smaller eigenvalue.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    require(
        x.ndim == 1
        and x.shape == y.shape
        and len(x) >= 2
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "invalid waveforms",
    )
    # Centering, filtering and phase sampling were done upstream.
    a, b, d = x @ x, x @ y, y @ y
    require(min(a, d) > 0, "silent channel")
    high = (a + d + hypot(a - d, 2 * b)) / 2
    # Sum of squared 2x2 minors without cancellation, by QR.
    r = np.linalg.qr(np.column_stack((x, y)), mode="r")
    det = float((r[0, 0] * r[1, 1]) ** 2)
    require(np.isfinite(det) and np.isfinite(high), "numerical overflow")
    low = det / high
    n = len(x)
    return dict(
        pair_mohm=sqrt(low / n),
        relative_pct=100 * sqrt(low / (a + d)),
        y_only_mohm=sqrt(det / (n * a)),
        x_mohm=sqrt(a / n),
        y_mohm=sqrt(d / n),
    )


def factors():
    """k for suppressing a column in channel 2 minus k times channel 1."""
    setups = defaultdict(dict)
    for r in table("channels"):
        name, lead = r["setup"], r["lead"]
        require(
            not ("U1" in name and "T3" in name) and lead not in setups[name],
            "excluded or duplicate lead",
        )
        j = {s: float(r["J_" + s]) for s in TISSUES if s != "soft"}
        require(all(np.isfinite(v) and v > 0 for v in j.values()), "undefined reference ratio")
        j["soft"] = j["arms"] + j["joint"] + j["rest_soft"]
        setups[name][lead] = j
    result = []
    for name, channels in sorted(setups.items()):
        participant, *leads = name.split("_")
        require(set(leads) == set(channels), "pair mismatch")
        if leads == ["A"]:
            continue
        lead1, lead2 = leads
        first, second = channels[lead1], channels[lead2]
        ratios = {s: second[s] / first[s] for s in TISSUES}
        # Scalar cancellation of two independent nuisances requires zero determinant.
        det = first["soft"] * second["fat"] - second["soft"] * first["fat"]
        posterior = any(s in ("R100", "R200") for s in leads)
        result.append(
            dict(
                setup=name,
                first=lead1,
                second=lead2,
                contour="posterior_contour" if posterior else "",
                disputed=int(posterior and participant == "U2"),
                det_soft_fat_ohm2=det,
                **{"k_" + k: v for k, v in ratios.items()},
            )
        )
    require(len(result) == 14, "pair count")
    return result


def measurements(ratios):
    records = provenance()
    limits = unique(table("limits"), "record")
    windows = unique(table("windows"), "record", "window")
    previous = unique(table("pulse"), "trial", "source")
    stats = []
    with (
        np.load(BytesIO(read("arms")), allow_pickle=False) as arms,
        np.load(BytesIO(read("chest")), allow_pickle=False) as chest,
    ):
        for trial in TRIALS:
            r = records[trial]
            w, j = windows[trial, "main"], r["windows"]["main"]
            n = len(j["accepted"])
            require(
                r["lead"] == "ТЕПС-" + str(int(trial) - 10)
                and w["status"] == j["status"] == "candidate"
                and n == int(w["used"]) == int(limits[trial,]["n"]) >= 5
                and n + int(w["rejected"]) == int(w["full"]),
                "cycle selection",
            )
            for end in ("start", "stop"):
                close(1000 * float(w[end + "_s"]), j[end])
            last = j["start"]
            for a, b in j["accepted"]:
                require(last <= a < b < j["stop"], "cycle outside window")
                last = b
            for band in BANDS:
                key = trial + "_" + band
                x, y = arms[key][:, :, 0], chest[key]
                require(x.shape == y.shape == (n, 200), "curve shape")
                each = [rank_floor(a, b)["pair_mohm"] for a, b in zip(x, y, strict=True)]
                together = rank_floor(x.ravel(), y.ravel())
                med = rank_floor(np.median(x, axis=0), np.median(y, axis=0))
                # Joint minimum cannot be smaller than with separate directions per beat.
                per_beat = float(np.sqrt(np.mean(np.square(each))))
                require(together["pair_mohm"] + 1e-10 >= per_beat, "inconsistent lower bounds")
                if band == "main":
                    close(med["y_mohm"], float(limits[trial,]["zero_mohm"]))
                    close(med["y_only_mohm"], float(limits[trial,]["min_mohm"]))
                    if trial in ("013", "014"):
                        ref = ratios["U2_A_T" + trial[-1]]
                        for s in ("soft", "fat", "lung", "heart"):
                            p = previous[trial, s]
                            close(ref["k_" + s], float(p["k_ref"]))
                            close(med["y_only_mohm"], float(p["same_trial_floor_mohm"]))
                stats.append(
                    dict(
                        trial=trial,
                        band=band,
                        start_s=w["start_s"],
                        stop_s=w["stop_s"],
                        accepted=n,
                        rejected=w["rejected"],
                        **med,
                        pooled_mohm=together["pair_mohm"],
                        separate_mohm=per_beat,
                        beat_min=min(each),
                        beat_max=max(each),
                    )
                )
    return stats
