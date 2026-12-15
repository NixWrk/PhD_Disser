"""Scoring only. LV and motion labels never enter inverse.py."""

from inputs import np, js, RUN, WORK, write, PAIRS, PCT, sha
from predict import transition
from collections import defaultdict


def coefficient(data, version, dropped=()):
    # Mandatory reference retained, including when scoring a transition from it.
    keep = [j for j in range(1, 9) if j not in dropped]
    x = data[keep, 0] - data[0, 0]
    return (x @ (data[keep, version] - data[0, version])) / (x @ x)


def summary(table):
    groups = defaultdict(list)
    for r in table:
        groups[tuple(r[k] for k in ("rr", "version", "law", "variant"))].append(r)
    result = []
    for (rr, version, law, var), group in groups.items():
        valid = [x for x in group if x["accepted"]]
        err = np.array([x["error_ml"] for x in valid])
        ref = np.array([x["reference_ml"] for x in valid])
        n = len(valid)
        worst = valid[np.argmax(abs(err))] if n else {}
        result.append(
            dict(
                rr=rr,
                version=version,
                law=law,
                variant=var,
                attempts=len(group),
                rejected=len(group) - n,
                n=n,
                MAE_ml=np.mean(abs(err)) if n else "",
                RMSE_ml=np.sqrt(np.mean(err**2)) if n else "",
                worst_ml=max(abs(err)) if n else "",
                worst_start=worst.get("start", ""),
                correct_sign=sum(x["sign_match"] for x in valid),
                opposite=sum(x["opposite"] for x in valid),
                hits=sum(x["hit"] for x in valid),
                mean_width_ml=np.mean([x["high_ml"] - x["low_ml"] for x in valid]) if n else "",
                zero_MAE_matched_ml=np.mean(abs(ref)) if n else "",
                zero_RMSE_matched_ml=np.sqrt(np.mean(ref**2)) if n else "",
            )
        )
    return result


def score():
    frozen = js(WORK / "predictions.json")
    assert frozen["program"] == sha(RUN / "inverse.py")
    data = np.load(WORK / "answers.npy", allow_pickle=False)
    assert np.array_equal(data[:, -1], np.arange(12))
    np.testing.assert_allclose(coefficient(data, 1), 0.5826, atol=0.00005)
    dif = np.diff(data, axis=0)
    table = []
    omissions = []
    diagnostics = []
    for i in PAIRS:
        d = dif[i]
        diagnostics.append(
            dict(
                **transition(i),
                abs_dV_over_60=int(abs(d[0]) > 60),
                max_abs_shift_mm=max(abs(d[3:6])),
                move_over_3=int(max(abs(d[3:6])) > 3),
                external_ml=d[0],
                LV_ml=d[1],
                alternate_LV_ml=d[2],
                opposite=int(d[0] * d[1] < 0),
            )
        )
    for version in [1, 2]:
        tag = "v2" if version == 1 else "v1"
        for omit in range(9):
            b = coefficient(data, version, [omit])
            e = dif[9:, 0] * b - dif[9:, version]
            omissions.append(
                dict(
                    version=tag,
                    dropped_pct=PCT[omit] if omit else "none",
                    k=b,
                    error_first_ml=e[0],
                    error_second_ml=e[1],
                    RMSE_ml=np.sqrt(np.mean(e**2)),
                )
            )
        for law in ["half", "personal"]:

            def add(i, name, iv, tau="", eta=""):
                ref = dif[i, version]
                b = 0.5 if law == "half" else coefficient(data, version, [i, i + 1])
                lo = hi = est = err = ae = correct = opp = hit = sign = ""
                if iv is not None:
                    lo, hi = np.asarray(iv) * b
                    assert hi >= lo
                    est = (lo + hi) / 2
                    err = est - ref
                    ae = abs(err)
                    sign = int(np.sign(est))
                    correct = int(sign == np.sign(ref))
                    opp = int(est * ref < 0)
                    hit = int(lo - 1e-8 <= ref <= hi + 1e-8)
                table.append(
                    dict(
                        **transition(i),
                        version=tag,
                        law=law,
                        k=b,
                        variant=name,
                        tau_mohm=tau,
                        min_tau_mohm=eta,
                        accepted=int(iv is not None),
                        reference_ml=ref,
                        estimate_ml=est,
                        error_ml=err,
                        abs_error_ml=ae,
                        reference_sign=int(np.sign(ref)),
                        estimate_sign=sign,
                        sign_match=correct,
                        opposite=opp,
                        low_ml=lo,
                        high_ml=hi,
                        hit=hit,
                    )
                )

            for i in PAIRS:
                add(i, "zero", [0.0, 0.0])
                add(i, "knownH", [dif[i, 0]] * 2)
            for x in frozen["predictions"]:
                if version == 2 and x["variant"] not in (
                    "native_move_TB",
                    "native_still_TB",
                    "native_onlyV_TB",
                ):
                    continue
                add(x["i"], x["variant"], x["interval"], x["tau"], x["min_tau"])
    stats = summary(table)
    write(RUN / "errors.csv", table)
    write(RUN / "summary.csv", stats)
    write(RUN / "omissions.csv", omissions)
    write(RUN / "transitions.csv", diagnostics)
    base = [r for r in stats if r["version"] == "v2" and r["rr"] == 2]
    (control,) = [r for r in base if r["law"] == "personal" and r["variant"] == "knownH"]
    np.testing.assert_allclose(control["RMSE_ml"], 3.18, atol=0.005)
    sensitivity = []
    for r in table:
        if r["rr"] != 2 or r["version"] != "v2" or r["law"] != "half" or not r["accepted"]:
            continue
        lo, hi = r["low_ml"], r["high_ml"]
        ref = r["reference_ml"]
        sensitivity.append(
            dict(
                start=r["start"],
                stop=r["stop"],
                variant=r["variant"],
                low_ml=lo,
                high_ml=hi,
                width_ml=hi - lo,
                contains_zero=int(lo <= 0 <= hi),
                midpoint_error_ml=r["abs_error_ml"],
                nearest_error_ml=max(0.0, lo - ref, ref - hi),
                farthest_error_ml=max(abs(lo - ref), abs(hi - ref)),
                midpoint_worst_over_interval_ml=(hi - lo) / 2,
            )
        )
    write(RUN / "midpoints.csv", sensitivity)


if __name__ == "__main__":
    score()
