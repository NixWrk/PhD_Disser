"""Separate holdout in measurement space. No regression on CT labels."""

from inputs import np, WORK, RUN, PAIRS, write
from predict import transition
from inverse import distance, interval
from forward import design, LEADS


def compare(fields, contrasts):
    qc = []
    changes = []
    shrink = []
    A, b = design(fields, "native")
    z = np.load(WORK / "contrasts.npz")

    def record(w, i, d):
        return z[f"{w}_{i}_{d}"]

    for i in PAIRS:
        for d in (-20, 0, 20):
            first = record(1, i, d)
            last = record(3, i, d)
            assert len(first) >= 5 and len(last) >= 5
            sd = first.std(0, ddof=1)
            obs = last.mean(0)
            assert min(sd) > 0
            signal = contrasts["", i]
            diff = signal - obs
            changes.append(
                dict(
                    **transition(i),
                    delay_ms=d,
                    n_first=len(first),
                    n_holdout=len(last),
                    sd_T=sd[0],
                    sd_B=sd[1],
                    hold_T=obs[0],
                    hold_B=obs[1],
                    calc_T=signal[0],
                    calc_B=signal[1],
                    diff_T=diff[0],
                    diff_B=diff[1],
                    repeat_T=obs[0] - first[:, 0].mean(),
                    repeat_B=obs[1] - first[:, 1].mean(),
                    match_both=int(np.all(abs(diff) <= sd)),
                )
            )
            for key, kw in [
                ("onlyV", dict(motion=0, pulse=0)),
                ("still", dict(motion=0)),
                ("mobile", {}),
                ("largerPulse", dict(pulse=0.003)),
            ]:
                op, box = design(fields, "native", **kw)
                for lead, s in LEADS.items():
                    M, y, tol = op[s], obs[s], sd[s]
                    eta = distance(M, box, y)
                    exact = interval(M, box, y, 0.0)
                    trial = interval(M, box, y, tol)
                    qc.append(
                        dict(
                            **transition(i),
                            delay_ms=d,
                            model=key,
                            lead=lead,
                            min_tau_mohm=eta,
                            min_scale_SD=distance(M / tol[:, None], box, y / tol),
                            exact=int(exact is not None),
                            within_SD=int(trial is not None),
                            cycles=len(last),
                            cycles_within_SD=sum(
                                interval(M, box, q[s], tol) is not None for q in last
                            ),
                            V_width_exact_ml=exact[1] - exact[0] if exact else "",
                            V_width_SD_ml=trial[1] - trial[0] if trial else "",
                        )
                    )
    write(RUN / "measured.csv", qc)
    write(WORK / "comparison_all.csv", changes)
    write(RUN / "comparison.csv", [r for r in changes if r["rr"] == 2])
    for i in (9, 10):
        y = contrasts["", i]
        for label, idx in [
            ("none", []),
            ("x", [1]),
            ("y", [2]),
            ("z", [3]),
            ("translation", [1, 2, 3]),
            ("soft", [5]),
            ("lung", [6]),
            ("fat", [7]),
            ("allTissues", [5, 6, 7]),
            ("translation+soft", [1, 2, 3, 5]),
            ("allNuisance", [1, 2, 3, 5, 6, 7]),
        ]:
            # Hypothetical independent knowledge that a particular change is zero.
            box = b.copy()
            box[idx] = 0.0
            for tau in [0.0, 1.0]:
                result = interval(A, box, y, tau)
                shrink.append(
                    dict(
                        **transition(i),
                        known_zero=label,
                        tau_mohm=tau,
                        compatible=int(result is not None),
                        min_tau_mohm=distance(A, box, y),
                        LV_width_ml=(result[1] - result[0]) / 2 if result else "",
                    )
                )
    write(RUN / "additional.csv", shrink)


if __name__ == "__main__":
    from forward import generate
    import sys

    compare(*generate("--main" not in sys.argv))
