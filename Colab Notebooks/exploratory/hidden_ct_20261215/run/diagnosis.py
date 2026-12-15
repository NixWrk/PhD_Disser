"""After scoring only. Extra information is explicitly supplied in these experiments."""

from inputs import np, WORK, RUN, PAIRS, write
from forward import design
from inverse import interval, distance
from predict import transition


def diagnose(fields, contrasts):
    data = np.load(WORK / "answers.npy", allow_pickle=False)
    A, b = design(fields, "native")
    tab = []
    alternatives = []
    noise = []
    prior = []
    for i in PAIRS:
        y = contrasts["", i]
        truth = data[i + 1] - data[i]
        by_v = A[:, 0] * truth[0]
        by_motion = A[:, 1:4] @ truth[3:6]
        residual = y - by_v - by_motion
        tab.append(
            dict(
                **transition(i),
                yT=y[0],
                yB=y[1],
                vT=by_v[0],
                vB=by_v[1],
                moveT=by_motion[0],
                moveB=by_motion[1],
                residualT=residual[0],
                residualB=residual[1],
                max_residual_mohm=max(abs(residual)),
            )
        )
        if i < 9:
            continue
        for label in [
            "reference",
            "knownXYZ",
            "knownXYZ_soft",
            "knownXYZ_all",
            "limit1",
            "limit1p5",
            "V90",
            "V120",
        ]:
            box = b.copy()
            if label.startswith("knownXYZ"):
                box[1:4] = truth[3:6, None]
                if label != "knownXYZ":
                    box[5] = 0
                if label == "knownXYZ_all":
                    box[5:] = 0
            elif label.startswith("limit"):
                box[1:4] *= (1 if label == "limit1" else 1.5) / 3
            elif label.startswith("V"):
                box[0] *= float(label[1:]) / 60
            iv = interval(A, box, y, 1.0)
            alternatives.append(
                dict(
                    **transition(i),
                    condition=label,
                    min_tau_mohm=distance(A, box, y),
                    feasible=int(iv is not None),
                    LV_width_ml=(iv[1] - iv[0]) / 2 if iv else "",
                    low_ml=iv[0] / 2 if iv else "",
                    high_ml=iv[1] / 2 if iv else "",
                )
            )
        for shape in ("native", "sphere", "ellipsoid"):
            for move in [0, 3]:
                for bound in [45, 60, 90, 120]:
                    op, box = design(fields, shape, motion=move, limit=bound)
                    iv = interval(op, box, y, 1.0)
                    estimate = sum(iv) / 4 if iv else None
                    prior.append(
                        dict(
                            **transition(i),
                            shape=shape,
                            motion=move,
                            limit_ml=bound,
                            low_ml=iv[0] / 2 if iv else "",
                            high_ml=iv[1] / 2 if iv else "",
                            estimate_ml=estimate if iv else "",
                            err_ml=estimate - truth[1] if iv else "",
                            active=int(any(abs(abs(v) - bound) < 1e-8 for v in iv)) if iv else "",
                        )
                    )
        for mode in ("", "coarse", "lung", "border", "pulse", "mix", "rr2"):
            q = contrasts[mode, i]
            noise.append(
                dict(
                    **transition(i),
                    scenario=mode or "primary",
                    yT=q[0],
                    yB=q[1],
                    differenceT=q[0] - y[0],
                    differenceB=q[1] - y[1],
                )
            )
    write(RUN / "residual.csv", tab)
    write(RUN / "extra_information.csv", alternatives)
    write(RUN / "contrasts.csv", noise)
    write(RUN / "prior.csv", prior)
