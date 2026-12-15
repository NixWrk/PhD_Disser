"""Generate and freeze volume intervals before scoring any LV labels."""

from inputs import np, sys, json, WORK, RUN, PCT, PAIRS, write, sha
from forward import generate, design, SHAPES, LEADS, LABELS
from inverse import interval, solve, witness, distance
from scipy.optimize import linprog
import subprocess


def transition(i):
    return dict(rr=1 + int(i >= 9), start=PCT[i], stop=PCT[i + 1])


def rank(B):
    s = np.linalg.svd(B, compute_uv=False)
    return int(np.sum(s > 1e-10)), s


def protocols(fields, extra):
    for shape in SHAPES:
        for move in [0, 3]:
            for lead in LEADS:
                name = f"{shape}_{'move' if move else 'still'}_{lead}"
                yield name, lead, "", design(fields, shape, motion=move), 1.0, [0, 0]
    for key in ["native", "sphere", "ellipsoid"]:
        for lead in LEADS:
            yield (
                key + "_onlyV_" + lead,
                lead,
                "",
                design(fields, key, motion=0, pulse=0),
                1.0,
                [0, 0],
            )
    central = design(fields, "native")
    yield "exact", "TB", "", central, 0.0, [0, 0]
    yield "widerMotion", "TB", "", design(fields, "native", motion=6), 1.0, [0, 0]
    yield "freeHeart", "TB", "", design(fields, "native", "independent"), 1.0, [0, 0]
    yield "noPulse", "TB", "", design(fields, "native", pulse=0), 1.0, [0, 0]
    yield "halfStep", "TB", "", design(fields, "halfnative"), 1.0, [0, 0]
    yield "plusNoise", "TB", "", central, 1.0, [1, -1]
    yield "minusNoise", "TB", "", central, 1.0, [-1, 1]
    yield "largerPulse", "TB", "", design(fields, "native", pulse=0.003), 1.0, [0, 0]
    if extra:
        for mode in ["lung", "border", "coarse"]:
            yield mode, "TB", mode, design(fields, mode + "native"), 1.0, [0, 0]
            yield mode + "Unmatched", "TB", mode, central, 1.0, [0, 0]
        for move in [0, 3]:
            yield (
                "otherAnchor" + str(move),
                "TB",
                "rr2",
                design(fields, "rr2native", motion=move),
                1.0,
                [0, 0],
            )
        yield "mix", "TB", "mix", design(fields, "native", "mix"), 1.0, [0, 0]
        yield "mixUnmatched", "TB", "mix", central, 1.0, [0, 0]
        yield "withPulse", "TB", "pulse", central, 1.0, [0, 0]
        yield "withPulseStill", "TB", "pulse", design(fields, "native", motion=0), 1.0, [0, 0]


def prove(A, b, y, source, tab):
    iv = interval(A, b, y, 0.0)
    if iv is None:
        return
    for side, v in zip(["min", "max"], iv):
        x = witness(A, b, y, v)
        z = A @ x
        tab.append(
            dict(
                observation=source,
                side=side,
                **dict(zip(LABELS, x)),
                g_ml=v / 2,
                yT=y[0],
                yB=y[1],
                predT=z[0],
                predB=z[1],
                errT=z[0] - y[0],
                errB=z[1] - y[1],
                half_gap_ml=(iv[1] - iv[0]) / 4,
            )
        )


def predict(extra):
    fields, contrasts = generate(extra)
    param = []
    records = []
    ranks = []
    verify = []
    for name, lead, mode, (A, b), tau, noise in protocols(fields, extra):
        idx = LEADS[lead]
        A = A[idx]
        scaled = A * np.diff(b, axis=1).T / 2
        full, s = rank(scaled)
        nuisance, _ = rank(scaled[:, 1:])
        ranks.append(
            dict(
                variant=name,
                channels=lead,
                rank=full,
                nuisance_rank=nuisance,
                s1_mohm=s[0],
                s2_mohm=s[1] if len(s) > 1 else "",
                volume_identifiable=int(full > nuisance),
            )
        )
        for i in [9, 10] if mode else PAIRS:
            y = (contrasts[mode, i] + noise)[idx]
            packet = dict(A=A.tolist(), box=b.tolist(), y=y.tolist(), tau=tau)
            records.append(packet)
            param.append(
                dict(
                    i=i,
                    variant=name,
                    lead=lead,
                    source=mode or "primary",
                    tau=tau,
                    min_tau=distance(A, b, y),
                )
            )
    packets = json.dumps(records, allow_nan=False)
    expected = solve(records)

    # Substitution test: poison all hidden columns and try the same immutable observations.
    def child(cwd, guard=True):
        cmd = [sys.executable, "-B", "-I", str(RUN / "inverse.py")]
        if not guard:
            cmd = [
                sys.executable,
                "-B",
                "-I",
                "-c",
                "import json,sys,runpy; print(json.dumps(runpy.run_path(sys.argv[1])['solve'](json.load(sys.stdin))))",
                str(RUN / "inverse.py"),
            ]
        return json.loads(
            subprocess.run(
                cmd, cwd=cwd, input=packets, text=True, capture_output=True, check=True
            ).stdout
        )

    actual = child(WORK)
    # Independent optimization of each endpoint instead of the projection formula.
    for r, iv in zip(records, actual):
        M = np.array(r["A"])
        y = np.array(r["y"])
        for j, sign in enumerate([1.0, -1.0]):
            sol = linprog(
                sign * np.eye(M.shape[1])[0],
                A_ub=np.vstack((M, -M)),
                b_ub=np.r_[y, -y] + r["tau"],
                bounds=r["box"],
                method="highs",
            )
            if iv is None:
                assert sol.status == 2
            else:
                assert sol.success
                np.testing.assert_allclose(sol.x[0], iv[j], atol=1e-7, rtol=0)
    assert actual == expected
    # In a writable test directory, replace the complete reference file, not just LV.
    test = WORK / "blind"
    test.mkdir(exist_ok=True)
    ref = np.load(WORK / "answers.npy", allow_pickle=False)
    assert ref.shape == (12, 10)
    outputs = []
    for data in [ref, np.arange(ref.size, dtype=float).reshape(ref.shape) * -57.0]:
        np.save(test / "answers.npy", data)
        outputs.extend([child(test, False), child(test)])
    assert all(result == actual for result in outputs)
    # Exact examples for observed contrasts plus an interior perturbation.
    A, b = design(fields, "native")
    for i in (9, 10):
        prove(A, b, contrasts["", i], f"CT_{PCT[i]}_{PCT[i + 1]}", verify)
    prove(A, b, A @ b.mean(1), "box_center", verify)
    write(RUN / "witness.csv", verify)
    write(RUN / "rank.csv", ranks)
    frozen = dict(
        predictions=[dict(**p, interval=v) for p, v in zip(param, actual)],
        program=sha(RUN / "inverse.py"),
        checks=dict(
            n=len(actual),
            independent_LP=2 * len(actual),
            denied_file_access=True,
            substitution=True,
        ),
    )
    (WORK / "predictions.json").write_text(json.dumps(frozen, allow_nan=False), encoding="utf-8")
    np.savez(WORK / "observations.npz", **{f"{mode}_{i}": y for (mode, i), y in contrasts.items()})
    return fields, contrasts


if __name__ == "__main__":
    predict("--main" not in sys.argv)
