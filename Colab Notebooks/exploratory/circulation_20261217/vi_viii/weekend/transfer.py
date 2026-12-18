"""КО3.8а. Две условные привязки запаса крови к объёмам исходных моделей VI."""

# ruff: noqa: E402
import sys
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from parents import N, OUT, read, sha, require, emit, select
from pathlib import Path
import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(N))
from pulse8 import prepare as pulse


def regions(row, files, cache):
    req = read(Path(row["folder"]) / "request.json")
    for key in ["parts", "region", "step0"]:
        source = Path(files[key]["path"])
        if source not in cache:
            cache[source] = sha(source)
        require(cache[source] == files[key]["sha"], "checksum")
    proof = read(Path(files["parts"]["path"]).with_name("parts.json"))
    require(
        proof["mesh_sha"] == files["mesh"]["sha"]
        and proof["parts_sha"] == files["parts"]["sha"]
        and proof["builder"] == sha(N / "materials6.py")
        and req["points"] == 4096,
        "parts",
    )
    x = np.array(proof["volume_ml"], dtype=float)
    reg = loadmat(files["region"]["path"])
    counts = loadmat(files["step0"]["path"])["counts"]
    initial = read(Path(row["folder"]) / "steps.json")[0]
    require(initial["step_ml"] == 0 and (counts.sum(2) == 4096).all(), "initial phase")
    y = x.copy()
    y[4:] += reg["volume"].ravel() @ (
        counts[:, req["column"] - 1, :] / 4096 - reg["original"]
    )
    require(
        (y > 0).all()
        and abs(y.sum() - x.sum()) < 1.0e-7
        and abs(y[6] - x[6]) < 1.0e-7
        and abs(y[7] - initial["realized_ml"]) < 1.0e-6,
        "volumes",
    )
    return y


def project(p, v):
    ref = pulse.static_probe(p, v, assume_uniform_arm=True)
    vv = np.array([v[5], v[4], v[8], v[:4].sum()])
    b = p.f * pulse.W
    require(
        np.max(abs(b - p.B_ml[:, [p.info["stocks"].index(i) for i in pulse.TISSUES]]))
        < 1.0e-9,
        "stocks",
    )
    require(np.ptp(p.B_ml.sum(axis=1)) < 1.0e-6, "balance")
    gap = np.array([ref["implied_gap_ml"][i] for i in pulse.TISSUES]).T
    require(np.max(abs(b + gap - p.f * vv)) < 1.0e-8, "projection")
    outputs = []
    signals = []
    for j, key in enumerate(pulse.TISSUES):
        ans = pulse.coupling.region(
            b[:, j],
            vv[j],
            p.rho_ohm_m[0, j],
            "fricke",
            index=pulse.coupling.PARTS[key][0],
            deep=key == "lung",
        )
        require(
            abs(ans["rho"][0] - p.rho_ohm_m[0, j]) < 1.0e-10
            and np.max(abs(ans["f"] * vv[j] - b[:, j])) < 1.0e-8,
            "preserve",
        )
        signals.append(ans["rho"])
        outputs.append(
            dict(
                region=key,
                volume_ml=vv[j],
                factor=vv[j] / pulse.W[j],
                stock_span_ml=np.ptp(b[:, j]),
                implied_span_ml=np.ptp(b[:, j] + gap[:, j]),
                fraction_max=ans["f"].max(),
                outside=int(ans["bad"].sum()),
                original_span=np.ptp(p.rho_ohm_m[:, j]),
                stock_span=np.ptp(ans["rho"]),
            )
        )
    # При неизменных объёмах областей проверяем сохранение переменной части запаса.
    s = np.stack(signals, axis=1)
    individual = ref["rho9_ohm_m"].copy()
    individual[:, :4] = s[:, 3, None]
    individual[:, 4] = s[:, 1]
    individual[:, 5] = s[:, 0]
    individual[:, 8] = s[:, 2]
    require(
        np.allclose(individual[0], ref["rho9_ohm_m"][0], rtol=0, atol=1.0e-10),
        "calibration",
    )
    return outputs, float(np.ptp(gap.sum(axis=1))), individual


def scenario(batch, case):
    """Только контроль на неподвижной нулевой фазе. Подбора по сигналу нет."""
    rows, _ = select(False)
    (row,) = [r for r in rows if r["batch_id"] == batch and r["points"] == 4096]
    files = read(Path(row["folder"]) / "request.json")["files"]
    v = regions(row, files, {})
    p = pulse.forward(case)
    items, err, curve = project(p, v)
    require(not any(t["outside"] for t in items), "rho out of range")
    return dict(
        case=case,
        time_s=p.time_s,
        rho9_ohm_m=curve,
        volumes_ml=v,
        source="synthetic_only",
        transfer_approved=False,
        unmodified_span_error_ml=err,
    )


def study():
    data, _ = select(False)
    require(data == read(OUT / "parents.json"), "parents")
    cache, unique, source = {}, {}, {}
    for r in data:
        if r["points"] != 4096:
            continue
        files = read(Path(r["folder"]) / "request.json")["files"]
        key = "|".join(
            [r["anchor"], r["policy"], str(r["level"]), files["mesh"]["sha"]]
        )
        signature = [files[x]["sha"] for x in ("parts", "region", "step0")]
        require(source.setdefault(key, signature) == signature, "mismatch")
        if key not in unique:
            unique[key] = regions(r, files, cache)
    cases = {}
    for name in pulse.CASES:
        p = pulse.forward(name)
        test, gap, _ = project(
            p, np.r_[[pulse.W[3] / 4] * 4, pulse.W[1], pulse.W[0], 1.0, 1.0, pulse.W[2]]
        )
        require(
            gap < 1.0e-8
            and all(abs(x["original_span"] - x["stock_span"]) < 1.0e-9 for x in test),
            "identity",
        )
        cases[name] = {}
        for key, v in unique.items():
            items, err, _ = project(p, v)
            cases[name][key] = dict(rows=items, imbalance_range_ml=err)
    results = dict(
        cases=cases,
        sources=source,
        source8=p.info["inventory_sha256"],
        source6=sha(OUT / "parents.json"),
        code=sha(Path(__file__)),
        electrical_release=False,
    )
    emit(OUT / "transfer.json", results)
    for who in ("U1", "U2"):
        records = [
            item for c in cases.values() for k, item in c.items() if k.startswith(who)
        ]
        print(
            who,
            "n",
            len(records),
            "balance",
            np.quantile([q["imbalance_range_ml"] for q in records], [0, 1]),
        )
        for key in pulse.TISSUES:
            rr = [x for c in records for x in c["rows"] if x["region"] == key]
            print(
                key,
                "outside",
                sum(x["outside"] > 0 for x in rr),
                *[
                    np.round(np.quantile([x[col] for x in rr], [0, 1]), 5)
                    for col in ("factor", "fraction_max")
                ],
                np.round(
                    np.quantile(
                        [x["stock_span"] / x["original_span"] for x in rr], [0, 1]
                    ),
                    5,
                ),
            )


if __name__ == "__main__":
    study()
