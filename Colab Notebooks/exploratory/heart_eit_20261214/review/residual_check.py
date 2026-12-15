"""D1. Independent QR lower bound and signed cross-record residuals on 208 rows."""
import argparse
from pathlib import Path
import numpy as np
from checks import require, rows, save
from spatial import MAIN, inputs, matrix

norm = np.linalg.norm


def cos(a, b):
    require(min(norm(a), norm(b)) > 1e-14, "undefined angle")
    return float((a @ b) / (norm(a) * norm(b)))


def project(J, y):
    require(J.shape == (208, 4) and np.linalg.matrix_rank(J) == 4, "rank")
    q, _ = np.linalg.qr(J, mode="reduced")
    r = y - q @ (q.T @ y)
    require(norm(y) > 0 and norm(r) > 0, "empty")
    require(norm(q.T @ r) / norm(r) < 1e-12, "normal equations")
    np.testing.assert_allclose(norm(y)**2, norm(q.T @ y)**2 + norm(r)**2, rtol=2e-13)
    return r


def run(write=False):
    data, windows, ops, rec, _, peer, pulse, tables = inputs()
    prior = rows(Path(__file__).with_name("projection.csv"))
    require(tuple(x["target"] for x in prior) == MAIN, "wrong sample")
    jac, breath, per_frame, own = {}, {}, {}, {}
    for k in MAIN:
        wid, span = rec[k]
        jac[k] = matrix(ops[wid])[0]
        low, = [v for v in windows.values() if v["source_key"] == k and
                v["condition"] == ("lower" if k[0] == "B" else "s1")]
        sl = slice(int(low["first_frame"]) - 1, int(low["last_frame"]))
        breath[k] = data[k][span].mean(0) - data[k][sl].mean(0)
        per_frame[k] = next(iter(tables[k]["full"].values()))
        own[k] = project(jac[k], pulse[k])
    out = []
    for row in prior:
        k = row["target"]
        J, y, r = jac[k], per_frame[k], own[k]
        residual = project(J, y)
        pct = 100 * norm(residual) / norm(y)
        mean_pct = 100 * norm(r) / norm(pulse[k])
        np.testing.assert_allclose([pct, mean_pct], [float(row["all_frames_min_pct"]),
                                   float(row["mean_pulse_min_pct"])], rtol=0, atol=6e-9)
        for donor in MAIN:
            if k[0] != donor[0] or donor == k:
                continue
            # Apply the SAME target projector to both contrasts. No fitted sign or shift.
            d = project(J, pulse[donor])
            b = project(J, breath[donor])
            sym = lambda u: (u + u[peer]) / 2
            out.append(dict(target=k, source=donor, n_frames=y.shape[1], rank=4,
                            all_frames_min_pct=pct, residual_energy_pct=pct**2/100,
                            mean_pulse_min_pct=mean_pct, cos_pulse=cos(r, d),
                            cos_breath=cos(r, b), cos_own_projectors=cos(r, own[donor]),
                            cos_pulse_symmetric=cos(sym(r), sym(d)),
                            cos_breath_symmetric=cos(sym(r), sym(b)),
                            pulse_antisym_norm_pct=100 * norm(r-sym(r))/norm(r)))
    require(len(out) == 8, "donor selection")
    save("residual_check.csv", out, write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
