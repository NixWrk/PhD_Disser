"""Cross-check H0, H2 and H7 on the original September frames, without refitting.

Run python -B compare.py.  Only derived aggregate rows are printed.
"""
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parents[1] / ".notebook-runs"
EIT = CACHE / "eit_september_20261214"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare():
    sel, swaps = ROOT / "H2/selection.csv", ROOT / "H7/swaps.csv"
    low = next(r for r in records(sel) if r["tag"] == "A08")
    start, last = int(low["first_frame"]), int(low["last_frame"])
    assert (start, last) == (1171, 1285)
    assert (start-1)/20 == float(low["start_s"]) and last/20 == float(low["end_s"])
    mat = loadmat(EIT / "arc/solo08.mat", simplify_cells=True)
    pair = mat["pairs"][6].astype(int)
    a, b = pair.T
    assert (np.all(a < b) and np.all(b[:-1] < a[1:]) and len(a) == 8)
    h0 = [r for r in records(CACHE / ROOT.name / "H0/pairs.csv")
          if (r["record"], r["step"]) == ("08", "7")]
    np.testing.assert_array_equal(pair, [[int(r["minimum"]), int(r["maximum"])] for r in h0])
    x = mat["vv"][:, b-1] - mat["vv"][:, a-1]
    full = np.ones(len(pair), dtype=bool)
    masks = {"H0": full, "H2": (a >= start) & (b <= last),
             "H2_earlier_1_frame": (a >= start-1) & (b <= last),
             "H2_trim_0.5s": (a >= start+10) & (b <= last-10)}
    assert list(np.flatnonzero(masks["H2"])+1) == [4,5,6,7,8]
    for mode in ("box", "free"):
        for fat in (5,10,15,20,25,30,40):
            file = EIT / "e05" / mode / f"s7_f{fat:02d}.mat"
            data = loadmat(file, simplify_cells=True)
            f = data["f"]
            assert list(f["names"]) == ["background","blood","bones","lungs","fat"]
            np.testing.assert_array_equal(f["pairs"], pair)
            assert f["frame"] == mat["frames"][6]
            assert start <= f["frame"] <= last
            keep = data["pulse"]["free"].astype(bool)
            np.testing.assert_array_equal(keep, [1,1,0,1,1])
            w = 1 / np.abs(f["V_pred"][:, None])
            J = f["S"][:, keep] * f["sigma"][keep]
            c, _, rank, _ = np.linalg.lstsq(w*J, w*x, rcond=None)
            assert rank == 4
            rho = 1 / f["sigma"][1]
            np.testing.assert_allclose(np.expm1(-c[1]), data["pulse"]["cycle_delta"][1],
                                       rtol=0, atol=1e-10)
            if mode == "box" and fat == 5:
                np.testing.assert_allclose(c[1], [float(r["log_sigma_change"]) for r in h0],
                                           rtol=0, atol=1e-10)
            for name, mask in masks.items():
                rel = np.expm1(-np.median(c[1,mask]))
                delta_med = np.median(rho*np.expm1(-c[1,mask]))
                if name == "H0":
                    np.testing.assert_allclose(rho*rel, data["pulse"]["delta"][1], atol=1e-9)
                    if fat == 20:
                        swap = next(r for r in records(swaps) if r["code"] == "A08"
                                    and r["stage"] == "s7" and r["mode"] == mode
                                    and r["start"] == r["end"] == "G")
                        np.testing.assert_allclose(rho*rel, float(swap["heart"]), rtol=0, atol=1e-9)
                yield dict(series="EIT_SEP1_M", record="08", stage=7, mode=mode,
                           fat_ohm_m=fat, selection=name, n=int(mask.sum()), ref_frame=int(f["frame"]),
                           rho_heart_ohm_m=round(rho,8), pct=round(100*rel,8),
                           delta_logfirst_ohm_m=round(rho*rel,8),
                           delta_median_ohm_m=round(delta_med,8),
                           positive=int(np.sum(c[1,mask]<0)))


if __name__ == "__main__":
    rows = list(compare())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
