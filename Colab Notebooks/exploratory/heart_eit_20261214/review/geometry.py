"""Conditional LV changes from observed CT volumes. Never use as an impedance estimate."""
import argparse
import numpy as np
from checks import R, PRIVATE, rows, verify, save, require


def arrays():
    verify("H3")
    all_masks = rows(PRIVATE/"H3/masks.csv")
    require([(r["series"],r["pct"]) for r in all_masks if not r["rr"]] ==
            [("EIT_SEP1_M", "")], "single static scan is not a transition")
    data = [r for r in all_masks if r["rr"]]
    require(len(data)==12 and {r["series"] for r in data}=={"EIT_JUL_L"}, "cohort")
    rr = np.array([int(r["rr"]) for r in data])
    np.testing.assert_array_equal(rr, [1]*9+[2]*3)
    np.testing.assert_array_equal([int(r["pct"]) for r in data], [14,23,33,43,53,62,72,82,92,1,11,21])
    regions = ("H","V","A","B","LV","RV")
    x = {name:np.array([int(r[name+"_n"])*float(r["voxel_ml"]) for r in data])
         for name in (*regions,"V1","A1","B1","LV1","RV1")}
    old = rows(R.parents[1]/"posterior_lv_20261209/direction_error/ct_volumes.csv")
    for j,key in [("H","whole_heart"),("LV","LV")]:
        values = {(int(r["rr_number"]),int(float(r["rr_percent"]))):float(r["volume_ml"])
                  for r in old if r["region"]==key}
        np.testing.assert_allclose(x[j], [values[int(r["rr"]),int(r["pct"])] for r in data],
                                   atol=1e-6, rtol=0.)
    for suffix in ("","1"):
        np.testing.assert_allclose(x["V"+suffix],x["LV"+suffix]+x["RV"+suffix])
        np.testing.assert_allclose(x["B"+suffix],x["V"+suffix]+x["A"+suffix])
    return x


def estimate(x, y, keep):
    u = x[keep]-x[0]
    return (u @ (y[keep]-y[0]))/(u @ u)


def assess(x, y, k):
    observed, pred = np.diff(y[9:]), k*np.diff(x[9:])
    return np.sqrt(np.mean((pred-observed)**2)), int(np.sum(observed*pred>0)), pred-observed


def run(write):
    v, tab = arrays(), []
    for version, suf in (("current",""),("v1","1")):
        y = v["LV"+suf]
        for name in ("H","B","V","RV","A","V_half","zero"):
            key = name if name in ("H","B","V","RV","A") else "V"
            x = v[key+("" if key=="H" else suf)]
            coeffs = []
            for dropped in range(9):  # zero means no omission; retain the anchor
                keep = [i for i in range(9) if i!=dropped or not dropped]
                coeffs.append({"V_half":.5,"zero":0.}.get(name, estimate(x,y,keep)))
            rmse, correct, err = assess(x,y,coeffs[0])
            loo = [assess(x,y,k)[0] for k in coeffs[1:]]
            if name=="H" and not suf:
                np.testing.assert_allclose(coeffs[0],.5826,atol=.00005)
                np.testing.assert_allclose([rmse,min(loo),max(loo)],[3.18,2.61,4.17],atol=.005)
            tab.append(dict(segmentation=version, predictor=name, coefficient=coeffs[0],
                            rmse_ml=rmse, error_first_ml=err[0], error_second_ml=err[1],
                            correct_sign_of_two=correct, omit_min_rmse_ml=min(loo),
                            omit_max_rmse_ml=max(loo), omit_min_k=min(coeffs[1:]),
                            omit_max_k=max(coeffs[1:])))
    save("geometry.csv", tab, write)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    run(parser.parse_args().write)
