"""Post hoc nonlinear counterexample. No LV labels used for matching."""

from inputs import np, WORK, RUN, RHO, check, write
from scipy.io import savemat, loadmat
from forward import response
from launch import matlab


def construct(save=True):
    target = (response("ph10")[0] - response("ph9")[0]) * 1000
    z = response("native")[0]
    vol = loadmat(WORK / "support.mat", variable_names=["volume"])["volume"].ravel()
    original = loadmat(WORK / "native.mat", variable_names=["delta"])["delta"][:, 3]
    table = []
    for src in ("vm", "vp"):
        start, j, _ = response(src)
        a = loadmat(WORK / (src + ".mat"), variable_names=["delta"])["delta"]
        v = vol @ (a[:, 3] - original)
        before = (start - z) * 1000
        # One Newton correction in log resistivity. Both current paths are solved again.
        change = np.linalg.solve(j[:, [0, 3]], target - before)
        assert np.max(abs(change)) < 0.001
        rho = RHO.copy()
        rho[[0, 4]] *= np.exp(change)
        check(rho)
        key = "pair" + src
        if save:
            savemat(WORK / (key + ".mat"), dict(delta=a, rho=rho, probes=np.zeros((len(a), 0))))
        else:
            saved = loadmat(WORK / (key + ".mat"))
            np.testing.assert_array_equal(saved["delta"], a)
            np.testing.assert_allclose(saved["rho"].ravel(), rho, rtol=0, atol=1e-14)
        table.append(
            dict(
                case=key,
                V_ml=v,
                g_ml=v / 2,
                x_mm=0,
                y_mm=0,
                z_mm=0,
                lnH=0,
                lnS=change[0],
                lnL=0,
                lnF=change[1],
                yT=target[0],
                yB=target[1],
                beforeT=before[0],
                beforeB=before[1],
            )
        )
    if save:
        (WORK / "pair.txt").write_text("pairvm\npairvp\n", encoding="ascii")
    return table


def verify(table):
    z = response("native")[0]
    for r in table:
        t, _, qc = response(r["case"])
        target = np.array([r["yT"], r["yB"]])
        y = (t - z) * 1000
        e = y - target
        r.update(
            predT=y[0],
            predB=y[1],
            errT=e[0],
            errB=e[1],
            max_error=max(abs(e)),
            system_residual=qc["system_relative_residual"],
            reciprocity_ohm=qc["reciprocity_ohm"],
        )
    write(RUN / "nonlinear.csv", table)
    assert max(r["max_error"] for r in table) <= 0.01


if __name__ == "__main__":
    table = construct()
    matlab("pair")
    verify(table)
