"""Post-reveal cross-checks, summary by method and optional private diagnostic figure."""
import argparse
import csv
from io import BytesIO

import numpy as np
from scipy import signal

from predict import load_arrays
from records import DATA, FS, HERE, IDS, PHASE, read, require, sha
from score import csv_text, verify
from lateral_pilot import cycle_ensemble


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def median_curve(z, info):
    # Independent TXT reader, direct SOS filtering, 33.20 phase implementation.
    filt = signal.butter(4, [.7, 12], fs=FS, btype="bandpass", output="sos")
    wave = signal.sosfiltfilt(filt, z, padlen=5000)
    pairs = info["windows"]["main"]["accepted"]
    return np.median([cycle_ensemble(wave, [a,b], a, b+1, FS)["median_ohm"]
                      for a,b in pairs], axis=0)*1000


def recompute(path, manifest, records, arms, values, obs):
    x, y = {}, {}
    residuals, diagnostics = [], []
    for key in IDS:
        body = (DATA/records[key]["txt"]).read_bytes().split(b"\n",1)[1]
        z1, z2 = np.loadtxt(BytesIO(body.replace(b",", b".")), usecols=(3,4), unpack=True)
        x[key], y[key] = (median_curve(z, records[key]) for z in (z1,z2))
        np.testing.assert_allclose(x[key], np.median(arms[key+"_main"][:,:,0],axis=0), atol=1e-8, rtol=0)
        np.testing.assert_allclose(y[key], np.median(obs[key+"_main"],axis=0), atol=1e-8, rtol=0)
    for k in IDS:
        data = load_arrays(path/(k+".npz"))
        if manifest["external"] is None:
            others = [j for j in IDS if j != k]
            xy = {j: x[j] @ y[j] for j in others}
            xx = {j: x[j] @ x[j] for j in others}
            g = sum(xy.values()) / sum(xx.values())
            model = "constant"
            envelope = np.max([abs(y[j]-x[j]*(sum(xy.values())-xy[j])/(sum(xx.values())-xx[j]))
                               for j in others], axis=0)
            for name, curve in [("lo",g*x[k]-envelope), ("hi",g*x[k]+envelope)]:
                np.testing.assert_allclose(curve, data["main_constant_"+name], atol=1e-8, rtol=0)
        else:
            g = manifest["external"]["ratios"][k]
            model = "external"
        pred = g*x[k]
        np.testing.assert_allclose(data["main_"+model+"_pred"], pred, atol=1e-8, rtol=0)
        row, = [v for v in values if v["record"] == k and v["model"] == model]
        mse = np.mean((pred-y[k])**2)
        err = mse**.5
        rel = err / np.mean(y[k]**2)**.5
        residuals.append(abs(err-float(row["rmse_mohm"])))
        np.testing.assert_allclose([g,err,rel], [float(row[t]) for t in
                                   ("effective_k","rmse_mohm","relative")], rtol=0, atol=1e-8)
        # Exact identity without fitting anything to the withheld lead.
        gap = (np.linalg.norm(pred)-np.linalg.norm(y[k]))**2 / len(pred)
        ip, iy = np.argmax(abs(pred)), np.argmax(abs(y[k]))
        diagnostics.append(dict(record=k, model=model, amplitude_mse_fraction=gap/mse if mse else None,
                                dominant_pred_mohm=pred[ip], dominant_obs_mohm=y[k][iy],
                                dominant_pred_pct=PHASE[ip]*100, dominant_obs_pct=PHASE[iy]*100,
                                sign_match=int(np.sign(pred[ip]) == np.sign(y[k][iy])) if pred[ip] and y[k][iy] else None))
    print("Maximum RMSE difference, mOhm", max(residuals))
    return csv_text(diagnostics)


def aggregate(values):
    result = []
    for name in sorted(set(r["model"] for r in values)):
        data = [v for v in values if v["model"] == name]
        require(tuple(r["record"] for r in data) == IDS, "not six scored records")
        def col(key):
            return np.array([float(v[key]) for v in data])
        rmse = col("rmse_mohm")
        relative = np.linalg.norm(rmse)/np.linalg.norm(col("observed_rms_mohm"))
        result.append(dict(model=name, records=len(data), cycles=int(sum(col("n"))),
                           better_than_zero=int(sum(col("relative")<1)),
                           pooled_rmse_mohm=np.sqrt(np.mean(rmse**2)),
                           mean_rmse_mohm=rmse.mean(), mean_mae_mohm=col("mae_mohm").mean(),
                           pooled_relative=relative, pooled_explained=1-relative**2,
                           mean_relative=col("relative").mean(), median_relative=np.median(col("relative")),
                           max_relative=max(col("relative"))))
    return csv_text(result)


def plot(path, method, obs, values):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    def decimal(x):
        return f"{float(x):.2f}".replace(".", ",")
    fig, grid = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    fig.subplots_adjust(left=.085, bottom=.105, right=.965, top=.87, wspace=.23, hspace=.45)
    fig.suptitle("У2  /  Прогноз грудного отведения по сигналу рук", x=.085, y=.98,
                 ha="left", fontsize=18, weight="bold", color="#163552")
    phase = PHASE*100
    for ax, k in zip(grid.flat, IDS):
        d = load_arrays(path/(k+".npz"))
        prefix = "main_"+method+"_"
        row, = [v for v in values if v["record"] == k and v["model"] == method]
        ax.axhline(0, color="#687e8b", lw=.9, ls=":")
        band = ax.fill_between(phase, d[prefix+"lo"], d[prefix+"hi"], color="#dceaf5", lw=0)
        actual, = ax.plot(phase, np.median(obs[k+"_main"],axis=0), lw=2.2, color="#162c46")
        pred, = ax.plot(phase, d[prefix+"pred"], lw=2, color="#c24c1c")
        ax.set_title(f"{k}  ·  ТЕПС-{int(k)-10}  ·  {row['n']} цикл."+
                     f"     RMSE {decimal(row['rmse_mohm'])} мОм    ε {decimal(row['relative'])}",
                     loc="left", fontsize=11, color="#163552", pad=9)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#adc1ce")
        ax.tick_params(length=3, colors="#435669")
        ax.set_xlim(0,100)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
        ax.grid(axis="y", alpha=.2)
        ax.set_ylabel("ΔZ, мОм")
    for ax in grid[-1]:
        ax.set_xlabel("Доля интервала QRS–QRS, %")
    labels = ["Измеренный BEI2", "Прогноз по пяти другим пробам", "Диапазон по ошибкам пяти проб"]
    if method == "external":
        labels[1:] = ["Прогноз по отношению чувствительностей", "Межквартильный размах по циклам"]
    fig.legend([actual,pred,band], labels, loc="upper left", bbox_to_anchor=(.075,.945),
               frameon=False, ncol=3, fontsize=11)
    fig.text(.085,.028,"«Скорпион»  ·  100 кГц  ·  0,7–12 Гц  ·  ε = ‖прогноз − BEI2‖ / ‖BEI2‖"
             "  ·  Шкалы по вертикали различаются. Для 016 принято пять циклов.", fontsize=10)
    with (path/"curves.png").open("xb") as f:
        fig.savefig(f, format="png", dpi=150)
    plt.close(fig)


def run(name, check=False, figure=False):
    path, manifest, records, arms = verify(name)
    receipt = read(path/"score/receipt.json")
    require(receipt["sealed_sha256"] == sha(path/"sealed.json") and
            receipt["sealed_utc"] == manifest["sealed_utc"] <= receipt["opened_utc"]
            <= receipt["completed_utc"], "order or prediction checksum changed")
    for f, h in receipt["files"].items():
        require(sha(path/"score"/f) == h, "changed score file "+f)
        if check and f.endswith(".csv"):
            require((path/"score"/f).read_text(encoding="utf-8") ==
                    (HERE/f).read_text(encoding="utf-8"), "different reference "+f)
    obs = load_arrays(path/"score/observations.npz")
    values = rows(path/"score/scores.csv")
    diagnostic = recompute(path, manifest, records, arms, values, obs)
    summary = aggregate(values)
    for filename, table in [("summary.csv",summary), ("diagnostic.csv",diagnostic)]:
        print(table)
        if check:
            require((HERE/filename).read_text(encoding="utf-8") == table, "different "+filename)
        elif not (path/filename).exists():
            with (path/filename).open("x", encoding="utf-8", newline="") as f:
                f.write(table)
        else:
            require((path/filename).read_text(encoding="utf-8") == table, "changed "+filename)
    if figure:
        plot(path, "external" if manifest["external"] else "constant", obs, values)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--figure", action="store_true")
    opts = cli.parse_args()
    run(opts.run, opts.check, opts.figure)
