"""Проверка восьми условных циклов VIII и передача таблиц."""
import csv
import json
import platform

from dynamics import (HERE, STEPS, TOTAL, TOL, BASE, PROFILES, TARGETS, VEIN,
                      HASHES, checks, digest, flow, np, solve, ventricle)
import scipy


def label(profile, target):
    return f"{profile}_{target[0]}_{target[1]}"


def describe(profile, target, cycle, history):
    c = cycle
    p = c.params
    audit = checks.audit(c)
    if abs(audit["total_ml"]-TOTAL) > 1e-7 or len(c.time_s) != STEPS+1:
        raise ArithmeticError("Изменились полный объём крови или число отсчётов")
    if p.rr_s != BASE.rr_s or (p.rise_s[0], p.fall_s[0]) != PROFILES[profile]:
        raise ArithmeticError("Нарушена длительность цикла или активации")
    edv, esv, sv, i, j = ventricle(c, "LV")
    rv_edv, rv_esv, rv_sv, i_rv, j_rv = ventricle(c, "RV")
    if max(abs(edv-target[0]), abs(sv-target[1])) > TOL or abs(rv_sv-sv) > 1e-6:
        raise ArithmeticError("Нарушено условие опыта для объёмов")
    reference = checks.independent(c)
    if (not np.isfinite(list(reference.values())).all()
            or reference["max_B_ml"] > 0.01 or reference["max_Q_ml_s"] > 1.
            or reference["max_integral_ml"] > 0.01):
        raise ArithmeticError("Расхождение с независимым интегрированием")
    t, q = c.time_s, c.flow("AV")
    peak = int(q.argmax())
    if not i <= peak < j or (q == q[peak]).sum() != 1:
        raise ValueError("Неоднозначный максимум расхода")
    av = np.r_[0., np.cumsum(c.transfer_ml[:, flow.FLOWS.index("AV")])]
    frac = av / av[-1]
    # Обе границы берём на сетке от R. В начале изгнания учитываем и неполный шаг.
    start, stop = t[i-1], t[j]
    shape = np.interp(np.linspace(start, stop, 101), t, frac)
    qlv = (edv - c.stock("LV")) / sv
    cols = {**c.columns(), **{f"Q_{k}_ml_s": c.flow(k) for k in flow.FLOWS},
            "AV_integral_ml": av, "AV_fraction": frac, "q_LV": qlv}
    L = label(profile, target)
    row = dict(case=L, profile=profile, EDV_ml=edv, ESV_ml=esv, SV_ml=sv,
               EF_percent=100*sv/edv, target_EDV_ml=target[0], target_SV_ml=target[1],
               rr_s=p.rr_s, AV_open_s=t[i], AV_closed_s=t[j], duration_s=t[j]-t[i],
               AV_peak_s=t[peak], AV_peak_ml_s=q[peak], AV_integral_ml=av[-1],
               AV_trap_ml=np.trapezoid(q, t), AV_fraction_half=shape[50],
               RV_EDV_ml=rv_edv, RV_ESV_ml=rv_esv, RV_SV_ml=rv_sv,
               PV_open_s=t[i_rv], PV_closed_s=t[j_rv],
               LV_active_mmhg_ml=p.active[0], sys_vein_unstressed_ml=p.unstressed_ml[VEIN],
               excess_scale=history[-1]["scale"], rise_s=p.rise_s[0], fall_s=p.fall_s[0],
               steps=STEPS, iterations=len(history), **audit, **reference)
    if not np.isfinite(list(row.values())[2:]).all():
        raise ValueError("Неконечный результат")
    return row, cols, shape


def comparisons(cases):
    def compare(kind, key_a, key_b):
        a, ca, sa = cases[key_a]
        b, cb, sb = cases[key_b]
        d_edv, d_sv, d_ef = (b[k]-a[k] for k in ("EDV_ml", "SV_ml", "EF_percent"))
        delta_t = b["duration_s"]-a["duration_s"]
        shape_gap = checks.magnitude(sb-sa)
        if not {
            "same_SV": abs(d_sv) <= 0.01 and abs(d_edv-35) <= 0.01,
            "same_EDV": abs(d_edv) <= 0.01 and abs(d_sv-14) <= 0.01,
            "same_EF": abs(d_ef) <= 0.01 and abs(d_edv-35) <= 0.01 and abs(d_sv-14) <= 0.01,
            "shape": max(abs(d_sv), abs(d_edv)) <= 0.01
                     and abs(delta_t) > 0.001 and shape_gap > 0.01,
        }[kind]:
            raise ArithmeticError(f"Не выполнено условие {kind} для {key_a} и {key_b}")
        lv_a, lv_b = ca["B_LV_ml"], cb["B_LV_ml"]
        return dict(pair=kind, first=key_a, second=key_b, dEDV_ml=d_edv, dSV_ml=d_sv,
                    dEF_pp=d_ef, dDuration_s=delta_t, dPeak_ml_s=b["AV_peak_ml_s"]-a["AV_peak_ml_s"],
                    max_diff_AV_fraction=shape_gap,
                    max_diff_q_LV=checks.magnitude(cb["q_LV"]-ca["q_LV"]),
                    max_diff_delta_LV_ml=checks.magnitude((lv_b-lv_b[0])-(lv_a-lv_a[0])))

    for profile in PROFILES:
        a, b, c, d = (label(profile, t) for t in TARGETS)
        yield compare("same_SV", a, b)
        yield compare("same_SV", c, d)
        yield compare("same_EDV", c, a)
        yield compare("same_EDV", d, b)
        yield compare("same_EF", c, b)
    for t in TARGETS:
        yield compare("shape", label("main", t), label("altered", t))


def write_results(cases, traces):
    pairs = list(comparisons(cases))
    tables = {"states.csv": [row for row, _, _ in cases.values()], "pairs.csv": pairs}
    for path, rows in tables.items():
        with (HERE/path).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (HERE/"curves.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["case", *next(iter(cases.values()))[1]])
        for key, (_, cols, _) in cases.items():
            for values in zip(*cols.values(), strict=True):
                writer.writerow([key, *(format(x, ".14g") for x in values)])
    files = ("dynamics.py", "build.py", *tables, "curves.csv")
    metadata = dict(status=flow.STATUS, source_sha256_lf=HASHES,
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    sha256_lf={name: digest(HERE/name) for name in files}, trials=traces)
    (HERE/"checks.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n",
                                    encoding="utf-8", newline="")


def build():
    cases, traces = {}, {}
    for profile in PROFILES:
        for target in TARGETS:
            key = label(profile, target)
            c, hist = solve(profile, *target)
            cases[key] = describe(profile, target, c, hist)
            traces[key] = hist
            print(key, hist[-1], flush=True)
    write_results(cases, traces)


if __name__ == "__main__":
    build()
