"""VIII–IX. Условные циклы, два открытых ряда и проверка на скрытом ряду."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
try:
    from pulse8 import prepare as p
finally:
    sys.path.pop(0)
import numpy as np

o = p.observe
PULSE_SHA = "05cd8f083869f8bc7fb489e654540d1ec7d4c9207fc71fb6144b987b7c3e2ca9"
DELAYS = ("native", "fat_10ms", "soft_then_fat", "fat_then_soft")
UNIT = -1e6  # Положительное направление при снижении ρ.
HIDDEN_TOL = 200.0


def cycles():
    """Проверяем только зависимости синтетического опыта, без описи записей."""
    p.require(Path(p.__file__).resolve() == BASE/"pulse8/prepare.py" and
              p.digest(Path(p.__file__), lf=True) == PULSE_SHA, "Версия pulse8")
    for mod, name in ((o, "observe8/observe.py"), (p.coupling, "coupling.py"),
                      (p.coupling.laws, "../../physiology_20261216/mixing.py"),
                      (p.limits, "../../scorpion_20261214/limits.py")):
        p.require(Path(mod.__file__).resolve() == (BASE/name).resolve() and
                  p.digest(BASE/name, lf=True) == p.PINS[name], name)
    p.require(p.digest(BASE/"dynamics8/checks.json", lf=True) == p.PINS["dynamics8/checks.json"],
              "Контрольные суммы dynamics8")
    meta = json.loads((BASE/"dynamics8/checks.json").read_text(encoding="utf-8"))
    p.require(meta["status"] == p.STATUS and (p.DEVICE, p.HZ) == ("Scorpion", 100000)
              and p.TISSUES == ("lung", "soft", "fat", "arm"), "Протокол")
    for key, sha in o.DIGESTS.items():
        name = key+".csv"
        p.require(p.digest(BASE/"dynamics8"/name, lf=True) == meta["sha256_lf"][name] == sha, name)
    p.require(Path(p.flow.__file__).resolve() == BASE/"flow/flow.py" and
              p.digest(BASE/"flow/flow.py", lf=True) == meta["source_sha256_lf"]["flow.py"], "flow")
    return {case: p.case_arrays(b)[0] for case, b, _ in p.cycles()}


@dataclass(frozen=True)
class Model:
    case: str
    shift: int
    delay: str


def dictionary(data):
    """Формы из 1600 точек. В подбор попадают только мягкие ткани и жир."""
    keys, x, lung = [], [], {}
    for case, arrays in data.items():
        rho = arrays["fricke"]
        signal = UNIT*np.log(rho/rho[0]).T
        for shift in p.SHIFTS:
            offset = int(shift/p.DT_MS)
            lung[case, shift] = o.view(signal[:1], offset)[0]
            for delay in DELAYS:
                lags = p.HYPOTHESES[delay][1:3]
                shifted = [np.roll(row, int(dt/p.DT_MS))
                           for row, dt in zip(signal[1:3], lags, strict=True)]
                keys.append(Model(case, shift, delay))
                x.append(o.view(np.array(shifted), offset))
    return keys, np.array(x), lung


def sample(arrays, key, gains=(1., 1.), noise=0.):
    """Наблюдения формирует pulse8 независимо от индексации словаря."""
    frame = p._frame(arrays, key.case, "fricke", p.TISSUES, key.shift, key.delay,
                     10, False, "Scorpion", 100000)
    signal = UNIT*frame.delta_ln_rho.T
    signal -= signal.mean(axis=1, keepdims=True)
    y = signal[1:3]*np.asarray(gains)[:, None]
    y += noise*np.array([1., -1.])[:, None]*(-1.)**np.arange(y.shape[1])
    return y, signal[0]


def fit(y, x, eps, *, free=False):
    """Все допустимые индексы и отрезки усиления. Нет меток и проверочного ряда."""
    if (y.ndim != 2 or y.shape[0] not in (1, 2) or y.shape[1] != len(o.CLOCK)
            or x.ndim != 3 or x.shape[1:] != y.shape or not len(x)
            or not np.isfinite(eps) or eps <= 0
            or not np.isfinite(y).all() or not np.isfinite(x).all()):
        raise ValueError("Нужны конечные ряды на общей сетке и положительный допуск")
    if not free:
        ix = np.flatnonzero(o.compatible(y, x, eps, False))
        ones = np.ones((len(ix), len(y)))
        return ix, ones, ones.copy()

    # Отдельное постоянное усиление каждого открытого ряда на всём периоде.
    zero = x == 0
    safe = np.where(zero, 1., x)
    tol = eps + 1e-10  # Та же поправка на округление, что в observe8 для a=1.
    a, b = (y-tol)/safe, (y+tol)/safe
    low = np.maximum(.5, np.where(zero, -np.inf, np.minimum(a, b)).max(axis=2))
    high = np.minimum(1.5, np.where(zero, np.inf, np.maximum(a, b)).min(axis=2))
    ok = np.all(~zero | (np.abs(y) <= tol), axis=2)
    ix = np.flatnonzero(np.all(ok & (low <= high), axis=1))
    return ix, low[ix], high[ix]


def predict(keys, lung):
    """Все допустимые прогнозы, без выбора по скрытым отсчётам."""
    return np.array([lung[k.case, k.shift] for k in keys]).reshape(-1, len(o.CLOCK))


def check_hidden(predictions, target):
    if (predictions.ndim != 2 or predictions.shape[1:] != target.shape
            or target.shape != (len(o.CLOCK),) or not np.isfinite(target).all()
            or not np.isfinite(predictions).all()):
        raise ValueError("Неполный прогноз или проверочный ряд")
    if not len(predictions):
        return dict(hidden="no_fit", best=None, worst=None, width=None)
    errors = np.abs(predictions-target).max(axis=1)
    verdict = "all" if errors.max() <= HIDDEN_TOL else "none" if errors.min() > HIDDEN_TOL else "some"
    return dict(hidden=verdict, best=errors.min(), worst=errors.max(),
                width=np.ptp(predictions, axis=0).max())


@dataclass(frozen=True)
class Trial:
    label: str
    eps: float = 1.
    free: bool = False
    clock: bool = False
    channels: int = 2
    delays: tuple = DELAYS
    profiles: tuple = ("main", "altered")
    gains: tuple = (1., 1.)
    noise: float = 0.


TRIALS = (
    Trial("exact_clock", 1e-6, clock=True),
    Trial("exact", 1e-6),
    Trial("clock", clock=True),
    Trial("clock_gain", free=True, clock=True),
    Trial("shift"),
    Trial("shift_gain", free=True),
    Trial("soft_only", free=True, channels=1),
    Trial("gain_only", free=True, gains=(1.2, .8)),
    Trial("perturbed", free=True, gains=(1.2, .8), noise=.5),
    Trial("uncalibrated", gains=(1.2, .8), noise=.5),
    Trial("wide", 4., free=True),
    Trial("wrong_order", 1e-6, delays=("fat_then_soft",)),
    Trial("wrong_delay", 1e-6, delays=("soft_then_fat",)),
    Trial("main_only", 1., free=True, profiles=("main",)),
)


def unique(items, answer):
    return int(set(items) == {answer})


def evaluate(data):
    keys, x, lung = dictionary(data)
    with (BASE/"dynamics8/states.csv").open(encoding="utf-8-sig", newline="") as src:
        states = {row["case"]: row for row in csv.DictReader(src)}
    for trial in TRIALS:
        # Известная метка времени в контроле задана до генерации наблюдений.
        allowed = [i for i, k in enumerate(keys) if k.delay in trial.delays and
                   k.case.split("_")[0] in trial.profiles and (not trial.clock or k.shift == 15)]
        templates = x[allowed, :trial.channels]
        for case in p.CASES:
            truth = Model(case, 15, "fat_10ms")
            y, target = sample(data[case], truth, trial.gains, trial.noise)
            ix, lo, hi = fit(y[:trial.channels], templates, trial.eps, free=trial.free)
            found = [keys[allowed[i]] for i in ix]
            prediction = predict(found, lung)
            gains = np.array(trial.gains[:trial.channels])
            covered = any(k == truth and np.all(a <= gains) and np.all(gains <= b)
                          for k, a, b in zip(found, lo, hi, strict=True))
            # Параметры известных моделей раскрываем только после прогноза.
            cases = sorted({k.case for k in found})
            values = [name.split("_") for name in cases]
            scale = [float(states[name]["excess_scale"]) for name in cases]
            active = [float(states[name]["LV_active_mmhg_ml"]) for name in cases]
            profile, edv, sv = case.split("_")
            yield dict(trial=trial.label, case=case, count=len(found), covered=int(covered),
                       profile=unique((v[0] for v in values), profile),
                       edv=unique((v[1] for v in values), edv),
                       sv=unique((v[2] for v in values), sv),
                       shift=unique((k.shift for k in found), truth.shift),
                       delay=unique((k.delay for k in found), truth.delay),
                       span_sv_ml=np.ptp([int(v[2]) for v in values]) if found else None,
                       span_ms=np.ptp([k.shift for k in found]) if found else None,
                       scale_min=min(scale, default=None), scale_max=max(scale, default=None),
                       active_min=min(active, default=None), active_max=max(active, default=None),
                       cases="|".join(cases),
                       **check_hidden(prediction, target))


def example(data):
    """Два прогноза при неизвестном сдвиге. Столбец контроля добавляем последним."""
    truth = Model("main_140_70", 15, "fat_10ms")
    y, target = sample(data[truth.case], truth)
    keys, x, lung = dictionary(data)
    indices = fit(y, x, 1e-6)[0]
    found = [keys[i] for i in indices]
    predicted = predict(found, lung)
    columns = {f"{k.case}_{k.shift}ms_{k.delay}": row
               for k, row in zip(found, predicted, strict=True)}
    for j, t in enumerate(o.CLOCK):
        yield dict(time_ms=int(t*p.DT_MS), soft=y[0, j], fat=y[1, j],
                   **{name: row[j] for name, row in columns.items()}, lung_target=target[j])


def write_csv(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="два прогноза по 80 отсчётов")
    run = example if parser.parse_args().example else evaluate
    write_csv(list(run(cycles())), sys.stdout)
