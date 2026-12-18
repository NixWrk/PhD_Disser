"""VIII, КО3.8. Проверка условных циклов и подготовка ρ(t) без решения поля."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
import tempfile

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PINS = {
    "dynamics8/checks.json": "19bae65d15cd47698d9da6ec422eeb441bf3d0844cd5dd5329945a6ea9ee7caf",
    "observe8/observe.py": "28104390226c21b84e961a862d374c8670405db05ccc008f45625596f841466d",
    "flow/demo.csv": "16a67936096b2753396ee6818119c3b0a9a28c579de8386bfd61d5240ef93c11",
    "link8.py": "fee07f4373b63a442bc80275fde4ae9285d7ca4feeedee51a2e0201017967071",
    "link.csv": "7d692bc92a26252a4acf1d13dba6b032becd450a2e0c23a7f12183dabe7ed22f",
    "coupling.py": "bb10a84f1c94a927d0aad392828a826cd90c274a50429b66ef084835e678af45",
    "../../physiology_20261216/mixing.py": "310da90f5705864005d562031373001039cb7858fb22807acba02364b256a567",
    "../../scorpion_20261214/limits.py": "1936682387a72b9076224ea3257a8164b8919be5e092fe57adf0fb573e953e84",
    "tissue/README.md": "f2fe46242c96d698c971dd62581156713a438bd1a96376e2f02b52be266a8d74",
    "../records.csv": "4708a5bb73955bb07abf81b6ab8c5f6b145d0b749abaf1f4435dbd5cde957e6e",
    "waves/experiment.py": "3d90f4b561abb355da687da0d58b7e7c076956f428b1998919f49c8f778cb535",
    "waves/pulse_inverse.py": "8f17467c39dce0fa8b10c0a1585c958b4df03ead1157acc06f7f67bd1186bae6",
    "../../scorpion_20261214/RHO.md": "d12e2dbdc889ed6d8dd983f207a779160aa7af98bf80acbad51cc9d02dbf61ed",
    "materials6.py": "da003df5884fa12294c304da356a837b2ae1e46646f7c0f62e1c67b6d8ad715b",
    "size/kernel.py": "7c9a589ffa7987c2224ae77e2086a584f0740854a8f5daa1a8b30a3da7cdad56",
}

# Старые модули используют абсолютный импорт. Не оставляем их каталоги в sys.path.
_previous = sys.path[:]
try:
    sys.path.insert(0, str(BASE))
    import coupling
    from flow import flow
    from observe8 import observe
    import link8
finally:
    sys.path[:] = _previous

limits = coupling.limits
TISSUES = ("lung", "soft", "fat", "arm")
LAWS = coupling.laws.LAWS
W = np.array([coupling.PARTS[k][1] for k in TISSUES])
N, DT_MS = 1600, 0.5
SHIFTS = tuple(int(i * DT_MS) for i in observe.OFF)
CASES = tuple(f"{p}_{e}_{v}" for p, (e, v) in product(("main", "altered"), observe.PARAMS))
SCENARIOS = (*LAWS, "mixed", *("edge_" + law for law in LAWS))
DEVICE, HZ = "Scorpion", 100000
STATUS = "exploratory_hypothesis_not_validated"
# Это варианты отклика материала. Они не меняют расходы и запасы исходного цикла.
HYPOTHESES = {
    "native": (0, 0, 0, 0),
    "fat_10ms": (0, 0, 10, 0),
    "soft_then_fat": (0, 10, 20, 0),
    "fat_then_soft": (0, 20, 10, 0),
    "common": (0, 0, 0, 0),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path, *, lf=False):
    h = hashlib.sha256()
    with path.open("rb") as f:
        if lf:
            for line in f:
                h.update(line.replace(b"\r\n", b"\n"))
        else:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)
    return h.hexdigest()


def sources():
    """Опись версий. Хеши таблиц связаны с проверками dynamics8 и observe8."""
    for mod, name in ((coupling, "coupling.py"), (flow, "flow/flow.py"),
                      (link8, "link8.py"), (observe, "observe8/observe.py"),
                      (limits, "../../scorpion_20261214/limits.py"),
                      (coupling.laws, "../../physiology_20261216/mixing.py")):
        require(Path(mod.__file__).resolve() == (BASE/name).resolve(), "Подмена модуля " + name)
    meta = json.loads((BASE/"dynamics8/checks.json").read_text(encoding="utf-8"))
    require(meta["status"] == STATUS and set(meta["trials"]) == set(CASES), "Неверная серия")
    files = dict(PINS)
    files.update({"dynamics8/"+k: v for k, v in meta["sha256_lf"].items()})
    files.update({"flow/"+k: v for k, v in meta["source_sha256_lf"].items()})
    for key, value in observe.DIGESTS.items():
        require(files["dynamics8/"+key+".csv"] == value, "Иная версия observe8")
    for key, value in files.items():
        require(digest(BASE/key, lf=True) == value, "Изменился источник " + key)
    require(limits.digest(limits.REGISTRY) == limits.SHA, "Версия реестра")
    return dict(files, registry=limits.SHA, program=digest(Path(__file__), lf=True))


def peak(x):
    return float(np.max(np.abs(x)))


def audit_cycle(t, b, q):
    """Проверка всех 1 601 моментов, включая конец периода. Q в мл/с."""
    require(t.shape == (N+1,) and peak(t - np.arange(N+1)*0.0005) <= 1e-12,
            "Неверная шкала времени в секундах")
    require(b.shape == (N+1, 12) and q.shape == (N+1, 16)
            and np.isfinite(b).all() and np.isfinite(q).all()
            and b.min() > 0 and q[:, :4].min() >= 0, "Состав, единицы или знак B, Q")
    total = peak(b.sum(axis=1)-4835.)
    end_b, end_q = peak(b[-1]-b[0]), peak(q[-1]-q[0])
    require(max(total, end_b) <= 1e-7 and end_q <= 1e-5, "Нарушены сумма крови или периодичность")
    # Для объединённых лёгких внутренний расход pulmonary взаимно уничтожается.
    cumulative = np.cumsum((q[1:]+q[:-1]) * np.diff(t)[:, None]/2, axis=0)
    expected = np.zeros_like(b[1:])
    for j, (_, src, dst) in enumerate(flow.EDGES):
        for name, sign in ((src, -1), (dst, 1)):
            key = "lung" if name in ("pul_art", "pul_vein") else name
            expected[:, flow.EXPORT.index(key)] += sign*cumulative[:, j]
    change = b[1:]-b[0]
    trap = peak(change-expected)
    chest = [flow.EXPORT.index(k) for k in ("LV", "RV", "LA", "RA", "aorta", "lung", "soft", "fat")]
    v = dict(zip(flow.FLOWS, cumulative.T, strict=True))
    net = v["venous"]-v["systemic"]+v["soft_in"]+v["fat_in"]-v["soft_out"]-v["fat_out"]
    chest_trap = peak(change[:, chest].sum(axis=1)-net)
    require(max(trap, chest_trap) <= .01, "Невязка интеграла Q в мл")
    return dict(total_error_ml=total, end_B_ml=end_b, end_Q_ml_s=end_q,
                trap_ml=trap, chest_trap_ml=chest_trap)


def cycles():
    """По одному циклу в памяти. Отдельно проверяем единицы и заголовки."""
    pd = coupling.pd
    data = BASE/"dynamics8"
    states = pd.read_csv(data/"states.csv").set_index("case")
    require(set(states.index) == set(CASES) and states.index.is_unique, "Состав опытов")
    stocks = [f"B_{k}_ml" for k in flow.EXPORT]
    flows = [f"Q_{k}_ml_s" for k in flow.FLOWS]
    fields = ["case", "time_s", *stocks, *flows, "AV_integral_ml", "AV_fraction", "q_LV"]
    seen = set()
    with pd.read_csv(data/"curves.csv", chunksize=N+1) as reader:
        for x in reader:
            require(list(x) == fields and x.case.nunique() == 1 and not x.case.isna().any(),
                    "Смешение циклов или неверные единицы")
            case = x.case.iloc[0]
            require(case in CASES and case not in seen, "Чужой или повторный цикл")
            seen.add(case)
            r = states.loc[case]
            require(case == f"{r.profile}_{r.target_EDV_ml}_{r.target_SV_ml}"
                    and r.rr_s == .8 and r.steps == N and r.total_ml == 4835
                    and max(abs(r.EDV_ml-r.target_EDV_ml), abs(r.SV_ml-r.target_SV_ml)) <= .001,
                    "Несовпадение паспорта цикла")
            b = x[stocks].to_numpy()
            audit = audit_cycle(x.time_s.to_numpy(), b, x[flows].to_numpy())
            # Независимая сверка знака сдвига, единиц и удаления среднего observe8.
            raw = x[observe.FIELDS].to_numpy()[:-1].T
            for i in observe.OFF:
                a = np.roll(raw, i, axis=1)[:, ::20]
                require(peak(a-a.mean(axis=1, keepdims=True)-observe.view(raw, i)) < 1e-10,
                        "Расхождение с observe8")
            yield case, b[:-1].copy(), audit
    require(seen == set(CASES), "Неполный набор циклов")


def bounds(k):
    i = coupling.PARTS[k][0]
    lo, hi = limits.bounds("primary")[i]
    return (limits.anchor[i] if k == "lung" else lo), hi


def amplitude_interval(b, w, host, law, lo, hi):
    """Допустимый размах B при фиксированных матрице, среднем и форме."""
    mean = float(b.mean())
    span = float(np.ptp(b))
    require(span > 0 and 0 < mean < w, "Не определена нормированная форма")
    g = (b-mean)/span
    capacity = min(mean/-g.min(), (w-mean)/g.max())
    # В этих опытах проводимость крови выше проводимости матрицы.
    blood = coupling.BLOOD
    require(host > blood and lo > blood and host >= lo, "Не выполнены условия монотонности")
    def fraction_at(rho):
        if host <= rho:
            return 0.
        return brentq(lambda f: coupling.effective(host, blood, f, law)-rho,
                      0., 1., xtol=1e-15)
    f_lo, f_hi = fraction_at(hi), fraction_at(lo)
    cap = min((mean-w*f_lo)/-g.min(), (w*f_hi-mean)/g.max())
    # Если средний запас недопустим, допустимых размахов при этом среднем нет.
    return dict(mean_B_ml=mean, span_B_ml=span, capacity_sup_ml=float(capacity),
                f_interval=[f_lo, f_hi], max_span_ml=float(cap) if cap >= 0 else None)


def mixture(b, k, law, *, lung_reference="interior"):
    """От исходной доли к ρ. Нулевая точка разности и опора смеси различаются."""
    require(k in TISSUES and law in LAWS and b.shape == (N,), "Неизвестная область, закон или форма")
    require(lung_reference in ("interior", "low_min", "low_max"), "Неизвестная опора")
    idx, w = coupling.PARTS[k]
    r = int(b.argmax() if k == "lung" and lung_reference == "low_max" else b.argmin())
    base = 11. if k == "lung" and lung_reference == "interior" else limits.anchor[idx]
    res = coupling.region(b, w, base, law, index=idx, reference=r, deep=k == "lung")
    f, rho, h = res["f"], res["rho"], res["host"]
    require(peak(w*f-b) < 1e-10 and abs(rho[r]-base) < 1e-12, "Ошибка доли или опоры")
    # В точке калибровки ρ известно по определению. Иные отсчёты не корректируем.
    rho[r] = base
    sm, sb = 1/h, 1/coupling.BLOOD
    if law == "fricke":
        beta = (sb-sm)/(sb+2*sm)
        sigma = sm*(1+2*beta*f)/(1-beta*f)
    elif law == "parallel":
        sigma = sm*(1-f)+sb*f
    else:
        sigma = 1/((1-f)/sm+f/sb)
    err = peak(1/sigma-rho)
    require(err < 1e-10 and np.isfinite(rho).all(), "Ошибка перехода от См/м к Ом·м")
    lo, hi = bounds(k)
    outside = int(np.count_nonzero((rho < lo) | (rho > hi)))
    interval = amplitude_interval(b, w, h, law, lo, hi)
    cap = interval["max_span_ml"]
    if not outside:
        require(cap is not None and interval["span_B_ml"] <= cap+1e-8, "Превышен допустимый размах")
    summary = dict(tissue=k, law=law, W_ml=w, ref_ms=r*DT_MS, ref_rho=base, host_rho=h,
                   f_min=float(f.min()), f_max=float(f.max()), peak_B_ms=int(b.argmax())*DT_MS,
                   rho_min=float(rho.min()), rho_max=float(rho.max()), rho_R=float(rho[0]),
                   span_rho=float(np.ptp(rho)), error_rho=err, outside=outside, **interval)
    return rho, summary


def validate_rho(rho, *, device=DEVICE, frequency_hz=HZ):
    """Проверка всего ряда по основной области, с отдельным пределом вдоха."""
    require(rho.ndim == 2 and rho.shape[1] == 4 and len(rho) and np.isfinite(rho).all(),
            "Требуются четыре конечных ряда")
    edges = set()
    for vals in (rho.min(axis=0), rho.max(axis=0)):
        lung, soft, fat, arm = vals
        for muscle in (soft, arm):
            limits.classify([muscle, lung, *limits.anchor[2:4], fat],
                            mode="primary", device=device, frequency_hz=frequency_hz)
        for k, x in zip(TISSUES, vals, strict=True):
            lo, hi = bounds(k)
            require(lo <= x <= hi, "Нарушена граница ρ для " + k)
            if math.isclose(x, lo, rel_tol=1e-7) or math.isclose(x, hi, rel_tol=1e-7):
                edges.add(k)
    return sorted(edges)


def reference_check():
    """link8 — другой цикл. Сверяем только условные ряды до подбора."""
    demo = coupling.pd.read_csv(BASE/"flow/demo.csv")
    period, waves = link8.signals()
    require(period == .8 and tuple(link8.SOURCES) == TISSUES[:3], "Иная версия link8")
    initial = coupling.pd.read_csv(BASE/"link.csv").set_index("case")
    max_error = 0.
    for law in LAWS:
        rho = np.stack([mixture(demo[f"B_{k}_ml"].to_numpy()[:-1], k, law)[0]
                        for k in link8.SOURCES], axis=1)
        signal = -1000*np.log(rho[::20]/rho[0])
        max_error = max(max_error, peak(signal-signal.mean(axis=0)-waves[law]))
        for k, span in zip(link8.SOURCES, np.ptp(signal, axis=0), strict=True):
            require(abs(span-initial.loc[law, "initial_"+k]) < 1e-9, "Размах link8")
    require(max_error < 1e-9, "Расхождение с link8")
    return max_error


def measurement_inventory():
    """Считаем только строки описи. Метки подключений не означают допуска окна."""
    with (BASE/"../records.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    keys = {(x["person"], x["date"], x["posture"], x["record"]) for x in rows}
    require(len(keys) == len(rows) == 58, "Изменилась опись записей")
    counts = Counter(sum(bool(x[k]) for k in ("BEI1", "BEI2")) for x in rows)
    return dict(metadata_rows=len(rows), single=counts[1], paired_labels=counts[2],
                used_recordings=0, measured_tissue_curves=0, status="metadata_only")


def case_arrays(b):
    """Только прошедшие кривые. Граничные хранятся с отдельным ключом."""
    tissue_b = b[:, [flow.EXPORT.index(k) for k in TISSUES]]
    arrays = dict(time_s=np.arange(N)*.0005, B_ml=b, f=tissue_b/W)
    inventory = {}
    for law in LAWS:
        columns = []
        for j, k in enumerate(TISSUES):
            rho, info = mixture(tissue_b[:, j], k, law)
            require(not info["outside"], "Непригодная основная проба")
            inventory[law+"_"+k] = info
            columns.append(rho)
        arrays[law] = np.stack(columns, axis=1)
        for ref in ("low_min", "low_max"):
            rho, info = mixture(tissue_b[:, 0], "lung", law, lung_reference=ref)
            inventory[law+"_"+ref] = info
            if ref == "low_min":
                require(info["outside"] > 0, "Изменился отрицательный контроль")
            else:
                require(info["outside"] == 0, "Отказ граничной пробы")
                edge = arrays[law].copy()
                edge[:, 0] = rho
                arrays["edge_"+law] = edge
    arrays["mixed"] = arrays["fricke"].copy()
    arrays["mixed"][:, 2] = arrays["parallel"][:, 2]
    for name in SCENARIOS:
        rho = arrays[name]
        expected = ["lung"] if name.startswith("edge_") else []
        require(validate_rho(rho) == expected, "Иной статус границ")
        arrays[name+"_delta"] = rho-rho[0]
    return arrays, inventory


@dataclass(frozen=True)
class Pulse:
    """Ряды для прямой пробы. Столбцы в порядке TISSUES, B и f относятся к исходному балансу."""
    time_s: np.ndarray
    B_ml: np.ndarray
    f: np.ndarray
    rho_ohm_m: np.ndarray
    delta_rho_ohm_m: np.ndarray
    delta_ln_rho: np.ndarray
    info: dict

    @property
    def delta_f(self):
        return self.f-self.f[0]

    @property
    def sigma_s_m(self):
        return 1/self.rho_ohm_m


def _frame(arrays, case, scenario, active, shift_ms, hypothesis, step_ms, allow_boundary,
           device, frequency_hz):
    require(case in CASES and scenario in SCENARIOS and hypothesis in HYPOTHESES,
            "Неизвестный цикл, сценарий или временная гипотеза")
    require(shift_ms in SHIFTS and step_ms in (.5, 10), "Сдвиг или шаг вне протокола")
    require(isinstance(active, (tuple, list)) and len(set(active)) == len(active)
            and set(active) <= set(TISSUES), "Неверный набор областей")
    require(not scenario.startswith("edge_") or allow_boundary is True,
            "Граничная проба требует явного выбора")
    offset = int(shift_ms/DT_MS)
    ii = (np.arange(N)-offset) % N
    rho = arrays[scenario][ii].copy()
    # Запасы не сдвигаем по отдельности. Здесь варьируется лишь форма отклика ρ.
    for j, lag in enumerate(HYPOTHESES[hypothesis]):
        if lag:
            rho[:, j] = np.roll(rho[:, j], int(lag/DT_MS))
    if hypothesis == "common":
        # Профиль мягких тканей при собственном размахе ln ρ жировой ткани.
        g = np.log(rho[:, 1]/rho[:, 1].min())
        rho[:, 2] = rho[:, 2].min()*np.exp(g*np.ptp(np.log(rho[:, 2]))/np.ptp(g))
    for j, name in enumerate(TISSUES):
        if name not in active:
            rho[:, j] = rho[0, j]
    edges = validate_rho(rho, device=device, frequency_hz=frequency_hz)
    take = slice(None, None, int(step_ms/DT_MS))
    x = rho[take]
    info = dict(case=case, scenario=scenario, active=list(active), tissues=TISSUES,
                stocks=flow.EXPORT, step_ms=step_ms, shift_ms=shift_ms, hypothesis=hypothesis,
                device=device, frequency_hz=frequency_hz, edges=edges, status=STATUS,
                source="synthetic_only", measured=False, static_mapping=False,
                isolated_or_modified=len(active) != 4 or hypothesis != "native")
    return Pulse(arrays["time_s"][take], arrays["B_ml"][ii[take]], arrays["f"][ii[take]],
                 x, x-x[0], np.log(x/x[0]), info)


def static_probe(pulse, volume_ml, *, assume_uniform_arm=False):
    """Условный перенос долей в девять статических областей VI. Не перенос запасов."""
    require(pulse.info["source"] == "synthetic_only" and not pulse.info["measured"],
            "Только условные пробы")
    validate_rho(pulse.rho_ohm_m, device=pulse.info["device"], frequency_hz=pulse.info["frequency_hz"])
    v = np.asarray(volume_ml, dtype=float)
    require(v.shape == (9,) and np.isfinite(v).all() and (v >= 0).all() and (v[4:] > 0).all(),
            "Для k1…k9 нужны постоянные объёмы в мл")
    arm_present = bool((v[:4] > 0).all())
    require(arm_present or not v[:4].any(), "Неоднозначное выделение рук")
    require((arm_present and assume_uniform_arm is True)
            or (not arm_present and "arm" not in pulse.info["active"]),
            "Нет выделенных рук или не задано допущение о едином ρ рук")
    lung, soft, fat, arm = pulse.rho_ohm_m.T
    result = np.empty((len(lung), 9))
    result[:, :4] = arm[:, None] if arm_present else limits.anchor[0]
    result[:, 4], result[:, 5] = soft, lung
    result[:, 6:8] = limits.anchor[2:4]
    result[:, 8] = fat
    # Какой запас подразумевала бы та же доля при подстановке других объёмов?
    projected = np.array([v[5], v[4], v[8], v[:4].sum()])
    gap = {k: pulse.f[:, j]*(projected[j]-W[j]) for j, k in enumerate(TISSUES)
           if projected[j] > 0}
    return dict(rho9_ohm_m=result, implied_gap_ml=gap,
                status="synthetic_static_probe_only", transfer_approved=False,
                stock_preserved=arm_present and all(peak(x) <= 1e-7 for x in gap.values()),
                uniform_arm=arm_present)


def controls(arrays, case):
    """Контроль раздельных воздействий, взаимодействий на входе и нарушения баланса."""
    def sample(active=TISSUES, hypothesis="native", shift=0):
        return _frame(arrays, case, "fricke", active, shift, hypothesis, .5, False, DEVICE, HZ)
    full = sample()
    for mask in product((False, True), repeat=4):
        active = tuple(k for k, on in zip(TISSUES, mask) if on)
        require(peak(sample(active).delta_rho_ohm_m-full.delta_rho_ohm_m*mask) == 0.,
                "Изменился невыбранный материал")
    for shift in SHIFTS:
        s = sample(shift=shift)
        require(peak(s.B_ml.sum(axis=1)-4835.) <= 1e-7 and
                peak(s.rho_ohm_m-np.roll(full.rho_ohm_m, int(shift/DT_MS), axis=0)) == 0.,
                "Ошибка общего сдвига")
    contrast = {}
    for kind in HYPOTHESES:
        test = sample(hypothesis=kind)
        require(peak(test.f-full.f) == 0., "Подмена запаса при смене отклика")
        contrast[kind] = peak(test.delta_ln_rho-full.delta_ln_rho)*1000
    fat = full.B_ml[:, flow.EXPORT.index("fat")]
    defect = peak(np.roll(fat, 20)-fat)
    require(defect > 1e-7, "Неразличимый отрицательный контроль сдвига")
    # Условное уменьшение W лёгких на 10 % при переносе той же доли.
    probe = static_probe(full, [1000]*4+[3000, 4500, 1, 1, 2000], assume_uniform_arm=True)
    gap = probe["implied_gap_ml"]["lung"]
    require(not probe["stock_preserved"] and peak(gap+.1*full.B_ml[:, flow.EXPORT.index("lung")])
            < 1e-10, "Неверная интерпретация объёма статической области")
    return dict(shift_only_fat_B_error_ml=defect, max_change_1000_dln=contrast,
                static_lung_span_loss_ml=float(np.ptp(gap)))


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")


def folder(versions):
    directory = HERE/"private"/hashlib.sha256(encode(versions)).hexdigest()[:16]
    require(directory.resolve() == directory, "Каталог результата не должен быть ссылкой")
    return directory


def _read(path, sha):
    require(path.is_file() and not path.is_symlink() and digest(path) == sha, "Неверная SHA-256 пакета")
    with np.load(path, allow_pickle=False) as pack:
        return {k: pack[k] for k in pack.files}


def prepare(*, verify=False):
    """Создать опись и архивы либо повторить расчёт с проверкой каждого поля."""
    versions = sources()
    out = folder(versions)
    verify = verify or out.exists()
    if not verify:
        out.parent.mkdir(exist_ok=True)
    # Не оставляем частичную опись, если отказал хотя бы один цикл.
    with nullcontext(out) if verify else tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        report = _build(Path(tmp), versions, verify)
        if not verify:
            Path(tmp).rename(out)
    return report


def _build(out, versions, verify):
    target = out/"inventory.json"
    if verify:
        require(target.is_file() and not target.is_symlink(), "Нет завершённой описи")
        old = json.loads(target.read_bytes())
    report = dict(sha256_lf=versions, status=STATUS, device=DEVICE, frequency_hz=HZ,
                  profile=limits.PROFILE, blood_rho=coupling.BLOOD, series="synthetic_only",
                  stocks=flow.EXPORT, tissues=TISSUES, volumes_ml=W.tolist(),
                  limits_ohm_m={k: bounds(k) for k in TISSUES}, scenarios=SCENARIOS,
                  primary=[s for s in SCENARIOS if not s.startswith("edge_")],
                  boundary=[s for s in SCENARIOS if s.startswith("edge_")],
                  rejected=[s+"_low_min" for s in LAWS], transfer_approved=False,
                  active_sets=[[k for k, yes in zip(TISSUES, mask) if yes]
                               for mask in product((False, True), repeat=4)],
                  rr_ms=800, step_ms=DT_MS, samples=N, delta_reference="t=0",
                  hypotheses_ms=HYPOTHESES, shifts_ms=SHIFTS, measured=measurement_inventory(),
                  link_error_1000_dln=reference_check(), cases={})
    for case, b, audit in cycles():
        arrays, inventory = case_arrays(b)
        path = out/(case+".npz")
        if verify:
            sha = old["cases"][case]["sha256"]
        else:
            with path.open("xb") as f:
                np.savez_compressed(f, **arrays)
            sha = digest(path)
        back = _read(path, sha)
        require(back.keys() == arrays.keys() and all(np.array_equal(back[k], v)
                for k, v in arrays.items()), "Ошибка повторного чтения")
        report["cases"][case] = dict(sha256=sha, audit=audit, regions=inventory,
                                     controls=controls(back, case))
    require(sources() == versions, "Источники изменились во время проверки")
    if verify:
        require(target.read_bytes() == encode(report), "Расхождение при повторном расчёте")
    else:
        with target.open("xb") as f:
            f.write(encode(report))
        require(target.read_bytes() == encode(report), "Ошибка чтения описи")
    return report


def forward(case, scenario="fricke", *, active=TISSUES, shift_ms=0, hypothesis="native",
            step_ms=.5, allow_boundary=False, device=DEVICE, frequency_hz=HZ):
    """Проверить и прочитать один условный цикл. Никаких записей, геометрии и полей."""
    require(case in CASES, "Нет такого расчётного цикла")
    versions = sources()
    out = folder(versions)
    path = out/"inventory.json"
    require(path.is_file() and not path.is_symlink(), "Сначала выполните prepare()")
    report = json.loads(path.read_bytes())
    require(report["sha256_lf"] == versions and report["series"] == "synthetic_only"
            and report["status"] == STATUS and set(report["cases"]) == set(CASES), "Иная опись")
    sha = report["cases"][case]["sha256"]
    arrays = _read(out/(case+".npz"), sha)
    pulse = _frame(arrays, case, scenario, active, shift_ms, hypothesis, step_ms,
                   allow_boundary, device, frequency_hz)
    pulse.info.update(sha256=sha, inventory_sha256=digest(path))
    return pulse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="только сверка, без записи")
    result = prepare(verify=parser.parse_args().verify)
    print("Проверено циклов", len(result["cases"]), "· измерений использовано", result["measured"]["used_recordings"])
    print("SHA-256 описи", hashlib.sha256(encode(result)).hexdigest())
