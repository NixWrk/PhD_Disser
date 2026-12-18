"""VIII. Перенос условных запасов pulse8 на меняющееся разбиение VI, без расчёта поля."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from pulse8 import prepare as p
from size.protocol6 import POINTS, POLICIES

BASE = Path(__file__).resolve().parents[1]
EPS_ML = 1e-7  # Контроль суммы в pulse8.audit_cycle
CHAMBERS = ("LV", "RV", "LA", "RA")
UNMAPPED = ("aorta", "sys_art", "sys_vein", "rest")
PINS = {
    "pulse8/prepare.py": "05cd8f083869f8bc7fb489e654540d1ec7d4c9207fc71fb6144b987b7c3e2ca9",
    "size/protocol6.py": "fe74c82c3d2456f53b800179fa0d5c8fcddd5727e291b4ce4123b75cf4dcb1cd",
    "dynamics8/curves.csv": "437c8620aa0febb60c6751aa6bfe9136dfec69a879f11403e36b622aa5b1c6f0",
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


@lru_cache(maxsize=1)
def _source(case):
    """Только синтетические таблицы. Не создаём архивы и не читаем опись записей."""
    check(p.BASE == BASE and case in p.CASES, "источник pulse8")
    files = ("coupling.py", "dynamics8/checks.json", "../../physiology_20261216/mixing.py",
             "../../scorpion_20261214/limits.py", "materials6.py")
    pins = {**PINS, **{key: p.PINS[key] for key in files}}
    meta = json.loads((BASE / "dynamics8/checks.json").read_bytes())
    pins["dynamics8/states.csv"] = meta["sha256_lf"]["states.csv"]
    pins["flow/flow.py"] = meta["source_sha256_lf"]["flow.py"]
    for name, sha in pins.items():
        check(p.digest(BASE / name, lf=True) == sha, "SHA-256 " + name)
    check(tuple(p.flow.EXPORT) == (*p.TISSUES, "aorta", *CHAMBERS, *UNMAPPED[1:]),
          "порядок запасов")
    for key, stocks, _ in p.cycles():
        if key == case:
            return p.case_arrays(stocks)
    raise ValueError("нет цикла")


def cycle(case, scenario="fricke", *, allow_boundary=False, shift_ms=0, step_ms=.5):
    """Воспроизвести pulse8.forward в памяти по исходной таблице без private."""
    arrays, _ = _source(case)
    x = p._frame(arrays, case, scenario, p.TISSUES, shift_ms, "native",
                 step_ms, allow_boundary, p.DEVICE, p.HZ)
    # _frame возвращает представление шкалы времени исходного массива.
    return p.Pulse(x.time_s.copy(), x.B_ml, x.f, x.rho_ohm_m,
                   x.delta_rho_ohm_m, x.delta_ln_rho, x.info)


@dataclass(frozen=True)
class Volumes:
    time_s: np.ndarray
    volume_ml: np.ndarray  # N × 9, полные объёмы с кровью в порядке k1…k9
    points: int | None = None
    policy: str | None = None


def _check_volumes(v):
    check(v.ndim == 2 and v.shape[1] == 9 and len(v) > 0 and
          np.isfinite(v).all() and (v > 0).all(), "нужны девять положительных объёмов")
    check(np.array_equal(v[:, :4], np.broadcast_to(v[0, :4], v[:, :4].shape)),
          "изменились области рук")
    check(p.peak(v[:, 6] - v[0, 6]) <= EPS_ML, "изменился объём кости")
    check(p.peak(v.sum(1) - v[0].sum()) <= EPS_ML, "изменился полный объём")


def from_counts(parts_ml, region, frames, *, points, policy, zones):
    """Пересчитать k5…k9 по одной квадратуре и одному правилу замещения VI."""
    check(points in POINTS and policy in POLICIES, "квадратура или правило замещения")
    col = POLICIES.index(policy)
    parts = np.asarray(parts_ml, dtype=float)
    check(parts.shape == (9,), "порядок k1…k9")
    _check_volumes(parts[None, :])
    v = np.asarray(region["volume"], dtype=float).ravel()
    orig = np.asarray(region["original"], dtype=float)
    elem = np.asarray(region["elem"])
    n = len(v)
    check(n and np.isfinite(v).all() and (v > 0).all(), "объёмы ячеек в мл")
    check(elem.shape == (n, 4) and elem.dtype.kind in "iu" and (elem > 0).all(), "узлы ячеек")
    keys = np.sort(elem, axis=1)
    check((keys[:, 1:] > keys[:, :-1]).all() and len(np.unique(keys, axis=0)) == n,
          "повтор или ошибка ячейки")
    check(np.array_equal(np.asarray(zones).ravel(), np.zeros(n)), "пересечение с руками")
    check(orig.shape == (n, 5) and (orig >= 0).all() and (orig.sum(1) == 1).all()
          and np.array_equal(orig * 4096, np.rint(orig * 4096)), "исходные доли VI")
    fixed = parts[4:] - v @ orig
    check((fixed >= -EPS_ML).all() and abs(fixed[3]) <= EPS_ML,
          "область изменения не согласуется с исходными объёмами")
    # При soft освобождаемая исходная маска целиком переходит в k5 до новой вставки.
    soft_max = orig[:, [0, 1, 4]] * points
    soft_max[:, 0] += orig[:, 3] * points
    rows, times = [], []
    bone = None
    for frame in frames:
        c = np.asarray(frame["counts"])
        check(frame["outside"] == 0 and frame["bone"] == 0, "выход за границу или кость")
        check(c.dtype == np.uint16 and c.shape == (n, 2, 5)
              and (c.sum(2) == points).all(), "разбиение ячеек VI")
        check(np.array_equal(c[:, 0, 2:4], c[:, 1, 2:4]), "разные маски сердца или кости")
        soft, nearest = c[:, 0], c[:, 1]
        check((nearest[:, 0] <= soft[:, 0]).all() and
              (nearest[:, [1, 4]] >= soft[:, [1, 4]]).all(), "правила замещения VI")
        if points == 4096:
            check((soft[:, [0, 1, 4]] <= soft_max).all() and
                  (soft[:, 0] - nearest[:, 0] <= orig[:, 3] * points).all(),
                  "замещение вне исходной маски")
        if bone is None:
            bone = c[:, 0, 2].copy()
            if points == 4096:
                check(np.array_equal(bone, points * orig[:, 2]), "кость VI")
        check(np.array_equal(bone, c[:, 0, 2]), "изменение кости")
        local = v @ (c[:, col, :] / points)
        check(abs(local[3] - frame["ml"]) <= EPS_ML, "контрольный объём сердца")
        rows.append(np.r_[parts[:4], fixed + local])
        times.append(frame["time_s"])
    w = np.asarray(rows)
    _check_volumes(w)
    t = np.asarray(times, dtype=float)
    check(t.shape == (len(w),) and np.isfinite(t).all() and (np.diff(t) > 0).all(),
          "время масок")
    return Volumes(t, w, points, policy)


def _hosts(x, allow_boundary):
    info = x.info
    ref = cycle(info["case"], info["scenario"], allow_boundary=allow_boundary,
                shift_ms=info["shift_ms"], step_ms=info["step_ms"])
    for key, expected in ref.info.items():
        check(info.get(key) == expected, "несовместимый pulse8, поле " + key)
    for name in ("time_s", "B_ml", "f", "rho_ohm_m", "delta_rho_ohm_m", "delta_ln_rho"):
        check(np.array_equal(getattr(x, name), getattr(ref, name)), "изменён ряд " + name)
    _, inventory = _source(info["case"])
    scenario = info["scenario"]
    for k in p.TISSUES:
        law = scenario.removeprefix("edge_")
        if law == "mixed":
            law = "parallel" if k == "fat" else "fricke"
        key = "low_max" if k == "lung" and scenario.startswith("edge_") else k
        yield law, inventory[law + "_" + key]["host_rho"]


@dataclass(frozen=True)
class Transfer:
    time_s: np.ndarray
    volume_ml: np.ndarray
    B9_ml: np.ndarray           # Только явно учтённые запасы
    f9: np.ndarray
    rho9_ohm_m: np.ndarray
    unmapped_ml: dict
    residual_heart_ml: np.ndarray
    copied_f_error_ml: np.ndarray  # Четыре области в порядке pulse8.TISSUES
    info: dict

    @property
    def delta_f9(self):
        return self.f9 - self.f9[0]

    @property
    def delta_rho9_ohm_m(self):
        return self.rho9_ohm_m - self.rho9_ohm_m[0]


def transfer(pulse, masks, *, assume_disjoint=False, assume_uniform_arm=False,
             allow_boundary=False):
    """Сохранить B при смене W. Оба допущения относятся только к условному опыту."""
    hosts = list(_hosts(pulse, allow_boundary))
    return _transfer(pulse, masks, hosts, assume_disjoint, assume_uniform_arm, allow_boundary,
                     curves_sha256_lf=PINS["dynamics8/curves.csv"])


def _check_transit(result, owners):
    """Сверить каждый экспортированный запас по узлам и крови в пути, включая конец R–R."""
    n = p.N + 1
    lags = result.lag_steps
    nodes, paths = result.nodes_ml, result.transit_ml
    check(nodes.shape == (n, len(p.flow.NODES)) and np.isfinite(nodes).all()
          and (nodes > 0).all(), "запасы узлов delay8")
    check(paths.shape == (n, len(lags)) and np.isfinite(paths).all()
          and (paths >= 0).all(), "запасы в пути delay8")
    check(p.peak(nodes[-1] - nodes[0]) <= EPS_ML and
          (not lags or p.peak(paths[-1] - paths[0]) <= EPS_ML), "незамкнутый цикл delay8")
    stocks = dict(zip(p.flow.NODES, nodes.T, strict=True))
    stocks["lung"] = stocks.pop("pul_art") + stocks.pop("pul_vein")
    for (name, steps), path in zip(lags.items(), paths.T, strict=True):
        check(name in owners and type(steps) is int and 0 < steps <= p.N, "путь delay8")
        owner = owners[name]
        stocks[owner] = stocks[owner] + path
    expected = np.column_stack([stocks[k] for k in p.flow.EXPORT])
    check(result.B_ml.shape == expected.shape and p.peak(expected - result.B_ml) <= EPS_ML,
          "нарушен однократный учёт крови в пути")


def transfer_delayed(result, reference, masks, law="fricke", *, assume_disjoint=False,
                     assume_uniform_arm=False, allow_boundary=False):
    """Вход только через delay8.model.pulse с опорой смеси из цикла без задержек."""
    from delay8 import model

    check(Path(model.__file__).resolve() == BASE/"delay8/model.py" and model.prepare is p,
          "источник delay8")
    pulse = model.pulse(result, reference, law)
    _check_transit(reference, model.OWNER)
    _check_transit(result, model.OWNER)
    info = pulse.info
    check(info["case"] == "delay8" and info["scenario"] == law and law in p.LAWS
          and info["source"] == "synthetic_only" and info["measured"] is False
          and info["status"] == p.STATUS and info["transfer_approved"] is False
          and info["device"] == p.DEVICE and info["frequency_hz"] == p.HZ
          and info["hypothesis"] == "native" and not info["isolated_or_modified"]
          and info["step_ms"] == p.DT_MS and info["shift_ms"] == 0
          and tuple(info["stocks"]) == p.flow.EXPORT and tuple(info["tissues"]) == p.TISSUES
          and tuple(info["active"]) == p.TISSUES
          and info["delay_ms"] == {k: v*p.DT_MS for k, v in result.lag_steps.items()},
          "несовместимый pulse delay8")
    check(np.array_equal(pulse.time_s, result.time_s[:-1]) and
          np.array_equal(pulse.B_ml, result.B_ml[:-1]) and
          np.array_equal(pulse.f, pulse.B_ml[:, :4] / p.W), "изменены время, запасы или доли")
    check(not info["edges"] or allow_boundary is True, "граничная проба delay8")
    hosts = [(law, info["host_ohm_m"][k]) for k in p.TISSUES]
    check(all(np.isfinite(h) and h > 0 for _, h in hosts), "матрица смеси delay8")
    return _transfer(pulse, masks, hosts, assume_disjoint, assume_uniform_arm, allow_boundary,
                     delay8_sha256_lf=p.digest(Path(model.__file__), lf=True))


def _transfer(pulse, masks, hosts, assume_disjoint, assume_uniform_arm, allow_boundary, **source):
    check(assume_disjoint is True, "не подтверждено непересечение запасов и областей")
    check(assume_uniform_arm is True, "не задана единая доля крови в руках")
    w = np.asarray(masks.volume_ml, dtype=float)
    _check_volumes(w)
    check(len(w) == len(pulse.time_s) and np.array_equal(masks.time_s, pulse.time_s),
          "маски и запасы на разных шкалах времени")
    b = dict(zip(p.flow.EXPORT, pulse.B_ml.T, strict=True))
    chamber = sum(b[k] for k in CHAMBERS)
    residual = w[:, 7] - chamber
    check((residual > 0).all(), "маска не вмещает камеры с положительным остатком")

    # Доля для всей ветви рук едина. Доли кости и сердца не управляют смесью.
    projected = np.column_stack((w[:, 5], w[:, 4], w[:, 8], w[:, :4].sum(1)))
    tissue_b = np.column_stack([b[k] for k in p.TISSUES])
    check(((0 <= tissue_b) & (tissue_b < projected)).all(), "запас вне вместимости ткани")
    f = tissue_b / projected
    b9 = np.zeros_like(w)
    b9[:, :4] = w[:, :4] * f[:, 3:4]
    b9[:, [5, 4, 8]] = tissue_b[:, :3]
    b9[:, 7] = chamber
    f9 = b9 / w
    check(((0 <= f9) & (f9 < 1)).all(), "доли вне [0, 1)")
    unmapped = {k: b[k].copy() for k in UNMAPPED}
    total = b9.sum(1) + sum(unmapped.values())
    check(p.peak(total - 4835.) <= EPS_ML and p.peak(b9[:, :4].sum(1) - b["arm"]) <= EPS_ML,
          "нарушен баланс крови")
    check(p.peak(w * (f9 - f9[0]) + (w - w[0]) * f9[0] - (b9 - b9[0])) <= EPS_ML,
          "баланс при движении границы")

    rho = np.empty_like(f)
    for j, (law, host) in enumerate(hosts):
        same = f[:, j] == pulse.f[:, j]
        rho[same, j] = pulse.rho_ohm_m[same, j]
        rho[~same, j] = [p.coupling.effective(host, p.coupling.BLOOD, z, law)
                         for z in f[~same, j]]
    edges = p.validate_rho(rho)
    check(not edges or allow_boundary is True, "требуется допуск граничной пробы")
    rho9 = np.empty_like(w)
    rho9[:, :4] = rho[:, 3:4]
    rho9[:, [5, 4, 8]] = rho[:, :3]
    rho9[:, 6:8] = p.limits.anchor[2:4]
    info = dict(pulse.info, transfer_approved=False, target_edges=edges,
                points=masks.points, policy=masks.policy, fixed_rho=("k7", "k8"),
                **source, breath="deep_inspiration",
                uniform_arm=True, disjoint=True, total_error_ml=p.peak(total - 4835.))
    return Transfer(pulse.time_s.copy(), w.copy(), b9, f9, rho9, unmapped, residual,
                    pulse.f * projected - tissue_b, info)
