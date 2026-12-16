"""СКТ2.4 и КО2. Проверки баланса в мл, без загрузки электрических данных."""

from csv import DictReader, DictWriter
from hashlib import sha256
from io import StringIO
from math import isclose, isfinite
from pathlib import Path
import argparse

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
SK = EXP / "hidden_ct_20261215/cardiac"
OLD = EXP / "study_20261216/exchange"
PINS = {
    "phases": (
        SK / "phases.csv",
        "4a30e75b93bb3c6764ba80e9e6e573ee8311788dd051c8f237a0ec0c600b958b",
    ),
    "flows": (
        OLD / "flows.csv",
        "932e6613d8ad654de643c3f5721caacbbe105994926b8fe0e8f44ce5f81c282d",
    ),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def near(x, y):
    require(isclose(x, y, abs_tol=1e-7, rel_tol=0), "Нарушен баланс")


def read(name):
    file, pin = PINS[name]
    data = file.read_bytes()
    require(sha256(data).hexdigest() == pin, "Изменился исходный файл")
    return list(DictReader(StringIO(data.decode("utf-8-sig"))))


def amount(state):
    """Тройки (объём, доля крови, способ учёта) для непересекающихся областей.

    Явное представление крови в сосудах миокарда и её повторное включение
    в эффективное свойство той же области несовместимы.
    """
    total = blood = 0.0
    require(set(state) == {"cavities", "residual", "wall"}, "Неполное разбиение")
    for key, (v, f, mode) in state.items():
        require(isfinite(v) and v >= 0, "Недопустимый объём")
        if mode == "effective":
            require(key == "wall" and f is None, "Повторный учёт крови миокарда")
            f = 0.0  # В сумму явно выделенной крови этот сектор не входит.
        else:
            require(mode == "explicit" and f is not None and 0 <= f <= 1, "Недопустимая доля")
        require(key != "cavities" or f == 1, "Камеры должны содержать кровь")
        total += v
        blood += v * f
    require(total > 0, "Пустая область")
    return total, blood


def split(start, stop):
    """Точное разложение приращения явно выделенной крови по серединам."""
    v0, b0 = amount(start)
    v1, b1 = amount(stop)
    require(start["wall"][2] == stop["wall"][2], "Смена определения крови")
    f0, f1 = b0 / v0, b1 / v1
    geom = (v1 - v0) * (f0 + f1) / 2
    composition = (f1 - f0) * (v0 + v1) / 2
    near(geom + composition, b1 - b0)
    return geom, composition


def change_in_lumen(area0, area1, lengths0, lengths1):
    """Кусочно-постоянные площади в мм², длины в мм. Результат в мл."""
    require(len(area0) > 0, "Пустая аорта")
    area_part = length_part = 0.0
    for a0, a1, l0, l1 in zip(area0, area1, lengths0, lengths1, strict=True):
        require(all(isfinite(x) and x > 0 for x in (a0, a1, l0, l1)), "Неверные размеры")
        area_part += (a1 - a0) * (l1 + l0) / 2000
        length_part += (l1 - l0) * (a1 + a0) / 2000
    return area_part, length_part


def interval_integral(time_ms, inlet, distal, branches):
    """Интеграл разности известных расходов в мл/с. Линейная интерполяция."""
    require(len(time_ms) >= 2, "Недостаточно временных точек")
    total = 0.0
    prev = None
    for t, i, o, b in zip(time_ms, inlet, distal, branches, strict=True):
        require(all(v is not None and isfinite(v) for v in (t, i, o, b)), "Неизвестный поток")
        q = i - o - b
        if prev is not None:
            require(t > prev[0], "Нарушен порядок фаз")
            total += (prev[1] + q) * (t - prev[0]) / 2000
        prev = t, q
    return total


def event_delay(origin, event):
    """Границы разности времени в мс для меток одной записи.

    Метка — (сеанс, номер опорного R, левая, правая границы в мс).
    Для P перед R допускается отрицательное время относительно этого R.
    Координаты обеих меток уже приведены к единой шкале.
    """
    session, beat, lo, hi = origin
    run, ref, begin, end = event
    require(session and beat is not None and (session, beat) == (run, ref), "Разные опорные R")
    require(all(v is not None and isfinite(v) for v in (lo, hi, begin, end)), "Нет метки")
    require(lo <= hi and begin <= end, "Перевёрнутый интервал")
    return begin - hi, end - lo


def pulse(inflow, outlet, sign, h):
    """За два шага весь пришедший объём покидает рассматриваемый сегмент."""
    require(len(inflow) == len(outlet) == 2 and sign in (-1, 1), "Нужны два шага одного R–R")
    require(isfinite(h) and h >= 0, "Недопустимый шаг")
    storage, rest, leaving = 0.0, 0.0, []
    for i, o, d in zip(inflow, outlet, (sign * h, -sign * h), strict=True):
        q = i - d
        require(all(isfinite(v) and v >= 0 for v in (i, o, q)), "Обратный ток не предусмотрен")
        leaving.append(q)
        storage += d
        rest += q - o
    near(storage, 0.0)
    near(rest, sum(inflow) - sum(outlet))
    return leaving


def reservoir(first, second):
    require(
        first["version"] == second["version"]
        and first["rr"] == second["rr"]
        and first["stop"] == second["start"],
        "Несогласованные переходы",
    )
    pair = first, second
    require(all(x["closed_possible"] == "1" for x in pair), "Закрытие клапанов несовместимо")
    require(int(first["start"]) < int(first["stop"]) < int(second["stop"]), "Обратный ход фаз")
    # Аортальный клапан — вход. В расход на выходе входят все боковые ветви.
    a, c = ([float(x[k]) for x in pair] for k in ("A", "C"))
    h = min(a)
    results = [pulse(a, c, sign, h) for sign in (-1, 1)]
    for sign, q in zip((-1, 1), results, strict=True):
        near(sum(q), sum(a))
        for j, x in enumerate(pair):
            small = float(x["P"]) - float(x["V"])
            near(small, float(x["small"]))
            near(a[j] - c[j], float(x["large"]))
            change_aorta = (1 - 2 * j) * sign * h
            change_other = q[j] - c[j]
            near(float(x["dB"]) + small + change_aorta + change_other, 0)
    # Прочая часть большого круга включает дополнительную кровь X.
    rest = [0.0, sum(a) - sum(c)] + [q[0] - c[0] for q in results]
    return dict(
        version=first["version"],
        rr=first["rr"],
        start=first["start"],
        middle=first["stop"],
        end=second["stop"],
        A1=a[0],
        A2=a[1],
        upper_h=h,
        distance=2 * h,
        out1_if_rise=results[1][0],
        out2_if_rise=results[1][1],
        out1_if_fall=results[0][0],
        out2_if_fall=results[0][1],
        C1=c[0],
        C2=c[1],
        rest_initial_min=-min(rest),
        rest_free_min=max(rest),
    )


def local():
    phases = read("phases")
    flows = read("flows")
    require(len(phases) == 24 and len(flows) == 20, "Неполная КТ")
    result = []
    for version in ("v1", "v2"):
        for rr, times in (("1", (14, 23, 33)), ("2", (1, 11, 21))):
            selected = []
            for t0, t1 in zip(times[:-1], times[1:], strict=True):
                (x,) = [
                    r
                    for r in flows
                    if (r["version"], r["rr"], r["start"], r["stop"])
                    == (version, rr, str(t0), str(t1))
                ]
                a, b = [
                    [
                        s
                        for s in phases
                        if (s["version"], s["rr"], s["pct"]) == (version, rr, str(t))
                    ]
                    for t in (t0, t1)
                ]
                require(len(a) == len(b) == 1, "Неоднозначная фаза")
                prev, nxt = a[0], b[0]
                near(float(x["A"]), float(prev["LV_in_ml"]) - float(nxt["LV_in_ml"]))
                near(float(x["C"]), float(nxt["RA_in_ml"]) - float(prev["RA_in_ml"]))
                near(float(x["P"]), float(prev["RV_in_ml"]) - float(nxt["RV_in_ml"]))
                near(float(x["V"]), float(nxt["LA_in_ml"]) - float(prev["LA_in_ml"]))
                near(float(x["dB"]), float(nxt["B_in_ml"]) - float(prev["B_in_ml"]))
                near(float(x["dt_ms"]), float(nxt["t_ms"]) - float(prev["t_ms"]))
                selected.append(x)
            result.append(reservoir(*selected))
    return result


def table():
    rows = local()
    output = StringIO()
    writer = DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return output.getvalue().encode("utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="Обновить только reservoir.csv")
    args = cli.parse_args()
    blob = table()
    target = HERE / "reservoir.csv"
    if args.write:
        target.write_bytes(blob)
    require(target.read_bytes() == blob, "Не совпала таблица")
    print("Баланс проверен для четырёх сочетаний разметки и R–R.")
