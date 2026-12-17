"""VIII. Проверка готовых синтетических рядов и сборка автономного представления."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = ("flow/demo.csv", "mixture.csv", "pulse.csv")
REGIONS = ("soft", "fat", "arm", "lung")
LAWS = ("parallel", "fricke", "series")
CHAMBERS = ("LV", "RV", "LA", "RA")
STOCKS = (*CHAMBERS, *REGIONS, "aorta", "sys_art", "sys_vein", "rest")
N = 1600
STEP_MS = 0.5
MARKER = "__CYCLE_JSON__"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_csv(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    names = reader.fieldnames or []
    check(names and len(set(names)) == len(names), "Повтор или пропуск заголовка")
    rows = list(reader)
    check(all(None not in row and all(row.values()) for row in rows), "Неполная строка CSV")
    return rows


def numbers(row):
    values = {k: float(v) for k, v in row.items()}
    check(all(map(math.isfinite, values.values())), "Неконечное число")
    return values


def validate_clock(rows, fields):
    check(len(rows) == N + 1 and set(rows[0]) == {"time_s", *fields}, "Неверный состав ряда")
    for i, row in enumerate(rows):
        check(row["time_s"] == i * STEP_MS / 1000, f"Неверное время в отсчёте {i}")


def prepare(demo, mixture, pulse):
    data = list(map(numbers, demo))
    wave = list(map(numbers, pulse))
    validate_clock(data, {f"B_{s}_ml" for s in STOCKS})
    validate_clock(wave, {f"{r}_{law}_dln_R" for r in REGIONS for law in LAWS})
    stock = {s: [row[f"B_{s}_ml"] for row in data] for s in STOCKS}
    for values in stock.values():
        check(min(values) >= 0 and abs(values[-1] - values[0]) <= 1e-7, "Нарушена периодичность или знак")
    error = max(abs(math.fsum(row) - 4835) for row in zip(*stock.values()))
    check(error < 1e-7, "Нарушено сохранение крови")

    cases = {(row["region"], row["case"], row["law"]): row for row in mixture}
    expected = {(r, "reference", law) for r in REGIONS for law in LAWS}
    expected.update(("lung", "interior_test", law) for law in LAWS)
    check(set(cases) == expected and len(cases) == len(mixture), "Неверный набор вариантов")
    for law in LAWS:
        row = cases["lung", "reference", law]
        check(row["status"] == "outside_deep" and int(row["outside"]) == N - 1
              and int(row["samples"]) == N, "Изменился статус граничного варианта лёгких")

    # В pulse делитель — ρ при R. В mixture опора соответствует минимуму крови.
    props = {}
    for region in REGIONS:
        v = stock[region][:-1]
        low, high = v.index(min(v)), v.index(max(v))
        scenario = "interior_test" if region == "lung" else "reference"
        curves = {}
        for law in LAWS:
            row = cases[region, scenario, law]
            m = numbers({k: x for k, x in row.items() if k not in ("case", "law", "region", "status")})
            check(row["status"] == "synthetic_only" and m["outside"] == 0
                  and m["samples"] == N, "Вариант смеси исключён")
            check(m["reference_index"] == low and m["peak_ms"] == high * STEP_MS
                  and abs(m["pulse_ml"] - (max(v) - min(v))) < 1e-7
                  and abs(m["base_blood_ml"] - min(v)) < 1e-7 and max(v) < m["region_ml"],
                  "Запас крови не соответствует сводке")
            if region == "lung":
                check(m["base_rho"] == 11, "Для лёгких допустим только внутренний пример")
            d = [point[f"{region}_{law}_dln_R"] for point in wave]
            check(d[0] == 0 and abs(d[-1]) < 1e-8, "Проверить привязку ρ к R")
            check(min(d[:-1]) == d[high] and max(d[:-1]) == d[low]
                  and 0 < m["min_rho"] < m["max_rho"] == m["base_rho"]
                  and abs(math.log(m["max_rho"] / m["min_rho"]) - (d[low] - d[high])) < 2e-9,
                  "Экстремумы ρ не соответствуют сводке")
            curves[law] = [round(100 * math.expm1(x), 10) for x in d]
        props[region] = {"peak": high, "ref": low, "curves": curves}
    return {
        "step": STEP_MS,
        "blood": {k: stock[k] for k in (*CHAMBERS, *REGIONS)},
        "tissue": props,
        "maxError": error,
        "status": "exploratory_hypothesis_not_validated",
    }


def render():
    raw = {name: (HERE.parent / name).read_bytes() for name in SOURCES}
    payload = prepare(*(read_csv(raw[name]) for name in SOURCES))
    template = (HERE / "template.html").read_bytes()
    check(template.count(MARKER.encode()) == 1, "Нужна единственная точка вставки")
    raw.update({"build.py": Path(__file__).read_bytes(), "template.html": template})
    payload["sha256"] = {name: hashlib.sha256(buf).hexdigest() for name, buf in raw.items()}
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    return template.decode("utf-8").replace(MARKER, text)


if __name__ == "__main__":
    page = render()
    target = HERE / "private" / "model.html"
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(page.encode("utf-8"))
    print(f"Готово · private/model.html · {target.stat().st_size} байт")
