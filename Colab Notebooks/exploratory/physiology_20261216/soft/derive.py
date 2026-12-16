"""Independent arithmetic and table checks. No electrical data or solver."""
import csv
import hashlib
from decimal import Decimal as D
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
HEAD = "tissue observable baseline pulse waveform reference delay conditions method n source locator limits".split()
PET = "10.1152/ajpendo.1995.269.6.E1000"
NIRS = "10.1152/japplphysiol.00173.2022"
MISS = "нет данных"


def read(name):
    with (ROOT/name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def require(flag, msg):
    if not flag:
        raise ValueError(msg)


def verify_inputs():
    # Keep identical comparisons after an LF/CRLF checkout.
    checks = (ROOT/"inputs.sha256").read_text(encoding="ascii").splitlines()
    require(len(checks) == 2, "input list")
    for line, name in zip(checks, ("evidence.csv", "versions.csv")):
        data = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
        require(line == hashlib.sha256(data).hexdigest()+"  "+name, name+" changed")


def fraction(volume_per_100g, density):
    """ml / 100 g * g / ml -> ml / ml."""
    require(density > 0 and volume_per_100g >= 0, "domain")
    f = volume_per_100g*density/100
    require(0 <= f <= 1, "impossible volume fraction")
    return f


def fraction_change(b0, v0, db, dv):
    """All four quantities must be expressed in the same volume unit."""
    require(v0 > 0 and v0+dv > 0 and 0 <= b0 <= v0 and 0 <= b0+db <= v0+dv, "domain")
    return (db - (b0/v0)*dv)/(v0+dv)


def net_systolic(flow, rate, incoming_share, outgoing_share):
    """Illustrative periodic balance per 100 ml, no estimate for an individual."""
    require(flow >= 0 and rate > 0, "flow or rate")
    require(0 <= incoming_share <= 1 and 0 <= outgoing_share <= 1, "share")
    return (flow / rate)*(incoming_share - outgoing_share)


def numbers(text):
    return [D(x.replace(",", ".")) for x in re.findall(r"\d+,\d+", text)]


def validate(rows, inventory):
    require(len(rows) == 11 and list(rows[0]) == HEAD, "schema")
    checked = {r["source"] for r in inventory if r["pmid"] not in ("-", "4068776")}
    require(len(checked) == 9 and checked == {r["source"] for r in rows}, "versions")
    for row in rows:
        require(set(row) == set(HEAD) and all(x and x.strip() for x in row.values()), "missing cell")
        require("дыхани" in row["conditions"] or "вдох" in row["conditions"], "respiration")
        if row["pulse"] != MISS:
            require(row["source"] == "10.1038/srep10494" and "AC/DC" in row["pulse"], "unsupported pulse")
        if row["delay"] != MISS:
            require(row["reference"] != MISS and "мс" in row["delay"], "delay reference")
            if row["source"] == NIRS:
                require("сонной" in row["reference"], "not ECG")
            else:
                require(row["source"] == "10.3390/bios14040205" and
                        "R ЭКГ" in row["reference"] and "максимум" in row["waveform"], "peak")
        if row["tissue"].startswith("подкожная"):
            require(row["pulse"] == MISS and row["delay"] == MISS, "unsupported adipose pulse")


def derive(rows):
    pet, = [r for r in rows if r["source"] == PET]
    require("мл/100 г (SE)" in pet["baseline"], "mass denominator or error type")
    mean, se, low, high = numbers(pet["baseline"])
    require(low <= mean <= high and se >= 0, "order")
    density = D("1.04")  # Raitakari et al., E1002
    table = [["quantity", "value", "unit", "source", "locator"]]
    for label, x, unit in (("средняя доля", mean, "%"), ("SE", se, "п.п."),
                           ("минимум", low, "%"), ("максимум", high, "%")):
        result = fraction(x, density)*100
        table.append([label, f"{result:.3f}", unit, PET, "E1002"])
    it, = [r for r in rows if r["source"] == NIRS and "ITM" in r["observable"]]
    ph, = [r for r in rows if r["source"] == NIRS and "PHASE" in r["observable"]]
    require(it["conditions"] == ph["conditions"] and it["tissue"] == ph["tissue"], "cohort")
    diff = numbers(ph["delay"])[0] - numbers(it["delay"])[0]
    table.append(["разность средних PHASE − ITM в покое", str(diff), "мс", NIRS, "рис. 7–8"])
    # Patterson p. 413. Assume all arterial inflow occurs in systole,
    # uniform outflow and a systolic fraction of one third.
    net = net_systolic(D(5), D(70), D(1), D(1)/3)
    table.append(["модель Паттерсона при постоянном оттоке", f"{net:.6f}",
                  "мл/100 мл за систолу", "10.1007/BF02448927", "413"])
    return table


def main():
    verify_inputs()
    rows = read("evidence.csv")
    validate(rows, read("versions.csv"))
    results = derive(rows)
    path = ROOT/"derived.csv"
    if sys.argv[1:] == ["--init"]:
        with path.open("x", encoding="utf-8", newline="") as fp:
            csv.writer(fp, lineterminator="\n").writerows(results)
    elif sys.argv[1:]:
        raise SystemExit("usage: python derive.py [--init]")
    with path.open(encoding="utf-8", newline="") as fp:
        require(list(csv.reader(fp)) == results, "derived table differs")
    print(f"Проверено наблюдений: {len(rows)}. Производных величин: {len(results)-1}.")


if __name__ == "__main__":
    main()
