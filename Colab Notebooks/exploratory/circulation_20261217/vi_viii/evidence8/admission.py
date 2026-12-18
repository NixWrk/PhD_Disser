"""VIII, 18.12.2026. Сопоставление опубликованных сводок. Входов для расчёта нет."""

import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import NamedTuple

TABLE = Path(__file__).with_name("admission.tsv")
SHA256 = "5b8aad69e29db7d1967fbff9c73715f55b946bae0caa77d0e5e3900ffa4f7997"


class Comparison(NamedTuple):
    row: str
    mean: float
    sem: float
    unit: str
    n: int
    doi: str


def records(path=TABLE):
    """Допуск относится только к проверенной редакции таблицы, с переносами строк LF."""
    data = path.read_text(encoding="utf-8")
    if sha256(data.encode("utf-8")).hexdigest() != SHA256:
        raise ValueError("Изменилась таблица допуска. Требуется повторная сверка источников.")
    return tuple(csv.DictReader(StringIO(data), delimiter="\t"))


def select(*, purpose, region, quantity, unit, reference, conditions):
    """Вернуть только сопоставимую групповую сводку. Отсутствие допуска обозначено None."""
    if purpose != "compare":
        return None
    requested = region, quantity, unit, reference, conditions
    for r in records():
        if r["role"] != "compare" or r["stat"] != "mean_SEM":
            continue
        if requested == (r["region"], r["quantity"], r["unit"], r["reference"], r["conditions"]):
            return Comparison(r["id"], float(r["value"]), float(r["spread"]),
                              unit, int(r["n"]), r["doi"])
    return None
