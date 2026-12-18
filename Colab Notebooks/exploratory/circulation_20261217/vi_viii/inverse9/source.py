"""Чтение завершённой версии VII. Никаких импортов расчётной очереди."""
import csv
import hashlib
import json
from dataclasses import dataclass
from itertools import groupby, product
from math import isfinite
from pathlib import Path

if __package__:
    from .intervals import H, NODES, require
else:
    from intervals import H, NODES, require

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
STATUS = "exploratory_hypothesis_not_validated"
VI = "a8ec09c886ccc654e2a72d25fedb1b2982f14ea24a305e5b32b473eff970d550"
VII = "abef5640b759d242da2ba93b1d751d895cd8b6a9dc2f87589b07b8b9f1411656"
SUM6 = "ce2d5d4f7efd3b82d11df1526d24d75d945ecb771fc34a14753ebd1470e59b42"
SUM7 = "87902b6d46453da9eb54e80832b91079693620a4cc1c2c729eb0ea50eff64edd"
PROTOCOL = "5d4d30b4f11eb8dded71ff652643d67cd09bf01da1da1e036e4c298945bfd73b"
PHASES = "389dce95b06c5677f86d950fd0023d3e79b7958fccabea252a1f2477ce0be838"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, digest):
    require(sha(path) == digest, "изменился файл " + path.name)
    return path


def read(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "версия " + path.name)
    return json.loads(data)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "заголовок")
        for r in reader:
            require(None not in r and None not in r.values(), "формат CSV")
            yield r


def unique(table, key):
    out = {}
    for r in table:
        require(r[key] and r[key] not in out, "дублированный ключ " + key)
        out[r[key]] = r
    return out


@dataclass
class Packet:
    meta: dict
    leads: tuple
    values: dict
    actual: dict
    stress: dict

    @property
    def key(self):
        return self.meta["batch_id"]

    @property
    def family(self):
        x = self.meta
        return (x["set_id"], x["anchor"], x["policy"], x["record_id"], self.leads,
                x["role"] if x["role"] in ("passive", "overlap") else "standard")


def grid(table, leads):
    values = {k: {} for k in leads}
    actual = {}
    for r in table:
        lead = r["lead"]
        p = float(r["dh_ml"]), float(r["z_mm"])
        y, h = float(r["direct_mohm"]), float(r["actual_ml"])
        require(lead in values and p in NODES and p not in values[lead], "узел VII")
        require(isfinite(y) and isfinite(h) and actual.setdefault(p, h) == h, "расхождение состояния")
        values[lead][p] = y
    require(all(set(v) == set(NODES) and v[0, 0] == 0 for v in values.values())
            and actual[0, 0] == 0, "неполный блок z6 или неверный ноль")
    return values, actual


def perturbations(table, leads, subject):
    """Точное обращение формул even и slope из runner7/contrast7.py."""
    out = {}
    for r in table:
        axis, lead, s = r["axis"], r["lead"], float(r["step"])
        require(lead in leads, "неизвестное отведение")
        for step in (s, -s):
            d = out.setdefault((axis, step), {})
            y = float(r["even_mohm"]) + step * float(r["slope"])
            require(lead not in d and isfinite(y), "повтор или ошибка отклика")
            d[lead] = y
    xy = .25 if subject == "U1" else .5
    scale = dict(x_mm=xy, y_mm=xy, rx_rad=.01, ry_rad=.01, rz_rad=.01, log_strain=.01)
    require(set(out) == {(k, v*i) for k, v in scale.items() for i in (-2, -1, 1, 2)}
            and all(set(x) == set(leads) for x in out.values()), "неполная проверка движения")
    return out


def accepted():
    """Описи ограничены исходной приёмкой. Решения текущего пересчёта сюда не попадают."""
    root = BASE/"electric"/"private"
    candidates = list((root/"verified6").glob("*/full/" + VI))
    require(len(candidates) == 1, "не найдена однозначная версия VI")
    a, b = candidates[0], root/"series7"/VII[:16]
    p6, p7 = read(a/"plan.json", VI), read(b/"plan.json", VII)
    s6, s7 = read(a/"summary.json", SUM6), read(b/"summary.json", SUM7)
    require(p7["vi"] == s6["version"] == VI and s7["version"] == VII[:16]
            and p6["scope"] == p7["scope"] == s6["scope"] and p6["groups"] == p7["groups"],
            "несвязанные планы")
    for folder, hashes in ((a, s6["tables"]), (b, s7["hashes"])):
        for name, digest in hashes.items():
            checked(folder/name, digest)
    protocol = read(BASE/"protocol.json", PROTOCOL)
    require(protocol["device"] == "Scorpion" and protocol["frequency_hz"] == 100000
            and protocol["observation_tolerance_mohm"] == 1, "протокол")
    sets = unique(rows(checked(BASE/"sets.csv", protocol["digests"]["sets.csv"])), "set_id")
    checked(BASE/"links.csv", protocol["digests"]["links.csv"])
    checked(BASE.parent/"records.csv", protocol["source"]["records.csv"])
    permits = read(a.parents[1]/"scope.json", s6["scope"])["permits"]
    proof = read(a.parents[1]/"verified.json", p6["inventory"])["packets"]
    index = unique(rows(a/"index.csv"), "batch_id")
    held = set(s6["held"])
    require(len(index) == 1728 and index.keys() == permits.keys() == proof.keys()
            and held == set(s7["blocked"]) == {k for k, r in index.items() if r["held"] == "1"}
            and len(held) == 400, "состав приёмки")
    wanted = index.keys() - held
    seen = set()
    hashes = {}
    for r in rows(b/"index.csv"):
        key, block = r["batch"], r["block"]
        require(key in wanted and (key, block) not in seen and r["parent"] == index[key]["response"]
                and all(0 <= float(r[f]) < 1.e-7 for f in ("max_common", "residual", "reciprocity")),
                "приёмка VII")
        seen.add((key, block))
        if block == "z6":
            hashes[key] = r["input"]
    require(seen == set(product(wanted, p7["blocks"])), "неполный набор блоков")
    common = {}
    for r in rows(a/"responses.csv"):
        k = r["batch_id"]
        if k in wanted and float(r["step_ml"]) in H:
            ref = k, r["lead"], float(r["step_ml"])
            require(r["held"] == "0" and ref not in common, "повтор VI")
            common[ref] = float(r["dz_mohm"])
    packets = {}
    def groups(name):
        return groupby(rows(b/name), lambda r: r["batch_id"])
    for (k, zrows), (other, curves) in zip(groups("contrasts.csv"), groups("curvature.csv"), strict=True):
        require(k == other and k in wanted and k not in packets, "состав VII")
        x, permit = index[k], permits[k]
        req = read(b/k/"z6"/"request.json", hashes[k])
        setup = sets[x["set_id"]]
        leads = tuple(permit["leads"])
        require(req["study"] == "VII" and req["device"] == "Scorpion" and req["frequency"] == 100000
                and req["confirmed"] is True and req["status"] == STATUS and req["block"] == "z6"
                and req["input6_sha"] == x["request"] == proof[k]["input"] and x["held"] == "0"
                and permit["scope"] == "VI" and permit["batch_id"] == k
                and all(permit[f] is True for f in ("shown", "approved", "release"))
                and req["record_id"] == permit["record"] == (setup["record_id"] or None)
                and req["subject"] == setup["person"] == k[:2] and req["anchor"].startswith(k[:2]+"_")
                and req["leads"] == setup["leads"].split("+") == list(leads)
                and 1 <= len(leads) == len(set(leads)) <= 3
                and req["group"] == x["grid_group"] == permit["group"], "источник пакета")
        meta = {f: x[f] for f in ("batch_id", "set_id", "anchor", "policy", "level", "points", "role")}
        require(all(str(req[f]) == v for f, v in meta.items()), "условия пакета")
        zrows, curves = list(zrows), list(curves)
        require(all(all(r[f] == v for f, v in meta.items()) and r["group"] == req["group"]
                    and r["status"] == STATUS for r in zrows + curves)
                and all(r["request_id"] == req["id"] and r["block"] == "z6" for r in zrows),
                "смешаны пакеты")
        values, actual = grid(zrows, leads)
        for lead in leads:
            for h in H:
                require(abs(common.pop((k, lead, h)) - values[lead][h, 0]) < 1.e-7, "общая проба VI")
        meta.update(subject=req["subject"], record_id=setup["record_id"], setup=setup["role"],
                    request_sha=x["request"], z6_sha=hashes[k], group=req["group"])
        packets[k] = Packet(meta, leads, values, actual, perturbations(curves, leads, req["subject"]))
    require(not common and packets.keys() == wanted, "пропущен пакет")
    return packets, dict(vi=VI, vii=VII, summary6=SUM6, summary7=SUM7, protocol=PROTOCOL,
                         scope=p6["scope"], inventory=p6["inventory"], tables7=s7["hashes"],
                         held=len(held), accepted=len(packets), planned=len(index))


def repeats(packets):
    """Для каждого наблюдения выбираем другой повтор без просмотра его ответа."""
    families = {}
    for packet in packets.values():
        level = int(packet.meta["level"]), int(packet.meta["points"])
        group = families.setdefault(packet.family, {})
        require(level not in group, "повтор уровня")
        group[level] = packet
    pairs = {}
    for family, group in families.items():
        levels = (2,) if family[-1] == "overlap" else (1, 2)
        require(set(group) == set(product(levels, (1024, 4096))), "неполные численные повторы")
        for (level, points), packet in group.items():
            partner = (3-level, points) if len(levels) == 2 else (level, 5120-points)
            pairs[packet.key] = group[partner]
    return pairs
