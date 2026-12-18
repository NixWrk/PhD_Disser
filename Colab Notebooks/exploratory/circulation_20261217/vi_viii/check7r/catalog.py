"""СКТ3.5. Независимая сверка описей и всех временных пар без чтения КТ."""
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PRIVATE = HERE / "private"
STATUS = "exploratory_hypothesis_not_validated"
CHECKS = "389dce95b06c5677f86d950fd0023d3e79b7958fccabea252a1f2477ce0be838"
PLAN = {"sets.csv": "bd85606aec076590ced18ae99caef08333c519b95a50a27561ff16ec65f55643",
        "batches.csv": "a342bca0cf268c4ad76a08ed96ef90a8c9f638fac9a3a2085f352c63e8716118"}
GRID = tuple(product((1, 2), (1024, 4096)))
SUBSETS = ["".join(c) or "0" for n in range(5) for c in combinations("VTRD", n)]
END = {"native": "VTRD", "ellipsoid": "VTRD", "sphere": "VT"}
VARIANTS = [f"{form}_{s}" for form, names in (
    ("native", SUBSETS + ["P", "VTRP"]), ("ellipsoid", SUBSETS),
    ("sphere", ["0", "V", "T", "VT"])) for s in names]


def require(test, code):
    if not test:
        raise ValueError(code)


def number(x):
    require(type(x) in (float, int) and math.isfinite(x), "nonfinite_or_type")
    return x


def close(x, y, code, tol=1e-7):
    require(abs(number(x) - number(y)) < tol, code)


def unique(obj):
    out = {}
    for key, value in obj:
        require(key not in out, "duplicate_key")
        out[key] = value
    return out


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, expected=None):
    # Ограничиваем один JSON. Пакеты VI и ответы VII читаются последовательно.
    require(path.stat().st_size <= 32 * 1024**2, "json_size_limit")
    raw = path.read_bytes()
    h = digest(raw)
    require(expected is None or h == expected, "sha_" + path.name)
    return json.loads(raw, object_pairs_hook=unique), h


def table(path, expected, key):
    raw = path.read_bytes()
    require(digest(raw) == expected, "sha_" + path.name)
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    require(len(set(rows.fieldnames)) == len(rows.fieldnames), "duplicate_column")
    return unique((key(row), row) for row in rows)


def catalog():
    root = BASE / "transitions7"
    checks, _ = read(root / "checks.json", CHECKS)
    require(checks["status"] == STATUS, "status")

    def get(name, key):
        data = table(root / name, checks["tables"][name], key)
        require(all(r["status"] == STATUS for r in data.values()), "table_status")
        return data

    frames = get("frames.csv", lambda r: (r["subject"], r["rr"], int(r["pct"])))
    transitions = get("transitions.csv", lambda r: r["pair"])
    screen = get("screen.csv", lambda r: r["pair"])
    pairs, states = build(frames, transitions, screen)
    require(set(pairs) == set(checks["packets"]), "packet_scope")
    return pairs, states


def build(frames, transitions, screen):
    groups = defaultdict(list)
    for (subject, rr, pct), row in frames.items():
        anchor = f"{subject}_R{rr}"
        require(0 <= pct < 100 and float(row["H_ml"]) > 0, "frame")
        close(float(row["t_ms"]), pct * float(row["rr_ms"]) / 100, "time")
        groups[anchor].append(dict(key=f"{anchor}_{pct}", index=int(row["index"]),
                                   pct=pct, t=float(row["t_ms"]), h=number(float(row["H_ml"])),
                                   rr_ms=float(row["rr_ms"]), raw=row))
    require({a: len(f) for a, f in groups.items()} ==
            {"U1_R1": 9, "U1_R2": 3, "U2_R1": 8, "U2_R2": 7}, "fragments")
    pairs, states = {}, {}
    for anchor, group in sorted(groups.items()):
        group.sort(key=lambda f: f["pct"])
        start = {"U1_R1": 0, "U1_R2": 9, "U2_R1": 0, "U2_R2": 8}[anchor]
        require([x["index"] for x in group] == list(range(start, start+len(group))), "index")
        real, approx = {}, {}
        for x in group:
            real[x["key"]] = dict(index=x["index"], pct=x["pct"], pair=None, variant="native",
                                  zero=x is group[0], target_ml=x["h"],
                                  screen=x["raw"]["native_screen"])
        zero = group[0]["key"]
        approx[zero] = real[zero]
        states[anchor] = dict(real=real, approx=approx)
        for a, b in combinations(group, 2):
            token = f"{anchor}_{a['pct']:02}_{b['pct']:02}"
            require(token in transitions and token in screen, "missing_pair")
            t, flags = transitions[token], screen[token]
            dt, dh, steps = b["t"]-a["t"], b["h"]-a["h"], b["index"]-a["index"]
            require(dt > 0 and t["subject"] == anchor[:2] and t["rr"] == anchor[-1] and
                    (int(t["start"]), int(t["stop"]), int(t["steps"]), int(t["short_140"])) ==
                    (a["pct"], b["pct"], steps, int(dt < 140)), "time_order")
            close(a["rr_ms"], b["rr_ms"], "rr")
            for field, value in (("t0_ms", a["t"]), ("t1_ms", b["t"]), ("dt_ms", dt),
                                 ("dH_ml", dh), ("scale", (b["h"]/a["h"]) ** (1/3))):
                close(float(t[field]), value, field)
            gain, loss = float(t["occupied_ml"]), float(t["released_ml"])
            require(min(gain, loss) >= 0, "volume_sign")
            close(gain-loss, dh, "volume_balance")
            close(gain+loss, float(t["mask_change_ml"]), "mask_change")
            require(set(flags) == set(VARIANTS) | {"pair", "status"}, "variants")
            for form, end in END.items():
                require(flags[form+"_0"] == a["raw"][form+"_screen"] and
                        flags[form+"_"+end] == b["raw"][form+"_screen"], "end_screen")
            require(flags["native_0"] == flags["native_VTRD"] == "clear", "real_conflict")
            for name in VARIANTS:
                require(flags[name] in {"clear", "bone", "outside", "touch", "field_limit"},
                        "screen_value")
                if steps == 1:
                    # Даже у *_0 метка состояния соответствует концу пары.
                    approx[token+"__"+name] = dict(
                        index=b["index"], pct=b["pct"], pair=token, variant=name, zero=False,
                        target_ml=(b if "V" in name.split("_")[1] else a)["h"], screen=flags[name])
            pairs[token] = dict(pair=token, anchor=anchor, subject=anchor[:2], rr=int(anchor[-1]),
                                a=a["key"], b=b["key"], zero=zero, start=a["pct"], stop=b["pct"],
                                t0_ms=a["t"], t1_ms=b["t"], dt_ms=float(t["dt_ms"]),
                                steps=steps, short_140=int(dt < 140), dH_ml=float(t["dH_ml"]),
                                flags=flags)
    require(set(transitions) == set(pairs) == set(screen), "foreign_pair")
    return pairs, states


def controls(pair):
    """Формы с прошедшими началом и концом. Отдельно указывается область очереди."""
    flags = pair["flags"]
    for variant in VARIANTS:
        form, factors = variant.split("_")
        base = form + "_0"
        kind = ("base" if factors == "0" else
                "identity" if variant == "native_VTRD" else "model")
        allowed = flags[base] == flags[variant] == "clear"
        yield dict(pair=pair["pair"], variant=variant, kind=kind, base=base,
                   base_screen=flags[base], screen=flags[variant], allowed=int(allowed),
                   scheduled=int(pair["steps"] == 1 and allowed and kind != "base"))


def families(path, states):
    data, h = read(path)
    sets = table(BASE / "sets.csv", PLAN["sets.csv"], lambda r: r["set_id"])
    batches = table(BASE / "batches.csv", PLAN["batches.csv"], lambda r: r["batch_id"])
    require(isinstance(data, list) and data, "empty_parents")
    groups = defaultdict(dict)
    for p in data:
        b = batches[p["batch_id"]]
        placement = sets[p["set_id"]]
        require(p["anchor"] in states and p["subject"] == placement["person"] == p["anchor"][:2]
                and all(str(p[f]) == b[f] for f in b)
                and p["source"] in ("original", "retry"), "parent_plan")
        key = (p["anchor"], p["set_id"], p["policy"])
        repeat = (p["level"], p["points"])
        require(repeat in GRID and repeat not in groups[key] and
                (p["role"] == "main") == (repeat == (2, 4096)), "duplicate_or_role")
        groups[key][repeat] = dict(p, leads=placement["leads"].split("+"),
                                   record_id=placement["record_id"] or None)
    for group in groups.values():
        require(set(group) == set(GRID) and len({p["source"] for p in group.values()}) == 1,
                "repeat_scope")
    return groups, h
