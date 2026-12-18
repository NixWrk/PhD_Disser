"""Сколько состояний можно поставить в очередь без повторного решения одних и тех же фаз."""

from collections import defaultdict, Counter
from itertools import product
from statistics import median
import sys
from pathlib import Path
from parents import N, OUT, rows, read, require, sha, emit, coverage
from budget import from_series

TRANS = N / "transitions7"
PINS = {
    "frames": "3dd6e4177001ef878ea7194c7aa7063d099bca3198f13d870627f85d01f9837a",
    "transitions": "2b2731f76bda284f6e6c3d37aff47ec2e65d52b40942b640f9d408c07a3a282c",
    "screen": "02711527c58f0d2cf195830833242bc4168cc5e727e14f4f4cfeed695752072d",
}
# Контроли включены также в основную выборку. Повторно их не решаем.
PILOT = [
    ("U1_S_T4", "U1_R1"),
    ("U2_S_T3", "U2_R1"),
    ("U1_M_A_T4_R100", "U1_R2"),
    ("U2_S_A", "U2_R2"),
]
PRIORITY = {
    "U1_S_T4",
    "U1_M_A_T4_R100",
    "U1_M_A_T4_R200",
    "U1_S_A",
    "U1_S_B140",
    "U2_S_T3",
    "U2_S_A",
    "U2_S_T4",
    "U2_S_B140",
    "U2_S_L200",
}


def inventory():
    for name, value in PINS.items():
        require(sha(TRANS / (name + ".csv")) == value, "transition source")
    frames = defaultdict(list)
    for x in rows(TRANS / "frames.csv"):
        key = x["subject"] + "_R" + x["rr"]
        require(x["native_screen"] == "clear", "native")
        frames[key].append(int(x["pct"]))
    screen = {x["pair"]: x for x in rows(TRANS / "screen.csv")}
    adjacent = defaultdict(list)
    for x in rows(TRANS / "transitions.csv"):
        if int(x["steps"]) != 1:
            continue
        key = x["subject"] + "_R" + x["rr"]
        flags = screen[x["pair"]]
        valid = [k for k, v in flags.items() if v == "clear"]
        require(
            len(flags) == 40 and "native_0" in valid and "native_VTRD" in valid,
            "screen",
        )
        adjacent[key].append(
            dict(
                pair=x["pair"],
                start=int(x["start"]),
                stop=int(x["stop"]),
                variants=valid,
            )
        )
    for k, t in frames.items():
        require(
            t == sorted(set(t))
            and [(a["start"], a["stop"]) for a in adjacent[k]] == list(zip(t, t[1:])),
            "order",
        )
    require(sum(map(len, frames.values())) == 27 and len(screen) == 88, "coverage")
    return frames, adjacent


def organize(data):
    coverage(data)
    blocks = defaultdict(list)
    for row in data:
        blocks[row["set_id"], row["anchor"]].append(row)
    for (name, anchor), block in blocks.items():
        require(
            len(block) == 8
            and name[:2] == anchor[:2]
            and {(x["level"], x["points"], x["policy"]) for x in block}
            == set(product((1, 2), (1024, 4096), ("nearest", "soft"))),
            "factorial",
        )
        require(len({x["source"] for x in block}) == 1, "mixed grids")
        for level in (1, 2):
            members = [x for x in block if x["level"] == level]
            first = None
            for item in members:
                f = Path(item["folder"]) / "request.json"
                require(sha(f) == item["request_sha"], "request")
                req = read(f)
                require(
                    req["subject"] == anchor[:2] and req["anchor"] == anchor, "subject"
                )
                signature = [
                    req[h]
                    for h in ("rho", "leads", "record_id", "ports", "nodes", "level")
                ]
                signature.extend(
                    req["files"][h] for h in ("mesh", "parts", "pads", "region")
                )
                if first is None:
                    first = signature
                require(first == signature, "incompatible")
        for x in block:
            x["channels"] = len(req["leads"])
    require(set(PILOT) <= set(blocks), "pilot missing")
    return blocks


def rank(key):
    if key in PILOT:
        return (0, PILOT.index(key))
    return (1 if key[0] in PRIORITY else 2, key[1], key[0])


def project(mode):
    require(mode in ("parents", "preview", "final"), "scope")
    f = OUT / (mode + ".json")
    frames, pairs = inventory()
    blocks = organize(read(f))
    times = from_series()
    totals = Counter()
    for key in sorted(blocks, key=rank):
        name, anchor = key
        obs = times[anchor[:2], blocks[key][0]["channels"]]
        # Между VI (72 состояния) и VII (336) оцениваем стоимость шага при общей факторизации.
        rates = [(b - a) / 264 for a, b in obs]
        sec = median(rates)
        start = median(a - 72 * sec for a, b in obs)
        for group, m in [
            ("real", len(frames[anchor])),
            ("approx", 1 + sum(len(x["variants"]) for x in pairs[anchor])),
        ]:
            totals[group + "_states"] += 8 * m
            totals[group + "_minutes"] += (2 * max(0, start) + sec * 8 * m) / 60
            if rank(key)[0] <= 1:
                totals[group + "_priority_minutes"] += (
                    2 * max(0, start) + sec * 8 * m
                ) / 60
    print("blocks", len(blocks), "one-grid groups per stage", 2 * len(blocks))
    print("geometric ceiling and extrapolation", dict(totals))
    emit(
        OUT / (mode + "_layout.json"),
        dict(
            source=sha(f),
            frames=frames,
            adjacent=pairs,
            order=list(sorted(blocks, key=rank)),
            totals=totals,
            release=False,
        ),
    )


if __name__ == "__main__":
    project(sys.argv[1])
