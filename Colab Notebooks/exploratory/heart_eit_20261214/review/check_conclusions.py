"""Cross-check claims against the compact, de-identified tables. No subject files."""
from pathlib import Path
import math
import re
from checks import rows, require

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
R2 = BASE / "round2"
ES = BASE.parent / "electrode_search_20261215"


def fmt(num, places=2):
    return f"{float(num):.{places}f}".replace(".", ",")


def extent(items, key, places=2):
    data = [float(x[key]) for x in items]
    return "–".join(fmt(v, places) for v in (min(data), max(data)))


def links(doc, content):
    paths = re.findall(r"\]\(([^)#]+)", content)
    for x in paths:
        if not x.startswith("https://"):
            require((doc.parent / x.replace("%20", " ")).is_file(), "missing " + x)
    return len(paths)


def cards(text):
    blocks = {}
    for line in text.splitlines():
        if not re.match(r"\| (H[0-7]|Д1|E0[345]) · ", line):
            continue
        parts = [s.strip() for s in line.strip("|").split("|")]
        require(len(parts) == 4 and all(parts), line)
        key, obs, explanation, action = parts
        require(key not in blocks and "](" in obs and re.search(r"\d", obs), key)
        require(len(explanation) > 25 and len(action) > 25, key)
        blocks[key] = obs
    for i, stage in enumerate(["К1", "К2", "К1", "К1", "К1", "К3", "К2"], start=1):
        for suffix in ("I", "II", stage):
            tag = f"H{i} · {suffix}"
            require(tag in blocks, tag)
    require(len(blocks) == 30 and "H6 · К1" in blocks, "stage coverage")
    return blocks


def verify(text):
    b = cards(text)
    proj = rows(HERE / "projection.csv")
    cross = rows(HERE / "residual_check.csv")
    require(len(proj) == 5 and len(cross) == 8, "window count")
    for item in proj:
        k = item["target"]
        obs = [x for x in cross if x["target"] == k]
        pct = float(item["all_frames_min_pct"])
        mean = float(item["mean_pulse_min_pct"])
        for x in obs:
            require(x["source"][0] == k[0] and x["source"] != k and x["rank"] == "4", k)
            require(abs(float(x["all_frames_min_pct"])-pct) < 1e-7 and
                    abs(float(x["mean_pulse_min_pct"])-mean) < 1e-7, k)
            require(math.isclose(float(x["residual_energy_pct"]), pct**2/100, abs_tol=1e-7), k)
        line = f"| {k} | {obs[0]['n_frames']} | {fmt(pct)} | {fmt(pct**2/100)} | {fmt(mean)} |"
        require(line in text, "D1 summary " + k)
    require(extent(proj, "all_frames_min_pct") in text, "D1 limit")
    a = [x for x in cross if x["target"][0] == "A"]
    require(extent(a, "cos_pulse", 3) in b["Д1 · У3"] and
            extent(a, "cos_own_projectors", 3) in b["Д1 · У3"], "D1 A")
    require(all(fmt(x["cos_pulse"], 3) in b["Д1 · У1"] for x in cross if x["target"][0] == "B"), "D1 B")
    require(extent(cross, "pulse_antisym_norm_pct") in b["Д1 · контроль взаимности"], "reciprocity")
    pairs = [x for x in rows(BASE / "coordinator/comparison.csv")
             if x["mode"] == "box" and x["fat_ohm_m"] == "5" and x["selection"] in ("H0", "H2")]
    require(len(pairs) == 2 and all(fmt(x["pct"], 3) in b["H0 · повторная выборка"] and
            fmt(x["delta_logfirst_ohm_m"], 5) in b["H0 · повторная выборка"] for x in pairs), "H0")
    windows = {x["window_id"] for x in rows(R2 / "H2/windows.csv") if x["status"] == "primary"}
    pc = [x for x in rows(R2 / "H2/pair_counts.csv") if x["window_id"] in windows and
          x["d_first"] == x["d_last"] == "0" and x["detector"] == "GMA"]
    totals = [sum(int(x[k]) for x in pc) for k in ("original", "n", "n_ma_window")]
    require(len(pc) == 5 and totals == [61, 42, 37] and all(str(v) in b["H2 · II"] for v in totals), "H2")
    geo = [x for x in rows(HERE / "geometry.csv") if x["segmentation"] == "current" and
           x["predictor"] in ("H", "B", "V")]
    require(len(geo) == 3 and all(fmt(x["rmse_ml"]) in b["H3 · К1"] for x in geo), "geometry")
    limits = rows(R2 / "H1/limits.csv")
    limit, = [x for x in limits if x["branch"] == "H3"]
    require(fmt(float(limit["conditional_diameter"])/2, 3) in b["H3 · II"], "H3")
    primary = {x["target"] for x in proj}
    volt = [x for x in rows(HERE / "voltage.csv") if x["sample"] == "full" and x["target"] in primary]
    require(len(volt) == 10, "five primary windows and two weights")
    for weight in ["unit", "H5"]:
        require(extent([x for x in volt if x["weights"] == weight], "gain_F") in b["H4 · К1"], "H4")
    height, = [x for x in rows(R2 / "H5/ranges.csv") if x["from_variant"] == x["to_variant"]
               == "primary" and x["direct"] == "1" and x["series"] == "EIT_SEP1_M"]
    require(f"{height['better_all_blocks']} из {height['n']}" in b["H5 · К1"], "H5")
    curve = [x for x in rows(HERE / "cycle.csv") if x["method"] == x["limits"] == "H6" and
             x["sample"] == "mean" and x["window_s"] != "both"]
    require(len(curve) == 4 and all(fmt(x["fixed_floor_max_mohm"]) in b["H6 · К1"] for x in curve), "H6")
    witness = rows(HERE / "witness.csv")
    require(len(witness) == 4 and all(fmt(x["max_change_T_heart_mohm"], 3)
            in b["H6 · К3"] for x in witness), "H6 witness")
    overlap = [x for x in rows(R2 / "H7/overlap.csv") if x["reference"] == "GMA" and
               x["alternative"] == "BP3" and x["scope"] == "H2" and x["status"] == "primary"
               and x["split_id"] != "ALL"]
    require(len(overlap) == 80 and all(str(sum(int(x[k]) for x in overlap)) in b["H7 · II"]
                                       for k in ("matched", "exact", "within1")), "H7 timing")
    transfer = [x for x in rows(HERE / "transfer.csv") if x["kind"] == "same_person" and x["sample"] == "full"]
    modes = [x for x in rows(HERE / "modes.csv") if x["split"] == "normal" and x["sample"] == "full"]
    for data, key in [(transfer, "E_3D"), (transfer, "E_single"), (modes, "E_resp"), (modes, "E_together")]:
        require(len(data) == 8 and extent(data, key) in b["H7 · К2"], key)


def main():
    report = BASE / "CONCLUSIONS.md"
    content = report.read_text(encoding="utf-8")
    verify(content)
    for bad in [content.replace("| H4 · II |", "| removed |"), content.replace("| 55,89 |", "| 55,80 |")]:
        try:
            verify(bad)
        except ValueError:
            continue
        raise AssertionError("altered report accepted")
    docs = [report, ES/"PLAN.md", BASE.parent/"hidden_ct_20261215/TASK.md"]
    count = sum(links(p, p.read_text(encoding="utf-8")) for p in docs)
    plan = docs[1].read_text(encoding="utf-8")
    data = rows(ES / "archive.csv")
    require(len(data) == 7 and sum(int(x["rows"]) for x in data[:6]) == 458897, "TEPC frames")
    for x in data:
        delta = float(x["inhale_BEI2_ohm"]) - float(x["exhale_BEI2_ohm"])
        line, = [s for s in plan.splitlines() if s.startswith("| " + x["record"] + " |")]
        expected = [fmt(x["inhale_BEI1_ohm"], 3), fmt(x["inhale_BEI2_ohm"], 3), "+"+fmt(delta, 3)]
        require([v.strip() for v in line.strip("|").split("|")][-3:] == expected, x["record"])
    require(sum(int(x["before_anatomical_filter"]) for x in rows(ES / "screen.csv")) == 176715, "layouts")
    print("30 stages, D1 QR table, H0–H7 selected values, 7 recordings, layout count,"
          f" {count} links checked. Both negative controls rejected.")


if __name__ == "__main__":
    main()
