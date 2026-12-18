"""IX. Прогноз по открытым каналам и отдельная оценка зафиксированного прогноза."""
from collections import Counter, defaultdict
from itertools import combinations
from math import isfinite

from inverse9 import evaluate as ev, intervals as iv, source as src
from inverse9.intervals import require
from check7r.contrast import delta

MODES = ("fixed", "free")


def observations(packet, series):
    """Проверяем принадлежность строк до вычитания. Используем только Z и контроль ΔZ."""
    m, leads = packet.meta, packet.leads
    anchor = m["anchor"]
    require(anchor in (m["subject"] + "_R1", m["subject"] + "_R2"), "anchor")
    require(len(leads) == len(set(leads)) and tuple(packet.values) == leads, "channel_order")
    n = len(leads)
    require((m["setup"] == "single" and n == 1 and not m["record_id"])
            or (m["setup"] == "record_pair" and n == 2 and m["record_id"])
            or (m["setup"] == "model_only" and n in (2, 3) and not m["record_id"]), "session")
    frames = {}
    for key, rows in series.items():
        require(set(rows) == set(leads), "incomplete_phase")
        pct = rows[leads[0]]["phase"]
        require(type(pct) is int and 0 <= pct < 100 and key == f"{anchor}_{pct}", "phase")
        for lead in leads:
            r = rows[lead]
            require(all(str(r[k]) == m[k] for k in (
                "batch_id", "anchor", "set_id", "subject", "level", "points", "policy", "role"))
                and (r.get("record_id", m["record_id"]) or "") == m["record_id"]
                and r["rr"] == int(anchor[-1]) and r["phase"] == pct and r["key"] == key
                and r["lead"] == lead and r["variant"] == "native" and r["pair"] is None
                and r["group"] == "real" and r["status"] == src.STATUS, "foreign_row")
        frames[pct] = rows
    require(len(frames) >= 2, "short_series")
    for a, b in combinations(sorted(frames), 2):
        yield (a, b), {k: delta(frames[a][k], frames[b][k]) for k in leads}


def models(packet):
    # Только узлы прямой таблицы. Фактические объёмы и перемещения фаз сюда не входят.
    require(all(t.keys() == set(iv.NODES) and t[0, 0] == 0 and all(map(isfinite, t.values()))
                for t in packet.values.values()), "model_nodes")
    return {mode: {lead: iv.Field.build({p: v[p] for cell in iv.DOMAINS[mode] for p in cell}, mode)
                   for lead, v in packet.values.items()} for mode in MODES}


def predict(fields, observed):
    return ev.forecast(fields, None, observed)


def encode(predictions):
    return [[s, p.intervals, p.held, p.touches_z] for s, p in predictions.items()]


def decode(rows, leads):
    result = {}
    for s, parts, held, edge in rows:
        require([k for k, _ in held] == [k for k in leads if k not in s]
                and type(edge) is bool, "hidden_scope")
        result[tuple(s)] = ev.Prediction(iv.merge(parts), tuple((k, iv.merge(v)) for k, v in held),
                                         (), edge)
    require(len(rows) == len(result) and tuple(result) == tuple(ev.subsets(leads)), "subset_scope")
    return result


def compare(report, packet, unit, series, refs, frozen):
    """Численные повторы, сеансы, роли и фрагменты R–R разделены до усреднения."""
    m = packet.meta
    counts = defaultdict(Counter)
    seen = set()
    for pair, y in observations(packet, series):
        seen.add(pair)
        ref = refs[pair]
        truth = ref["dH_ml"]
        require(ref["anchor"] == m["anchor"] and (ref["start"], ref["stop"]) == pair
                and ref["rr"] == int(m["anchor"][-1]) and isfinite(truth)
                and isfinite(ref["dt_ms"]) and ref["dt_ms"] > 0, "reference")
        kind = "adjacent" if ref["steps"] == 1 else "distant"
        for mode in MODES:
            key, rows = next(frozen)
            require(key == trial_key(unit, m, pair, mode), "prediction_order")
            preds = decode(rows, packet.leads)
            for opened, result, hidden in ev.compare(preds, y, truth):
                tag = "+".join(opened)
                case = report.counts["cases.csv.gz"] + 1
                for group in ("all", kind, "outside" if result["outside"] else "inside"):
                    ev.count_result(counts[mode, tag, group], result, hidden)
                for unused in ("actual_truth_ml", "realized_intervals_ml", "actual_covered"):
                    result.pop(unused)
                report.put("cases.csv.gz", dict(case=case, unit=unit, setup=m["setup"],
                           source=m.get("source", "original"),
                           role=m["role"], policy=m["policy"], level=m["level"], points=m["points"],
                           leads="+".join(packet.leads), opened=tag, mode=mode, start=pair[0],
                           stop=pair[1], dt_ms=ref["dt_ms"], kind=kind, **result))
                for test in hidden:
                    report.put("hidden.csv.gz", dict(case=case, **test))
    require(seen == refs.keys(), "missing_pair")
    for (mode, tag, group), c in counts.items():
        summary = ev.summarize(c)
        summary["coverage"] = c["covered"] / c["total"]
        report.put("summary.csv.gz", dict(unit=unit, setup=m["setup"], role=m["role"],
                   source=m.get("source", "original"),
                   policy=m["policy"], level=m["level"], points=m["points"],
                   leads="+".join(packet.leads), opened=tag, mode=mode, group=group,
                   **{k: summary.get(k, 0) for k in METRICS}))


METRICS = ("total covered coverage excluded empty solved outside disconnected hull_false_hit "
           "whole_range touches_h touches_z wrong_sign ambiguous_sign mean_width_ml mean_span_ml "
           "mean_absolute_error_ml hidden_total forecasts no_forecast compatible hidden_miss "
           "point_within mean_abs_hidden_mohm mean_width_mohm both_solved narrower narrower_covered "
           "lost_truth mean_gain_ml").split()


def trial_key(unit, meta, pair, mode):
    return [unit, meta["policy"], meta["level"], meta["points"], *pair, mode]
