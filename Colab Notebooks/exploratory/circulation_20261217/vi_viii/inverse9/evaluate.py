"""ОЗ3.1. Формирование опыта, замораживание прогнозов и последующее сопоставление."""
from dataclasses import dataclass
from itertools import combinations

if __package__:
    from .intervals import (DOMAINS, EPS, Field, NODES, center, contains, distance,
                            invert, length, require)
else:
    from intervals import (DOMAINS, EPS, Field, NODES, center, contains, distance,
                           invert, length, require)

TAU = 1.


def subsets(leads):
    for n in range(1, len(leads)+1):
        yield from combinations(leads, n)


def fields(packet, mode):
    """Исключённые узлы не входят даже в построение коэффициентов."""
    nodes = {p for cell in DOMAINS[mode] for p in cell}
    def build(table):
        return Field.build({p: table[p] for p in nodes}, mode)
    return {k: build(v) for k, v in packet.values.items()}, build(packet.actual)


@dataclass(frozen=True)
class Prediction:
    intervals: tuple
    held: tuple
    realized: tuple
    touches_z: bool


def predict(model, opened, realized):
    """На входе только наблюдения раскрытых каналов. Эталонов и меток пробы нет."""
    fit = invert({k: model[k] for k in opened}, opened, TAU)
    hidden = tuple((k, fit.project(v)) for k, v in model.items() if k not in opened)
    edge = fit.mode != "fixed" and any(abs(z) >= .5-EPS for _, poly in fit.regions for _, z in poly)
    return Prediction(fit.project(), hidden, fit.project(realized), edge)


def sign(parts):
    if not parts:
        return "empty"
    if parts[0][0] > EPS:
        return "positive"
    if parts[-1][1] < -EPS:
        return "negative"
    if parts[0][0] >= -EPS and parts[-1][1] <= EPS:
        return "zero"
    return "ambiguous"


def score(pred, truth, actual=None):
    """Покрытие проверяется по компонентам, включая вырожденные точки."""
    parts = pred.intervals
    answer = center(parts)
    lo, hi = (parts[0][0], parts[-1][1]) if parts else (None, None)
    label = sign(parts)
    return dict(status="ok" if parts else "empty", intervals_ml=parts,
                components=len(parts), lower_ml=lo, upper_ml=hi,
                width_ml=length(parts) if parts else None,
                span_ml=hi-lo if parts else None, sign=label,
                covers_zero=contains(parts, 0), touches_z=pred.touches_z if parts else None,
                touches_h=(lo <= -6+EPS or hi >= 6-EPS) if parts else None,
                truth_ml=truth, outside=abs(truth) > 6+EPS, covered=contains(parts, truth),
                distance_ml=distance(parts, truth), estimate_ml=answer,
                error_ml=answer-truth if parts else None,
                absolute_error_ml=abs(answer-truth) if parts else None,
                actual_truth_ml=actual, realized_intervals_ml=pred.realized,
                actual_covered=contains(pred.realized, actual) if actual is not None else None)


def hidden_score(parts, y):
    d = distance(parts, y)
    return dict(predicted_mohm=parts, measured_mohm=y, distance_mohm=d,
                width_mohm=length(parts) if parts else None,
                compatible=d <= TAU+EPS if parts else None,
                estimate_mohm=center(parts), error_mohm=center(parts)-y if parts else None)


def forecast(model, actual, observations):
    require(model.keys() == observations.keys(), "неполный набор наблюдений")
    return {s: predict(model, {k: observations[k] for k in s}, actual) for s in subsets(tuple(model))}


def compare(predictions, observations, truth, actual=None):
    """После прогноза проверяем все добавления одного канала в одной и той же пробе."""
    measured = {s: score(p, truth, actual) for s, p in predictions.items()}
    for opened, pred in predictions.items():
        result = measured[opened]
        hidden = []
        for lead, parts in pred.held:
            richer = next(key for key in predictions if set(key) == set(opened) | {lead})
            after = measured[richer]
            test = hidden_score(parts, observations[lead])
            require(bool(after["components"]) == bool(test["compatible"]), "скрытый канал и пересечение")
            if after["components"]:
                require(all(any(a-EPS <= lo and hi <= b+EPS for a, b in pred.intervals)
                            for lo, hi in after["intervals_ml"]), "нарушена вложенность")
            both = bool(after["components"] and result["components"])
            gain = result["width_ml"] - after["width_ml"] if both else None
            span = result["span_ml"] - after["span_ml"] if both else None
            hidden.append(dict(lead=lead, **test, after_covered=after["covered"],
                               lost_truth=result["covered"] and not after["covered"],
                               after_empty=not bool(after["components"]),
                               width_gain_ml=gain, span_gain_ml=span))
        yield opened, result, hidden


def experiments(obs, other):
    """Отдельные проверки полного набора состояний. Нуль при движении не дублируем."""
    require(obs.family == other.family and obs.key != other.key, "несопоставимые повторы")
    for test, model, mode in (("self", obs, "nodes"), ("fixed", other, "fixed"),
                              ("free", other, "free"), ("omit", obs, "omit")):
        coeff, realized = fields(model, mode)
        for h, z in NODES:
            if mode == "omit" and abs(z) != .25:
                continue
            y = {k: obs.values[k][h, z] for k in obs.leads}
            predictions = forecast(coeff, realized, y)
            yield test, model.key, "z_mm", z, y, predictions, h, obs.actual[h, z]
    coeff, realized = fields(obs, "free")
    for (axis, step), y in obs.stress.items():
        y = {k: y[k] for k in obs.leads}
        yield "stress", obs.key, axis, step, y, forecast(coeff, realized, y), 0., None


def count_result(c, r, hidden):
    c["total"] += 1
    c["outside"] += int(r["outside"])
    c["covered"] += int(r["covered"])
    if r["actual_covered"] is not None:
        c["with_actual"] += 1
        c["actual_covered"] += int(r["actual_covered"])
    if r["status"] == "empty":
        c["empty"] += 1
    else:
        c["solved"] += 1
        c["excluded"] += int(not r["covered"])
        c["disconnected"] += int(r["components"] > 1)
        c["hull_false_hit"] += int(not r["covered"] and r["lower_ml"] <= r["truth_ml"] <= r["upper_ml"])
        c["touches_h"] += int(r["touches_h"])
        c["touches_z"] += int(bool(r["touches_z"]))
        c["both_ends"] += int(r["span_ml"] >= 12-EPS)
        c["whole_range"] += int(r["width_ml"] >= 12-EPS)
        c["ambiguous_sign"] += int(r["sign"] == "ambiguous")
        c["wrong_sign"] += int((r["sign"] == "positive" and r["truth_ml"] <= 0)
                               or (r["sign"] == "negative" and r["truth_ml"] >= 0))
        for field in ("width_ml", "span_ml", "absolute_error_ml", "distance_ml"):
            c["sum_"+field] += r[field]
    for h in hidden:
        c["hidden_total"] += 1
        if h["compatible"] is None:
            c["no_forecast"] += 1
            continue
        c["forecasts"] += 1
        c["compatible"] += int(h["compatible"])
        c["hidden_miss"] += int(not h["compatible"])
        c["sum_abs_hidden_mohm"] += abs(h["error_mohm"])
        c["sum_width_mohm"] += h["width_mohm"]
        c["point_within"] += int(abs(h["error_mohm"]) <= TAU+EPS)
        c["lost_truth"] += int(h["lost_truth"])
        if h["width_gain_ml"] is not None:
            c["both_solved"] += 1
            c["narrower"] += int(h["width_gain_ml"] > EPS)
            c["narrower_covered"] += int(h["width_gain_ml"] > EPS and h["after_covered"])
            c["smaller_span"] += int(h["span_gain_ml"] > EPS)
            c["sum_gain_ml"] += h["width_gain_ml"]


def summarize(c):
    require(c["total"] == c["covered"] + c["excluded"] + c["empty"]
            and c["hidden_total"] == c["no_forecast"] + c["compatible"] + c["hidden_miss"],
            "знаменатели IX")
    result = dict(c)
    for key in ("solved", "empty", "excluded", "disconnected", "hidden_total", "hidden_miss", "no_forecast",
                "compatible", "forecasts", "lost_truth", "narrower", "both_solved", "point_within"):
        result.setdefault(key, 0)
    for n, fields_ in (("solved", ("width_ml", "span_ml", "absolute_error_ml", "distance_ml")),
                       ("forecasts", ("abs_hidden_mohm", "width_mohm")),
                       ("both_solved", ("gain_ml",))):
        for f in fields_:
            total = result.pop("sum_"+f, 0.)
            result["mean_"+f] = total/c[n] if c[n] else None
    return result
