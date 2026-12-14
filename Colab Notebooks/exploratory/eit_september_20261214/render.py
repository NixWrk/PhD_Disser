"""Автономная сводка ЭИТ. Запуск: python render.py <каталог_выхода>."""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = {
    "base": "Передняя и задняя области лёгких. Сопротивление костной ткани задано.",
    "sternum": "Грудина выделена отдельно. Её удельное сопротивление задано.",
    "sternum-lr": "Грудина выделена отдельно. Каждая область лёгких разделена на левую и правую.",
    "shell-lr": "Лёгкие разделены по сторонам. Свойства рёбер, хрящей и грудины заданы.",
    "shellfree-lr": "Лёгкие разделены по сторонам. Свойства рёбер и хрящей определены при подборе.",
}
REGIONS = {
    "background": "Мягкие ткани", "blood": "Сердечная область",
    "lungs_ventral": "Лёгкие, передняя область", "lungs_dorsal": "Лёгкие, задняя область",
    "lungs_all": "Лёгкие в целом",
    "lungs_ventral_left": "Левое лёгкое, передняя область",
    "lungs_ventral_right": "Правое лёгкое, передняя область",
    "lungs_dorsal_left": "Левое лёгкое, задняя область",
    "lungs_dorsal_right": "Правое лёгкое, задняя область",
    "bones": "Костная ткань", "sternum": "Грудина", "shell_ribs": "Рёбра",
    "shell_cartilage": "Хрящи", "shell_sternum": "Грудина",
}
METRICS = ("rho_ohm_m", "delta_rho_ohm_m", "swing_rho_pct", "volume_ml")
QUALITY = ("beats", "converged", "gn_residual_pct", "pulse_res_pct")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f"{path.name} — ошибка заголовка")
        for row in reader:
            require(None not in row and None not in row.values(),
                    f"{path.name} — неверное число полей в строке {reader.line_num}")
            yield {k: v.strip() for k, v in row.items()}


def number(value):
    v = float(value)
    require(math.isfinite(v), "Ожидалось конечное число")
    return v


def bit(s):
    require(s in ("0", "1"), "Ожидался признак 0 или 1")
    return int(s)


def step_of(row):
    i = int(row["step"])
    require(0 <= i <= 7 and row["record"] == ("08" if i else "06"), "Запись не соответствует ступени")
    return i


def quality(row, author=False, prefix=""):
    conv = "conv_free" if author else prefix + "converged"
    flag = row[conv]
    # После чтения MAT число пар может быть записано как 15.0.
    beats = number(row[prefix + "beats"])
    require(beats.is_integer(), "Число пар должно быть целым")
    q = {"frame": int(row["frame"]), "beats": int(beats),
         "converged": None if not flag and row["record"] == "06" and (author or prefix) else bit(flag)}
    require(q["frame"] > 0 and q["beats"] > 0, "Некорректный кадр или число пар")
    for k in QUALITY[2:]:
        q[k] = number(row[prefix + k])
        require(q[k] >= 0, "Отрицательная невязка")
    return q


def tissue(row, prefix=""):
    t = {"free": bit(row["free"])}
    for k in METRICS:
        value = row[prefix + k]
        if not t["free"] and k in ("delta_rho_ohm_m", "swing_rho_pct"):
            require(not value or number(value) == 0, "Пульсовое изменение фиксированной области")
            t[k] = None  # В эталоне 0 по условию. В сравнении параметр не определяли.
        else:
            t[k] = number(value)
    require(t["rho_ohm_m"] > 0 and t["volume_ml"] > 0, "Ожидались положительные ρ и объём")
    return t


def read_author(folder):
    data = {m: [None] * 8 for m in MODELS}
    for r in rows(folder / "quality.csv"):
        model, i = r["model"], step_of(r)
        require(data[model][i] is None, "Повтор строки показателей качества")
        data[model][i] = dict(quality(r, author=True), regions={})
    for r in rows(folder / "reference.csv"):
        frame = data[r["model"]][step_of(r)]
        c = r["compartment"]
        require(frame and frame["frame"] == int(r["frame"]), "Кадр отсутствует или отличается")
        require(c in REGIONS and c not in frame["regions"], "Неизвестная или повторная область")
        frame["regions"][c] = tissue(r)
    for (m, frames), n in zip(data.items(), (5, 6, 8, 10, 10)):
        require(all(f and len(f["regions"]) == n for f in frames), f"Неполный эталон {m}")
        flags = [{k: t["free"] for k, t in f["regions"].items()} for f in frames]
        require(all(g == flags[0] for g in flags), f"Изменился набор областей {m}")
    return data


def check_ref(values, original, label):
    for k, v in values.items():
        w = original[k]
        exact = v is None or w is None or isinstance(w, int)
        require((v == w) if exact else math.isclose(v, w, rel_tol=1e-8, abs_tol=1e-9),
                f"Расхождение с эталоном base, {label}, поле {k}")


def read_comparison(path, base):
    # Сопоставление по условию и области, независимо от порядка строк.
    result = [None] * 8
    for r in rows(path):
        i, c = step_of(r), r["compartment"]
        ref = base[i]
        require(c in ref["regions"], "В повторе допустимы только области base")
        label = f"ступень {i}, {c}"
        check_ref(quality(r, prefix="ref_"), ref, label)
        check_ref(tissue(r, "ref_"), ref["regions"][c], label)
        q = quality(r)
        if result[i] is None:
            result[i] = dict(q, regions={})
        frame = result[i]
        require(all(q[k] == frame[k] for k in q), f"Показатели качества различаются, {label}")
        require(c not in frame["regions"], f"Повтор строки, {label}")
        frame["regions"][c] = tissue(r)
    for i, f in enumerate(result):
        require(f and f["regions"].keys() == base[i]["regions"].keys(),
                f"Неполный повтор base, ступень {i}")
    return result


def read_relative(path):
    """Отдельная серия GenFEM. Относительные изменения без переноса ρ."""
    out = {}
    if not path.exists():
        return out
    names = {"background": "Мягкие ткани", "heart": "Сердечная область"}
    for side, lung in (("left", "Левое лёгкое"), ("right", "Правое лёгкое")):
        names["lung_" + side] = lung
        names["lung_" + side + "_ventral"] = lung + ", передняя область"
        names["lung_" + side + "_dorsal"] = lung + ", задняя область"
    for r in rows(path):
        v, i = r["variant"], step_of(r)
        require(i and v in ("stlheart", "stlheart-h300", "stlheart-split", "stlheart-h300-split"),
                "Неизвестная серия GenFEM")
        values = out.setdefault(v, {}).setdefault(names[r["compartment"]], [None] * 7)
        require(values[i-1] is None, "Повтор строки GenFEM")
        values[i-1] = number(r["swing_rho_pct"])
    return out


def add_whole_lung(frames, source_rows):
    """Keep the derived lung result out of the number of fitted parameters."""
    seen = set()
    for r in source_rows:
        i = step_of(r)
        frame = frames[i]
        require(i not in seen and frame["frame"] == int(r["frame"]), "Запись сводной строки лёгких")
        seen.add(i)
        regions = frame["regions"]
        parts = [v for k, v in regions.items() if k.startswith("lungs_")]
        volume = sum(t["volume_ml"] for t in parts)
        base = volume / sum(t["volume_ml"] / t["rho_ohm_m"] for t in parts)
        peak = volume / sum(t["volume_ml"] / (t["rho_ohm_m"] + t["delta_rho_ohm_m"]) for t in parts)
        rho, delta = number(r["rho_ohm_m"]), number(r["delta_rho_ohm_m"])
        check_ref({"rho": base, "delta": peak - base}, {"rho": rho, "delta": delta}, "лёгкие в целом")
        regions["lungs_all"] = dict(derived=True, free=False, volume_ml=volume,
                                    rho_ohm_m=rho, delta_rho_ohm_m=delta, swing_rho_pct=100*delta/rho)
    require(len(seen) == 8, "Неполная сводка для лёгких")


def render(root=HERE):
    author = read_author(root / "reference")
    source = root / "comparison.csv"
    replay = read_comparison(source, author["base"]) if source.is_file() else None
    solo_path = root / "standalone.csv"
    solo = read_comparison(solo_path, author["base"]) if solo_path.is_file() else None
    groups = list(rows(root / "reference" / "lung_groups.csv"))
    for m, frames in author.items():
        add_whole_lung(frames, (r for r in groups if r["model"] == m and r["group"] == "lungs all"))
    if replay:
        add_whole_lung(replay, rows(root / "lungs.csv"))
    if solo:
        add_whole_lung(solo, rows(root / "standalone_lungs.csv"))
    data = dict(author=author, replay=solo or replay, sequential=replay, solo=solo, models=MODELS, labels=REGIONS,
                relative=read_relative(root / "reference" / "genfem_swing.csv"))
    # В HTML попадают только числовые поля и названия из заданных словарей.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__DATA__", payload.replace("<", r"\u003c")), bool(solo or replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Каталог для index.html")
    args = parser.parse_args()
    try:
        page, compared = render()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "index.html").write_text(page, encoding="utf-8")
    except (OSError, KeyError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print("index.html — " + ("сравнение base и пять вариантов автора" if compared
                            else "пять вариантов автора, comparison.csv отсутствует"))


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>ЭИТ · Удельное сопротивление тканей · 06 и 08</title>
<style>
:root{
 --ink:#192e42;--muted:#526980;--line:#dce4ea;--light:#f3f6f9;--a:#125e92;--r:#ae4a14;
 --teal:#086760;--tint:#e7f4f1;--warning:#994019;--warm:#fdf0e6
}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--light);font:15px/1.48 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
[hidden]{display:none!important}
main,header>div{max-width:1220px;margin:auto;padding-inline:30px}
header{background:#122d43;color:white}
header>div{padding-block:26px 0}
h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,3vw,34px);line-height:1.2;font-weight:600;letter-spacing:-.7px;margin:6px 0 10px}
h2{font-size:20px;letter-spacing:-.3px;font-weight:650}h3{font-size:16px;margin:20px 0 8px}
.eyebrow{font-size:12px;font-weight:700;letter-spacing:1.7px;text-transform:uppercase;color:#92dcd5}
header p{font-size:14px;color:#d4e4ee}
nav,.row,.legend,.segment,.steps,.choices{display:flex;align-items:center}
.row{flex-wrap:wrap;justify-content:space-between;gap:12px}
nav{margin-top:20px;gap:27px}
button,select{font:inherit;color:inherit;cursor:pointer;line-height:1.3}
button{border:none;background:none;padding:0}
button:focus-visible,select:focus-visible,summary:focus-visible,.scroll:focus-visible{outline:3px solid #389cd7;outline-offset:3px}
nav button{padding:10px 0 13px;color:#bfd0de;border-bottom:3px solid transparent;font-weight:600}
nav button[aria-pressed=true]{color:white;border-color:#76dfcd}
nav button:hover{color:white}
main{padding-block:20px 36px}
section,details,.notice{background:#fff;border:1px solid var(--line);border-radius:14px;margin-bottom:16px;padding:22px 24px}
.notice{color:var(--warning);background:var(--warm);border-color:#f1d8c6;padding:13px 18px;font-size:14px}
.choices{flex-wrap:wrap;gap:14px;align-items:flex-end}
label,.label{display:block;color:var(--muted);font-size:13px;font-weight:600}
select,.segment{margin-top:5px;border:1px solid #bfcdd8;border-radius:8px;height:40px;color:var(--ink);background:white;font-weight:600;font-size:14px}
select{max-width:100%;display:block;padding:0 28px 0 11px}
.segment{background:var(--light);padding:3px;gap:3px}
.segment button{padding:6px 14px;border-radius:5px;color:var(--muted);flex:1;white-space:nowrap}
.segment button[aria-pressed=true]{background:var(--ink);color:white}
.segment button:hover:not([aria-pressed=true]),.steps button:hover,.link:hover{background:#e2ecf2}
.note,.legend,.hint,details p,footer{font-size:13px;color:var(--muted)}
.note{margin-top:5px}.hint{margin-top:12px}.legend{gap:20px;flex-wrap:wrap;font-weight:600}
.a{color:var(--a)}.r{color:var(--r)}
.a::before{content:"● ";font-size:15px}.r::before{content:"◇ ";font-size:17px;font-weight:800}
#summary{display:grid;grid-template-columns:repeat(4,1fr);margin:18px 0 20px;gap:1px;border-radius:10px;background:var(--line);overflow:hidden}
.stat{background:#f1f6fa;padding:13px 16px}
.stat b{display:block;font-weight:600;font-size:22px;letter-spacing:-.4px;margin:1px 0}
.stat span{font-size:13px;color:var(--muted)}
#plot{margin-top:8px}
svg{display:block;width:100%;overflow:visible}
svg text{font-family:inherit;font-size:12px;fill:var(--muted)}
svg .tick{font-size:12px;font-weight:600}
svg [data-pick]{cursor:pointer}
.steps{gap:5px;margin:10px 0;align-items:stretch}
.steps button{border:1px solid var(--line);border-radius:8px;padding:8px 0;flex:1;color:var(--muted);font-size:13px;font-weight:600}
.steps button:first-child{margin-right:10px}
.steps button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}
#readout{display:flex;flex-wrap:wrap;gap:6px 22px;align-items:center;background:var(--tint);border-radius:8px;padding:10px 14px;font-size:14px}
#readout .warn{color:var(--warning);font-weight:600}
.scroll{overflow-x:auto;margin-top:14px}
table{width:100%;border-spacing:0;font-size:14px;text-align:right;white-space:nowrap}
th,td{padding:10px 12px;border-bottom:1px solid var(--line)}
thead th{font-weight:600;font-size:13px;background:var(--light);color:var(--muted)}
thead tr:first-child th[colspan]{text-align:center;border-left:2px solid white;color:var(--ink)}
th:first-child{text-align:left}
tbody th{font-weight:500;position:sticky;left:0;background:#fff}
tbody tr.active,tbody tr.active th{background:#e9f5f3}
tbody tr:hover,tbody tr:hover th{background:#f3f8fa}
tbody tr:last-child>*{border-bottom:0}
td.diff{background:rgba(38,109,142,.045);font-weight:600}
.link{color:var(--a);font-weight:600;text-align:left;border-bottom:1px dotted currentColor}
small{font-size:12px;color:var(--muted);margin-left:7px}
.ok,.bad,.missing{display:inline-block;font-size:12px;font-weight:600;border-radius:5px;padding:3px 7px}
.ok{background:var(--tint);color:var(--teal)}.bad{background:var(--warm);color:var(--warning)}.missing{background:var(--light);color:var(--muted)}
details{padding-block:16px}summary{cursor:pointer;font-weight:600}details p{max-width:92ch;margin-top:10px}
footer{padding-inline:6px}
@media(max-width:850px){
 main,header>div{padding-inline:15px}section,details{padding:16px}
 #summary{grid-template-columns:repeat(2,1fr)}.stat b{font-size:19px}
 .stat{padding:10px}.stat span{font-size:12px}th,td{padding:9px}
 .steps button{font-size:12px}.steps button:first-child{margin-right:2px}
 .segment button{padding-inline:10px}
}
@media(max-width:580px){
 main,header>div{padding-inline:10px}section,details{padding:13px 11px;border-radius:10px}
 header>div{padding-top:18px}nav{gap:18px;font-size:14px;margin-top:12px}
 .choices{gap:9px}.choices>label,.choices>div,select{width:100%}h2{font-size:18px}
 .steps{gap:3px}.steps button{padding:9px 0}.steps button span{display:none}
 .legend{gap:12px}.stat{padding:9px}.stat b{font-size:17px}
 .stat span{display:block;line-height:1.3}.note,.hint{font-size:12px}
 table{font-size:13px}tbody th{max-width:135px;white-space:normal;min-width:100px}
 #readout{gap:5px 12px;font-size:13px}#readout strong{width:100%}
}
@media print{
 body,header{background:white;color:black}header p,.eyebrow{color:black}nav,.steps{display:none}
 section,details{padding:10px;border:none;page-break-inside:avoid}
 main,header>div{max-width:none;padding:0}.scroll{overflow:visible}
 td,th,thead th{font-size:9px;padding:4px}svg{max-height:290px}
}
</style>
</head>
<body>
<header><div>
 <div class="eyebrow">Электроимпедансная томография · 28.09.2026</div>
 <h1>Удельное сопротивление тканей</h1>
 <p>06 · Задержка при функциональной остаточной ёмкости (ФОЕ) &nbsp; / &nbsp; 08 · Семь ступеней вдоха</p>
 <nav aria-label="Источник расчёта">
  <button id="compare">Сравнение · base</button>
  <button id="original">Расчёты автора · 5 вариантов</button>
 </nav>
</div></header>
<main>
 <noscript>Для просмотра таблиц и графиков включите JavaScript в браузере. Подключение к сети не требуется.</noscript>
 <div id="absent" hidden class="notice">Данные повторного расчёта пока отсутствуют. Показаны только исходные результаты автора.</div>
 <section>
  <div class="choices">
   <label id="variantLabel">Вариант автора<select id="variant"></select></label>
   <label id="runLabel">Разметка циклов<select id="run"><option value="solo">Отдельный запуск 08</option><option value="sequential">06 и 08 подряд</option></select></label>
   <label>Область модели<select id="region"></select></label>
   <div><div class="label">Показатель</div><div class="segment" role="group" aria-label="Показатель">
    <button id="rho">ρ · базовое</button><button id="delta">Δρ · пульсовое</button>
   </div></div>
  </div>
  <p class="hint" id="modelNote"></p>
  <p class="hint" id="scopeNote"></p>
  <p class="hint" id="timingNote">В шестом цикле первой ступени 08 два запуска выделили соседние максимумы в кадрах 124 и 125. Разница составляет 50 мс. Раздельный запуск воспроизвёл таблицу автора. Базовые ρ одинаковы в обоих расчётах.</p>
  <div id="summary"></div>
  <div class="row"><h2 id="chartTitle"></h2><div class="legend"><span class="a">Автор</span><span id="legendReplay" class="r">Повтор base</span></div></div>
  <div id="plot"></div>
  <div class="steps" id="steps" role="group" aria-label="Запись и ступень"></div>
  <div id="readout" aria-live="polite"></div>
  <p class="note" id="plotNote"></p>
 </section>
 <section>
  <div class="row"><h2 id="tableTitle"></h2>
   <div class="segment" role="group" aria-label="Строки таблицы"><button id="byRegion">По областям</button><button id="byStep">По ступеням</button></div>
  </div>
  <p class="note" id="tableNote"></p>
  <div id="tissues" class="scroll" tabindex="0"></div>
  <p class="hint">«Задано» означает, что ρ фиксировали при подборе. Для таких областей пульсовое изменение не определяли.</p>
 </section>
 <section>
  <h2>Сходимость и невязка напряжений</h2>
  <p id="qualityNote" class="note"></p>
  <div id="quality" class="scroll" tabindex="0"></div>
  <p class="hint">Для 06 у автора нет признака сходимости. Для 08 показана сходимость итогового подбора со свободными параметрами. Невязки характеризуют согласование напряжений. Погрешность определения ρ по ним установить нельзя.</p>
 </section>
 <section id="allModels" hidden><h2>Результаты автора по пяти вариантам</h2>
  <p class="note">Запись 08. Диапазон невязок охватывает все семь ступеней, включая расчёты без сходимости.</p>
  <div class="scroll" id="overview" tabindex="0"></div>
 </section>
 <details>
  <summary>Объёмы областей и относительные пульсовые изменения</summary>
  <p id="extraNote"></p><div id="extra" class="scroll" tabindex="0"></div>
 </details>
 <details id="gen" hidden><summary>GenFEM · отдельная серия автора, запись 08</summary>
  <p>Приведена медиана относительных изменений ρ за сердечный цикл, %. В этой серии нет исходных значений ρ для расчёта размерного Δρ. Метод усреднения отличается от основного.</p>
  <div id="genData"></div>
 </details>
 <details>
  <summary>Определения и ограничения сравнения</summary>
  <p>Запись 06 получена при расположении пояса на 1 см ниже отметки. Для 08 положение электродов подбирали по пятой ступени. Записи разделены на графике. Номер ступени не задаёт величину объёма вдоха.</p>
  <p>ρ — значение в точке линеаризации на опорном кадре. Медиана ρ за всю задержку даёт другую оценку. Сердечная область включает сердце и крупные сосуды. Свойства крови, миокарда и жировой ткани по отдельности здесь не определяли.</p>
  <p>Пульсовое Δρ соответствует разности «систола минус конец диастолы» при опорном ρ. Фазы выделены по сигналу ЭИТ. Для каждой области взята медиана приращений логарифма проводимости по парам фаз. Если она равна c, то Δρ = ρ · (exp(−c) − 1). Изменение ρ между ступенями вдоха имеет иной смысл.</p>
  <p>Базовая невязка равна отношению нормы разности измеренных и расчётных напряжений к норме измеренных напряжений. Пульсовая невязка — медиана относительных норм остатка по парам фаз с весами, обратными модулям опорных напряжений.</p>
  <p id="diffNote">Разница равна значению повтора за вычетом значения автора. Вычитание выполняется до округления. Для повторного расчёта доступен только вариант base. Совпадение оценок проверяет воспроизводимость расчёта. Независимая точность тканевых параметров не установлена.</p>
 </details>
 <footer>Источники — сводные таблицы расчётов ЭИТ. Обозначения вариантов соответствуют исходным таблицам.</footer>
</main>
<script>
"use strict";
const D = __DATA__;
const $ = id => document.getElementById(id);
const R="rho_ohm_m", P="delta_rho_ohm_m", V="volume_ml", S="swing_rho_pct";
const state={compare:!!D.replay,variant:"base",metric:R,region:"blood",step:0,byStep:false};
const conditions=Array.from({length:8},(_,i)=>i);
const label=i=>i?"08 · "+i:"06 · ФОЕ";
const fullLabel=i=>i?"08 · ступень "+i:"06 · ФОЕ";
const author=()=>D.author[state.compare?"base":state.variant];
const paired=()=>state.compare?[author(),D.replay]:[author()];
const names=()=>Object.keys(D.labels).filter(c=>author()[0].regions[c]);
function pressed(id,active){$(id).setAttribute("aria-pressed",String(active))}
function fmt(x,d=3,signed=false){
 if(x==null)return "—";
 const a=Math.abs(x);
 const n=a!==0 && (a<Math.pow(10,1-d)||a>=1e5)?a.toExponential(3):a.toFixed(d);
 return (x<0?"−":signed&&x>0?"+":"")+n.replace(".",",").replace("e-","e−");
}
const diff=(a,b)=>a==null||b==null?null:b-a;
const status=x=>x==null?'<span class="missing">Нет данных</span>':x?'<span class="ok">Да</span>':'<span class="bad">Нет</span>';
const count=frames=>frames.slice(1).filter(f=>f.converged===1).length+" / 7";
const range=(frames,k)=>{const a=frames.map(f=>f[k]);return fmt(Math.min(...a),2)+"–"+fmt(Math.max(...a),2)};
function stat(title,value,sub){
 return '<div class="stat"><span>'+title+'</span><b>'+value+'</b><span>'+sub+'</span></div>';
}
function summary(){
 const a=author(), out=[];
 if(state.compare){
  for(const k of [R,P]){
   let max=-1, at="";
   for(const i of conditions) for(const c of names()){
    const t=a[i].regions[c];
    if(!t.free)continue;
    const d=Math.abs(D.replay[i].regions[c][k]-t[k]);
    if(d>max){max=d;at=label(i)+" · "+D.labels[c].toLowerCase()}
   }
   out.push(stat("Макс. |разница| по "+(k===R?"ρ":"Δρ")+", Ом·м",fmt(max,6),max===0?"Все свободные области":at));
  }
  out.push(stat("Сходимость · автор",count(a),"08 · число ступеней"),stat("Сходимость · повтор",count(D.replay),"08 · число ступеней"));
 }else{
  out.push(stat("Свободные области",names().filter(c=>a[0].regions[c].free).length+" / "+names().filter(c=>!a[0].regions[c].derived).length,"выбранный вариант"),
   stat("Сходимость",count(a),"08 · число ступеней"),
   stat("Базовая невязка, %",range(a.slice(1),"gn_residual_pct"),"08 · все ступени"),
   stat("Пульсовая невязка, %",range(a.slice(1),"pulse_res_pct"),"08 · все ступени"));
 }
 $("summary").innerHTML=out.join("");
}
function plot(){
 const {metric:k,region:c,compare,step}=state;
 const t=author()[0].regions[c];
 const fixed=!t.free&&!t.derived;
 $("scopeNote").textContent=t.derived?"Лёгкие в целом. Проводимости до и после пульсового изменения усреднены по объёму. Отдельного подбора этого параметра не было.":c==="blood"?"Сердечная область включает сердце и крупные сосуды. Отдельные свойства крови и миокарда не определяли.":c==="background"?"Мягкие ткани включают жировую ткань. Отдельной оценки её свойств нет.":"";
 if((state.compare||state.variant==="base")&&c.startsWith("lungs_")) $("scopeNote").textContent+=" На ступенях 5–7 в передней области ρ превышает 30 Ом·м. Физиологическая точность этих оценок не установлена.";
 const title=(k===R?"ρ":"Δρ")+" · "+D.labels[c]+", Ом·м";
 $("chartTitle").textContent=title;
 const warning=paired().some(f=>f.some(q=>q.converged===0))?" Знак «!» указывает на отсутствие сходимости.":"";
 $("plotNote").textContent=(compare?"Разница = повтор − автор. Сводные максимумы рассчитаны по всем свободным областям 06 и 08.":"Выберите точку или ступень для просмотра значений.")+warning;
 const series=paired().map(frames=>frames.map(f=>f.regions[c][k]));
 const a=series[0], b=series[1];
 if(fixed && k===P){
  $("plot").innerHTML='<p class="notice">Для этой области ρ задано. Пульсовое Δρ не определяли.</p>';
  $("readout").innerHTML="<strong>"+fullLabel(step)+"</strong>ρ задано · "+fmt(author()[step].regions[c][R],4)+" Ом·м";
  return;
 }
 const current=["<strong>"+fullLabel(step)+" · кадр "+author()[step].frame+"</strong>",
  '<span class="a">Автор '+fmt(a[step],6,k===P)+'</span>'];
 if(compare)current.push('<span class="r">Повтор '+fmt(b[step],6,k===P)+'</span>',
                         "<span>Разница "+fmt(b[step]-a[step],6,true)+"</span>");
 if(paired().some(f=>f[step].converged===0))current.push('<span class="warn">Нет сходимости · см. невязки</span>');
 $("readout").innerHTML=current.join("");
 const W=Math.max(284,Math.floor($("plot").clientWidth)), narrow=W<520;
 const L=narrow?66:86, pitch=(W-L-8)/8.45, x=i=>L+(.5+i+(i ? .45 : 0))*pitch;
 const T=39, B=narrow?214:246, mid=B+88, H=compare?mid+64:B+14;
 const vals=series.flat(), lo=Math.min(...vals), hi=Math.max(...vals);
 const pad=Math.max((hi-lo)*.085,Math.abs(hi)*.005,1e-8);
 const raw=(hi-lo+2*pad)/5, power=10**Math.floor(Math.log10(raw));
 const unit=[1,2,2.5,5,10].find(r=>r>=raw/power)*power;
 const low=Math.floor((lo-pad)/unit), high=Math.ceil((hi+pad)/unit);
 const y=v=>B-(v/unit-low)*(B-T)/(high-low);
 const svg=[];
 function line(a,b,c,d,stroke,dash=""){
  svg.push(`<line x1="${a}" y1="${b}" x2="${c}" y2="${d}" stroke="${stroke}" stroke-dasharray="${dash||'none'}"/>`);
 }
 function text(x,y,value,anchor="middle",cl=""){
  svg.push(`<text x="${x}" y="${y}" class="${cl}" text-anchor="${anchor}">${value}</text>`);
 }
 function rect(x,y,width,height,fill,rx=0){
  svg.push(`<rect x="${x}" y="${y}" width="${width}" height="${height}" rx="${rx}" fill="${fill}"/>`);
 }
 const divider=L+1.225*pitch;
 rect(L,1,1.10*pitch,H-3,"#f1f5f8",6);
 rect(x(step)-pitch*.43,1,pitch*.86,H-3,"#e3f3ef",6);
 text(x(0),16,narrow?"06":"06 · ФОЕ","middle","tick");
 text((x(1)+x(7))/2,16,"08 · ступени вдоха","middle","tick");
 line(divider,1,divider,H-2,"#a8b8c5","4 4");
 for(let i=low;i<=high;i++){
  const yy=y(i*unit);
  text(L-8,yy+4,(i*unit).toFixed(Math.max(0,Math.min(8,1-Math.floor(Math.log10(unit))))).replace(/(\.\d*?)0+$/,"$1").replace(/\.$/,"").replace(".",",").replace("-","−"),"end");
  line(L,yy,W-7,yy,i===0?"#879aaa":"#dce4ea");
 }
 if(compare){
  const ds=b.map((v,i)=>v-a[i]), max=Math.max(...ds.map(Math.abs));
  const dy=v=>max?mid-v*40/max:mid;
  text(L-8,B+29,"Разница","end","tick");
  if(max){
   for(const sign of [1,-1]){
    const v=max*sign;
    text(L-8,dy(v)+4,fmt(v,narrow?2:4,true),"end");
    line(L,dy(v),W-7,dy(v),"#dce4ea","3 4");
   }
  }
  text(L-8,mid+4,"0","end");line(L,mid,W-7,mid,"#9baebc");
  ds.forEach((v,i)=>{
   const w=Math.min(24,pitch*.42);
   if(v)rect(x(i)-w/2,Math.min(mid,dy(v)),w,Math.abs(mid-dy(v)),"#397d81",2);
   else line(x(i)-5,mid,x(i)+5,mid,"#086760");
  });
 }
 // Первая точка каждой ломаной — ступень 1 записи 08. ФОЕ остаётся отдельной.
 series.forEach((values,j)=>{
  const ink=j?"#ba5118":"#125e92";
  const points=values.slice(1).map((v,n)=>x(n+1)+","+y(v)).join(" ");
  svg.push(`<polyline points="${points}" stroke="${ink}" stroke-width="2.4" stroke-dasharray="${j?"6 5":"none"}" fill="none" stroke-linejoin="round"/>`);
  values.forEach((v,i)=>{
   const xx=x(i), yy=y(v);
   svg.push(j?`<path d="M${xx} ${yy-7}l7 7 -7 7 -7 -7Z" stroke="${ink}" stroke-width="2" fill="none"/>`:
             `<circle cx="${xx}" cy="${yy}" r="4" fill="${ink}" stroke="white" stroke-width="1"/>`);
  });
 });
 for(const i of conditions){
  const warn=paired().some(f=>f[i].converged===0);
  text(x(i),32,(i?i:narrow?"ФОЕ":"")+(warn?" !":""),"middle","tick");
  const tip=fullLabel(i)+" · "+fmt(a[i],7,k===P)+(compare?" / "+fmt(b[i],7,k===P)+" · разница "+fmt(b[i]-a[i],7,true):"");
  svg.push(`<rect data-pick="${i}" x="${x(i)-pitch/2}" width="${pitch}" height="${H}" fill="transparent"><title>${tip}</title></rect>`);
 }
 $("plot").innerHTML=`<svg role="img" aria-label="${title}. 06 отдельно, 08 по ступеням." viewBox="0 0 ${W} ${H}">${svg.join("")}</svg>`;
}

function table(id,head,body,caption){
 $(id).innerHTML=`<table aria-label="${caption}"><thead>${head}</thead><tbody>${body}</tbody></table>`;
}
const selection=(attr,value,title)=>`<button class="link" data-${attr}="${value}">${title}</button>`;
const tr=(s,active=false)=>`<tr class="${active?"active":""}">${s}</tr>`;
const td=s=>"<td>"+s+"</td>";
const th=s=>'<th scope="row">'+s+'</th>';
function measurements(extra=false){
 const {compare,byStep,step,region}=state;
 const title=byStep?D.labels[region]+" · обе записи":fullLabel(step)+" · кадр "+author()[step].frame;
 const first=byStep?"Запись":"Область модели";
 const fields=extra?[[V,"Объём, мл",2],[S,"Δρ / ρ, %",4]]:[[R,"ρ, Ом·м",5],[P,"Δρ, Ом·м",6]];
 let head="<tr><th>"+first+"</th>"+fields.map(([,label])=>`<th colspan="${compare?3:1}">${label}</th>`).join("")+"</tr>";
 if(compare)head+=tr("<th></th>"+'<th class="a">Автор</th><th class="r">Повтор</th><th>Разница</th>'.repeat(2));
 const keys=byStep?conditions.map(i=>[i,region]):names().map(c=>[step,c]);
 const body=keys.map(([i,c])=>{
  const a=author()[i].regions[c], b=compare?D.replay[i].regions[c]:null;
  let row=th((byStep?selection("pick",i,label(i)):selection("area",c,D.labels[c]))+(a.derived?"<small>сводное значение</small>":!a.free?"<small>задано</small>":""));
  for(const [k,,d] of fields){
   row+=td(fmt(a[k],d,k===P||k===S));
   if(compare)row+=td(fmt(b[k],d,k===P||k===S))+'<td class="diff">'+fmt(diff(a[k],b[k]),d+1,true)+"</td>";
  }
  return tr(row,i===step&&c===region);
 }).join("");
 if(extra)$("extraNote").textContent=title+(compare?". Разница относительных изменений приведена в процентных пунктах.":".");
 else{
  $("tableTitle").textContent=title;
  $("tableNote").textContent=(compare?"Разница = повтор − автор. ":"Вариант "+state.variant+". ")+(byStep?"Выберите строку для перехода к ступени.":"Выберите область для построения графика.");
 }
 table(extra?"extra":"tissues",head,body,title);
}
function qualityTable(){
 const n=state.compare?2:1, frames=paired();
 let head='<tr><th>Запись</th><th>Кадр</th>'+["Пар фаз","Сходимость","Базовая, %","Пульсовая, %"].map((t,j)=>`<th colspan="${state.compare&&j>1?3:n}">${t}</th>`).join("")+"</tr>";
 const pairHead='<th class="a">Автор</th><th class="r">Повтор</th>';
 if(state.compare)head+=tr("<th></th><th></th>"+pairHead.repeat(2)+(pairHead+"<th>Разница, п. п.</th>").repeat(2));
 const body=conditions.map(i=>{
  let s=th(selection("pick",i,label(i)))+td(frames[0][i].frame);
  for(const k of ["beats","converged","gn_residual_pct","pulse_res_pct"]){
   for(const series of frames){
    const value=series[i][k];
    s+=td(k==="converged"?status(value):k==="beats"?value:fmt(value,3));
   }
   if(state.compare && k.endsWith("_pct"))s+='<td class="diff">'+fmt(frames[1][i][k]-frames[0][i][k],5,true)+'</td>';
  }
  return tr(s,i===state.step);
 }).join("");
 $("qualityNote").textContent=(state.compare?"Сравнение base":"Вариант "+state.variant)+" · Пульсовая невязка рассчитана с весами. Одна строка соответствует одному условию для всех областей.";
 table("quality",head,body,"Сходимость и невязка напряжений");
}
function authorTables(){
 table("overview",tr("<th>Вариант</th><th>Сходимость</th><th>Базовая, %</th><th>Пульсовая, %</th>"),
   Object.entries(D.author).map(([m,f])=>tr(th(selection("variant",m,m))+td(count(f))+
    td(range(f.slice(1),"gn_residual_pct"))+td(range(f.slice(1),"pulse_res_pct")),state.variant===m)).join(""),"Сравнение вариантов автора");
 $("genData").innerHTML=Object.entries(D.relative).map(([v,g])=>"<h3>"+v+"</h3><div class='scroll' tabindex='0'><table><thead>"+
  tr("<th>Ступень</th>"+conditions.slice(1).map(i=>"<th>"+i+"</th>").join(""))+"</thead><tbody>"+
  Object.entries(g).map(([c,values])=>tr(th(c)+values.map(n=>td(fmt(n,3,true))).join(""))).join("")+"</tbody></table></div>").join("");
}
function refresh(){
 $("variantLabel").hidden=state.compare;
 $("runLabel").hidden=$("timingNote").hidden=!(state.compare && D.sequential && D.solo);
 $("legendReplay").hidden=$("diffNote").hidden=!state.compare;
 $("allModels").hidden=state.compare;
 $("gen").hidden=state.compare||!Object.keys(D.relative).length;
 $("variant").value=state.variant;
 $("modelNote").textContent=state.compare?"Повтор выполнен только для base. Показаны исходный и повторный расчёты при одних и тех же опорных кадрах.":D.models[state.variant];
 for(const [id,b] of Object.entries({compare:state.compare,original:!state.compare,rho:state.metric===R,delta:state.metric===P,byRegion:!state.byStep,byStep:state.byStep}))pressed(id,b);
 if(!names().includes(state.region))state.region="blood";
 $("region").innerHTML=names().map(c=>`<option value="${c}">${D.labels[c]}</option>`).join("");
 $("region").value=state.region;
 for(const i of conditions)pressed("step"+i,state.step===i);
 summary();plot();measurements();measurements(true);qualityTable();
 if(!state.compare)authorTables();
}
$("steps").innerHTML=conditions.map(i=>`<button id="step${i}" data-pick="${i}" aria-label="${fullLabel(i)}">${i?"<span>08 · </span>"+i:"<span>06 · </span>ФОЕ"}</button>`).join("");
$("variant").innerHTML=Object.keys(D.models).map(m=>"<option>"+m+"</option>").join("");
$("compare").hidden=!D.replay;
$("absent").hidden=!!D.replay;
$("compare").onclick=()=>{state.compare=true;refresh()};
$("original").onclick=()=>{state.compare=false;refresh()};
$("region").onchange=e=>{state.region=e.target.value;refresh()};
$("run").onchange=e=>{D.replay=D[e.target.value];refresh()};
$("variant").onchange=e=>{state.variant=e.target.value;refresh()};
$("rho").onclick=()=>{state.metric=R;refresh()};
$("delta").onclick=()=>{state.metric=P;refresh()};
$("byRegion").onclick=()=>{state.byStep=false;refresh()};
$("byStep").onclick=()=>{state.byStep=true;refresh()};
document.addEventListener("click",e=>{
 const hit=e.target.closest("[data-pick],[data-area],[data-variant]");
 if(!hit)return;
 const d=hit.dataset;
 if(d.pick!==undefined)state.step=Number(d.pick);
 if(d.area)state.region=d.area;
 if(d.variant)state.variant=d.variant;
 refresh();
 if(hit.classList.contains("link"))$("chartTitle").scrollIntoView({block:"start"});
});
window.addEventListener("resize",plot);
refresh();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
