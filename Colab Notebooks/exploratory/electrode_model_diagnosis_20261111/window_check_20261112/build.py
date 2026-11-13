"""Package the read-only window audit, preserving prior annotations and estimates."""
import base64
import csv
import hashlib
import html
import json
import sys
import zipfile
from pathlib import Path
from bs4 import BeautifulSoup
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import ROOT,WORK,read,write,sha
LOCAL=WORK/HERE.name
NAME="Проверка_окон_Scorpion.html"

FINDINGS={
"SCV2-N-001":("Крупный переход не захвачен","Окно 21–32 с находится после подъёма около 16–19 с и до возобновления крупных колебаний около 35–36 с. Небольшой спад уровня продолжается и внутри окна."),
"SCV2-N-003":("Крупный переход не захвачен","Окно 21–27 с расположено между основным подъёмом и последующим спадом около 30–31 с. Канал 1 отключён; дыхательную форму здесь оцениваем по боковому каналу 2."),
"SCV2-N-005":("Крупный переход не захвачен; уровень меняется","Окно 21–29 с находится после основного подъёма и до спада около 32–33 с. Боковой уровень медленно снижается, хотя форма пульсовых циклов хорошо повторяется."),
"SCV2-N-006":("60 мм: крупный переход вне окна, плохая повторяемость внутри","В окне 20–25 с уже нет основного подъёма; последующий крупный спад начинается около 29 с. Медленное снижение и нерегулярные колебания бокового сигнала сохраняются в середине окна. Сужение до 21–24 с не исправляет пульсовую форму."),
"SCV2-N-007":("60 мм: крупный переход вне окна, плохая повторяемость внутри","Окно 24–31 с отделено от подъёма около 18–22 с и последующего спада около 33–35 с. На ТТРКГ видна повторяющаяся пульсовая форма; боковые колебания плохо повторяются и после сужения до 25–30 с."),
"SCV2-N-008":("60 мм: крупный переход вне окна, плохая повторяемость внутри","Окно 22–31 с лежит после подъёма около 16–20 с и до крупного спада около 33–35 с. В боковом сигнале сохраняются нерегулярные колебания. Сужение до 23–30 или 24–29 с не даёт устойчивой формы."),
"SCV2-G-002":("Не подтверждено стационарное плато","В окне 30–40 с оба уровня выраженно снижаются. Возобновление крупных циклов видно позже, около 44–45 с, но внутри окна нельзя отделить медленный выдох от релаксации уровня без независимой дыхательной записи."),
"SCV2-G-003":("Левая граница включает окончание перехода","Окно начинается в 29 с, когда ТТРКГ ещё выходит на новый уровень, а боковой сигнал проходит переходный максимум и спад примерно до 31 с. Это не соответствует прежнему диапазону окончания перехода 21–27 с. Проверка 32–44 с приведена отдельно, без замены исходного расчёта."),
"SCV2-G-004":("Крупный переход не захвачен; небольшой спад уровня","Окно 27–37 с находится после основного подъёма и до выраженного спада около 40–42 с. Слабое монотонное изменение уровня остаётся внутри окна."),
"SCV2-G-005":("Не подтверждено стационарное плато","Окно 28–38 с отделено от крупного подъёма ТТРКГ. При этом вертикальный боковой уровень заметно повышается внутри окна примерно в 31–35 с. Крупные циклы начинаются позже; причина внутреннего изменения не установлена."),
"SCV2-G-006":("Крест 140 мм: крупные циклы вне окна","В окне 31–41 с нет выраженного начала последующих циклов около 46–47 с. Горизонтальный сигнал относительно устойчив, вертикальный продолжает повышаться. Отсутствие ТТРКГ ограничивает независимую проверку дыхательной фазы."),
"SCV2-G-007":("Не подтверждено стационарное плато","После подъёма около 25–27 с оба уровня снижаются почти всё окно 31–44 с. Крупный последующий переход виден около 47–48 с, но возможное медленное изменение дыхательного состояния внутри окна не исключено."),
"SCV2-G-008":("Крупные циклы вне окна; сохраняется дрейф","В окне 30–39 с нет нового крупного подъёма или спада, сопоставимого с переходами протокола. Оба уровня постепенно снижаются. Следующие выраженные колебания появляются после окна."),
"SCV2-G-009":("Крупные циклы вне окна; сохраняется дрейф","Окно 30–40 с отделено от основного подъёма около 24–26 с и последующего спада около 44–45 с. Боковой уровень заметно снижается, поэтому это не постоянная база."),
"SCV2-G-010":("60 мм: дрейф и плохая повторяемость бокового пульса","Окно 30–46 с отделено от основного подъёма и крупных последующих циклов. Боковой уровень растёт, ТТРКГ снижается. Корреляция боковых циклов около нуля и при сужении до 32–44 с; одной заменой границ проблема не устраняется."),
"SCV2-G-011":("Крест 60 мм: точная граница не подтверждена","Окно 31–42 с находится между видимыми крупными изменениями, но оба канала сильно зашумлены и медленно меняются. Надёжной пульсовой ЭКГ-опоры нет. Уверенно подтвердить неизменное дыхательное состояние по этой записи нельзя.")
}
INTRO=[
"Проверены все 16 файлов Scorpion, вошедшие в текущие графики Ника и Георгия: 18 измерительных направлений с учётом двух каналов крестовых записей. Исходные TXT прочитаны заново и поотсчётно сопоставлены с использованными массивами BEI и ЭКГ. Воспроизведены базовые медианы и каждый ранее использованный пульсовой цикл.",
"У Ника три окна 60 мм не включают очевидных крупных переходов: 20–25, 24–31 и 22–31 с. Однако их боковые сигналы плохо повторяются в середине окон. Отсечение ещё одной секунды с каждого края почти не меняет эту картину.",
"У Георгия запись 140 мм с ТТРКГ 2×2 (G-003) начинается слишком рано: в 29 с ещё виден переход на предполагаемую задержку. Кроме того, в ряде окон есть выраженный дрейф. На 60 мм (G-010) боковой пульс также плохо повторяется после сужения окна.",
"Итог ограничен формой импеданса: отсутствие крупного перехода не доказывает задержку на неизменной глубине вдоха. Датчика потока воздуха и зарегистрированных команд дыхания в этих файлах нет. Медленный выдох, релаксацию и иные причины дрейфа по двум BEI однозначно не разделить."
]
METHOD=[
"Зелёная область — точное окно, ранее использованное для базовой медианы Z₀. Чередующиеся синие отрезки внизу увеличенного графика — полные QRS–QRS циклы, реально вошедшие в пульсовой ансамбль. При отсутствии пригодной ЭКГ таких отрезков нет.",
"Жёлтая и красная области — прежние диапазоны неопределённости дыхательных переходов. Они показывают сохранённую разметку, а не измеренные события и не итог настоящей проверки. На G-003 штриховкой дополнительно отмечен спорный участок 29–31 с.",
"Серая линия — все исходные отсчёты BEI в омах, без вычитания тренда и подбора масштаба. Оранжевая линия — сохранённая медленная составляющая: Butterworth четвёртого порядка, 0,5 Гц, прямая и обратная фильтрация. Сглаживание может размывать края, поэтому вывод сверяется с исходной кривой.",
"Частота отсчётов: Георгий G-005/G-006 — 400 Гц, остальные рассмотренные записи — 1000 Гц. Сохранённая поправка частоты применена и к окнам, и к меткам циклов. Время отсчитывается от первого отсчёта каждого файла.",
"Для проверки влияния краёв каждое окно дополнительно сужено на 1 и 2 с с обеих сторон. Фильтрованный сигнал и QRS-метки оставлены прежними; повторно отбирались только полные циклы. Это проверка включения краевых циклов, а не независимая проверка фильтра или новое принятие дыхательной разметки.",
"Дрейф оценён как медиана исходного BEI за последнюю секунду окна минус медиана за первую секунду, в омах. Повторяемость — медиана коэффициентов Пирсона между всеми парами фазово нормированных циклов; коэффициент безразмерен. При менее двух циклах он не определён. Отдельный порог физиологической пригодности не назначался.",
"Первичные файлы, дыхательная разметка, частоты и прежние оценки ρ/Δρ не изменены. Более позднее начало G-003, 32–44 с, рассчитано только как диагностический вариант. Точную физиологическую границу и новые рабочие окна эта проверка автоматически не утверждает."
]

CSS="""
*{box-sizing:border-box}body{margin:0;background:#edf0f2;color:#182028;font:11pt/1.4 Arial,sans-serif}
.toolbar{position:sticky;top:0;background:white;border-bottom:1px solid #b4c0c7;padding:10px;z-index:4;display:flex;gap:10px;flex-wrap:wrap}
button,.toolbar a{font:inherit;font-size:10pt;color:#164f70;background:white;border:1px solid #b4c0c7;padding:6px 10px;text-decoration:none;cursor:pointer}
section{max-width:940px;padding:30px 34px;margin:22px auto;background:white;scroll-margin-top:70px}
h1{font-size:23pt;line-height:1.2;margin:0 0 16px}h2{font-size:16pt;line-height:1.2;margin:0 0 12px}h3{font-size:12pt}
p{margin:0 0 12px}.status{border-left:3px solid #b65f25;padding-left:12px}
img{width:100%;height:auto;display:block}.caption,.source{font-size:9pt;line-height:1.3}.source{overflow-wrap:anywhere;color:#52616c}
.toc{columns:2}.toc a{display:block;color:#164f70;margin:0 0 7px;font-size:10pt}
details{margin:18px 0}summary{color:#164f70;cursor:pointer}table{border-collapse:collapse;font-size:9pt;width:100%;margin-top:12px}
th,td{border:1px solid #bcc7ce;padding:5px;text-align:left;vertical-align:top}th{background:#eff4f7}
.record p{font-size:10pt}.actions{margin-top:12px}
@page{size:A4 portrait;margin:12mm}
@media print{
 body{background:white;font-size:10pt;line-height:1.3}.toolbar,.toc,.actions{display:none!important}
 section{margin:0;padding:0;width:186mm;max-width:none;break-after:page}
 h1{font-size:18pt}h2{font-size:14pt}img{max-height:210mm;object-fit:contain}
 .record h2{display:none}.record .status{font-size:9pt;margin-bottom:2mm}.record .caption{font-size:8pt;margin-top:2mm}
 body[data-print="single"] section:not(.selected){display:none}
 body[data-print="figures"] .text-only{display:none}
 table{font-size:8pt}tr{break-inside:avoid}.source{font-size:7.5pt}
}
"""
JS="""
function printScope(scope,id){document.querySelectorAll('.selected').forEach(x=>x.classList.remove('selected'));if(id)document.getElementById(id).classList.add('selected');document.body.dataset.print=scope;window.print();}
window.addEventListener('afterprint',()=>{document.body.removeAttribute('data-print');document.querySelectorAll('.selected').forEach(x=>x.classList.remove('selected'));});
"""
def esc(s):return html.escape(str(s),quote=True)
def fmt(v):
    if v in ("",None):return "—"
    return f"{float(v):.4g}".replace(".",",").replace("-","−")
def csvrows(name):
    with (HERE/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def image(name,title):
    p=HERE/(name+".png")
    return '<img src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode("ascii")+'" alt="'+esc(title)+'">'
def table(headers,rows):
    return "<table><thead><tr>"+"".join("<th>"+esc(h)+"</th>" for h in headers)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+esc(v)+"</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table>"

def build():
    index=read(LOCAL/"index.local.json")
    assert index["slow_lowpass_hz"]==.5
    records=index["records"];metrics=csvrows("window_metrics.csv");trims=csvrows("inner_window_check.csv")
    gtest=csvrows("georg003_later_start.csv")
    chunks=['<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
      '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'; script-src \'unsafe-inline\'">',
      '<title>Scorpion: проверка использованных окон задержки</title><style>'+CSS+'</style></head><body>',
      '<nav class="toolbar"><button onclick="printScope(\'all\')">Печатать всё</button><button onclick="printScope(\'figures\')">Только графики</button><a href="#nik60">Ник: 60 мм</a><a href="#SCV2-G-003">Георгий: спорная граница</a><a href="#contents">Содержание</a></nav>',
      '<section id="contents" class="text-only"><h1>Scorpion: проверка использованных окон задержки</h1><p>Ник и Георгий · 12 ноября 2026 года</p>']
    chunks += ["<p>"+esc(p)+"</p>" for p in INTRO]
    chunks.append('<div class="toc"><a href="#methods">Как читать графики и что проверено</a><a href="#window-table">Точные окна и показатели</a><a href="#trim-check">Проверка исключением краёв</a>')
    for r in records:
        lo,hi=r["window_s"];chunks.append('<a href="#'+r["id"]+'">'+esc(r["id"]+" · "+str(r["size_mm"])+" мм · "+fmt(lo)+"–"+fmt(hi)+" с")+'</a>')
    chunks.append('</div></section><section class="text-only" id="methods"><h2>Что показано на исходных сигналах</h2>')
    chunks += ["<p>"+esc(p)+"</p>" for p in METHOD]
    chunks.append('</section><section id="nik60"><h2>Ник, 60 мм: все три использованных окна</h2>'+image("nik60_windows","Ник, 60 мм: оба исходных канала и использованные окна"))
    chunks.append('<p class="caption">Зелёным выделены окна 20–25, 24–31 и 22–31 с. Оранжевые и красные области относятся к прежней кандидатной разметке. Основные подъёмы и последующие крупные спады находятся вне выбранных окон. На боковом канале нерегулярные колебания присутствуют и в середине задержки.</p></section>')
    chunks.append('<section id="trim-check"><h2>Исключение краёв не восстанавливает пульсовую форму</h2>'+image("trimmed_pulse_comparison","Исходные и суженные окна: три записи Ника и 60 мм Георгия"))
    chunks.append('<p class="caption">Слева — ранее использованное окно; справа — на 1 с короче с каждого края. Тонкие линии — отдельные циклы, толстая — медиана. n — число циклов; r — медиана парных корреляций. Сигнал отфильтрован в прежней полосе 0,7–12 Гц. Слабая повторяемость сохраняется; число циклов при сужении уменьшается.</p></section>')
    chunks.append('<section id="window-table" class="text-only"><h2>Окна, дрейф и повторяемость</h2><p>Все окна по прежней разметке отступают от диапазонов переходов на 2 с. Эта арифметическая проверка не подтверждает правильность самих границ.</p>')
    chunks.append('<details><summary>Все 18 измерительных направлений: точные окна и показатели</summary>'+table(
      ["Запись / канал","Размер, мм","Окно, с","Изменение уровня, Ом","Число циклов","Корреляция"],
      [[r["record_id"]+" / "+r["channel"],r["size_mm"],fmt(r["window_start_s"])+"–"+fmt(r["window_end_s"]),
        fmt(r["last_minus_first_second_ohm"]),r["retained_cycles"],fmt(r["median_cycle_correlation"])] for r in metrics])+'</details>')
    chunks.append('<details><summary>Проверка сужением на 1 и 2 с с каждого края</summary>'+table(
      ["Запись / канал","Убрано с края, с","Новое окно, с","Циклы","Корреляция","Размах, мОм"],
      [[r["record_id"]+" / "+r["channel"],r["trim_each_edge_s"],fmt(r["start_s"])+"–"+fmt(r["end_s"]),
        r["n_cycles"],fmt(r["median_cycle_correlation"]),fmt(r["median_cycle_ptp_mOhm"])] for r in trims])+'</details>')
    chunks.append('<h3>Георгий G-003: более позднее начало</h3><p>Окно 32–44 с рассмотрено как диагностический вариант, исключающий видимый переход 29–31 с. Это не утверждённая новая разметка. Сходство итоговых медиан не отменяет нарушения исходного правила отбора.</p>')
    chunks.append('<details><summary>G-003: сравнение 29–44 и 32–44 с</summary>'+table(
      ["Окно, с","Z₀, Ом","Циклы","Корреляция","Пульсовой размах, мОм"],
      [[fmt(r["start_s"])+"–"+fmt(r["end_s"]),fmt(r["median_Z_ohm"]),r["n_cycles"],
        fmt(r["median_cycle_correlation"]),fmt(r["median_cycle_ptp_mOhm"])] for r in gtest])+'</details></section>')
    for r in records:
        rid=r["id"];title,body=FINDINGS[rid]
        chunks.append('<section class="record" id="'+rid+'"><h2>'+esc(rid+" · "+title)+'</h2><p class="status">'+esc(body)+'</p>'+image(rid,rid+" — исходные сигналы и использованное окно"))
        chunks.append('<p class="caption">Верхние два графика — полная запись, нижние — увеличение выбранного участка. Зелёный: использованное окно. Жёлтый/красный: прежние неопределённые переходы. Синие отрезки: использованные циклы. Серая линия: исходный BEI; оранжевая: медленная составляющая.</p>')
        chunks.append('<p class="source">Файл: '+esc(r["source_name"])+' · SHA-256: '+r["source_hash"]+'</p><div class="actions"><button onclick="printScope(\'single\',\''+rid+'\')">Печатать эту запись</button></div></section>')
    chunks.append('<script>'+JS+'</script></body></html>')
    (HERE/NAME).write_text("\n".join(chunks),encoding="utf-8")
    md=["# Scorpion: проверка использованных окон задержки","","12.11.2026",""]
    for p in INTRO+METHOD:md += [p,""]
    md += ["![Ник, 60 мм](nik60_windows.png)","","![Проверка сужением](trimmed_pulse_comparison.png)",""]
    for r in records:
        rid=r["id"];t,b=FINDINGS[rid];md += ["## "+rid+" · "+t,"",b,"",f"![{rid}]({rid}.png)",""]
    (HERE/"README.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    review=[dict(record_id=r["id"],status=FINDINGS[r["id"]][0],finding=FINDINGS[r["id"]][1],
                 original_window_s=r["window_s"],annotations_changed=False) for r in records]
    write(HERE/"findings.json",dict(status="visual_signal_review_not_physiological_confirmation",records=review))
    with zipfile.ZipFile(HERE/"Графики_PNG_SVG.zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(HERE.iterdir()):
            if p.suffix in (".png",".svg",".csv") or p.name=="README.md":z.write(p,p.name)
    verify(index)

def verify(index):
    soup=BeautifulSoup((HERE/NAME).read_text(encoding="utf-8"),"html.parser")
    assert len(soup.select("section.record"))==16 and len(soup.select("img"))==18
    assert not soup.select("script[src],link[href],iframe")
    for table in soup.select("table"):
        parent=table.find_parent("details");assert parent is not None and not parent.has_attr("open")
    for im in soup.select("img"):
        assert im["src"].startswith("data:image/png;base64,")
        base64.b64decode(im["src"].split(",",1)[1],validate=True)
    ids={e["id"] for e in soup.select("[id]")}
    for a in soup.select("a[href]"):assert a["href"][1:] in ids and a["href"].startswith("#")
    for p in HERE.glob("*.png"):
        with Image.open(p) as im:
            assert im.width>1000 and all(abs(v-300)<.1 for v in im.info["dpi"]);im.verify()
    for src in index["sources"]:assert sha(ROOT/src["path"])==src["sha256"],src["path"]
    assert index["producer_sha256"]==sha(HERE.parent/"window_check.py")
    for name in ["window_metrics.csv","inner_window_check.csv","georg003_later_start.csv","used_cycles.csv"]:assert csvrows(name)
    for r in csvrows("window_metrics.csv"):
        assert float(r["margin_after_old_transition_s"])==2 and float(r["margin_before_old_exit_s"])==2
    with zipfile.ZipFile(HERE/"Графики_PNG_SVG.zip") as z:assert z.testzip() is None
    report=dict(source_recordings=16,used_directions=18,figures=18,
       source_TXT_BEI_and_ECG_arrays_verified=True,all_original_cycles_and_baselines_reproduced=True,
       original_source_hashes_unchanged=len(index["sources"]),all_images_embedded=True,PNG_dpi=300,
       original_annotations_changed=False,tissue_estimates_changed=False,
       physiological_breath_hold_confirmed=False,visual_transition_overlap_flag="SCV2-G-003, start 29 s",
       poor_60mm_repeatability_after_trimming=["SCV2-N-006","SCV2-N-007","SCV2-N-008","SCV2-G-010"],
       browser_print_render_verified=False,
       visual_review="Both channels of all 16 full traces reviewed; detailed plots checked for flagged cases.")
    write(HERE/"verification.json",report)
    files=[p for p in HERE.iterdir() if p.is_file() and p.name!="artifact_manifest.json"]
    write(HERE/"artifact_manifest.json",dict(files=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)]))
    print(json.dumps(report,ensure_ascii=False));print("HTML MiB",round((HERE/NAME).stat().st_size/1048576,2))

if __name__=="__main__":build()
