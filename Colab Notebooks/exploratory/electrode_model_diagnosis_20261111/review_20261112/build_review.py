"""Audit and formula supplement from frozen outputs; no numerical model is run."""
import base64
import csv
import hashlib
import html
import importlib.util
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter
import numpy as np
from bs4 import BeautifulSoup

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent
sys.path.insert(0,str(SOURCE))
from common import ROOT,WORK,BACK,BACK_SUBDIR
spec=importlib.util.spec_from_file_location("review_content",HERE/"content.py")
content=importlib.util.module_from_spec(spec)
spec.loader.exec_module(content)
AUDIT,CARDS=content.AUDIT,content.CARDS
ASSETS=HERE/"assets"
NAME="Критическая_проверка_и_формулы.html"
TITLE="Проверка полноты исследования и формулы расчёта"
SOURCES=set()
PEOPLE={"nik":"Ник","georg":"Георгий"}
SERIES={"bmstu":"МГТУ / реокардиомонитор","scorpion":"Scorpion"}
TISSUES=["soft_background","lung","bone","heart","fat"]
LABELS=["Мягкие\nткани","Лёгкие","Кость","Сердце","Жир"]
GROUPS=[("bmstu","nik"),("bmstu","georg"),("scorpion","nik"),("scorpion","georg")]
METHODS={
 "full_FEM_separate":"FEM: мягкие ткани, лёгкие, жир раздельно",
 "full_FEM_merged":"FEM: мягкие ткани и жир объединены",
 "full_FEM_five":"FEM: пять свободных параметров",
 "full_flat":"Плоская: два свободных параметра",
 "sequential_flat_rho60_CT":"60 мм по КТ → плоская",
 "sequential_FEM_fat_fixed_rho60_CT":"60 мм по КТ → FEM, жир задан",
 "sequential_FEM_fat_merged_rho60_CT":"60 мм по КТ → FEM, жир объединён",
 "sequential_flat_rho60_flat":"60 мм по плоской → плоская",
 "sequential_FEM_fat_fixed_rho60_flat":"60 мм по плоской → FEM, жир задан",
 "sequential_FEM_fat_merged_rho60_flat":"60 мм по плоской → FEM, жир объединён",
}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
 "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"path",
 "axes.titlesize":10,"xtick.labelsize":9,"ytick.labelsize":9,
 "legend.fontsize":9,"savefig.facecolor":"white"})

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def esc(s):return html.escape(str(s),quote=True)
def fmt(x):
    if x in ("",None):return "—"
    return f"{float(x):.4g}".replace(".",",").replace("-","−")
def rows(name):
    p=SOURCE/name;SOURCES.add(p)
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def read(p):
    SOURCES.add(p);return json.loads(p.read_text(encoding="utf-8-sig"))
def uri(p):return "data:image/svg+xml;base64,"+base64.b64encode(p.read_bytes()).decode("ascii")
def save(fig,key):
    fig.savefig(ASSETS/(key+".svg"),bbox_inches="tight",pad_inches=.1)
    fig.savefig(ASSETS/(key+".png"),dpi=300,bbox_inches="tight",pad_inches=.1)
    plt.close(fig)

def back_figures():
    result=[]
    for subject in PEOPLE:
        data={stage:read(BACK/subject/BACK_SUBDIR[subject]/(stage+".local.json"))["rows"]
              for stage in ("base","pulse_plus","pulse_minus")}
        fits=read(WORK/(subject+"_uniform_comparison.local.json"))["results"]
        fig,axes=plt.subplots(2,2,figsize=(7.1,5.3),sharex=True,layout="constrained")
        for col,side in enumerate(("right","left")):
            rr={s:sorted([r for r in rr if r["side"]==side and r["size_mm"]>=60],
                         key=lambda r:r["size_mm"]) for s,rr in data.items()}
            sizes=[r["size_mm"] for r in rr["base"]]
            fit=next(r for r in fits if r["side"]==side and r["condition"]=="cem" and r["h_rule"]=="plane_size_h")["fits"]
            axes[0,col].plot(sizes,[r["Z_ohm"] for r in rr["base"]],"o-",color="#195e83",label="КТ / FEM")
            axes[0,col].plot(sizes,fit["base"]["predicted"],"s--",ms=4,color="#b5571e",label="Подбор плоской")
            dz=np.array([r["Z_ohm"] for r in rr["pulse_plus"]])-np.array([r["Z_ohm"] for r in rr["pulse_minus"]])
            flat=np.array(fit["pulse_plus"]["predicted"])-np.array(fit["pulse_minus"]["predicted"])
            axes[1,col].plot(sizes,1000*dz,"o-",color="#195e83")
            axes[1,col].plot(sizes,1000*flat,"s--",ms=4,color="#b5571e")
            axes[0,col].set_title("Спина "+("справа" if side=="right" else "слева"))
            axes[1,col].set_xlabel("Размер L, мм")
            for ax in axes[:,col]:
                ax.grid(alpha=.25);ax.set_xticks([60,80,100,120,140])
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:fmt(v)))
        axes[0,0].set_ylabel("Базовый Z, Ом")
        axes[1,0].set_ylabel("Знаковый ΔZ⁺⁻, мОм")
        axes[0,0].legend()
        key="back_signals_"+subject;save(fig,key)
        result.append(dict(key=key,title=f"{PEOPLE[subject]}: рассчитанные сигналы на спине",
          caption="Базовый сигнал и разность двух заданных состояний на одной геометрии. "
          "Сплошные линии — сохранённый КТ/FEM-расчёт. Пунктир — сигналы после отдельного "
          "подбора двух ρ плоской модели в каждом состоянии; h взято по медиане лучей "
          "для каждого размера в плоскости электродов. Близость линий не означает "
          "правильность восстановленных тканей. Это вычислительный опыт, не запись пульса.",
          source="back_placements_20261111: base/pulse_plus/pulse_minus; *_uniform_comparison.local.json"))
    return result

def five_figures(tissues,comparisons):
    result=[]
    for pulse in (False,True):
        fig,axes=plt.subplots(2,2,figsize=(7.1,6.0),layout="constrained",sharey=True)
        for ax,(series,subject) in zip(axes.flat,GROUPS):
            subset=[r for r in tissues if r["series"]==series and r["subject"]==subject and r["method"]=="full_FEM_five"]
            rr=[next(r for r in subset if r["tissue"]==t) for t in TISSUES]
            check=next(r for r in comparisons if r["series"]==series and r["subject"]==subject and r["method"]=="full_FEM_five")
            vals=[float(r["delta_peak_to_peak_ohm_m" if pulse else "rho_ohm_m"]) for r in rr]
            x=np.arange(5);ax.scatter(x,vals,s=40,color="#195e83",zorder=3)
            for i,v in enumerate(vals):
                if not pulse and (v<.10001 or v>99.999):
                    ax.scatter([i],[v],marker="x",s=85,color="#b02f2f",zorder=4)
                label=f"{v:.3g}".replace(".",",").replace("e+0","e").replace("e-0","e−")
                ax.annotate(label,(i,v),xytext=(0,7),textcoords="offset points",ha="center",fontsize=8)
            status="Ранг 3 из 5; решение не единственно" if subject=="nik" and series=="scorpion" else "База на границе; Δρ вне пределов"
            ax.set_title(PEOPLE[subject]+" · "+("МГТУ" if series=="bmstu" else "Scorpion")+"\n"+status,fontsize=9)
            ax.set_xticks(x,LABELS);ax.set_xlim(-.55,4.55)
            ax.set_yscale("log");ax.grid(axis="y",alpha=.25)
            if not pulse:
                ax.set_ylim(.06,230)
                ax.axhline(.1,ls=":",lw=.8,color="#b02f2f")
                ax.axhline(100,ls=":",lw=.8,color="#b02f2f")
            else:ax.set_ylim(.0001,1e8)
        for ax in axes[:,0]:ax.set_ylabel(("Размах δρ" if pulse else "Базовое ρ")+", Ом·м")
        key="five_free_"+("pulse" if pulse else "base");save(fig,key)
        result.append(dict(key=key,title="Пять свободных тканей: "+("пульсовые размахи" if pulse else "базовые кандидаты"),
          caption=("Размах локально восстановленной кривой каждой ткани. "
          "Большие значения — проявление неустойчивого или неприемлемого решения, "
          "не оценка физиологической нормы. У Ника/Scorpion дополнительно ненадёжен пульсовый вход 60 мм."
          if pulse else
          "Показаны все пять параметров диагностической инверсии. Красный крест — техническая "
          "граница 0,1 или 100 Ом·м. Три решения граничные; четвёртое имеет лишь три независимых "
          "наблюдения на пять неизвестных. Ни одно не подтверждает свойства всех тканей.")
          +" Вертикальная шкала логарифмическая. Мягкие ткани показаны без отдельно выделенного жира.",
          source="tissue_estimates_and_pulses.csv; inverse_method_comparison.csv"))
    return result

CSS=r"""
.review-supplement{font-family:Arial,"DejaVu Sans",sans-serif;color:#171b20;line-height:1.4;font-size:11pt}
.review-page,.formula-card{max-width:900px;margin:22px auto;padding:30px 36px;background:white;scroll-margin-top:90px}
.review-supplement h2{font-size:19pt;line-height:1.2;margin:0 0 14px}
.review-supplement h3{font-size:13pt;line-height:1.25;margin:0 0 9px}
.review-supplement p{margin:0 0 12px}.review-status{color:#813b12;font-weight:bold}
.audit-item{margin:20px 0;border-top:1px solid #d0d7dd;padding-top:14px;break-inside:avoid}
.review-source{font-size:8.3pt;color:#4a535c;overflow-wrap:anywhere}
.review-toc{columns:2;column-gap:24px}.review-toc a{display:block;margin:0 0 7px;color:#174c69;font-size:10pt;text-decoration:none;break-inside:avoid}
.review-equation{margin:14px 0;break-inside:avoid}.review-equation img{display:block;max-width:100%;height:auto}
.formula-defs{padding-left:22px;margin:16px 0}.formula-defs li{margin-bottom:8px}
.review-figure{margin:0;break-inside:avoid}.review-figure img{display:block;width:100%;height:auto}
.review-figure figcaption{font-size:9.5pt;line-height:1.35;margin-top:12px}
.review-supplement details{margin:16px 0}.review-supplement summary{cursor:pointer;color:#174c69;font-weight:bold}
.review-table-wrap{overflow-x:auto}.review-supplement table{border-collapse:collapse;font-size:8.3pt;min-width:710px;width:100%;margin-top:12px}
.review-supplement th,.review-supplement td{border:1px solid #b9c3ca;padding:5px;vertical-align:top;text-align:left}
.review-supplement th{background:#eef3f6}.review-note{border-left:3px solid #b76518;padding-left:12px}
@media(max-width:700px){.review-page,.formula-card{padding:22px 16px;margin:10px 0}.review-toc{columns:1}}
@media print{
 .review-page,.formula-card{max-width:none;width:186mm;margin:0;padding:0;box-shadow:none;break-after:page;page-break-after:always}
 .review-supplement{font-size:10.5pt;line-height:1.32}.review-supplement h2{font-size:16pt}.review-supplement h3{font-size:12pt}
 .review-nav{display:none}.review-equation{margin:3mm 0}.formula-defs li{margin-bottom:2mm}
 .review-figure img{max-height:170mm;object-fit:contain}
 .review-supplement table{min-width:0;font-size:7.4pt}.review-supplement tr{break-inside:avoid}
 .review-supplement:last-child .formula-card:last-child{break-after:auto}
 body[data-print="main"] .review-supplement,body[data-print="figures"] .review-nonfigure,
 body[data-print="single"] .review-supplement,body[data-print="methods"] .sheet{display:none!important}
}
"""

OVERVIEW=[
 "Не все поставленные задачи решены. Вычислительная часть содержит полезные отрицательные результаты, "
 "но надёжные значения базовых ρ и пульсовых Δρ всех тканей и обоснованный выбор двух сборок пока не получены.",
 "В раздельной модели мягкие ткани не включают отдельно выделенную жировую ткань. "
 "Объединение этих областей рассматривается как гипотеза упрощения обратного расчёта.",
 "Есть 37 записей и направлений измерения, 350 коэффициентов чувствительности, 40 вариантов обратной задачи "
 "и контролируемые сравнения моделей. У 26 из 40 базовых решений достигнуты технические границы. "
 "Численный контроль заданной модели не превращает эти кандидаты в валидированные тканевые свойства.",
 "При этой проверке расчёты тканей не повторялись. Из сохранённых результатов добавлены графики сигналов "
 "на спине и пяти свободных тканевых параметров, раскрыты все 40 вариантов и 31 группа формул. "
 "Формулы отделяют использованный расчёт от ещё не выполненной оценки неопределённости и выбора пары.",
]
NEXT=[
 "Сначала зафиксировать пригодные измерительные входы. Для Scorpion Ника отдельно разобраться с "
 "неповторяемым сигналом 60 мм; текущая проверка не даёт оснований менять его частоту на 400 Гц.",
 "Задать допустимую ошибку ρ и Δρ, диапазоны изменений остальных тканей и уровень шума. "
 "Без этих условий нельзя принять объединение жира или подстановку 60 мм и выбрать пару сборок.",
 "На индивидуальной модели с известными заданными свойствами проверить каждый способ обратного расчёта "
 "при независимых изменениях мягких тканей, лёгких и жира. Оценить ошибку и неединственность, "
 "затем повторить сравнение плоской модели и её ограниченного нелинейного оценивателя.",
 "Выбор пары выполнять по различимости мягких тканей и лёгких и ограничению вклада сердца "
 "при фиксированной геометрии. Для спины сначала сравнить заданные линии тем же критерием; "
 "поиск новых положений и экспериментальная запись остаются отдельными этапами.",
]

def status_text(r):
    flags=[]
    if r["at_boundary_parameters"]:flags.append("база на границе")
    if int(r["rank"])<int(r["free_parameters"]):flags.append("недостаточный ранг")
    if r["pulse_within_bounds"]!="True":flags.append("пульс вне пределов")
    if r["subject"]=="nik" and r["series"]=="scorpion":flags.append("ненадёжный пульсовый вход 60 мм")
    return "; ".join(flags) or "численные проверки пройдены; независимой валидации нет"

def method_tables(comparisons):
    chunks=[]
    for series,subject in GROUPS:
        group=[r for r in comparisons if r["series"]==series and r["subject"]==subject]
        chunks.append('<details><summary>'+esc(PEOPLE[subject]+" · "+SERIES[series]+" — все 10 вариантов")+'</summary>')
        chunks.append('<div class="review-table-wrap"><table><thead><tr>')
        headers=["Метод","ρ первого параметра, Ом·м","ρ лёгких, Ом·м","ρ жира, Ом·м",
                 "Размах первого, Ом·м","Размах лёгких, Ом·м","RMSE по всем размерам, Ом","Статус"]
        chunks.extend("<th>"+esc(t)+"</th>" for t in headers)
        chunks.append("</tr></thead><tbody>")
        for r in group:
            vals=[METHODS[r["method"]]]+[fmt(r[k]) for k in ["rho_first_ohm_m","rho_lung_ohm_m","rho_fat_ohm_m",
                "delta_first_peak_to_peak_ohm_m","delta_lung_peak_to_peak_ohm_m","RMSE_all_sizes_ohm"]]+[status_text(r)]
            chunks.append("<tr>"+"".join("<td>"+esc(v)+"</td>" for v in vals)+"</tr>")
        chunks.append("</tbody></table></div></details>")
    return "\n".join(chunks)

def render_fragment(figures,comparisons):
    parts=['<article class="review-supplement" id="critical-review">']
    parts.append('<section class="review-page review-nonfigure"><h2>'+TITLE+'</h2><p>Проверка по состоянию на 12 ноября 2026 года.</p>')
    parts.extend("<p>"+esc(p)+"</p>" for p in OVERVIEW)
    parts.append('<p class="review-note">Пульсовая кривая δρ(φ), её размах и знаковый контраст двух заданных состояний — разные величины. '
      'Кажущееся ρ также не является сопротивлением выделенной ткани. Эти различия раскрыты в F04–F05 и F12–F13.</p>')
    parts.append('<nav class="review-toc review-nav"><a href="#scope-audit">Проверка всех требований</a>'
      '<a href="#all-methods">Все 40 вариантов обратной задачи</a><a href="#next-steps">Что остаётся выполнить</a>')
    for f in figures:parts.append('<a href="#review-'+f["key"]+'">'+esc(f["title"])+'</a>')
    for c in CARDS:parts.append('<a href="#'+c["key"]+'">'+esc(c["key"]+" · "+c["title"])+'</a>')
    parts.append("</nav></section>")
    parts.append('<section class="review-page review-nonfigure" id="scope-audit"><h2>Что выполнено, а что остаётся открытым</h2>')
    for key,title,status,body,source in AUDIT:
        parts.append('<div class="audit-item" id="'+key+'"><h3>'+esc(key+" · "+title)+'</h3><p class="review-status">'+esc(status)+'</p><p>'+esc(body)+'</p><p class="review-source">Основание: '+esc(source)+'</p></div>')
    parts.append("</section>")
    for f in figures:
        parts.append('<section class="review-page" id="review-'+f["key"]+'"><h2>'+esc(f["title"])+'</h2>'
          '<figure class="review-figure"><img src="'+uri(ASSETS/(f["key"]+".svg"))+'" alt="'+esc(f["title"])+'">'
          '<figcaption>'+esc(f["caption"])+'</figcaption></figure><p class="review-source">Источник: '+esc(f["source"])+'</p></section>')
    parts.append('<section class="review-page review-nonfigure" id="all-methods"><h2>Полный набор методов</h2>'
      '<p>Первый параметр означает мягкие ткани без жира, общий параметр мягких тканей и жира или верхний слой — '
      'согласно строке метода. Все ρ и пульсовые размахи здесь в Ом·м. Таблицы можно раскрыть и напечатать; '
      'красивое число внутри пределов само по себе не подтверждает правильность решения.</p>'+method_tables(comparisons)+'</section>')
    parts.append('<section class="review-page review-nonfigure" id="next-steps"><h2>Порядок дальнейших проверок</h2><ol>')
    parts.extend("<li><p>"+esc(p)+"</p></li>" for p in NEXT)
    parts.append('</ol><p>Объём сердца и его движение в эту задачу не входят. '
      'Нужны свойства тканей при принятой фиксированной геометрии.</p></section>')
    for c in CARDS:
        parts.append('<section class="formula-card review-nonfigure" id="'+c["key"]+'"><h2>'+esc(c["key"]+" · "+c["title"])+'</h2><p class="review-status">'+esc(c["status"])+'</p>')
        for i,e in enumerate(c["equations"],1):
            parts.append('<div class="review-equation"><img src="'+uri(ASSETS/(c["key"]+f"_{i:02d}.svg"))+'" alt="'+esc(" ".join(e.split()))+'"></div>')
        parts.append('<ul class="formula-defs">'+"".join("<li>"+esc(d)+"</li>" for d in c["definitions"])+"</ul>")
        parts.append('<p class="review-note">'+esc(c["meaning"])+'</p><p class="review-source">Соответствие коду: '+esc(c["source"])+'</p></section>')
    parts.append("</article>")
    return "\n".join(parts)

def render_math():
    sizes=[]
    for c in CARDS:
        for i,e in enumerate(c["equations"],1):
            key=c["key"]+f"_{i:02d}"
            expression=re.sub(r"\\(mathbf|mathrm)\s+([A-Za-z])",r"\\\1{\2}"," ".join(e.split()))
            math_to_image("$"+expression+"$",ASSETS/(key+".svg"),
                          prop=FontProperties(size=13),format="svg")
            svg=ET.parse(ASSETS/(key+".svg")).getroot()
            width,height=map(float,(svg.attrib["width"].removesuffix("pt"),svg.attrib["height"].removesuffix("pt")))
            sizes.append(dict(key=key,width_pt=width,height_pt=height))
    return sizes

def write_markdown(figures):
    audit=["# "+TITLE,"","12.11.2026",""]+sum(([p,""] for p in OVERVIEW),[])
    for key,title,status,body,source in AUDIT:
        audit+=["## "+key+" · "+title,"",status,"",body,"","Основание: "+source,""]
    for f in figures:audit+=["## "+f["title"],"",f'![{f["title"]}](assets/{f["key"]}.svg)',"",f["caption"],""]
    audit+=["## Дальнейшие проверки",""]+[f"{i}. {t}" for i,t in enumerate(NEXT,1)]
    (HERE/"AUDIT.md").write_text("\n".join(audit)+"\n",encoding="utf-8")
    md=["# Формулы, обозначения и размерности","",
      "Сопоставлено с кодом 12.11.2026. Использованные и предлагаемые расчёты различены явно.",""]
    for c in CARDS:
        md+=["## "+c["key"]+" · "+c["title"],"",c["status"],""]
        for e in c["equations"]:md+=["$$"," ".join(e.split()),"$$",""]
        md+=["- "+d for d in c["definitions"]]+["",c["meaning"],"","Код: "+c["source"],""]
    (HERE/"FORMULAS.md").write_text("\n".join(md)+"\n",encoding="utf-8")

def verify_html(path):
    soup=BeautifulSoup(path.read_text(encoding="utf-8"),"html.parser")
    assert not soup.select("script[src],link[href],iframe")
    ids=[x["id"] for x in soup.select("[id]")]
    assert len(ids)==len(set(ids))
    for a in soup.select("a[href]"):assert a["href"].startswith("#") and a["href"][1:] in ids
    for table in soup.select("table"):
        parent=table.find_parent("details");assert parent is not None and not parent.has_attr("open")
    for im in soup.select("img"):
        assert im["src"].startswith("data:image/svg+xml;base64,")
        svg=ET.fromstring(base64.b64decode(im["src"].split(",",1)[1],validate=True))
        for node in svg.iter():
            for attr,value in node.attrib.items():
                if attr.endswith("href"):assert value.startswith(("#","data:"))
    assert len(soup.select(".formula-card"))==31
    return len(soup.select("img"))

def main():
    ASSETS.mkdir(exist_ok=True)
    comparisons=rows("inverse_method_comparison.csv")
    tissues=rows("tissue_estimates_and_pulses.csv")
    apparent=rows("apparent_values.csv");sens=rows("sensitivity_all_placements.csv")
    assert (len(comparisons),len(tissues),len(apparent),len(sens))==(40,164,37,350)
    assert len({r["method"] for r in comparisons})==10
    assert sum(bool(r["at_boundary_parameters"]) for r in comparisons)==26
    figures=back_figures()+five_figures(tissues,comparisons)
    math_sizes=render_math()
    fragment=render_fragment(figures,comparisons)
    standalone='<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    standalone+='<meta http-equiv="Content-Security-Policy" content="default-src \'none\';img-src data:;style-src \'unsafe-inline\';script-src \'unsafe-inline\'">'
    standalone+='<title>'+TITLE+'</title><style>body{margin:0;background:#edf0f2}.review-toolbar{padding:12px;text-align:center}'+CSS+'@media print{.review-toolbar{display:none}}</style></head><body>'
    standalone+='<div class="review-toolbar"><button onclick="window.print()">Печатать проверку и формулы</button></div>'+fragment+'</body></html>'
    (HERE/NAME).write_text(standalone,encoding="utf-8")
    write_markdown(figures)
    image_count=verify_html(HERE/NAME)
    report=dict(audit_items=len(AUDIT),formula_cards=len(CARDS),equations=len(math_sizes),new_figures=len(figures),
      all_inverse_cases=40,baseline_boundary_cases=26,all_tissue_rows=164,embedded_images=image_count,
      frozen_numerical_outputs_unchanged=True,numerical_models_recomputed=False,browser_print_render_verified=False,
      math_sizes=math_sizes,figures=figures,
      sources=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for p in sorted(SOURCES)])
    (HERE/"coverage.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("sources","math_sizes","figures")},ensure_ascii=False))
    print("Widest equation, pt:",max(x["width_pt"] for x in math_sizes))

if __name__=="__main__":main()
