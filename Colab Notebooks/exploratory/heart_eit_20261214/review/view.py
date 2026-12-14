"""Create or verify an offline view of aggregate EIT transfer results."""
from checks import HERE, rows, require
import argparse

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f4f0;color:#122d39;font:16px/1.48 'Segoe UI',sans-serif}
main{max-width:1050px;margin:auto;padding:28px 5%}h1{font-size:clamp(23px,3vw,34px);line-height:1.15;margin:12px 0}
header{color:#4b6067;font-size:14px}p{margin:12px 0}.lead{max-width:860px}
input{position:absolute;opacity:0}label{cursor:pointer;display:inline-block;padding:8px 14px;border:1px solid #abb8b6;border-radius:6px;margin:6px 6px 6px 0}
input:checked+label{background:#163c50;color:white}input:focus-visible+label{outline:3px solid #d48741}
section{display:none}#full:checked~.full,#pairs:checked~.pairs,#trim:checked~.trim{display:block}
.chart{padding:10px 22px 15px;background:white;border-radius:12px;margin:12px 0}
.legend{display:flex;flex-wrap:wrap;column-gap:24px;margin-top:8px;font-size:14px}
.legend span:before{content:'';display:inline-block;height:10px;width:18px;margin-right:6px;background:var(--c)}
.p{--c:#04786b}.j{--c:#526f9f}.d{--c:#af6024}
.line{display:grid;grid-template-columns:130px 1fr;align-items:center;padding:6px 0;border-bottom:1px solid #e6e9e9}
.plot{background:linear-gradient(to right,#dfe6e5 1px,transparent 1px) left/25% 100%;border-right:1px solid #dde4de}
.bar{background:var(--c);height:14px;width:var(--w);position:relative;margin:3px 0}
.bar b{position:absolute;left:100%;margin-left:5px;font:600 13px/14px 'Segoe UI',sans-serif;color:var(--c)}
.axis{margin-left:130px;display:flex;justify-content:space-between;font-size:12px;color:#51616b}
h2{font-size:16px;margin:12px 0 0}.note{font-size:14px;color:#3a525c}a{color:#075f69}
@media(max-width:620px){main{padding:18px 10px}.line{grid-template-columns:72px 1fr;font-size:13px}.axis{margin-left:72px}.bar b{font-size:11px;margin-left:2px}.chart{padding:10px 12px}.bar{height:13px}label{font-size:14px}}
@media print{body{background:white}main{padding:0}input,label{display:none}.chart{padding:4px}*{print-color-adjust:exact}}
"""


def build():
    data=rows(HERE/"modes.csv")
    cases={"full":"Все кадры","pairs":"Между метками","trim":"Без 1 с по краям"}
    html=['<!doctype html><html lang="ru"><meta charset="utf-8">',
          '<meta name="viewport" content="width=device-width, initial-scale=1">',
          '<title>Перенос сигналов ЭИТ между записями</title><style>',STYLE,'</style>',
          '<main><header>ЭИТ · 14 декабря 2026 г. · Пять записей, два участника</header>',
          '<h1>Как точно можно предсказать напряжения другой записи?</h1>',
          '<p class="lead">Чем короче полоса, тем меньше ошибка на отложенных каналах. '
          'Стрелка ведёт от записи, где определяли пространственное распределение, к проверяемой записи. '
          'В каждой группе оценивали амплитуды по 182 каналам и проверяли на 13.</p>']
    for i,(tag,title) in enumerate(cases.items()):
        selected=" checked" if not i else ""
        html.append(f'<input type="radio" name="view" id="{tag}"{selected}><label for="{tag}">{title}</label>')
    html.append('<div class="legend"><span class="j">Четыре параметра 3D-модели</span>'
                '<span class="p">Пульсовая разность</span><span class="d">Пульсовая и дыхательная разности</span></div>')
    for tag in cases:
        filtered=[r for r in data if r["sample"]==tag and r["split"]=="normal"]
        require(len(filtered)==8,"transfers")
        html.append(f'<section class="{tag}"><div class="chart"><div class="axis">'
                    '<span>0</span><span>25</span><span>50</span><span>75</span><span>100 %</span></div>')
        for key,caption in (("B","Июль · пояс L · два высоких плато"),
                            ("A","Сентябрь · пояс M · 02 исходная высота, 05 выше на 10 мм, 08 ниже на 10 мм")):
            html.append("<h2>"+caption+"</h2>")
            for r in sorted(filtered,key=lambda x:(x["source"],x["target"])):
                if r["source"][0]!=key:
                    continue
                html.append(f'<div class="line"><strong>{r["source"][1:]} → {r["target"][1:]}</strong><div class="plot">')
                for css,field in (("j","E_3D_linear"),("p","E_pulse"),("d","E_together")):
                    v=float(r[field])
                    require(0<v<80,"plot scale")
                    val=f"{v:.2f}".replace(".",",")
                    html.append(f'<div class="bar {css}" style="--w:{v:.3f}%"><b>{val}</b></div>')
                html.append('</div></div>')
        html.append('</div></section>')
    html.append('<p class="note">Шкала показывает отношение норм ошибки и измеренных изменений напряжения. '
                'Нулевой прогноз соответствует 100 %. Все три способа используют равные веса. '
                'Пульсовый сигнал выделен в полосе 0,7–3 Гц. '
                'Повторяемость распределения не устанавливает его анатомический источник. '
                'По этим процентам нельзя оценить ошибку ударного объёма.</p>'
                '<p><a href="README.md">Разбор и ограничения</a> · <a href="modes.csv">Таблица расчётов</a></p></main></html>')
    return "\n".join(html)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    dest=HERE/"comparison.html"
    text=build()
    if parser.parse_args().write and not dest.exists():
        with dest.open("x",encoding="utf-8",newline="") as out:
            out.write(text)
    require(dest.read_text(encoding="utf-8")==text,"HTML differs")
    print("verified 3 views, 8 transfers per view")
