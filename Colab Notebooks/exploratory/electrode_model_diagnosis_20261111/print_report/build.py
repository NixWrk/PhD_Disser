"""Make a self-contained print-oriented HTML from frozen plots and prose."""
import base64
import html
import json
import re
import zipfile
from pathlib import Path
from content import pages
from figures import HERE,FIG
import importlib.util
review_spec=importlib.util.spec_from_file_location("print_review",HERE.parent/"review_20261112"/"build_review.py")
review=importlib.util.module_from_spec(review_spec)
review_spec.loader.exec_module(review)

TITLE='Электродные сборки: ход исследования, результаты и выводы'
NAME='Исследование_электродных_сборок.html'
SETS=HERE.parent/'method_sets_20261112'

CSS='''
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#edf0f2;color:#171b20;font-family:Arial,"DejaVu Sans",sans-serif;font-size:11pt;line-height:1.4}
.toolbar{position:sticky;top:0;z-index:3;background:#fff;border-bottom:1px solid #b7c1c9;padding:12px max(16px,calc((100vw - 900px)/2));display:flex;gap:8px;flex-wrap:wrap;align-items:center}
button,.toolbar a{font:inherit;font-size:10pt;background:white;color:#164c6b;border:1px solid #a5b8c3;border-radius:3px;padding:6px 10px;text-decoration:none;cursor:pointer}
button:hover,.toolbar a:hover{background:#eaf0f4}button:focus-visible,a:focus-visible{outline:3px solid #b76518;outline-offset:2px}
.intro-cover{max-width:900px;margin:30px auto 20px;padding:0 28px}.intro-cover h1{font-size:24pt;line-height:1.2;font-weight:600;margin:0 0 14px}.intro-cover p{max-width:780px}
.toc{columns:2;column-gap:28px;font-size:10pt;margin:16px 0}.toc a{display:block;text-decoration:none;color:#174c69;margin:0 0 7px;break-inside:avoid}
.sheet{max-width:900px;margin:22px auto;background:#fff;padding:30px 36px;box-shadow:0 2px 7px #00000010;scroll-margin-top:80px}
.kind{font-size:9pt;color:#465461;margin:0 0 5px;letter-spacing:.02em}.sheet h2{font-size:17pt;line-height:1.22;font-weight:600;margin:0 0 13px}
.sheet p{margin:0 0 12px}.sheet .before,.sheet .after{text-wrap:pretty}.figure{margin:12px 0 14px;break-inside:avoid}.figure img{display:block;width:100%;height:auto;max-height:570px;object-fit:contain;margin:0 auto 10px}
figcaption{font-size:9.5pt;line-height:1.35}.after{border-left:2px solid #a3b6c3;padding-left:12px}.source{font-size:8.5pt;color:#4a535c;overflow-wrap:anywhere;margin-top:12px!important}.figure-actions{display:flex;gap:7px;flex-wrap:wrap;margin:12px 0 0}.figure-actions button{font-size:9pt}.page-footer{font-size:8pt;color:#59626b;border-top:1px solid #d1d7db;padding-top:6px;margin-top:15px;display:flex;justify-content:space-between}
.appendix-title{max-width:900px;margin:40px auto 10px;padding:0 36px;font-size:20pt}.conclusions p{margin-bottom:17px}.print-only{display:none}
@media(max-width:700px){.sheet{padding:22px 16px;margin:10px 0}.intro-cover{padding:0 16px}.toc{columns:1}.sheet h2{font-size:16pt}.toolbar{position:static}.figure img{max-height:none}}
@page{size:A4 portrait;margin:12mm}
@media print{
 html{scroll-behavior:auto}body{background:#fff;font-size:10.5pt;line-height:1.32;color:#111;-webkit-print-color-adjust:exact;print-color-adjust:exact}
 .toolbar,.intro-cover,.figure-actions,.appendix-title{display:none!important}
 .sheet{width:186mm;max-width:none;padding:0;margin:0;box-shadow:none;break-after:page;page-break-after:always;break-inside:avoid}
 .sheet:last-of-type{break-after:auto;page-break-after:auto}.sheet h2{font-size:16pt;line-height:1.18;margin:0 0 3mm}.kind{font-size:8.5pt;margin-bottom:1.5mm}
 .sheet p{margin:0 0 3mm}.figure{margin:2mm 0 3mm}.figure img{max-height:142mm;width:100%;margin:0 auto 2mm;object-fit:contain}
 figcaption{font-size:9.1pt;line-height:1.28}.after{padding-left:3mm;border-left:.4mm solid #6d8492}.source{font-size:7.7pt;line-height:1.25;margin-top:2mm!important}.page-footer{font-size:7.7pt;margin-top:3mm;padding-top:1.5mm}
 .conclusions p{margin-bottom:4mm}.print-only{display:block}
 body[data-print="main"] .appendix{display:none!important}
 body[data-print="main"] .conclusions,body[data-print="single"] .selected{break-after:auto;page-break-after:auto}
 body[data-print="figures"] .conclusions,body[data-print="single"] .sheet:not(.selected){display:none!important}
 body[data-print="figures"] .before,body[data-print="figures"] .after,body[data-print="single"] .before,body[data-print="single"] .after{display:none!important}
 body[data-print="figures"] .figure img,body[data-print="single"] .figure img{max-height:215mm}
}
'''

JS='''
function printReport(scope,id){
  document.querySelectorAll('.selected').forEach(e=>e.classList.remove('selected'));
  if(id)document.getElementById(id).classList.add('selected');
  document.body.dataset.print=scope;window.print();
}
window.addEventListener('afterprint',()=>{document.body.removeAttribute('data-print');document.querySelectorAll('.selected').forEach(e=>e.classList.remove('selected'));});
function downloadFigure(id){
  const img=document.getElementById(id).querySelector('img');
  const a=document.createElement('a');a.href=img.src;a.download=id+'.svg';document.body.appendChild(a);a.click();a.remove();
}
'''


def esc(s):return html.escape(str(s),quote=True)


def build():
    meta=json.loads((HERE/'figure_sources.json').read_text(encoding='utf-8'));items=pages(meta['pulse_pages'])
    sets_meta=json.loads((SETS/'contents.json').read_text(encoding='utf-8'))
    numbered=[];n=0
    for i,r in enumerate(items,1):
        r=dict(r,page=i)
        if 'paragraphs' not in r:n+=1;r['figure']=n
        numbered.append(r)
    text=['# '+TITLE,'','Материал для печати. 11 ноября 2026 года.','']
    chunks=['<!doctype html><html lang="ru"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'; script-src \'unsafe-inline\';">',
        '<title>'+esc(TITLE)+'</title><style>'+CSS+review.CSS+'</style></head><body>',
        '<nav class="toolbar" aria-label="Печать и навигация"><button onclick="printReport(\'main\')">Печать основного разбора</button><button onclick="printReport(\'all\')">Печать всего</button><button onclick="printReport(\'figures\')">Только рисунки</button><button onclick="printReport(\'methods\')">Проверка и формулы: печать</button><button onclick="printReport(\'sets\')">Способы и наборы: печать</button><a href="#calculation-sets">ρ: способы, две сборки / все, кресты</a><a href="#critical-review">Проверка и формулы</a><a href="#appendix">Приложение</a><a href="#contents">Содержание</a></nav>',
        '<header class="intro-cover" id="contents"><h1>'+esc(TITLE)+'</h1>',
        '<p>Ник и Георгий · МГТУ / реокардиомонитор и Scorpion · 11 ноября 2026 года</p>',
        '<p>Материал показывает, зачем выполнялся каждый этап, что сравнивалось и какие выводы допускают результаты. Основной разбор содержит 23 рисунка; приложение — полные пульсовые формы, знаковые чувствительности и численный контроль.</p>',
        '<p><strong>Дополнение от 12.11.2026:</strong> критическая проверка 19 требований, 4 дополнительных графика, все 40 вариантов обратного расчёта и 31 группа формул с обозначениями и размерностями. Научная задача не завершена: надёжные свойства всех тканей и обоснованная пара сборок пока не получены.</p>',
        '<p><strong>Лёгкие при гипотезе 60 мм и состав измерений:</strong> добавлены 84 отдельных расчёта «60 мм + каждый больший размер», базовые ρ лёгких и пульсовые Δρ, ориентиры РФФИ 2021, 20 контрольных вариантов 60/140 мм и сопоставление с прежними 40 расчётами. В этом разделе '+str(len(sets_meta['figures']))+' графиков и '+str(sets_meta['formula_groups'])+' групп формул. Отдельно показаны кажущиеся величины на общих осях и готовые сечения крестов; дальнейший FEM-расчёт крестов отменён автором. <a href="#sets-from60">Перейти к лёгочным оценкам для каждого размера.</a></p>',
        '<p>Для печати: A4, книжная ориентация, масштаб 100%; браузерные колонтитулы лучше отключить. Под каждым рисунком можно выбрать отдельную печать или сохранить векторный SVG. Изображения встроены в HTML, подключение к интернету не требуется.</p><div class="toc">']
    for r in numbered:
        if not r['appendix']:chunks.append('<a href="#'+esc(r['key'])+'">'+esc((f"Рисунок {r['figure']}. " if 'figure' in r else '')+r['title'])+'</a>')
    chunks.append('</div></header>')
    appendix_started=False
    for r in numbered:
        if r['appendix'] and not appendix_started:
            chunks.append('<h2 id="appendix" class="appendix-title">Приложение: подробные графики</h2>');appendix_started=True
        classes='sheet'+(' appendix' if r['appendix'] else '')+(' conclusions' if 'paragraphs' in r else '')
        chunks.append('<section class="'+classes+'" id="'+esc(r['key'])+'"><div class="kind">'+esc(r['kind'])+'</div><h2>'+esc(r['title'])+'</h2>')
        text+=['## '+r['title'],'',r['kind'],'']
        if 'paragraphs' in r:
            for paragraph in r['paragraphs']:chunks.append('<p>'+esc(paragraph)+'</p>');text+=[paragraph,'']
        else:
            path=FIG/(r['key']+'.svg');svg=path.read_bytes();assert b'<svg' in svg
            uri='data:image/svg+xml;base64,'+base64.b64encode(svg).decode('ascii')
            caption=f"Рисунок {r['figure']}. "+r['caption']
            chunks.extend(['<p class="before">'+esc(r['before'])+'</p>',
                '<figure class="figure"><img src="'+uri+'" alt="'+esc(r['title'])+'"><figcaption>'+esc(caption)+'</figcaption></figure>',
                '<p class="after">'+esc(r['after'])+'</p>'])
            text += [r['before'],'',f"![{r['title']}](figures/{r['key']}.svg)",'',caption,'',r['after'],'']
        chunks.append('<p class="source">Источник: '+esc(r['source'])+'</p>')
        if 'figure' in r:
            key=r['key'];chunks.append('<div class="figure-actions"><button onclick="printReport(\'single\',\''+esc(key)+'\')">Печатать этот рисунок</button><button onclick="downloadFigure(\''+esc(key)+'\')">Сохранить SVG</button></div>')
        chunks.append('<footer class="page-footer"><span>ρ и пульсовые Δρ тканей · 11.11.2026</span><span>'+str(r['page'])+'</span></footer></section>')
        text += ['Источник: '+r['source'],'']
    review_meta=review.read(review.HERE/'coverage.json')
    chunks.append(review.render_fragment(review_meta['figures'],review.rows('inverse_method_comparison.csv')))
    chunks.append((SETS/'fragment.html').read_text(encoding='utf-8'))
    chunks.append('<script>'+JS+'</script></body></html>')
    (HERE/NAME).write_text('\n'.join(chunks),encoding='utf-8')
    (HERE/'Текст_и_рисунки.md').write_text('\n'.join(text),encoding='utf-8')
    (HERE/'contents.json').write_text(json.dumps(numbered,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with zipfile.ZipFile(HERE/'Рисунки_PNG_SVG.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(FIG.iterdir()):
            if path.suffix in ['.png','.svg']:z.write(path,'figures/'+path.name)
        z.write(HERE/'Текст_и_рисунки.md','Текст_и_рисунки.md')
        for item in review_meta['figures']:
            for ext in ['.png','.svg']:
                z.write(review.ASSETS/(item['key']+ext),'Дополнение/assets/'+item['key']+ext)
        z.write(review.HERE/'AUDIT.md','Дополнение/Критическая_проверка.md')
        z.write(review.HERE/'FORMULAS.md','Дополнение/Формулы.md')
        with zipfile.ZipFile(SETS/'Графики_формулы_таблицы.zip') as extra:
            for name in extra.namelist():z.writestr('Способы_и_наборы/'+name,extra.read(name))
    assert len(numbered)==35 and n==34
    assert sum(not r['appendix'] and 'figure' in r for r in numbered)==23
    print('HTML',round((HERE/NAME).stat().st_size/1048576,2),'MiB;',len(numbered),'original sections;',n+4+len(sets_meta['figures']),'figures;',31+sets_meta['formula_groups'],'formula groups',flush=True)


if __name__=='__main__':build()
