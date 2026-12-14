"""Build the offline E04 comparison from aggregate tables, with no external requests."""
from pathlib import Path
import argparse, csv, json

HERE=Path(__file__).resolve().parent
LABELS={
    'split_original':'Исходный расчёт',
    'split_exact':'Исправленная производная',
    'united_exact':'Единые лёгкие',
    'fat_exact':'Единые лёгкие и жир',
    'united_box':'Единые лёгкие с границами',
    'fat_box':'Жир с границами',
    'united_old':'Единые лёгкие, старая производная',
    'united_cold':'Единые лёгкие, другой старт',
    'fat_cold':'С жиром, другой старт',
}


def data():
    def read(name):
        with (HERE/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    out={k:[None]*8 for k in LABELS}
    quality={(r['variant'],r['step']): r for r in read('quality')}
    omitted={(r['variant'],r['step']):r for r in read('omitted_channels') if r['rule']=='free'}
    for r in read('overview'):
        k=r['variant']; i=int(r['step']); key=(k,str(i))
        assert not out[k][i]
        el={a: (float(v) if v else None) for a,v in r.items() if a!='variant'}
        el['held']=float(omitted[key]['omitted_pct']) if key in omitted else None
        el['bound']=quality[key]['at_bound']
        el['outside']=quality[key]['outside_scenario']
        el['beats']=int(quality[key]['beats'])
        out[k][i]=el
    for r in read('tissues'):
        if r['region'].startswith('lungs_'):
            k='front' if r['region']=='lungs_ventral' else 'back'
            item=out[r['variant']][int(r['step'])]
            item[k]=float(r['rho_ohm_m'])
            item['d'+k]=float(r['delta_ohm_m'])
    assert all(all(v) for v in out.values())
    return json.dumps([LABELS,out],ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')


HTML="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ЭИТ 06 и 08 · Сравнение расчётов</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#142e3b;background:#f3f6f7;font:15px/1.48 "Segoe UI",sans-serif}main{max-width:1260px;padding:24px;margin:auto}h1{font-size:clamp(26px,3vw,38px);line-height:1.16;letter-spacing:-.7px;margin:6px 0 10px}h2{font-size:20px;margin:0 0 8px}p{margin:7px 0 14px}small,.hint{color:#48616b;font-size:13px}.eyebrow{font-weight:680;letter-spacing:1.6px;color:#116b65;font-size:13px}section{border:1px solid #d5e0e5;border-radius:12px;padding:19px;background:white;margin:14px 0}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.flex{display:flex;flex-wrap:wrap;gap:8px;align-items:center}label{flex:1;min-width:min(100%,230px);font-size:14px;font-weight:600}select,button{padding:9px 12px;border:1px solid #acc1cc;border-radius:7px;background:white;color:inherit;font:inherit;cursor:pointer}select{display:block;width:100%;margin-top:5px}button:hover,select:hover{border-color:#128379}button[aria-pressed=true]{background:#094b4b;color:white}button:focus-visible,select:focus-visible{outline:3px solid #e29a63}.legend{margin-top:12px}.scroll{overflow:auto}table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;border-bottom:1px solid #e2e9ee;padding:9px}th:first-child,td:first-child{text-align:left}th{color:#476171;font-weight:600;background:#f5f8fa}td:first-child{font-weight:600}tr.selected{background:#e8f4f0}tr[data-k],tr[data-step]{cursor:pointer}tr:hover td{background:#ebf4f8}.issue{color:#9e4017;font-weight:650}.note{border-left:4px solid #b75b23;background:#fff7ed;padding:10px 15px;margin-top:12px}a{color:#075b74}strong{font-weight:650}svg{display:block;width:100%;overflow:visible}svg text{font:13px "Segoe UI",sans-serif;fill:#415765}.charts{padding:16px 0 0}.charts h2{font-size:17px}
@media(max-width:780px){main{padding:12px}section{padding:13px}.grid{grid-template-columns:1fr}td,th{padding:7px}svg text{font-size:15px}}@media print{body{background:white}section{break-inside:avoid}select{border:none}.scroll{overflow:visible}table{font-size:10px}}
</style>
<main><div class="eyebrow">ЭИТ · 28 СЕНТЯБРЯ 2026 · E04</div>
<h1>Как состав областей влияет на ρ и Δρ</h1>
<p>Запись 06 — задержка после обычного выдоха. Запись 08 — семь ступеней вдоха. 68 пар кадров, 208 напряжений на кадр, 79,505 кГц.</p>
<section><div class="flex">
<label>Область<select id="area"><option value="lung">Лёгкие в целом</option><option value="heart">Сердце и крупные сосуды</option><option value="soft">Мягкие ткани</option><option value="fat">Жировая ткань</option><option value="front">Лёгкие спереди</option><option value="back">Лёгкие сзади</option></select></label>
<label>Сравнить с исходным расчётом<select id="variant"></select></label></div>
<div class="flex legend"><strong style="color:#5d708c">● Исходный расчёт</strong><strong id="comp" style="color:#007968"></strong></div>
<div class="grid charts"><div><h2>Базовое ρ, Ом·м</h2><div id="rho"></div></div><div><h2>Пульсовое Δρ, Ом·м</h2><div id="pulse"></div></div></div>
<p class="hint" id="remark"></p><div id="steps" class="flex"></div>
<div class="note" id="warning"></div></section>
<section><h2 id="subtitle"></h2><p class="hint" id="caption"></p><div class="scroll" id="tissues"></div>
<p class="hint">В исходной схеме лёгкие в целом рассчитаны через среднюю по объёму проводимость. В объединённой схеме параметр найден напрямую. Кости фиксированы на 50 Ом·м. Прочерк означает отсутствие отдельной оценки.</p></section>
<section><h2>Согласование с напряжениями</h2>
<p class="hint">Средние по восьми состояниям с равными весами. Меньшее значение соответствует меньшей невязке. Последний столбец относится только к прогнозу пульсовых напряжений. Для выбора варианта нажмите его строку.</p>
<div class="scroll" id="summary"></div>
<p class="hint">Условная проверка исключает каждую токовую пару и взаимные каналы при подборе пульсового изменения. Базовые ρ и разметка получены по полной записи. Ошибка определения тканевых параметров по этим числам неизвестна.</p></section>
<section><h2>Все ступени выбранного варианта</h2><div class="scroll" id="all"></div>
<p class="hint">В каждой ячейке с тканью указаны ρ / Δρ в Ом·м. Знак Δρ соответствует разности фаз, определённых по ЭИТ. Между 06 и 08 нет непрерывной записи. Номер ступени не измеряет объём вдоха.</p>
<a href="overview.csv">Сводная таблица CSV</a> · <a href="tissues.csv">Все области и квартили</a> · <a href="omitted_channels.csv">Отложенные каналы</a> · <a href="README.md">Методика и ограничения</a></section>
</main><script>
const [N,D]=__DATA__;
const $=id=>document.getElementById(id);
const keys={soft:'Мягкие ткани',fat:'Жировая ткань',heart:'Сердце и сосуды',lung:'Лёгкие в целом',front:'Лёгкие спереди',back:'Лёгкие сзади'};
const tr={blood:'сердце и сосуды',lungs:'лёгкие',fat:'жир',background:'мягкие ткани',lungs_ventral:'лёгкие спереди',lungs_dorsal:'лёгкие сзади'};
const orig=D.split_original;
let k='fat_exact',i=0;
function fmt(x,n=3,sign=false){return x==null?'—':(sign&&x>0?'+':'')+x.toFixed(n).replace('.',',').replace('-','−')}
const label=j=>j?'08 · '+j:'06';
function table(id,head,rows){$(id).innerHTML='<table><thead><tr>'+head.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table>'}
function row(cells,opts=''){return '<tr '+opts+'>'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>'}
function graph(id,field,places){
 let series=[orig,D[k]].map(s=>s.map(p=>p[field]));
 let v=series.flat().filter(Number.isFinite);
 if(!v.length){$(id).innerHTML='<p>Область не выделена в этих расчётах.</p>';return}
 let lower=Math.min(...v),upper=Math.max(...v),pad=Math.max((upper-lower)*.12,.002*Math.abs(upper),1e-6);
 let l=lower-pad,h=upper+pad;
 const X=j=>j?91+52*j:85,Y=t=>20+177*(h-t)/(h-l);
 let s='<svg role="img" aria-label="График по восьми состояниям" viewBox="0 0 510 241">';
 for(let j=0;j<=4;j++){let v=l+(h-l)*j/4; s+='<path stroke="#d8e4e6" d="M66 '+Y(v)+'H476"/><text text-anchor="end" x="61" y="'+(Y(v)+4)+'">'+fmt(v,places)+'</text>'}
 s+='<path d="M113 12V204" stroke="#92a9ba" stroke-dasharray="3 4"/><path d="M'+X(i)+' 12V204" stroke="#d29660"/>';
 if(l<0&&h>0)s+='<path d="M66 '+Y(0)+'H476" stroke="#758a95"/>';
 for(let a=0;a<2;a++){
 let arr=series[a],color=a?'#007968':'#5d708c';
 if(!Number.isFinite(arr[0]))continue;
 s+='<polyline stroke="'+color+'" stroke-width="2.5" points="'+arr.slice(1).map((v,j)=>X(j+1)+','+Y(v)).join(' ')+'" fill="none"/>';
 arr.forEach((v,j)=>{s+='<circle cx="'+X(j)+'" cy="'+Y(v)+'" r="'+(j===i?6:4)+'" fill="'+color+'"><title>'+label(j)+' · '+fmt(v,places+2)+'</title></circle>'})}
 for(let j=0;j<8;j++)s+='<text x="'+X(j)+'" y="221" text-anchor="middle">'+(j?j:'06')+'</text><rect x="'+(X(j)-24)+'" width="48" height="232" fill="transparent" cursor="pointer" data-step="'+j+'"/>';
 $(id).innerHTML=s+'</svg>';
}
function refresh(){
 let a=$('area').value,cur=D[k],r=cur[i],b=orig[i];
 $('variant').value=k;$('comp').textContent='● '+N[k];
 graph('rho',a,2);graph('pulse','d'+a,4);
 $('remark').textContent=({soft:'При отдельном учёте жира показаны мягкие ткани без отдельно выделенной жировой ткани. Состав областей меняется.',fat:'В исходном варианте жир объединён с мягкими тканями. Во всех восьми свободных решениях его ρ ниже ρ остальных мягких тканей.',lung:'Для 06 показана отдельная точка. Справа расположены ступени 1–7 записи 08.',heart:'Крупные сосуды включены в сердечную область. Кровь и миокард отдельно не оценивали.'})[a]||'В вариантах с едиными лёгкими раздельные оценки отсутствуют.';
 $('steps').innerHTML=cur.map((r,j)=>'<button data-step="'+j+'" aria-pressed="'+(i===j)+'">'+label(j)+'</button>').join('');
 let warn=[];
 if(!i)warn.push('Для исходного расчёта 06 уточнение не сошлось.');
 if(!r.converged)warn.push('В выбранном варианте нет сходимости.');
 for(const [field,caption] of [['outside','За рабочими границами'],['bound','Достигнута граница']]){
 if(r[field])warn.push(caption+' — '+r[field].split('|').map(v=>tr[v]).join(', ')+'.')}
 warn.push('Рабочие границы служат для проверки чувствительности. Точность ρ независимо не установлена.');
 $('warning').textContent=warn.join(' ');
 $('subtitle').textContent=(i?'08 · ступень '+i:'06 · обычный выдох')+' · кадр '+r.frame+' · пар фаз '+r.beats;
 $('caption').textContent=N[k]+'. Невязка базовых напряжений '+fmt(r.base_pct,2)+' %, пульсовых '+fmt(r.pulse_pct,2)+' % (исходно '+fmt(b.base_pct,2)+' и '+fmt(b.pulse_pct,2)+' %).';
 table('tissues',['Область','ρ исходное','ρ повтор','Разница','Δρ исходное','Δρ повтор','Разница'],Object.entries(keys).map(([m,title])=>row([title,fmt(b[m]),fmt(r[m]),fmt(b[m]==null||r[m]==null?null:r[m]-b[m],3,true),fmt(b['d'+m],5,true),fmt(r['d'+m],5,true),fmt(b['d'+m]==null||r['d'+m]==null?null:r['d'+m]-b['d'+m],5,true)],a===m?'class="selected"':'')));
 table('summary',['Вариант','Сошлось','Базовая, %','Пульсовая, %','Отложенные, %'],Object.keys(N).map(m=>{
  let values=D[m],n=values.filter(x=>x.converged).length;
  let mean=key=>values[0][key]==null?'—':fmt(values.reduce((acc,x)=>acc+x[key],0)/8,2);
  return row([N[m],n+' / 8',mean('base_pct'),mean('pulse_pct'),mean('held')],'data-k="'+m+'" class="'+(k===m?'selected':'')+'"')}));
 table('all',['Запись','Мягкие ткани','Жир','Сердце и сосуды','Лёгкие','Базовая, %','Пульсовая, %'],cur.map((v,j)=>row([label(j),...['soft','fat','heart','lung'].map(key=>v[key]==null?'—':fmt(v[key])+' / '+fmt(v['d'+key],5,true)),fmt(v.base_pct,2),fmt(v.pulse_pct,2)],'data-step="'+j+'" class="'+(i===j?'selected':'')+'"')));
}
$('variant').innerHTML=Object.entries(N).map(([a,b])=>'<option value="'+a+'">'+b+'</option>').join('');
$('area').onchange=refresh;
$('variant').onchange=e=>{k=e.target.value;refresh()};
document.addEventListener('click',e=>{let b=e.target.closest('[data-step],[data-k]');if(!b)return;if(b.dataset.k)k=b.dataset.k;else i=+b.dataset.step;refresh()});
refresh();
</script></html>"""


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    p.mkdir(exist_ok=True,parents=True)
    (p/'index.html').write_text(HTML.replace('__DATA__',data()),encoding='utf-8')
