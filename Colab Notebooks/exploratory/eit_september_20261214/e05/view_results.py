"""Write a self-contained offline result page from the four public E05 tables."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2]/'.notebook-runs'/'eit_september_20261214'/'e05'/'presentation'


def read(name):
    with (HERE/(name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


PAGE = r"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ЭИТ 06 и 08 · Сердце и влияние жира</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px;max-width:1390px;background:#f3f5f6;color:#122d40;font:16px/1.5 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(23px,3vw,34px);line-height:1.16;margin:9px 0 16px}h2{font-size:20px;margin:6px 0 12px}h3{margin:0;font-size:16px}p{margin:8px 0 14px}small,.hint,footer{font-size:14px;color:#40576a}
header{margin-bottom:20px}header b{color:#007267;letter-spacing:1.3px}section,.tile{background:white;border:1px solid #d5e0e5;border-radius:12px;padding:16px;margin:12px 0}section p:last-child{margin-bottom:0}
form{display:flex;flex-wrap:wrap;gap:12px}label{flex:1;min-width:220px;color:#3a5261;font-weight:600}select{font:inherit;background:#fff;color:#123048;border:1px solid #99b4bf;border-radius:6px;padding:9px;margin-top:4px;width:100%}
.graphs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.tile{margin-bottom:0;padding:14px}.tile strong{font-size:23px}
svg{display:block;width:100%;margin-top:5px}svg text{font:12px "Segoe UI";fill:#43596a}.table{overflow-x:auto}
table{width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;border-bottom:1px solid #e4eaed;padding:8px 10px}th{color:#3c5664;background:#f6fafb}td:first-child,th:first-child{text-align:left}
tr:hover td{background:#e2f5ef}td.hot{color:#985013;background:#fff5da;font-weight:600}td.main{color:#046d65;font-weight:700}
.act{border-left:4px solid #00796c;padding:10px 15px;background:#e5f3f0}.flag{color:#873a0d}.key{font-weight:bold;color:#006c61}
@media(max-width:950px){.graphs{grid-template-columns:1fr}svg{max-width:480px;margin:auto}body{padding:10px}.tile,section{padding:12px}}
@media print{body{padding:0;font-size:12px}table{font-size:10px}td,th{padding:4px}.graphs{grid-template-columns:repeat(3,1fr)}section,.tile{break-inside:avoid}select{border:none}}
</style>
<header><b>ЭИТ &nbsp; / &nbsp; 28.09.2026 &nbsp; / &nbsp; E05</b>
<h1>Как заданное ρ жира меняет оценку сердечной области</h1>
<p>Один участник. Мягкие ткани без отдельно выделенной жировой ткани, жир, сердце с крупными сосудами, единая область лёгких и кости. Все ρ и знаковые Δρ даны в Ом·м. Базовое ρ жира задано отдельно в каждом расчёте.</p></header>
<form>
<label>Состояние дыхания<select id="step">
<option value="0">06 · После обычного выдоха</option>
<option value="1">08 · Ступень 1</option><option value="2">08 · Ступень 2</option><option value="3">08 · Ступень 3</option>
<option value="4">08 · Ступень 4</option><option value="5">08 · Ступень 5</option><option value="6">08 · Ступень 6</option><option value="7">08 · Ступень 7</option>
</select></label>
<label>Подбор базовых ρ<select id="mode"><option value="box">В рабочих границах</option><option value="free">Без верхних границ, ρ &gt; 0</option></select></label>
<label>Пульсовое изменение жира<select id="rule"><option value="">Δρ жира оценивается</option><option value="_zero">Контроль при Δρ жира = 0</option></select></label>
</form>
<p id="info" class="hint"></p><div id="charts" class="graphs"></div>
<section><h2>Оценки пяти областей</h2><p class="hint">В каждой ячейке приведены ρ / Δρ. Цветом отмечено достижение границы или выход за рабочий диапазон. Кости фиксированы во всех расчётах.</p>
<div id="all" class="table"></div><p id="edge" class="flag"></p></section>
<section><h2>Невязки по напряжениям, %</h2><div class="table" id="errors"></div>
<p class="hint">База и пульс без весов рассчитаны в исходной шкале. Пульс с весами и прогноз используют деление по каналам на модуль расчётного базового напряжения. В каждом из 16 исключений проверены 13 каналов, из подбора Δρ также исключены их взаимные пары. Опорный кадр использован целиком. В последнем столбце дан прямой пересчёт тех же Δρ, доступный при рабочих границах и свободном Δρ жира.</p></section>
<section><h2>Сердце и крупные сосуды на всех ступенях</h2>
<p class="hint">Для каждого состояния приведены края сетки и полный размах относительного изменения по семи уровням ρ жира. Обратите внимание на разницу между состояниями дыхания.</p>
<div class="table" id="states"></div></section>
<p class="act">В 68 парах кадров знак Δρ сердечной области положителен при всех семи значениях ρ жира в основном расчёте. Фазы выделены по ЭИТ. Привязка этих фаз к ЭКГ не подтверждена. По этой таблице нельзя определить отдельные ρ крови и миокарда или подтвердить точность оценки объёма.</p>
<footer>79,505 кГц · 208 составляющих напряжений · 16 электродов · Рабочие диапазоны ρ в Ом·м для мягких тканей 2–3, сердечной области 1,35–4,6488, лёгких 3,6817–17. Это условия проверки чувствительности. Графики имеют собственные шкалы, ось по горизонтали линейна.</footer>
<script>
const data=__DATA__, nonlinear=__FORWARD__;
const el=id=>document.getElementById(id);
const fmt=(x,n=3,sign=false)=>((sign&&+x>0)?'+':'')+(+x).toFixed(n).replace('.',',').replace('-','−');
const span=a=>Math.max(...a)-Math.min(...a);
const render=(id,h,rows)=>el(id).innerHTML='<table><thead><tr>'+h.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(s=>'<td class="'+(Array.isArray(s)?s[1]:'')+'">'+(Array.isArray(s)?s[0]:s)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
function chart(title,rows,fn,color,n){
 const a=rows.map(fn),hi=Math.max(...a),lo=Math.min(...a),x=i=>76+256*(+rows[i].fat_set-5)/35,y=i=>22+103*(hi-a[i])/(hi-lo||1);
 let s='<svg role="img" aria-label="'+title+'" viewBox="0 0 360 171">';
 for(let k=0;k<3;k++){
 const Y=22+k*51.5;
 s+='<path stroke="#dce6ea" d="M70 '+Y+'H340"/><text x="64" y="'+(Y+4)+'" text-anchor="end">'+fmt(hi-k*(hi-lo)/2,n)+'</text>';
 }
 s+='<polyline stroke="'+color+'" stroke-width="2.8" fill="none" points="'+a.map((v,i)=>x(i)+','+y(i)).join(' ')+'"/>';
 a.forEach((v,i)=>{s+='<circle cx="'+x(i)+'" cy="'+y(i)+'" r="4" fill="'+color+'"><title>'+rows[i].fat_set+' → '+fmt(v,n+1)+'</title></circle><text x="'+x(i)+'" y="146" text-anchor="middle">'+rows[i].fat_set+'</text>'});
 return '<div class="tile"><h3>'+title+'</h3><strong style="color:'+color+'">'+fmt(a[0],n)+' → '+fmt(a[6],n)+'</strong>'+s+'<text x="200" y="166" text-anchor="middle">ρ жира, Ом·м</text></svg></div>'
}
function update(){
 const step=el('step').value,mode=el('mode').value,z=el('rule').value,tag=z?'zero_':'';
 const subset=data.filter(r=>r.mode===mode),rows=subset.filter(r=>r.step===step);
 const heart=r=>+r['dheart'+z],pct=r=>100*heart(r)/r.heart;
 el('info').textContent='Кадр '+rows[0].frame+' · '+rows[0].n+' пар кадров · В заголовках графиков показано изменение от 5 до 40 Ом·м.';
 el('charts').innerHTML=chart('ρ сердечной области, Ом·м',rows,r=>+r.heart,'#174966',3)+chart('Δρ сердечной области, Ом·м',rows,heart,'#006c61',5)+chart('100 Δρ/ρ сердечной области, %',rows,pct,'#754587',3);
 const marked=(r,k)=>r[mode==='box'?'active':'outside'].split('|').includes(k);
 render('all',['ρ жира','Мягкие ткани','Жир','Сердце и сосуды','Лёгкие','Кости','100 Δρ/ρ сердца, %'],rows.map(r=>[r.fat_set,...['soft','fat','heart','lung','bone'].map(k=>[fmt(r[k])+' / '+fmt(r['d'+k+z],5,true),marked(r,k)?'hot':k==='heart'?'main':'']),fmt(pct(r),3)]));
 el('edge').textContent=rows.some(r=>r.active||r.outside)?(mode==='box'?'Подбор достиг верхней границы. Такая оценка зависит от заданного ограничения.':'Часть оценок выходит за рабочий диапазон. Эти значения служат для проверки тенденции.'):'';
 render('errors',['ρ жира','База','Пульс с весами','Пульс без весов','Прогноз с весами','Прогноз без весов','Прямой пересчёт с весами'],rows.map(r=>[r.fat_set,...['base_pct',tag+'pulse_pct',z?'zero_plain_pct':'pulse_plain_pct',tag+'omitted_pct',tag+'omitted_plain_pct'].map(k=>fmt(r[k],2)),mode==='box'&&!z?fmt(nonlinear.find(s=>s.step===step&&s.fat_set===r.fat_set).nonlinear_pct,2):'—']));
 render('states',['Запись · ступень','Пар','ρ при 5','ρ при 40','Δρ при 5','Δρ при 40','Δρ/ρ при 5, %','Δρ/ρ при 40, %','Размах, п. п.'],Array.from({length:8},(_,i)=>{
 const s=subset.filter(r=>+r.step===i),a=s[0],b=s[6];
 return [[i?'08 · '+i:'06',+step===i?'main':''],a.n,fmt(a.heart),fmt(b.heart),fmt(heart(a),5,true),fmt(heart(b),5,true),fmt(pct(a)),fmt(pct(b)),fmt(span(s.map(pct)))];
 }));
}
document.querySelectorAll('select').forEach(e=>e.onchange=update);update();
</script></html>"""


def render():
    DEST.mkdir(parents=True, exist_ok=True)
    s = PAGE
    for name, token in [('sweep','__DATA__'),('forward','__FORWARD__')]:
        contents = json.dumps(read(name), ensure_ascii=False, allow_nan=False)
        s = s.replace(token, contents.replace('<', r'\u003c'))
    (DEST/'index.html').write_text(s, encoding='utf-8')


if __name__ == '__main__':
    render()
