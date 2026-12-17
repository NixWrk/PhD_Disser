"""Собирает автономную иллюстрацию из опубликованных производных V."""
import json
import numpy as np
import pandas as pd
from resolution import HERE, OLD, table

TEMPLATE = """<!doctype html>
<html lang="ru"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Размер и смещение сердца • КР5.1</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#122937;font:16px/1.5 system-ui,sans-serif}
main{width:min(980px,94%);margin:32px auto}h1{font-size:clamp(24px,3vw,34px);line-height:1.16;margin:.35em 0}
p{margin:.5em 0}.meta,small{font-size:14px;color:#425e6a}.meta{font-weight:600;letter-spacing:.03em}
section{padding:18px 22px;background:white;border-radius:12px;border:1px solid #dae2e6;margin:18px 0}
nav,.row{display:flex;flex-wrap:wrap;gap:14px;align-items:center}nav label:first-child{flex-basis:300px}nav label{flex:1 1 126px;font-size:14px;color:#425e6a}
select,button{display:block;color:#193947;background:white;border:1px solid #afc0c9;padding:9px;border-radius:6px;max-width:100%;font-size:15px}
select{margin-top:5px;width:100%}button{cursor:pointer}button:hover{background:#e5f1ef}input[type=range]{width:100%;accent-color:#036c73}
fieldset{border:none;margin:20px 0 0;padding:0;min-width:0}output{color:#005d66;font-variant-numeric:tabular-nums;font-weight:bold}
.spread{justify-content:space-between}.out{padding:12px 16px;border-left:5px solid #007572;background:#e8f5f4}
.out.warn{background:#fff0dd;border-color:#bb5d00} #chart{margin:15px 6px}svg{display:block;width:100%;overflow:visible}
#result{font-weight:650;font-size:18px}.key{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px}
#charts th,#charts td{padding:7px;text-align:right}#charts th:first-child,#charts td:first-child{text-align:left}
table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:14px}th,td{border-bottom:1px solid #dee5ea}
@media(max-width:600px){section{padding:14px}main{margin:18px auto}.row{gap:7px}nav{gap:6px}nav label{flex:1 1 45%}table{font-size:12px}}
</style>
<main><div class="meta">КР5.1 · У1 · Серия V · Линейное приближение</div>
<h1>Можно ли отличить увеличение сердца на 6 мл от его смещения?</h1>
<p>Сравниваем неизменное состояние с увеличением наружного объёма сердца на 6 мл и смещением вдоль оси тела. Удельные сопротивления и форма при изменении масштаба постоянны.</p>
<section><nav>
<label>Отведения<select id="pair"></select></label>
<label>Опорная КТ<select id="rr"><option value="1">R–R 1 · 14 %</option><option value="2">R–R 2 · 1 %</option></select></label>
<label>Замещение<select id="policy"><option value="nearest">Ближайшая ткань</option><option value="soft">Мягкие ткани</option></select></label>
<label>Сетка<select id="grid"><option value="2">L2</option><option value="1">L1</option></select></label>
<label>Шаг производной<select id="step"><option value="1">6 мл и 0,5 мм</option><option value="2">12 мл и 1 мм</option></select></label>
</nav>
<fieldset><label for="z">Разность положений сердца вдоль тела <output id="mm"></output></label>
<input id="z" type="range" min="-500" max="500" step="1" value="-500">
<div class="row spread"><small>−0,5 мм · к ногам</small><small>+0,5 мм · к голове</small></div></fieldset>
<div class="row" style="margin-top:12px"><button id="still">Без смещения</button><button id="mask">Наименьший разрыв</button><button id="reset">Исходный пример</button></div></section>
<section>
<div class="row"><small><i class="key" style="background:#166a9d"></i>0 мл, без смещения</small>
<small><i class="key" style="background:#b24f13"></i>+6 мл, выбранное смещение</small></div>
<p class="meta">Ожидаемое изменение сигнала в мОм. Полосы показывают принятый допуск ±1 мОм в каждом состоянии.</p>
<div id="chart"></div>
<div class="out" id="box" aria-live="polite"><div id="result"></div><div id="detail"></div></div>
<table id="charts"><thead><tr><th>Отведение</th><th>Размер, мОм</th><th>Сдвиг, мОм</th><th>Сумма, мОм</th></tr></thead><tbody id="terms"></tbody></table>
<p id="threshold"></p></section>
<p><strong>Как читать результат.</strong> Если разрыв хотя бы по одному каналу превышает 2 мОм, интервалы этих двух ответов не пересекаются. В остальных случаях есть хотя бы один результат, подходящий обоим состояниям.</p>
<p class="meta">Оба задних отведения расположены справа. Каждому набору площадок соответствует одна расчётная модель. Сочетания из разных записей не образуют синхронное измерение. Значения рассчитаны по прежним производным. Допуск и диапазон сдвига заданы для проверки. Ударный объём, фактическое движение, шум устройства и ошибка метода у людей здесь не измерялись.</p>
</main><script>
const data=__ROWS__;
const el=k=>document.getElementById(k),fmt=v=>Number(v).toFixed(3).replace('.',',');
const ids=['pair','rr','grid','policy','step'];
const names={T4:'ТЕПС-4',A:'Руки',R100:'Спина справа 100 мм',R200:'Спина справа 200 мм'};
function item(){return data[ids.map(id=>el(id).value).join('/')]}
let dz=-.5;
function paint(){
 const d=item(), v=d.s.map((s,i)=>s+d.b[i]*dz), dist=Math.max(...v.map(Math.abs));
 el('mm').textContent=fmt(dz)+' мм';el('z').value=Math.round(1000*dz);
 el('box').classList.toggle('warn',dist<=2+1e-10);
 el('result').textContent=dist>2+1e-10?'Состояния различимы при данном сдвиге':'Интервалы пересекаются на всех каналах';
 el('detail').textContent='Наибольший разрыв составляет '+fmt(dist)+' мОм.'+(dist<=1?' Даже точный ответ одного состояния подходит другому.':'');
 el('threshold').textContent=d.start===null?'В пределах ±0,5 мм пересечения нет.':d.start===0?'При нулевом сдвиге интервалы уже пересекаются.':'При выборе направления первое пересечение возникает при сдвиге около '+fmt(d.start)+' мм по модулю.';
 el('terms').innerHTML=d.leads.map((k,i)=>'<tr><td>'+names[k]+'</td><td>'+fmt(d.s[i])+'</td><td>'+fmt(d.b[i]*dz)+'</td><td>'+fmt(v[i])+'</td></tr>').join('');
 const w=Math.max(225,Math.floor(el('chart').clientWidth)), h=86*v.length+33;
 const span=Math.max(3,Math.ceil(Math.max(...d.s.map((s,i)=>Math.abs(s)+.5*Math.abs(d.b[i])))+1.05));
 const x=t=>w/2+t*(w-26)/(2*span);
 let svg='<svg role="img" aria-label="Интервалы ожидаемых показаний" viewBox="0 0 '+w+' '+h+'">';
 for(let k=-span;k<=span;k++){
  if(k!==0&&w<520&&span>4&&k%2!==0)continue;
  svg+='<path d="M'+x(k)+' 18V'+(h-22)+'" stroke="'+(k?'#e1e9ed':'#5f7179')+'"/><text x="'+x(k)+'" y="'+(h-4)+'" text-anchor="middle" fill="#435b6c" font-size="12">'+k+'</text>';
 }
 v.forEach((value,i)=>{
  svg+='<text x="0" y="'+(86*i+14)+'" font-weight="600" font-size="14" fill="#152f40">'+names[d.leads[i]]+'</text>';
  for(const [mean,color,y] of [[0,'#166a9d',86*i+34],[value,'#b24f13',86*i+58]]){
    svg+='<rect x="'+x(mean-1)+'" width="'+(x(1)-x(-1))+'" y="'+(y-8)+'" height="16" rx="3" fill="'+color+'" opacity=".27"/><circle cx="'+x(mean)+'" cy="'+y+'" r="5" fill="'+color+'"/>';
  }
 });
 el('chart').innerHTML=svg+'</svg>';
}
for(const k of [...new Set(Object.keys(data).map(s=>s.split('/')[0]))]){
 let op=new Option(k.split('_').slice(1).map(l=>names[l].replace('справа ', '')).join(' + '),k);
 el('pair').add(op);
}
function reset(){['U1_T4_R100','1','2','nearest','1'].forEach((v,i)=>el(ids[i]).value=v);dz=-.5;paint()}
el('z').oninput=e=>{dz=+e.target.value/1000;paint()};
el('still').onclick=()=>{dz=0;paint()};el('mask').onclick=()=>{dz=item().best;paint()};el('reset').onclick=reset;
ids.forEach(k=>el(k).onchange=paint);window.onresize=paint;reset();
</script></html>"""


def render():
    raw = pd.read_csv(OLD)
    series = {}
    for row in table().query("axes=='z'").itertuples():
        keys = [row.setup, row.rr, row.grid, row.policy, row.derivative_step]
        block = raw[(raw.setup == row.setup) & (raw.grid == row.grid)
                    & (raw.rr == row.rr) & (raw.policy == row.policy)]
        field = "slope" if row.derivative_step == 1 else "slope_x2"
        leads = row.setup.split("_")[1:]
        tab = block.pivot(index="lead", columns="term", values=field).loc[leads]
        s, b = 6*tab.V.to_numpy(), tab.z.to_numpy()
        if abs(max(abs(s+row.z_mm*b))-row.min_gap_mohm) > 1.e-8:
            raise ValueError("display")
        series["/".join(map(str, keys))] = dict(leads=leads, s=s.tolist(), b=b.tolist(),
                best=row.z_mm, start=None if np.isnan(row.first_overlap_mm) else row.first_overlap_mm)
    if len(series) != 176:
        raise ValueError("coverage")
    return TEMPLATE.replace("__ROWS__", json.dumps(series, allow_nan=False))


if __name__ == "__main__":
    (HERE/"private").mkdir(exist_ok=True)
    (HERE/"private/shift.html").write_text(render(), encoding="utf-8", newline="\n")
