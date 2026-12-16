// Таблицы парных проб. Запускать через Node из комплекта Codex.
import {createRequire} from "node:module";
import {fileURLToPath,pathToFileURL} from "node:url";
import {readFileSync,writeFileSync} from "node:fs";
import path from "node:path";
const lib = createRequire(process.execPath).resolve("@oai/artifact-tool");
const {Workbook,SpreadsheetFile} = await import(pathToFileURL(lib).href);
const base = fileURLToPath(new URL("./private/",import.meta.url));
const file = name=>path.join(base,name);
const csv = name=>{
  const rows=readFileSync(file(name+".csv"),"utf8").replace(/^\uFEFF/,"").trim().split(/\r?\n/);
  const fields=rows.shift().split(",");
  return rows.map(t=>{
    const row=t.split(",");
    if (t.includes('"')||row.length!==fields.length) throw Error("CSV schema");
    return Object.fromEntries(fields.map((f,i)=>[f,row[i]]));
  });
};
const src=csv("paired"),records=csv("registry"),grid=csv("grid").filter(v=>v.metric==="z_ohm");
const n=v=>v===""?null:Number(v);
const col=i=>String.fromCharCode(66+i);
const user=s=>"У"+s[1];
const posture=s=>s==="lying"?"Лёжа":"Сидя";
const label=v=>v.channel==="1"?"Спина":"Руки";
const warning=r=>r.pulse==="missing_window"?"Границы не определены":r.mm==="60"?"Чередование отсчётов":
  r.pulse==="insufficient"?"Мало общих циклов":
  r.flags.includes("ecg_candidate_disagreement")?"Расходятся метки ЭКГ":
  r.flags.includes("filter_sensitivity_over_20")?"Зависимость от фильтра":"";
const trials=[];
for(const s of ["U1","U2"])for(const size of ["100","200"])for(const pos of ["seated","lying"]){
  const pair=src.filter(r=>r.subject===s&&r.mm===size&&r.posture===pos).sort((a,b)=>a.channel-b.channel);
  if(pair.length!==2||pair[0].trial!==pair[1].trial)throw Error("Trial");
  trials.push(...pair);
}
const wb = Workbook.create({defaultFont:"Helvetica Neue"});
const names=["Сравнение","Отбор","Сетка","Чувствительность","Записи","Профили"];
const [report,log,mesh,sense,raw,cycles]=names.map(name=>wb.worksheets.add(name));
const ink="#17354A",muted="#445B6A",teal="#00695F",rust="#93401D",red="#A53337";
function style(sheet,title,notes,heads,widths,length){
  const last=col(heads.length-1);
  const range=a=>sheet.getRange(a);
  sheet.showGridLines=false;
  sheet.freezePanes.freezeRows(6);
  sheet.tabColor=teal;
  range("A1").format.columnWidth=2.8359375;
  for(let i=0;i<widths.length;i++)range(col(i)+"1").format.columnWidth=widths[i];
  const body=range("B2:"+last+(6+length));
  body.format.font={name:"Helvetica Neue",size:10,color:ink};
  body.format.verticalAlignment="center";
  const top=range("B2:"+last+"2");
  top.merge();range("B2").values=[[title]];
  top.format.font={name:"Helvetica Neue",size:14,bold:true,color:ink};
  top.format.horizontalAlignment="left";
  top.format.rowHeight=24;
  top.format.borders={bottom:{style:"thin",color:"#8399A5"}};
  for(let i=0;i<2;i++){
    let row=2*i+3,txt=range("B"+row+":"+last+row);
    txt.merge();range("B"+row).values=[[notes[i]]];
    txt.format.font={name:"Helvetica Neue",size:10,color:muted};
    txt.format.rowHeight=17;
    txt.format.horizontalAlignment="left";
  }
  range("B4").format.rowHeight=6;
  const header=range("B6:"+last+"6");
  header.values=[heads];
  header.format.fill="#E8EDF0";
  header.format.font={name:"Helvetica Neue",size:10,color:ink,bold:true};
  header.format.wrapText=true;
  header.format.horizontalAlignment="center";
  header.format.rowHeight=34;
  range("B7:"+last+(length+6)).format.rowHeight=14;
  if(length<=25)for(let i=0;i<length;i++){
    if(i%4<2)range("B"+(7+i)+":"+last+(7+i)).format.fill="#F3F7F9";
  }
}
function put(sheet,rows){
  const count=rows[0].length;
  for(let j=0;j<rows.length;j+=500){
    const block=rows.slice(j,j+500);
    sheet.getRangeByIndexes(6+j,1,block.length,count).values=block;
  }
}
const fmt=(s,a,form="0.000")=>s.getRange(a).setNumberFormat(form);
const basic=trials.filter(v=>v.posture==="seated");
const heads=trials.map(r=>user(r.subject)+" · "+r.mm+"\n"+posture(r.posture).toLowerCase()+" · "+label(r).toLowerCase());
style(raw,"Исходный импеданс, Ом. Восемь проб по восемь секунд",
  ["Начало каждого окна принято за ноль. Синхронны только соседние столбцы одной пробы. Столбец времени общий для показа.",
   "Источник — «Скорпион», 19.11.2026, 100 кГц, 1 000 отсчётов/с. BEI1 — спина справа, BEI2 — руки. Точные интервалы приведены на листе «Отбор»."],
  ["Время, с",...heads],[12,...heads.map(()=>19)],8000);
let matrix=Array.from({length:8000},(_,i)=>[i/1000]);
for(let i=0;i<trials.length;i+=2){
  const t=csv("curves/"+trials[i].trial);
  if(t.length!==8000)throw Error("Length");
  t.forEach((v,j)=>matrix[j].push(n(v.bei1_ohm),n(v.bei2_ohm)));
}
put(raw,matrix);
fmt(raw,"B7:B8006"); fmt(raw,"C7:R8006","0.00000");
matrix=null;
const ok=trials.filter(r=>r.pulse==="candidate");
style(cycles,"Медианные пульсовые волны, мОм",
  ["Изменение от начала цикла. Каждая волна приведена к 201 точке между последовательными метками ЭКГ. Полоса фильтра 0,7–12 Гц.",
   "Приведены семь пар с пятью общими циклами или более. У2 лёжа, 100 мм, исключено. Источник — частные таблицы кривых с окончанием _phase.csv."],
  ["Фаза, %",...ok.map(r=>heads[trials.indexOf(r)])],[12,...ok.map(()=>19)],201);
const waves=Array.from({length:201},(_,i)=>[i/2]);
for(let i=0;i<ok.length;i+=2){
  const t=csv("curves/"+ok[i].trial+"_phase");
  t.forEach((v,j)=>waves[j].push(n(v.bei1_median_mohm),n(v.bei2_median_mohm)));
}
put(cycles,waves);fmt(cycles,"B7:B207","0.0");fmt(cycles,"C7:P207");
style(log,"Отбор записей за 19 ноября 2026 года",
  ["Первый канал — справа на спине. Второй указан в таблице. Начало и конец окна отсчитаны от начала файла. Правая граница исключена.",
   "Окна соответствуют предполагаемой задержке на вдохе. Размах оценён от пяти общих циклов. Все причины отказа и предупреждения сохранены в registry.csv."],
  ["Код","Поза","Спина, мм","Второй канал","Начало, с","Конец, с","Общие циклы","Размах","Пара в III","Особенности"],[9,11,13,19,12,12,12,14,12,32],25);
put(log,records.map(v=>[user(v.subject),posture(v.posture),n(v.mm),v.pair==="back_arm"?"Руки":"Спина слева",
 n(v.start_s),n(v.end_s),n(v.cycles),v.pulse==="candidate"?"Оценён":"Исключён",v.matched==="1"?"Да":"Нет",warning(v)]));
style(mesh,"Серия III. Различия между сетками и способами задания тканей",
  ["На L2 сначала использованы доли тканей родителя L1, затем доли заново определены по КТ. Первые три значения импеданса приведены в омах.",
   "Разности выражены в мОм. Суммарная разность сопоставляет последнюю и первую опоры. Источник — grid.csv, показатель z_ohm."],
  ["Код","Спина, мм","Канал","L1, Ом","L2, доли L1, Ом","L2, доли КТ, Ом","Сетка, мОм","Доли, мОм","Сумма, мОм"],[10,14,14,15,20,20,17,17,17],8);
put(mesh,basic.map(r=>{
  const g=grid.find(x=>x.setup===r.setup&&x.lead===r.lead);
  return [user(r.subject),n(r.mm),label(r),n(g.previous),n(g.inherit),n(g.fresh)];
}));
mesh.getRange("H7:J14").formulas=basic.map((_,i)=>["=(F"+(i+7)+"-E"+(i+7)+")*1000","=(G"+(i+7)+"-F"+(i+7)+")*1000","=H"+(i+7)+"+I"+(i+7)]);
fmt(mesh,"E7:J14","0.000000");
style(sense,"Чувствительность модели и проверка шага по ρ сердца",
  ["Производные Z по ln ρ приведены в омах. Мягкие ткани без отдельно выделенной жировой ткани включают продолжения рук. Область лёгких единая.",
   "Последний столбец — конечная разность при изменении ln ρ сердца на −0,001, мОм. Геометрия неизменна. Источник — серия III, опора L2, levels.csv."],
  ["Код","Спина, мм","Канал","Мягкие ткани, Ом","Жир, Ом","Лёгкие, Ом","Кость, Ом","Сердце, Ом","Шаг сердца, мОм"],
  [10,14,14,21,15,16,15,16,22],8);
put(sense,basic.map(r=>[user(r.subject),n(r.mm),label(r),...["soft","fat","lung","bone","heart"].map(k=>n(r["J_"+k+"_ohm"])),n(r.heart_step_mohm)]));
fmt(sense,"E7:J14","0.000000");
style(report,"Записи со спины и рук. Сопоставление с моделью на сетке L2",
  ["«Скорпион», 100 кГц, 19.11.2026. Сравнение в пределах одной записи. Разность равна расчёту минус медиана исходной записи. Процент отсчитан от записи.",
   "У участника У2 лёжа при 100 мм приняты три цикла. Размах не оценён. Сдвиг окна на ±1 с проверяет выбор участка. Абсолютная погрешность прибора неизвестна."],
  ["Код","Поза","Спина, мм","Канал","Запись, Ом","Расчёт, Ом","Разность, Ом","Разность, %","Циклы","Q1, мОм","Размах, мОм","Q3, мОм","Сдвиг окна, мОм","Смена полосы, %"],
  [9,11,12,12,13,13,14,14,10,12,14,12,15,15],16);
put(report,trials.map(r=>[user(r.subject),posture(r.posture),n(r.mm),label(r),null,null,null,null,n(r.common),
                           n(r.q25_mohm),n(r.median_ptp_mohm),n(r.q75_mohm),n(r.shift_abs_ohm)*1000,
                           r.filter_change_pct?n(r.filter_change_pct)/100:null]));
report.getRange("F7:I22").formulas=trials.map((r,i)=>{
  const t=i+7,c=col(i+1),ref=7+basic.findIndex(j=>j.setup===r.setup&&j.lead===r.lead);
  return ["=MEDIAN('Записи'!"+c+"7:"+c+"8006)","='Сетка'!G"+ref,"=G"+t+"-F"+t,'=IFERROR(H'+t+'/F'+t+',"n.a.")'];
});
fmt(report,"F7:H22");fmt(report,"I7:I22","0.00%");fmt(report,"K7:N22","0.00");fmt(report,"O7:O22","0.0%");
for(let i=0;i<trials.length;i++){
  const r=trials[i],j=i+7;
  report.getRange("E"+j).format.font.color=r.channel==="1"?teal:rust;
  if (r.pulse!=="candidate") {report.getRange("J"+j+":M"+j).format.fill="#FCE8E5";report.getRange("J"+j).format.font.color=red;}
  if(n(r.filter_change_pct)>20)report.getRange("O"+j).format.font.color=red;
}
for(const [sheet,range] of [[report,"B7:E22"],[log,"B7:E31"],[mesh,"B7:D14"],[sense,"B7:D14"]])sheet.getRange(range).format.horizontalAlignment="center";
const preview=await wb.render({sheetName:"Сравнение",range:"A1:O23",scale:1,format:"png"});
writeFileSync(file("sheet_check.png"),new Uint8Array(await preview.arrayBuffer()));
const output=await SpreadsheetFile.exportXlsx(wb);
await output.save(file("back_19_11.xlsx"));
console.log("XLSX",names.length,8000,ok.length);
