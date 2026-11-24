"""Адресные рецензируемые изменения последнего доставленного Word."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy
from datetime import datetime, timezone
import json, hashlib, re, csv, sys
from lxml import etree as E

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
SOURCE=BASE/'source_snapshot.docx'
OUT=BASE/'Отчёт_ГПХ_РНЦХ_20261109_ЭКГ_и_рецензии.docx'
CALC=HERE.parents[2]/'calculation_20261109_ecg_boundaries_fem'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M='http://schemas.openxmlformats.org/officeDocument/2006/math'
W14='http://schemas.microsoft.com/office/word/2010/wordml'
q=lambda x:'{'+W+'}'+x
NS={'w':W,'m':M}
def serial(x):return E.tostring(x,xml_declaration=True,encoding='UTF-8',standalone=True)
def visible(p):return ''.join(p.xpath('.//w:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()|.//m:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()',namespaces=NS))
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='016362357dca171d60dc4bc97ca6e72e343f997496715c2ccaaa6d259e76b563'
with ZipFile(SOURCE) as z:parts={n:z.read(n) for n in z.namelist()}
root=E.fromstring(parts['word/document.xml']);original=deepcopy(root)
paras=root.xpath('.//w:body//w:p',namespaces=NS)
byid={p.get('{'+W14+'}paraId'):p for p in paras}
rid=max(int(v) for v in root.xpath('//@w:id',namespaces=NS) if v.isdigit())+1000
pid=0x69000000
date=datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00','Z')
newids=set();newpids=set();edits=[]
def rev(kind):
 global rid
 rid+=1;newids.add(str(rid));return E.Element(q(kind),{q('id'):str(rid),q('author'):'nix',q('date'):date})
def run(t,size=None):
 r=E.Element(q('r'))
 if size:
  rp=E.SubElement(r,q('rPr'));E.SubElement(rp,q('rFonts'),{q('ascii'):'Times New Roman',q('hAnsi'):'Times New Roman'});E.SubElement(rp,q('sz'),{q('val'):str(size)})
 E.SubElement(r,q('t'),{'{http://www.w3.org/XML/1998/namespace}space':'preserve'}).text=t
 return r
def delete(node):
 for ch in list(node):
  if ch.tag in [q('del'),q('moveFrom'),q('pPr'),q('rPr')]:continue
  if ch.tag==q('r') and any(ch.find(q(s)) is not None for s in ['t','instrText','fldChar','drawing','pict','footnoteReference']):
   at=node.index(ch);node.remove(ch);d=rev('del')
   for t in ch.findall(q('t')):t.tag=q('delText')
   for t in ch.findall(q('instrText')):t.tag=q('delInstrText')
   d.append(ch);node.insert(at,d)
  elif ch.tag in ['{'+M+'}oMath','{'+M+'}oMathPara']:
   at=node.index(ch);node.remove(ch);d=rev('del');d.append(ch);node.insert(at,d)
  elif ch.tag not in [q('commentRangeStart'),q('commentRangeEnd'),q('bookmarkStart'),q('bookmarkEnd')]:delete(ch)
def replace(p,text):
 before=visible(p)
 if before==text:return
 code=next((s for s in p.xpath('.//w:instrText[not(ancestor::w:del)]/text()',namespaces=NS) if s.strip().startswith(('SEQ Table','SEQ Figure'))),None)
 delete(p);ins=rev('ins')
 mt=re.match(r'((?:Таблица|Рисунок)\s+)(\d+)(.*)',text,re.S) if code else None
 if mt:
  ins.append(run(mt[1]))
  for k in ['begin','code','separate','result','end']:
   r=E.SubElement(ins,q('r'))
   if k=='code':E.SubElement(r,q('instrText')).text=code
   elif k=='result':E.SubElement(r,q('t')).text=mt[2]
   else:E.SubElement(r,q('fldChar'),{q('fldCharType'):k})
  ins.append(run(mt[3]))
 else:ins.append(run(text,24 if p.xpath('ancestor::w:tc',namespaces=NS) else None))
 p.insert(1 if p.find(q('pPr')) is not None else 0,ins)
 edits.append({'para_id':p.get('{'+W14+'}paraId'),'original_index':paras.index(p)+1 if p in paras else None,'before':before,'after':text})
def paragraph(text,style='af',size=None):
 global pid
 pid+=1;p=E.Element(q('p'),{'{'+W14+'}paraId':f'{pid:08X}'});newpids.add(f'{pid:08X}')
 pp=E.SubElement(p,q('pPr'));E.SubElement(pp,q('pStyle'),{q('val'):style});rp=E.SubElement(pp,q('rPr'));rp.append(rev('ins'))
 ins=rev('ins');ins.append(run(text,size));p.append(ins);return p
def after(anchor,elements):
 par=anchor.getparent();at=par.index(anchor)+1
 for i,x in enumerate(elements):par.insert(at+i,x)
def table(headers,rows,widths):
 t=E.Element(q('tbl'));pr=E.SubElement(t,q('tblPr'));E.SubElement(pr,q('tblW'),{q('w'):'9354',q('type'):'dxa'});E.SubElement(pr,q('tblLayout'),{q('type'):'fixed'})
 borders=E.SubElement(pr,q('tblBorders'))
 for side in ['top','left','bottom','right','insideH','insideV']:E.SubElement(borders,q(side),{q('val'):'single',q('sz'):'4',q('color'):'000000'})
 grid=E.SubElement(t,q('tblGrid'))
 for w in widths:E.SubElement(grid,q('gridCol'),{q('w'):str(w)})
 for nr,row in enumerate([headers]+rows):
  tr=E.SubElement(t,q('tr'));trp=E.SubElement(tr,q('trPr'));trp.append(rev('ins'));E.SubElement(trp,q('cantSplit'))
  if nr==0:E.SubElement(trp,q('tblHeader'))
  for val,w in zip(row,widths):
   tc=E.SubElement(tr,q('tc'));tcp=E.SubElement(tc,q('tcPr'));E.SubElement(tcp,q('tcW'),{q('w'):str(w),q('type'):'dxa'})
   p=paragraph(str(val),size=24);pp=p.find(q('pPr'));E.SubElement(pp,q('ind'),{q('firstLine'):'0'});E.SubElement(pp,q('spacing'),{q('after'):'60',q('before'):'60',q('line'):'240',q('lineRule'):'auto'});tc.append(p)
 return t
def caption(text,kind,number):
 p=paragraph('',style='af5');p.find(q('pPr')).append(E.Element(q('keepNext')));E.SubElement(p.find(q('pPr')),q('ind'),{q('firstLine'):'0'})
 ins=p.find(q('ins'));ins.clear();ins.attrib.update({q('id'):str(rid),q('author'):'nix',q('date'):date});ins.append(run(('Таблица' if kind=='Table' else 'Рисунок')+' '))
 for k in ['begin','code','separate','result','end']:
  r=E.SubElement(ins,q('r'))
  if k=='code':E.SubElement(r,q('instrText')).text=' SEQ '+kind+' \\* ARABIC '
  elif k=='result':E.SubElement(r,q('t')).text=str(number)
  else:E.SubElement(r,q('fldChar'),{q('fldCharType'):k})
 ins.append(run(' — '+text));return p
def fmt(x,d=6):
 if x is None:return 'Не определён'
 return format(float(x),f'.{d}g').replace('.',',').replace('e-','·10⁻')

CONTENT=json.loads((HERE/'method_edits.json').read_text(encoding='utf8'))
for id,text in CONTENT['replace'].items():replace(byid[id],text)
for id,texts in CONTENT.get('after',{}).items():after(byid[id],[paragraph(s) for s in texts])

# Замечания и цветные выделения адресуются к сохранённому исходному документу.
alex=json.loads((HERE/'alex_edits_applied.json').read_text(encoding='utf8'))
for no,text in alex.get('apply_map',{}).get('REPLACE',{}).items():
 p=paras[int(no)-1]
 pre=alex.get('apply_preconditions',{}).get(no)
 if pre:assert p.get('{'+W14+'}paraId')==pre['para_id'] and visible(p)==pre['exact_visible_text'],('Alex anchor changed',no)
 assert not (p.get('{'+W14+'}paraId','').startswith('6500')),('Глава 6 обрабатывается отдельно',no)
 replace(p,text)

# Новая таблица ЭКГ после описания границ; прежняя таблица 5 сохраняет n и RR.
ecg=json.loads((CALC/'ecg_endpoint_inputs.json').read_text(encoding='utf8'))
rows=[]
for r in ecg['records']:
 rows.append([f"{r['participant_code']}, {r['record_number']}",fmt(r['QRS_onset_relative_s']*1000,5),fmt(r['T_end_relative_s']*1000,5),fmt(r['Ts_QT_s']*1000,5),fmt(r['TPR_peak_s']*1000,5)])
cap=caption('Временные признаки медианного ЭКГ-комплекса каждой записи','Table',6)
tb=table(['Доброволец, запись','Начало QRS относительно R, мс','Конец T относительно R, мс','Интервал QRS–T, мс','Пик P — пик R, мс'],rows,[1870,1870,1870,1870,1874])
anchor=byid['6500002C']
# Добавленные текстовые пояснения должны предшествовать таблице.
tail=anchor
for _ in CONTENT.get('after',{}).get('6500002C',[]):tail=tail.getnext()
after(tail,[cap,tb])

# Рисунок основных ЭКГ-ансамблей встроен как новая рецензируемая иллюстрация.
from docx import Document
from docx.shared import Cm
doc=Document();pic=doc.add_picture(str(CALC/'ecg_review/ecg_boundaries_report.png'),width=Cm(16.5))
picp=paragraph('');picp.find(q('pPr')).append(E.Element(q('keepNext')))
E.SubElement(picp.find(q('pPr')),q('ind'),{q('firstLine'):'0'});E.SubElement(picp.find(q('pPr')),q('jc'),{q('val'):'center'})
ins=picp.find(q('ins'));ins.remove(ins[0]);drawing=deepcopy(pic._inline.getparent());rr=E.SubElement(ins,q('r'));rr.append(drawing)
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
REL='http://schemas.openxmlformats.org/package/2006/relationships'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
WP='http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
rels=E.fromstring(parts['word/_rels/document.xml.rels'])
relid='rIdECGBoundary20261109';assert not any(x.get('Id')==relid for x in rels)
E.SubElement(rels,'{'+REL+'}Relationship',{'Id':relid,'Type':R+'/image','Target':'media/ecg_boundaries_20261109.png'})
parts['word/_rels/document.xml.rels']=serial(rels)
parts['word/media/ecg_boundaries_20261109.png']=(CALC/'ecg_review/ecg_boundaries_report.png').read_bytes()
for b in drawing.iter('{'+A+'}blip'):b.set('{'+R+'}embed',relid)
for dp in drawing.iter('{'+WP+'}docPr'):dp.set('id','6911');dp.set('name','Границы ЭКГ У1 и У2');dp.set('descr','Пороговое начало QRS, пик P, касательная к концу T и изолиния TP')
fcap=caption('Определение временных границ на медианной ЭКГ основных записей У1 и У2. Серые линии — отдельные циклы; чёрная — медиана; зелёная — сглаживание для P и T. Начало QRS определено отдельно при окне 11 мс. Штриховая синяя линия — касательная к конечному спаду T; точечная — уровень TP, затенённый участок — интервал его оценки. Метки относятся к ансамблю.','Figure',16)
for x in list(fcap.find(q('pPr'))):
 if x.tag==q('keepNext'):fcap.find(q('pPr')).remove(x)
after(tb,[paragraph('Выбор электрических границ основных записей показан на рисунке 16. Сглаживание для P и T не используется для определения начала QRS.'),picp,fcap])

# Численные значения при новых границах; неизменная базовая FEM-задача не переоценивается.
runpath=CALC/'exploratory/runs/3989b7ee17beb5a0'
with (runpath/'endpoint_results.csv').open(encoding='utf-8-sig') as f:points=list(csv.DictReader(f))
for code,start in [('У1',0x650000DC),('У2',0x65000106)]:
 pts=[r for r in points if r['participant']==code and r['scenario']=='QRS_onset_to_T_end']
 assert len(pts)==2
 values=[]
 for r in pts:
  a=json.loads(r['dlogrho_soft_lung']);rho=json.loads(r['rho_all_ohm_m']);drho=json.loads(r['delta_rho_soft_lung_ohm_m'])
  values.append([r['deltaZT_ohm'],a[0],a[1],rho[0],rho[1],drho[0],drho[1],r['TT_tissue_term_ohm'],r['TT_geometry_remainder_ohm'],r['deltaV_ml'],r['V_ml'],r['R_mm'] or None])
 replace(byid[f'{start+1:08X}'],'Пороговое начало QRS');replace(byid[f'{start+2:08X}'],'Конец T')
 for j in range(12):
  for k in range(2):replace(byid[f'{start+4+j*3+k:08X}'],fmt(values[k][j]))
replace(byid['6500009F'],'Δzб при начале QRS, Ом');replace(byid['650000A0'],'Δzб при конце T, Ом')
for r,a,b in zip(ecg['records'],['650000A4','650000A9','650000AE','650000B3'],['650000A5','650000AA','650000AF','650000B4']):
 replace(byid[a],fmt(r['channels']['lateral']['deltaZ_ohm']['QRS_onset']))
 replace(byid[b],fmt(r['channels']['lateral']['deltaZ_ohm']['T_end']))

# Новая таблица сдвигает только прежние номера от 6; ссылки и подписи синхронны.
for p in paras:
 if p.get('{'+W14+'}paraId') in newpids:continue
 text=visible(p)
 def number(m):return m[1]+str(int(m[2])+1 if int(m[2])>=6 else int(m[2]))
 updated=re.sub(r'([Тт]аблиц[а-яё]*\s+)(\d+)',number,text)
 def fig_number(m):return m[1]+str(int(m[2])+1 if int(m[2])>=16 else int(m[2]))
 updated=re.sub(r'([Рр]исун[а-яё]*\s+)(\d+)',fig_number,updated)
 if updated!=text:replace(p,updated)

# Заголовок содержания — результат поля, его текст следует за заголовком главы.
for t in root.xpath('.//w:t[not(ancestor::w:del)]',namespaces=NS):
 if t.text=='5 Проверка анатомических и электрических моделей':t.text='5 Проверка геометрии и электрического отклика моделей грудной клетки'

# Режим рецензирования остаётся включённым.
settings=E.fromstring(parts['word/settings.xml'])
if settings.find(q('trackRevisions')) is None:E.SubElement(settings,q('trackRevisions'))
settings.find(q('trackRevisions')).set(q('val'),'true')
parts['word/settings.xml']=serial(settings)
parts['word/document.xml']=serial(root)

# Все прежние комментарии и медиа сохранены побайтно. Текст прежних правок не удалён.
with ZipFile(SOURCE) as z:
 for name in [n for n in z.namelist() if n.startswith('word/comments') or n.startswith('word/media/')]:assert parts[name]==z.read(name),name
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)
(HERE/'patch_audit.json').write_text(json.dumps({'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'output':str(OUT),'edits':edits,'new_revision_ids':sorted(newids,key=int),'new_paragraph_ids':sorted(newpids),'comments_unchanged':True,'source_immutable':True},ensure_ascii=False,indent=2),encoding='utf8')
print(OUT);print(len(edits),'адресных замен; комментарии сохранены')
