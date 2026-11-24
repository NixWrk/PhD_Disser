"""Оформляет самостоятельные замечания критика в отдельной рецензируемой копии."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy
from datetime import datetime, timezone
from collections import Counter
import json, hashlib, re
from lxml import etree as E

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ANALYSIS=BASE/'analysis'
SOURCE=HERE/'source_snapshot.docx'
OUT=BASE/'Отчёт_ГПХ_РНЦХ_20261109_независимая_критическая_рецензия.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M='http://schemas.openxmlformats.org/officeDocument/2006/math'
W14='http://schemas.microsoft.com/office/word/2010/wordml'
W15='http://schemas.microsoft.com/office/word/2012/wordml'
CID='http://schemas.microsoft.com/office/word/2016/wordml/cid'
CEX='http://schemas.microsoft.com/office/word/2018/wordml/cex'
NS={'w':W,'m':M}
q=lambda s:'{'+W+'}'+s
def serial(x):return E.tostring(x,xml_declaration=True,encoding='UTF-8',standalone=True)
def visible(p):return ''.join(p.xpath('.//w:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()|.//m:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()',namespaces=NS))
def semantic(e):return(e.tag,sorted(e.attrib.items()),e.text,[(semantic(c)) for c in e if not(c.tag==q('rPr') and not len(c) and not c.attrib)])
def scrub(text):
 # Обозначения участников задаёт рецензент по источнику. Автоматическое
 # переименование имён могло бы незаметно перепутать участников.
 return str(text)
def clean_md(s):
 s=re.sub(r'\[([^\]]+)\]\((?:<)?[^\)]+(?:>)?\)',r'\1',s)
 return s.replace('**','').replace('`','')

manifest=json.loads((HERE/'source_manifest.json').read_text(encoding='utf8'))
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==manifest['sha256']
data=json.loads((ANALYSIS/'findings.json').read_text(encoding='utf8'))
findings=data['findings'];assert findings,'Отсутствуют содержательные замечания'
assert len({x['id'] for x in findings})==len(findings)
with ZipFile(SOURCE) as z:parts={n:z.read(n) for n in z.namelist()}
root=E.fromstring(parts['word/document.xml']);original=deepcopy(root)
body=root.find(q('body'));paras=root.xpath('.//w:body//w:p',namespaces=NS)
byid={p.get('{'+W14+'}paraId'):p for p in paras if p.get('{'+W14+'}paraId')}
original_text={id:visible(p) for id,p in byid.items()}
comments=E.fromstring(parts['word/comments.xml']);oldcomments=deepcopy(comments)
extras={n:E.fromstring(parts[n]) for n in ['word/commentsExtended.xml','word/commentsIds.xml','word/commentsExtensible.xml']}
oldextras={n:deepcopy(r) for n,r in extras.items()}
allids=[int(v) for v in root.xpath('//@w:id',namespaces=NS) if v.isdigit()]
counter=max(allids+[100000])+1000
date=datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00','Z')
newrevs=set();newcomments=[];newbookmarks=[];newparas=set();applied=[];heading_changes=[]
usedpara=set(root.xpath('//@w14:paraId',namespaces={'w14':W14}))|set(comments.xpath('//@w14:paraId',namespaces={'w14':W14}))
pid=0x6B000000
def next_id():
 global counter
 counter+=1;return str(counter)
def para_id():
 global pid
 pid+=1
 while f'{pid:08X}' in usedpara:pid+=1
 value=f'{pid:08X}';usedpara.add(value);return value
def revision(kind):
 id=next_id();newrevs.add(id);return E.Element(q(kind),{q('id'):id,q('author'):'nix',q('date'):date})
def run(text,size=None,bold=False):
 r=E.Element(q('r'));rp=E.SubElement(r,q('rPr'))
 if size:E.SubElement(rp,q('sz'),{q('val'):str(size)});E.SubElement(rp,q('szCs'),{q('val'):str(size)})
 E.SubElement(rp,q('rFonts'),{q('ascii'):'Times New Roman',q('hAnsi'):'Times New Roman'})
 E.SubElement(rp,q('color'),{q('val'):'000000'})
 if bold:E.SubElement(rp,q('b'))
 E.SubElement(r,q('t'),{'{http://www.w3.org/XML/1998/namespace}space':'preserve'}).text=scrub(text)
 return r
def new_paragraph(text,kind='body'):
 id=para_id();newparas.add(id);p=E.Element(q('p'),{'{'+W14+'}paraId':id});pp=E.SubElement(p,q('pPr'))
 E.SubElement(pp,q('pStyle'),{q('val'):'aa' if kind=='title' else 'af'})
 if kind in ['title','heading']:E.SubElement(pp,q('keepNext'))
 E.SubElement(pp,q('spacing'),{q('before'):'180' if kind=='heading' else '0',q('after'):'120',q('line'):'276',q('lineRule'):'auto'});E.SubElement(pp,q('ind'),{q('firstLine'):'0'})
 E.SubElement(pp,q('jc'),{q('val'):'center' if kind=='title' else 'left'})
 rp=E.SubElement(pp,q('rPr'));rp.append(revision('ins'))
 ins=revision('ins');ins.append(run(clean_md(text),32 if kind=='title' else 28,kind in ['title','heading']));p.append(ins);return p
def delete_visible(node):
 for child in list(node):
  if child.tag in [q('del'),q('moveFrom'),q('pPr'),q('rPr')]:continue
  if child.tag==q('r'):
   if not child.findall(q('t')):continue
   pos=node.index(child);node.remove(child);d=revision('del')
   for t in child.findall(q('t')):t.tag=q('delText')
   d.append(child);node.insert(pos,d)
  elif child.tag not in [q('commentRangeStart'),q('commentRangeEnd'),q('bookmarkStart'),q('bookmarkEnd')]:delete_visible(child)
def replace_plain(p,text):
 delete_visible(p);ins=revision('ins');ins.append(run(text))
 # Вставка остаётся внутри диапазона нового комментария и закладки.
 pos=1 if p.find(q('pPr')) is not None else 0
 while pos<len(p) and p[pos].tag in [q('bookmarkStart'),q('commentRangeStart')]:pos+=1
 p.insert(pos,ins)

# Проверка адресов выполняется целиком до изменения первого абзаца.
targets={}
for f in findings:
 a=f['anchor'];id=a.get('para_id');num=a.get('paragraph')
 p=byid.get(id) if id else (paras[int(num)-1] if num else None)
 assert p is not None,('Не найден адрес',f['id'],a)
 if num:assert paras[int(num)-1] is p,('Номер и paraId расходятся',f['id'])
 quote=a.get('quote','');text=visible(p)
 assert quote and quote in text,('Цитата не совпала',f['id'],quote,text)
 assert f.get('problem') and f.get('recommendation'),('Неполное замечание',f['id'])
 targets[f['id']]=p

PRIORITY={'critical':'Критическое','major':'Существенное','minor':'Локальное','editorial':'Редакционное'}
durable_ids=set(extras['word/commentsIds.xml'].xpath('//@cid:durableId',namespaces={'cid':CID}))
durable_counter=0x6D000000
def comment_lines(f):
 lines=[f"Критическая рецензия {f['id']}. {PRIORITY.get(f['priority'],f['priority'])}. {f['category']}. {f['title']}",
  'Фрагмент: «'+f['anchor']['quote']+'»',
  'Замечание: '+f['problem']]
 if f.get('consequence'):lines.append('Значение замечания: '+f['consequence'])
 if f.get('evidence'):
  for e in f['evidence']:
   label=e.get('label') or e.get('source','');loc=e.get('location','');support=e.get('support','')
   lines.append('Основание: '+str(label)+(('; '+str(loc)) if loc else '')+(('. '+str(support)) if support else ''))
 lines.append('Предложение: '+f['recommendation'])
 repl=f.get('replacement')
 if repl:lines.append('Предлагаемая формулировка: '+repl['new'])
 if f.get('confidence'):lines.append('Статус замечания: '+f['confidence'])
 return [scrub(clean_md(s)) for s in lines]

for f in findings:
 p=targets[f['id']];cid=next_id();newcomments.append(cid)
 # Привязка к полному абзацу сохраняет существующие диапазоны и математические объекты.
 pos=1 if p.find(q('pPr')) is not None else 0
 p.insert(pos,E.Element(q('commentRangeStart'),{q('id'):cid}));p.append(E.Element(q('commentRangeEnd'),{q('id'):cid}))
 ref=E.SubElement(p,q('r'));rp=E.SubElement(ref,q('rPr'));E.SubElement(rp,q('rStyle'),{q('val'):'affa'});E.SubElement(ref,q('commentReference'),{q('id'):cid})
 bid=next_id();newbookmarks.append(bid);p.insert(pos,E.Element(q('bookmarkStart'),{q('id'):bid,q('name'):'_Critic_'+f['id']}));p.append(E.Element(q('bookmarkEnd'),{q('id'):bid}))
 c=E.SubElement(comments,q('comment'),{q('id'):cid,q('author'):'nix',q('initials'):'NX',q('date'):date})
 cpids=[]
 for line in comment_lines(f):
  cp_id=para_id();cpids.append(cp_id);cp=E.SubElement(c,q('p'),{'{'+W14+'}paraId':cp_id});pp=E.SubElement(cp,q('pPr'));E.SubElement(pp,q('pStyle'),{q('val'):'affb'});cp.append(run(line,22))
 durable_counter+=1
 while f'{durable_counter:08X}' in durable_ids:durable_counter+=1
 durable=f'{durable_counter:08X}';durable_ids.add(durable)
 # Word связывает расширенные свойства комментария с последним абзацем комментария.
 cpid=cpids[-1]
 E.SubElement(extras['word/commentsExtended.xml'],'{'+W15+'}commentEx',{'{'+W15+'}paraId':cpid,'{'+W15+'}done':'0'})
 E.SubElement(extras['word/commentsIds.xml'],'{'+CID+'}commentId',{'{'+CID+'}paraId':cpid,'{'+CID+'}durableId':durable})
 E.SubElement(extras['word/commentsExtensible.xml'],'{'+CEX+'}commentExtensible',{'{'+CEX+'}durableId':durable,'{'+CEX+'}dateUtc':date})

modified=set()
for f in findings:
 repl=f.get('replacement')
 if not repl:continue
 p=targets[f['id']];id=p.get('{'+W14+'}paraId');old=visible(p)
 if p.xpath('.//m:oMath[not(ancestor::w:del)]|.//w:instrText[not(ancestor::w:del)]|.//w:drawing[not(ancestor::w:del)]|.//w:pict[not(ancestor::w:del)]|.//w:object[not(ancestor::w:del)]|.//w:hyperlink[not(ancestor::w:del)]|.//w:footnoteReference[not(ancestor::w:del)]|.//w:tab[not(ancestor::w:del)]|.//w:br[not(ancestor::w:del)]',namespaces=NS):
  applied.append({'finding':f['id'],'mode':'proposal_in_comment','reason':'Формулы, поля, ссылки, рисунки и специальные элементы абзаца сохраняются; предложение приведено в комментарии'});continue
 if p.xpath('./w:pPr/w:pStyle[@w:val="1" or @w:val="21"]',namespaces=NS):
  applied.append({'finding':f['id'],'mode':'proposal_in_comment','reason':'Изменение заголовка и структуры содержания оставлено для рассмотрения в комментарии'});continue
 if id in modified:
  applied.append({'finding':f['id'],'mode':'proposal_in_comment','reason':'К абзацу уже предложена другая рецензируемая замена'});continue
 if repl['kind']=='paragraph':
  assert repl['old']==old,('Исходный абзац замены не совпал',f['id']);new=repl['new']
 elif repl['kind']=='text':
  assert old.count(repl['old'])==1,('Фрагмент замены неоднозначен',f['id']);new=old.replace(repl['old'],repl['new'],1)
 else:raise ValueError(('Неизвестный вид замены',f['id'],repl['kind']))
 assert new.strip();replace_plain(p,new);modified.add(id);applied.append({'finding':f['id'],'mode':'tracked_replacement','para_id':id,'before':old,'after':new})

# Сводка рецензента и навигация находятся перед неизменённой структурой отчёта.
preface=[new_paragraph('Критическая рецензия отчёта об оценке ударного объёма','title'),
 new_paragraph('Редакция отчёта от 9 ноября 2026 года. Отдельная копия для рассмотрения замечаний.'),
 new_paragraph('Новые замечания отдельного агента обозначены K01, K02 и далее. Они приведены в комментариях Word; конкретные текстовые предложения внесены как исправления с авторством nix. Предыдущие комментарии и исправления сохранены. Страницы в замечаниях относятся к исходной редакции, если не указано иное.')]
for line in (ANALYSIS/'summary.md').read_text(encoding='utf8').splitlines():
 line=line.strip()
 if not line:continue
 if line.startswith('#'):preface.append(new_paragraph(line.lstrip('# ').strip(),'heading'))
 else:preface.append(new_paragraph(re.sub(r'^[-*]\s+','• ',line)))
preface.append(new_paragraph('Переходы к замечаниям','heading'))
for f in findings:
 p=new_paragraph('');ins=p.find(q('ins'));ins.remove(ins[0]);h=E.SubElement(ins,q('hyperlink'),{q('anchor'):'_Critic_'+f['id'],q('history'):'1'})
 h.append(run(f"{f['id']} — {PRIORITY.get(f['priority'],f['priority'])}. {f['title']}",24));preface.append(p)
end=new_paragraph('');ins=end.find(q('ins'));ins.remove(ins[0]);rr=E.SubElement(ins,q('r'));E.SubElement(rr,q('br'),{q('type'):'page'});preface.append(end)
for i,p in enumerate(preface):body.insert(i,p)

settings=E.fromstring(parts['word/settings.xml']);tr=settings.find(q('trackRevisions'))
if tr is None:tr=E.SubElement(settings,q('trackRevisions'))
tr.set(q('val'),'true');rv=settings.find(q('revisionView'))
if rv is None:rv=E.SubElement(settings,q('revisionView'))
for k in ['markup','comments','insDel','formatting']:rv.set(q(k),'1')

# Проверка того, что существующая рецензия сохранена.
assert all(semantic(a)==semantic(b) for a,b in zip(oldcomments,comments))
for n,old in oldextras.items():assert all(semantic(a)==semantic(b) for a,b in zip(old,extras[n])),n
for tag in ['commentRangeStart','commentRangeEnd','commentReference']:
 old=Counter(original.xpath('.//w:'+tag+'/@w:id',namespaces=NS));new=Counter(root.xpath('.//w:'+tag+'/@w:id',namespaces=NS));assert all(new[k]==v for k,v in old.items())
assert len(comments)==len(oldcomments)+len(findings)
parts['word/document.xml']=serial(root);parts['word/comments.xml']=serial(comments);parts['word/settings.xml']=serial(settings)
for n,r in extras.items():parts[n]=serial(r)
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
 for n,b in parts.items():z.writestr(n,b)
audit={'source_sha256':manifest['sha256'],'output_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),'comments_before':len(oldcomments),'comments_added':len(findings),'comments_after':len(comments),'new_revision_ids':sorted(newrevs,key=int),'new_comment_ids':newcomments,'new_bookmark_ids':newbookmarks,'new_preface_para_ids':sorted(newparas),'applied':applied,'heading_changes':heading_changes,'author':'nix','source_immutable':hashlib.sha256(SOURCE.read_bytes()).hexdigest()==manifest['sha256'],'agent_findings_sha256':hashlib.sha256((ANALYSIS/'findings.json').read_bytes()).hexdigest()}
(HERE/'build_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'output':str(OUT),'comments':len(findings),'tracked_replacements':sum(x['mode']=='tracked_replacement' for x in applied),'preface_paragraphs':len(preface)},ensure_ascii=False,indent=2))
