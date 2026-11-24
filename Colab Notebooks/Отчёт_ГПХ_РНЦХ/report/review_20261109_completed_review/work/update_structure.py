"""Техническая нумерация и содержание; история авторских правок не нормализуется Word."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from copy import deepcopy
from lxml import etree as E
import json,re,hashlib
HERE=Path(__file__).resolve().parent
PATH=HERE.parent/'Отчёт_ГПХ_РНЦХ_20261109_методика_УО_рецензирование.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main';M='http://schemas.openxmlformats.org/officeDocument/2006/math'
NS={'w':W,'m':M};q=lambda n:'{'+W+'}'+n
def serialize(r):return E.tostring(r,encoding='UTF-8',xml_declaration=True,standalone=True)
with ZipFile(PATH) as z:parts={n:z.read(n) for n in z.namelist()}
root=E.fromstring(parts['word/document.xml']);body=root.find(q('body'))
def text(p):return ''.join(p.xpath('.//w:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()|.//m:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()',namespaces=NS))
def run(t=None):
 r=E.Element(q('r'));rp=E.SubElement(r,q('rPr'));E.SubElement(rp,q('sz'),{q('val'):'24'})
 if t is not None:te=E.SubElement(r,q('t'));te.text=t;te.set('{http://www.w3.org/XML/1998/namespace}space','preserve')
 return r
def field(p,code,value='0'):
 r=run();E.SubElement(r,q('fldChar'),{q('fldCharType'):'begin'});p.append(r)
 r=run();E.SubElement(r,q('instrText')).text=' '+code+' ';p.append(r)
 r=run();E.SubElement(r,q('fldChar'),{q('fldCharType'):'separate'});p.append(r)
 p.append(run(value));r=run();E.SubElement(r,q('fldChar'),{q('fldCharType'):'end'});p.append(r)

# Содержимое поля TOC не является авторским научным текстом; обновляем его отдельно.
toc_start=None;toc_end=None;depth=0;active=False
for bi,el in enumerate(body):
 for node in el.iter():
  if node.tag==q('fldChar'):
   k=node.get(q('fldCharType'))
   if k=='begin':depth+=1
   elif k=='end':
    depth-=1
    if active and depth==0:toc_end=bi;active=False;break
  elif node.tag==q('instrText') and (node.text or '').strip().startswith('TOC '):toc_start=bi;active=True
 if toc_end is not None:break
assert toc_start is not None and toc_end is not None
old_toc=list(body)[toc_start:toc_end+1]
assert not any(x.xpath('.//w:commentRangeStart|.//w:ins|.//w:del',namespaces=NS) for x in old_toc),'TOC содержит рецензию'
style1=deepcopy(old_toc[0].find(q('pPr')))
style2=deepcopy(old_toc[4].find(q('pPr')))
headings=[];bid=max(int(x) for x in root.xpath('.//w:bookmarkStart/@w:id',namespaces=NS))+100
for p in body.findall(q('p')):
 st=p.find('w:pPr/w:pStyle',NS)
 if st is None or st.get(q('val')) not in ['1','21']:continue
 if p.find('w:pPr/w:rPr/w:del',NS) is not None and not text(p):continue
 title=text(p)
 if not title:continue
 bid+=1;name=f'_SVH{len(headings)+1:03d}'
 start=E.Element(q('bookmarkStart'),{q('id'):str(bid),q('name'):name});end=E.Element(q('bookmarkEnd'),{q('id'):str(bid)})
 p.insert(1 if p.find(q('pPr')) is not None else 0,start);p.append(end)
 headings.append((title,name,st.get(q('val'))))
for el in old_toc:body.remove(el)
for i,(title,name,style) in enumerate(headings):
 p=E.Element(q('p'));p.append(deepcopy(style1 if style=='1' else style2))
 if i==0:
  r=run();E.SubElement(r,q('fldChar'),{q('fldCharType'):'begin'});p.append(r)
  r=run();E.SubElement(r,q('instrText')).text=' TOC \\o "1-2" \\h \\z \\u ';p.append(r)
  r=run();E.SubElement(r,q('fldChar'),{q('fldCharType'):'separate'});p.append(r)
 h=E.SubElement(p,q('hyperlink'),{q('anchor'):name,q('history'):'1'});h.append(run(title))
 r=run();E.SubElement(r,q('tab'));h.append(r);field(h,f'PAGEREF {name} \\h')
 if i==len(headings)-1:
  r=run();E.SubElement(r,q('fldChar'),{q('fldCharType'):'end'});p.append(r)
 body.insert(toc_start+i,p)
parts['word/document.xml']=serialize(root)
with ZipFile(PATH,'w',ZIP_DEFLATED) as z:
 for n,b in parts.items():z.writestr(n,b)
(HERE/'structure_audit.json').write_text(json.dumps({'headings':headings,'old_toc_paragraphs':len(old_toc),'new_toc_paragraphs':len(headings),'path':str(PATH),'sha256':hashlib.sha256(PATH.read_bytes()).hexdigest()},ensure_ascii=False,indent=2),encoding='utf-8')
print(len(headings),'записей содержания')
