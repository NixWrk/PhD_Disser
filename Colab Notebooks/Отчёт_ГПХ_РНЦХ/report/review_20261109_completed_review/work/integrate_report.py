from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy
from datetime import datetime, timezone
import hashlib, json, re
from lxml import etree as E
from integration_text import REPLACE, DELETE, INSERT_AFTER, COMMENTS

HERE = Path(__file__).resolve().parent
SOURCE=HERE.parent/'author_review_snapshot.docx'
EXPECTED='fe6b9b4e2c39df3a0256b69274a983f5e567c35109619f6eea462f72cc7cc686'
OUT = HERE.parent / 'Отчёт_ГПХ_РНЦХ_20261109_методика_УО_рецензирование.docx'
METHOD=HERE.parents[2]/'methodology_sv_20261109/work/method_math.docx'
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
NS = {'w': W, 'm': M}
W14 = 'http://schemas.microsoft.com/office/word/2010/wordml'
W15 = 'http://schemas.microsoft.com/office/word/2012/wordml'
CID = 'http://schemas.microsoft.com/office/word/2016/wordml/cid'
CEX = 'http://schemas.microsoft.com/office/word/2018/wordml/cex'
DATE = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')
def q(n): return '{'+W+'}'+n
def m(n): return '{'+M+'}'+n
def serialize(root): return E.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)

raw = SOURCE.read_bytes()
assert hashlib.sha256(raw).hexdigest() == EXPECTED, 'Исходник изменился'
with ZipFile(SOURCE) as z:
    parts = {n: z.read(n) for n in z.namelist()}
root = E.fromstring(parts['word/document.xml'])
original = deepcopy(root)
paragraphs = root.xpath('.//w:body//w:p', namespaces=NS)
assert len(paragraphs) == 1140
source_p = {n: paragraphs[n-1] for n in range(1,1141)}
ids = [int(x) for x in root.xpath('//@w:id', namespaces=NS) if str(x).isdigit()]
nextid = max(ids+[100000])+1
new_revision_ids = set()
def revision(kind):
    global nextid
    rid = str(nextid); nextid += 1; new_revision_ids.add(rid)
    return E.Element(q(kind), {q('id'):rid, q('author'):'Codex', q('date'):DATE})

def mt(t):
    r=E.Element(m('r')); E.SubElement(r,m('t')).text=t
    return r
def sub(a,b):
    s=E.Element(m('sSub')); E.SubElement(s,m('e')).append(mt(a)); E.SubElement(s,m('sub')).append(mt(b)); return s
def sup(a,b):
    s=E.Element(m('sSup')); E.SubElement(s,m('e')).append(a); E.SubElement(s,m('sup')).append(mt(b)); return s
def frac(a,b):
    f=E.Element(m('f')); nu=E.SubElement(f,m('num')); de=E.SubElement(f,m('den'))
    nu.extend(a); de.extend(b); return f
def DH(): return sub('D','H')
def DL(): return sub('D','L')
def DR(): return sub('D','R')
def TRR(): return sub('T','RR')
def TPR(): return sub('T','PR')
def TS(): return sub('T','s')
def radical(items,degree=None):
    rad=E.Element(m('rad'));pr=E.SubElement(rad,m('radPr'))
    if degree is None:E.SubElement(pr,m('degHide'),{m('val'):'1'})
    de=E.SubElement(rad,m('deg'))
    if degree is not None:de.append(mt(str(degree)))
    E.SubElement(rad,m('e')).extend(items);return rad

FORMULAS = {
 'D_H = 4π(R₁³ − R₂³)/3': lambda:[DH(),mt(' = '),frac([mt('4π('),sup(sub('R','1'),'3'),mt(' − '),sup(sub('R','2'),'3'),mt(')')],[mt('3')])],
 'УО = D_H/2':lambda:[mt('УО = '),frac([DH()],[mt('2')])],
 'A ≈ k(D_L + D_R), k = T_s/(T_RR − T_PR)':lambda:[mt('A ≈ k('),DL(),mt(' + '),DR(),mt('),  k = '),frac([TS()],[TRR(),mt(' − '),TPR()])],
 'D_H = D_L + D_R − A':lambda:[DH(),mt(' = '),DL(),mt(' + '),DR(),mt(' − A')],
 'УО ≈ D_H/[2(1 − k)]':lambda:[mt('УО ≈ '),frac([DH()],[mt('2(1 − k)')])],
 '0 ≤ k < 1':lambda:[mt('0 ≤ k < 1')],
 'D_H':lambda:[DH()], 'D_L':lambda:[DL()], 'D_R':lambda:[DR()],
 'T_s':lambda:[TS()], 'T_RR':lambda:[TRR()], 'T_PR':lambda:[TPR()],
 'R₁':lambda:[sub('R','1')], 'R₂':lambda:[sub('R','2')],
 'rV=(3V/4π)^(1/3)':lambda:[sub('r','V'),mt('='),radical([frac([mt('3V')],[mt('4π')])],3)],
 '√(5 tr(C)/3)':lambda:[radical([frac([mt('5 tr(C)')],[mt('3')])])],
 'k=[V/((4π/3)∏√(5λᵢ))]^(1/3)':lambda:[mt('k='),radical([frac([mt('V')],[frac([mt('4π')],[mt('3')]),mt('∏'),radical([mt('5'),sub('λ','i')])])],3)],
 '√(5λᵢ)':lambda:[radical([mt('5'),sub('λ','i')])],
 'a_min,0':lambda:[sub('a','min,0')], 'a_max,0':lambda:[sub('a','max,0')],
}
formula_rx = re.compile('|'.join(re.escape(s) for s in sorted(FORMULAS,key=len,reverse=True)))
def text_run(text, properties=None):
    r=E.Element(q('r'))
    if properties is not None:r.append(deepcopy(properties))
    t=E.SubElement(r,q('t')); t.set('{http://www.w3.org/XML/1998/namespace}space','preserve'); t.text=text
    return r
def text_properties(p):
    for r in p.xpath('.//w:r[w:t and not(ancestor::w:del)]',namespaces=NS):
        props=r.find(q('rPr'))
        if props is not None:
            result=E.Element(q('rPr'))
            for child in props:
                if child.tag in [q('rFonts'),q('sz'),q('szCs'),q('lang')]:result.append(deepcopy(child))
            return result if len(result) else None
        return None
def content(text, properties=None):
    seq=[]; offset=0
    for match in formula_rx.finditer(text):
        if match.start()>offset: seq.append(text_run(text[offset:match.start()],properties))
        math=E.Element(m('oMath')); math.extend(FORMULAS[match.group()]()); seq.append(math); offset=match.end()
    if offset<len(text):seq.append(text_run(text[offset:],properties))
    return seq

def delete_visible(node):
    """Не трогает чужие удаления, ссылки комментариев и свойства форматирования."""
    for child in list(node):
        if child.tag in [q('del'),q('moveFrom'),q('pPr'),q('rPr')]:continue
        if child.tag==q('r'):
            ts=child.findall(q('t'))
            instructions=child.findall(q('instrText'))
            payload=ts+instructions+child.findall(q('fldChar'))+child.findall(q('footnoteReference'))+child.findall(q('endnoteReference'))+child.findall(q('drawing'))+child.findall(q('pict'))
            if not payload:continue
            deleted=revision('del'); pos=node.index(child); node.remove(child)
            for t in ts:t.tag=q('delText')
            for t in instructions:t.tag=q('delInstrText')
            deleted.append(child); node.insert(pos,deleted)
        elif child.tag==m('oMath'):
            if child.xpath('.//m:t[not(ancestor::w:del)]',namespaces=NS):
                deleted=revision('del');pos=node.index(child);node.remove(child);deleted.append(child);node.insert(pos,deleted)
        elif child.tag not in [q('commentRangeStart'),q('commentRangeEnd'),q('bookmarkStart'),q('bookmarkEnd')]:
            delete_visible(child)

insertions = {}
def caption_content(text,code,properties=None):
    match=re.match(r'((?:Таблица|Рисунок)\s+)(\d+)(.*)',text,re.S)
    if not match:return content(text,properties)
    seq=[text_run(match.group(1),properties)]
    for kind in ['begin','instruction','separate','result','end']:
        r=E.Element(q('r'))
        if properties is not None:r.append(deepcopy(properties))
        if kind=='instruction':E.SubElement(r,q('instrText')).text=' '+code.strip()+' '
        elif kind=='result':E.SubElement(r,q('t')).text=match.group(2)
        else:E.SubElement(r,q('fldChar'),{q('fldCharType'):kind})
        seq.append(r)
    seq.extend(content(match.group(3),properties));return seq
for number in sorted(set(REPLACE)|DELETE):
    p=source_p[number]; properties=text_properties(p)
    seqcodes=p.xpath('.//w:instrText[not(ancestor::w:del)]/text()',namespaces=NS)
    seqcode=next((s for s in seqcodes if s.strip().startswith(('SEQ Table','SEQ Figure'))),None)
    delete_visible(p)
    if number in REPLACE:
        ins=revision('ins'); ins.extend(caption_content(REPLACE[number],seqcode,properties) if seqcode else content(REPLACE[number],properties))
        p.insert(1 if p.find(q('pPr')) is not None else 0,ins)
        insertions[number]=ins
    else:
        pp=p.find(q('pPr'))
        if pp is None:pp=E.Element(q('pPr'));p.insert(0,pp)
        rp=pp.find(q('rPr'))
        if rp is None:rp=E.SubElement(pp,q('rPr'))
        rp.append(revision('del'))

added_paragraphs=[]
for after, texts in INSERT_AFTER.items():
    anchor=source_p[after]; parent=anchor.getparent(); at=parent.index(anchor)+1
    for index,text in enumerate(texts):
        p=E.Element(q('p')); p.set('{'+W14+'}paraId',f'{0x62000000+len(added_paragraphs):08X}')
        pp=deepcopy(anchor.find(q('pPr')))
        if pp is None:pp=E.Element(q('pPr'))
        for x in pp.xpath('.//w:pPrChange|.//w:rPrChange|.//w:ins|.//w:del',namespaces=NS):x.getparent().remove(x)
        st=pp.find(q('pStyle'))
        if st is None:st=E.SubElement(pp,q('pStyle'))
        st.set(q('val'),'af')
        for prop in ['outlineLvl','keepNext','pageBreakBefore']:
            x=pp.find(q(prop))
            if x is not None:pp.remove(x)
        rp=pp.find(q('rPr'))
        if rp is None:rp=E.SubElement(pp,q('rPr'))
        rp.append(revision('ins'));p.append(pp)
        ins=revision('ins');ins.extend(content(text));p.append(ins)
        parent.insert(at+index,p);added_paragraphs.append(p)
        insertions[f'insert:{after}:{index}']=ins

# Новая глава 6 перед результатами дополнительных электрических проверок.
with ZipFile(METHOD) as zm:method_parts={n:zm.read(n) for n in zm.namelist()}
mr=E.fromstring(method_parts['word/document.xml'])
method_elements=[deepcopy(x) for x in mr.find(q('body')) if x.tag in [q('p'),q('tbl')]]
for element in method_elements:
 for bm in element.xpath('.//w:bookmarkStart|.//w:bookmarkEnd',namespaces=NS):bm.getparent().remove(bm)
styles=E.fromstring(parts['word/styles.xml']);known_styles=set(styles.xpath('./w:style/@w:styleId',namespaces=NS))
ms=E.fromstring(method_parts['word/styles.xml'])
style_map={'Heading1':'1','Heading2':'21','Normal':'af','Caption':'af5'}
needed=set()
for x in method_elements:
 for st in x.xpath('.//w:pStyle|.//w:tblStyle|.//w:rStyle',namespaces=NS):
  val=st.get(q('val'));st.set(q('val'),style_map.get(val,val));needed.add(st.get(q('val')))
while needed-known_styles:
 name=(needed-known_styles).pop();found=ms.xpath('./w:style[@w:styleId=$name]',namespaces=NS,name=name)
 assert found,('Missing style',name)
 new=deepcopy(found[0]);styles.append(new);known_styles.add(name)
 needed.update(new.xpath('./w:basedOn/@w:val|./w:link/@w:val',namespaces=NS))
bookmark_id=max([int(x) for x in root.xpath('.//w:bookmarkStart/@w:id',namespaces=NS)]+[0])+1000
bookmark_map={}
method_root_markers=set();new_para_count=0
for element in method_elements:
 for b in element.xpath('.//w:bookmarkStart|.//w:bookmarkEnd',namespaces=NS):
  old=b.get(q('id'))
  if old not in bookmark_map:bookmark_id+=1;bookmark_map[old]=str(bookmark_id)
  b.set(q('id'),bookmark_map[old])
 ps=[element] if element.tag==q('p') else element.xpath('.//w:p',namespaces=NS)
 for p in ps:
  new_para_count+=1;p.set('{'+W14+'}paraId',f'{0x65000000+new_para_count:08X}')
  pp=p.find(q('pPr'))
  if pp is None:pp=E.Element(q('pPr'));p.insert(0,pp)
  if pp.find(q('pStyle')) is None and element.tag==q('p'):E.SubElement(pp,q('pStyle'),{q('val'):'af'})
  rp=pp.find(q('rPr'))
  if rp is None:rp=E.SubElement(pp,q('rPr'))
  rp.append(revision('ins'))
  for c in list(p):
   if c.tag in [q('r'),m('oMath'),m('oMathPara')]:
    pos=p.index(c);p.remove(c);ins=revision('ins');ins.append(c);p.insert(pos,ins)
 for row in element.xpath('.//w:tr',namespaces=NS):
  trpr=row.find(q('trPr'))
  if trpr is None:trpr=E.Element(q('trPr'));row.insert(0,trpr)
  trpr.append(revision('ins'))
 if ps:method_root_markers.add(ps[0].get('{'+W14+'}paraId'))
anchor=source_p[487];at=anchor.getparent().index(anchor)+1
for i,x in enumerate(method_elements):anchor.getparent().insert(at+i,x)

# Ссылки в прежнем тексте следуют за сдвигом сквозной нумерации таблиц и формул.
table_shift=len([x for x in method_elements if x.tag==q('tbl')])
equation_shift=len(mr.xpath('.//w:instrText[contains(text(),"SEQ Equation")]',namespaces=NS))
def renumber_references(value):
 value=re.sub(r'\bq(64|256|1024)\b',r'q = \1',value)
 value=value.replace('§§7.1–7.10','__CURRENT_METHOD_RANGE__').replace('§§ 7.1–7.10','__CURRENT_METHOD_RANGE__')
 value=value.replace('В главе 7 приведены параметры','В __CURRENT_METHOD_CHAPTER__ приведены параметры')
 value=re.sub(r'(методик[а-яё]*\s+)главы 7',r'\1__CURRENT_METHOD_GENITIVE__',value)
 def tables(match):
  n=int(match.group(2));tail=match.group(3) or '';n2=match.group(4)
  return match.group(1)+str(n+table_shift if n>=5 else n)+(tail+str(int(n2)+table_shift if int(n2)>=5 else int(n2)) if n2 else '')
 value=re.sub(r'([Тт]аблиц[а-яё]*\s+)(\d+)(?:([–—-])(\d+))?',tables,value)
 value=re.sub(r'([Фф]ормул[а-яё]*\s*\(?)(15|16)(\)?)',lambda z:z.group(1)+str(int(z.group(2))+equation_shift)+z.group(3),value)
 value=re.sub(r'([Гг]лав[а-яё]*\s+)([678])(?!\d)',lambda z:z.group(1)+str(int(z.group(2))+1),value)
 value=re.sub(r'(§\s*)([678])(\.)',lambda z:z.group(1)+str(int(z.group(2))+1)+z.group(3),value)
 return value.replace('__CURRENT_METHOD_RANGE__','§§6.1–6.10').replace('__CURRENT_METHOD_CHAPTER__','главе 6').replace('__CURRENT_METHOD_GENITIVE__','главы 6')
reference_edits=[]
reference_paragraphs=[(n,p) for n,p in source_p.items() if n>=89]
reference_paragraphs.extend((f'new:{i}',p) for i,p in enumerate(added_paragraphs,1))
for number,p in reference_paragraphs:
 for t in list(p.xpath('.//w:t[not(ancestor::w:del or ancestor::w:moveFrom)]',namespaces=NS)):
  before=t.text or '';after=renumber_references(before)
  if before==after:continue
  if any(a.tag==q('ins') and a.get(q('id')) in new_revision_ids for a in t.iterancestors()):t.text=after
  else:
   r=t.getparent();parent=r.getparent();at=parent.index(r)
   if r.tag!=q('r'):continue
   newrun=deepcopy(r)
   for nt in newrun.findall(q('t')):nt.text=renumber_references(nt.text or '')
   parent.remove(r);deleted=revision('del')
   for oldtext in r.findall(q('t')):oldtext.tag=q('delText')
   deleted.append(r);inserted=revision('ins');inserted.append(newrun)
   parent.insert(at,deleted);parent.insert(at+1,inserted)
  reference_edits.append({'p':number,'before':before,'after':after})

# Рисунки заменяются как рецензируемые вставка и удаление. Исходные файлы
# изображений остаются в пакете, поэтому отклонение правки возвращает рисунок.
REL='http://schemas.openxmlformats.org/package/2006/relationships'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
WP='http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
relationships=E.fromstring(parts['word/_rels/document.xml.rels'])
rid_targets={r.get('Id'):r.get('Target') for r in relationships}
next_rid=max([int(v[3:]) for v in rid_targets if re.fullmatch(r'rId\d+',v)]+[0])+1
docpr_id=max([int(x.get('id')) for x in root.iter('{'+WP+'}docPr')]+[0])+1
image_changes=[];extra_parts={}
figdir=HERE/'revised_figures'
figure_map=json.loads((figdir/'figure_replacements.json').read_text(encoding='utf-8'))
for entry in figure_map.values():
 if entry.get('action')!='replace_image':continue
 number=entry['source_p'];p=source_p[number]
 runs=p.xpath('.//w:r[w:drawing and not(ancestor::w:del)]',namespaces=NS)
 assert len(runs)==1,('Число рисунков',number,len(runs))
 oldrun=runs[0];newrun=deepcopy(oldrun)
 oldblips=list(oldrun.iter('{'+A+'}blip'));newblips=list(newrun.iter('{'+A+'}blip'))
 assert len(oldblips)==len(newblips)==1
 target=rid_targets[oldblips[0].get('{'+R+'}embed')]
 oldmedia='word/'+target.lstrip('/') if not target.startswith('/') else target.lstrip('/')
 assert oldmedia==entry['source_media'],(oldmedia,entry['source_media'])
 assert hashlib.sha256(parts[oldmedia]).hexdigest()==entry['oldsha']
 data=(figdir/entry['imagefile']).read_bytes()
 assert hashlib.sha256(data).hexdigest()==entry['newsha']
 newmedia=f"word/media/review_figure_{entry['figure']:02d}.png"
 assert newmedia not in parts
 extra_parts[newmedia]=data
 rid=f'rId{next_rid}';next_rid+=1
 E.SubElement(relationships,'{'+REL+'}Relationship',Id=rid,Type=R+'/image',Target=newmedia[5:])
 newblips[0].set('{'+R+'}embed',rid)
 for pr in newrun.iter('{'+WP+'}docPr'):
  pr.set('id',str(docpr_id));docpr_id+=1
  pr.set('name',f"Рисунок {entry['figure']} — редакция 09.11.2026")
  pr.set('descr',f"Рисунок {entry['figure']}. Уточнённые русские обозначения; исходные численные данные сохранены.")
 # У проверенных замен размеры в пикселях совпадают с оригиналами.
 assert entry['checks']['original_pixel_dimensions_preserved']
 parent=oldrun.getparent();at=parent.index(oldrun);parent.remove(oldrun)
 deletion=revision('del');deletion.append(oldrun)
 insertion=revision('ins');insertion.append(newrun)
 parent.insert(at,deletion);parent.insert(at+1,insertion)
 image_changes.append({k:entry[k] for k in ['source_p','figure','oldsha','newsha','imagefile']})

comments=E.fromstring(parts['word/comments.xml'])
cext=E.fromstring(parts['word/commentsExtended.xml'])
cids=E.fromstring(parts['word/commentsIds.xml'])
cex=E.fromstring(parts['word/commentsExtensible.xml'])
maxcomment=max(int(c.get(q('id'))) for c in comments)
added_comment_ids=[]
for index,(anchor,text) in enumerate(COMMENTS,1):
    cid=str(maxcomment+index);added_comment_ids.append(cid)
    ins=insertions.get(anchor)
    if ins is None:
        p=source_p[anchor];ins=next(x for x in p if x.tag not in [q('pPr'),q('bookmarkStart'),q('bookmarkEnd')])
    else:p=ins.getparent()
    pos=p.index(ins)
    p.insert(pos,E.Element(q('commentRangeStart'),{q('id'):cid}))
    p.insert(pos+2,E.Element(q('commentRangeEnd'),{q('id'):cid}))
    rr=E.Element(q('r'));rp=E.SubElement(rr,q('rPr'));E.SubElement(rp,q('rStyle'),{q('val'):'CommentReference'})
    E.SubElement(rr,q('commentReference'),{q('id'):cid});p.insert(pos+3,rr)
    c=E.SubElement(comments,q('comment'),{q('id'):cid,q('author'):'Codex',q('initials'):'CX',q('date'):DATE})
    paraid=f'{0x63000000+index:08X}';durable=f'{0x64000000+index:08X}'
    cp=E.SubElement(c,q('p'),{'{'+W14+'}paraId':paraid});pp=E.SubElement(cp,q('pPr'));E.SubElement(pp,q('pStyle'),{q('val'):'CommentText'})
    cp.append(text_run(text))
    E.SubElement(cext,'{'+W15+'}commentEx',{'{'+W15+'}paraId':paraid,'{'+W15+'}done':'0'})
    E.SubElement(cids,'{'+CID+'}commentId',{'{'+CID+'}paraId':paraid,'{'+CID+'}durableId':durable})
    E.SubElement(cex,'{'+CEX+'}commentExtensible',{'{'+CEX+'}durableId':durable,'{'+CEX+'}dateUtc':DATE})

settings=E.fromstring(parts['word/settings.xml'])
track=settings.find(q('trackRevisions'))
if track is None:track=E.SubElement(settings,q('trackRevisions'))
track.set(q('val'),'true')
rv=settings.find(q('revisionView'))
if rv is None:rv=E.SubElement(settings,q('revisionView'))
for key in ['markup','comments','insDel','formatting','inkAnnotations']:rv.set(q(key),'1')

# Проверка обратимости: отклонение только наших правок возвращает исходные абзацы.
rolled=deepcopy(root)
for x in list(rolled.find(q('body'))):
    ps=[x] if x.tag==q('p') else x.xpath('.//w:p',namespaces=NS)
    if ps and ps[0].get('{'+W14+'}paraId') in method_root_markers:x.getparent().remove(x)
for p in list(rolled.xpath('.//w:body//w:p',namespaces=NS)):
    marker=p.find('w:pPr/w:rPr/w:ins',NS)
    if marker is not None and marker.get(q('id')) in new_revision_ids:p.getparent().remove(p)
for x in list(rolled.xpath('.//w:ins|.//w:del',namespaces=NS)):
    if x.get(q('id')) not in new_revision_ids:continue
    parent=x.getparent()
    if parent is None:continue
    if x.tag==q('ins'):parent.remove(x);continue
    at=parent.index(x)
    for t in x.xpath('./w:r/w:delText',namespaces=NS):t.tag=q('t')
    for t in x.xpath('./w:r/w:delInstrText',namespaces=NS):t.tag=q('instrText')
    for c in list(x):parent.insert(at,c);at+=1
    parent.remove(x)
for x in list(rolled.xpath('.//w:commentRangeStart|.//w:commentRangeEnd|.//w:commentReference',namespaces=NS)):
    if x.get(q('id')) not in added_comment_ids:continue
    parent=x.getparent()
    if x.tag==q('commentReference'):parent.getparent().remove(parent)
    else:parent.remove(x)

def semantic(element):
    # Пустые rPr, возникающие после отклонения изменения знака абзаца, без эффекта.
    children=[semantic(c) for c in element if not (c.tag==q('rPr') and len(c)==0 and not c.attrib)]
    return (element.tag, sorted(element.attrib.items()), element.text, children)
if semantic(rolled)!=semantic(original):
    a=list(original.find(q('body')));b=list(rolled.find(q('body')))
    for i,(x,y) in enumerate(zip(a,b)):
        if semantic(x)!=semantic(y):
            (HERE/'rollback_difference.xml').write_text(E.tostring(x,encoding='unicode',pretty_print=True)+'\nROLLED\n'+E.tostring(y,encoding='unicode',pretty_print=True),encoding='utf-8')
            raise AssertionError(('Отклонение новых правок не вернуло исходную структуру',i,len(a),len(b)))
    raise AssertionError(('Число элементов различается',len(a),len(b)))
assert len(comments)==196+len(COMMENTS)
oldcomments=E.fromstring(parts['word/comments.xml'])
assert all(semantic(a)==semantic(b) for a,b in zip(oldcomments,comments)), 'Изменены исходные комментарии'
for name in ['commentRangeStart','commentRangeEnd','commentReference']:
    old=[x.get(q('id')) for x in original.iter(q(name))]
    new=[x.get(q('id')) for x in root.iter(q(name)) if x.get(q('id')) not in added_comment_ids]
    assert old==new, name

changed={'word/document.xml':serialize(root),'word/settings.xml':serialize(settings),
         'word/_rels/document.xml.rels':serialize(relationships),
         'word/styles.xml':serialize(styles),
         'word/comments.xml':serialize(comments),'word/commentsExtended.xml':serialize(cext),
         'word/commentsIds.xml':serialize(cids),'word/commentsExtensible.xml':serialize(cex)}
with ZipFile(SOURCE) as zi, ZipFile(OUT,'w',ZIP_DEFLATED) as zo:
    for info in zi.infolist():zo.writestr(info,changed.get(info.filename,zi.read(info.filename)))
    for name,data in extra_parts.items():zo.writestr(name,data)
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==EXPECTED
audit={'source':str(SOURCE),'source_sha256':EXPECTED,'output':str(OUT),
       'output_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),
       'replaced_paragraphs':sorted(REPLACE),'deleted_paragraphs':sorted(DELETE),
       'inserted_paragraphs':len(added_paragraphs),'new_revision_elements':len(new_revision_ids),
       'method_inserted_paragraphs':new_para_count,'method_top_level_elements':len(method_elements),
       'reference_edits':reference_edits,'table_number_shift':table_shift,'equation_number_shift':equation_shift,
       'image_changes':image_changes,
       'comments_before':len(oldcomments),'comments_after':len(comments),
       'original_comments_and_anchors_preserved':True,'rejecting_only_new_edits_restores_source':True,
       'new_comment_ids':added_comment_ids,'author':'Codex','date':DATE}
(HERE/'edit_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
(HERE/'edited_text.txt').write_text('\n\n'.join(f'P{n}: {REPLACE[n]}' for n in sorted(REPLACE))+'\n\n'+ '\n\n'.join(INSERT_AFTER[131]),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
