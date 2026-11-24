from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy
from datetime import datetime, timezone
import hashlib, json, re
from lxml import etree as E
from editorial_text import REPLACE, DELETE, INSERT_AFTER, COMMENTS
from prepare_marked_copy import SOURCE, EXPECTED

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'Отчёт_ГПХ_РНЦХ_20261109_введение_глава1_рецензирование.docx'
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
            payload=ts+instructions+child.findall(q('fldChar'))+child.findall(q('footnoteReference'))+child.findall(q('endnoteReference'))
            if not payload:continue
            deleted=revision('del'); pos=node.index(child); node.remove(child)
            for t in ts:t.tag=q('delText')
            for t in instructions:t.tag=q('delInstrText')
            deleted.append(child); node.insert(pos,deleted)
        elif child.tag==m('oMath'):
            assert not child.xpath('.//m:t[not(ancestor::w:del)]',namespaces=NS), 'Существующая формула требует отдельной правки'
        elif child.tag not in [q('commentRangeStart'),q('commentRangeEnd'),q('bookmarkStart'),q('bookmarkEnd')]:
            delete_visible(child)

insertions = {}
for number in sorted(set(REPLACE)|DELETE):
    p=source_p[number]; properties=text_properties(p); delete_visible(p)
    if number in REPLACE:
        ins=revision('ins'); ins.extend(content(REPLACE[number],properties))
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
        p=E.Element(q('p')); p.set('{'+W14+'}paraId',f'{0x62000000+index+after:08X}')
        pp=deepcopy(anchor.find(q('pPr')))
        if pp is None:pp=E.Element(q('pPr'))
        for x in pp.xpath('.//w:pPrChange|.//w:rPrChange|.//w:ins|.//w:del',namespaces=NS):x.getparent().remove(x)
        rp=pp.find(q('rPr'))
        if rp is None:rp=E.SubElement(pp,q('rPr'))
        rp.append(revision('ins'));p.append(pp)
        ins=revision('ins');ins.extend(content(text));p.append(ins)
        parent.insert(at+index,p);added_paragraphs.append(p)
        insertions[f'insert:{after}:{index}']=ins

comments=E.fromstring(parts['word/comments.xml'])
cext=E.fromstring(parts['word/commentsExtended.xml'])
cids=E.fromstring(parts['word/commentsIds.xml'])
cex=E.fromstring(parts['word/commentsExtensible.xml'])
maxcomment=max(int(c.get(q('id'))) for c in comments)
added_comment_ids=[]
for index,(anchor,text) in enumerate(COMMENTS,1):
    cid=str(maxcomment+index);added_comment_ids.append(cid)
    ins=insertions[anchor];p=ins.getparent();pos=p.index(ins)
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
for p in list(rolled.xpath('.//w:body//w:p',namespaces=NS)):
    marker=p.find('w:pPr/w:rPr/w:ins',NS)
    if marker is not None and marker.get(q('id')) in new_revision_ids:p.getparent().remove(p)
for x in list(rolled.xpath('.//w:ins|.//w:del',namespaces=NS)):
    if x.get(q('id')) not in new_revision_ids:continue
    parent=x.getparent()
    if parent is None:continue
    if x.tag==q('ins'):parent.remove(x);continue
    at=parent.index(x)
    for t in x.xpath('.//w:delText',namespaces=NS):t.tag=q('t')
    for t in x.xpath('.//w:delInstrText',namespaces=NS):t.tag=q('instrText')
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
assert semantic(rolled)==semantic(original), 'Отклонение новых правок не вернуло исходную структуру'
assert len(comments)==133
oldcomments=E.fromstring(parts['word/comments.xml'])
assert all(semantic(a)==semantic(b) for a,b in zip(oldcomments,comments)), 'Изменены исходные комментарии'
for name in ['commentRangeStart','commentRangeEnd','commentReference']:
    old=[x.get(q('id')) for x in original.iter(q(name))]
    new=[x.get(q('id')) for x in root.iter(q(name)) if x.get(q('id')) not in added_comment_ids]
    assert old==new, name

changed={'word/document.xml':serialize(root),'word/settings.xml':serialize(settings),
         'word/comments.xml':serialize(comments),'word/commentsExtended.xml':serialize(cext),
         'word/commentsIds.xml':serialize(cids),'word/commentsExtensible.xml':serialize(cex)}
with ZipFile(SOURCE) as zi, ZipFile(OUT,'w',ZIP_DEFLATED) as zo:
    for info in zi.infolist():zo.writestr(info,changed.get(info.filename,zi.read(info.filename)))
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==EXPECTED
audit={'source':str(SOURCE),'source_sha256':EXPECTED,'output':str(OUT),
       'output_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),
       'replaced_paragraphs':sorted(REPLACE),'deleted_paragraphs':sorted(DELETE),
       'inserted_paragraphs':len(added_paragraphs),'new_revision_elements':len(new_revision_ids),
       'comments_before':len(oldcomments),'comments_after':len(comments),
       'original_comments_and_anchors_preserved':True,'rejecting_only_new_edits_restores_source':True,
       'new_comment_ids':added_comment_ids,'author':'Codex','date':DATE}
(HERE/'edit_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
(HERE/'edited_text.txt').write_text('\n\n'.join(f'P{n}: {REPLACE[n]}' for n in sorted(REPLACE))+'\n\n'+ '\n\n'.join(INSERT_AFTER[131]),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
