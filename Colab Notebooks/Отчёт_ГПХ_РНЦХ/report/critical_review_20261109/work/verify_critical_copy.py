"""Независимые технические проверки рецензируемой копии; не оценка науки."""
from pathlib import Path
from zipfile import ZipFile
from copy import deepcopy
from collections import Counter
import json, hashlib, re
from lxml import etree as E

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OUT=BASE/'Отчёт_ГПХ_РНЦХ_20261109_независимая_критическая_рецензия.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
W14='http://schemas.microsoft.com/office/word/2010/wordml'
M='http://schemas.openxmlformats.org/officeDocument/2006/math'
NS={'w':W,'w14':W14,'m':M}
q=lambda x:'{'+W+'}'+x
def semantic(e):
 return (e.tag,tuple(sorted(e.attrib.items())),e.text,tuple(semantic(c) for c in e))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def visible(e):return ''.join(e.xpath('.//w:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()|.//m:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()',namespaces=NS))
def field_nodes(root):
 stack=[];counts=Counter();result={}
 for n in root.iter():
  if any(a.tag in (q('del'),q('moveFrom')) for a in n.iterancestors()):continue
  if n.tag==q('fldChar'):
   t=n.get(q('fldCharType'))
   if t=='begin':stack.append({'code':'','result':False,'nodes':[]})
   elif t=='separate' and stack:stack[-1]['result']=True
   elif t=='end' and stack:
    f=stack.pop();code=' '.join(f['code'].split());counts[code]+=1
    if code.startswith(('SEQ ','PAGEREF ','REF ')):result[(code,counts[code])]=f['nodes']
  elif n.tag==q('instrText') and stack and not stack[-1]['result']:stack[-1]['code']+=n.text or ''
  elif n.tag==q('t') and stack and stack[-1]['result']:stack[-1]['nodes'].append(n)
 return result

manifest=json.loads((HERE/'source_manifest.json').read_text(encoding='utf8'))
audit=json.loads((HERE/'build_audit.json').read_text(encoding='utf8'))
findings=json.loads((BASE/'analysis/findings.json').read_text(encoding='utf8'))['findings']
assert digest(HERE/'source_snapshot.docx')==manifest['sha256']
assert digest(Path(manifest['source_docx']))==manifest['sha256'],'Изменён исходный отчёт'
assert digest(Path(manifest['gpt_context']))==manifest['gpt_context_sha256']
with ZipFile(HERE/'source_snapshot.docx') as z:old={n:z.read(n) for n in z.namelist()}
with ZipFile(OUT) as z:
 assert z.testzip() is None
 new={n:z.read(n) for n in z.namelist()}
assert old.keys()==new.keys(),'Изменён набор частей пакета'
allowed={'word/document.xml','word/comments.xml','word/commentsExtended.xml','word/commentsIds.xml','word/commentsExtensible.xml','word/settings.xml'}
changed={n for n in old if old[n]!=new[n]}
assert changed<=allowed,changed-allowed
roots={n:E.fromstring(b) for n,b in new.items() if n.endswith('.xml')}
source=E.fromstring(old['word/document.xml']);doc=roots['word/document.xml']
original_comments=E.fromstring(old['word/comments.xml']);comments=roots['word/comments.xml']
old_byid={c.get(q('id')):c for c in original_comments}
new_byid={c.get(q('id')):c for c in comments}
assert len(new_byid)==len(comments),'Повтор идентификатора комментария'
assert all(semantic(c)==semantic(new_byid[i]) for i,c in old_byid.items())
new_cids=set(audit['new_comment_ids']);new_rids=set(audit['new_revision_ids']);new_bids=set(audit['new_bookmark_ids'])
assert set(new_byid)-set(old_byid)==new_cids
assert len(new_cids)==len(findings)
assert all(new_byid[i].get(q('author'))=='nix' for i in new_cids)
for part in ['word/commentsExtended.xml','word/commentsIds.xml','word/commentsExtensible.xml']:
 o=E.fromstring(old[part]);n=roots[part]
 assert len(n)==len(o)+len(findings),part
 assert all(semantic(a)==semantic(b) for a,b in zip(o,n)),part
for i in new_cids:
 for tag in ('commentRangeStart','commentRangeEnd','commentReference'):
  assert len(doc.xpath('.//w:'+tag+'[@w:id="'+i+'"]',namespaces=NS))==1,(i,tag)
 c=new_byid[i]
 last=c.findall(q('p'))[-1].get('{'+W14+'}paraId')
 ext=roots['word/commentsExtended.xml']
 assert len(ext.xpath('./*[@*[local-name()="paraId"]="'+last+'"]'))==1,(i,'commentEx')
ids=[e.get(q('id')) for e in doc.iter() if e.tag in [q('ins'),q('del')] and e.get(q('id')) in new_rids]
assert len(ids)==len(set(ids))==len(new_rids),'Новые идентификаторы правок не уникальны'
assert all(e.get(q('author'))=='nix' for e in doc.iter() if e.get(q('id')) in new_rids)
assert roots['word/settings.xml'].find(q('trackRevisions')).get(q('val'))=='true'
for f in findings:
 assert len(doc.xpath('.//w:bookmarkStart[@w:name="_Critic_'+f['id']+'"]',namespaces=NS))==1
 assert len(doc.xpath('.//w:hyperlink[@w:anchor="_Critic_'+f['id']+'"]',namespaces=NS))==1

# Отмена только добавленной критической рецензии должна восстановить исходник.
back=deepcopy(doc)
preface=set(audit['new_preface_para_ids'])
for p in list(back.xpath('.//w:body//w:p',namespaces=NS)):
 if p.get('{'+W14+'}paraId') in preface:p.getparent().remove(p)
for n in list(back.iter()):
 if n.get(q('id')) in new_cids:
  if n.tag==q('commentReference'):
   r=n.getparent();r.getparent().remove(r)
  elif n.tag in [q('commentRangeStart'),q('commentRangeEnd')]:n.getparent().remove(n)
 elif n.get(q('id')) in new_bids and n.tag in [q('bookmarkStart'),q('bookmarkEnd')]:n.getparent().remove(n)
for n in list(back.iter()):
 if n.tag==q('ins') and n.get(q('id')) in new_rids:n.getparent().remove(n)
for n in list(back.iter()):
 if n.tag==q('del') and n.get(q('id')) in new_rids:
  par=n.getparent();pos=par.index(n)
  for t in n.iter(q('delText')):t.tag=q('t')
  for child in list(n):par.insert(pos,child);pos+=1
  par.remove(n)
# Разрешены только значения автоматически обновляемых полей страниц и ссылок.
sf=field_nodes(source);bf=field_nodes(back)
assert sf.keys()==bf.keys()
restored_cache=[]
for key in sf:
 assert len(sf[key])==len(bf[key]),('Изменена структура поля',key)
 for a,b in zip(sf[key],bf[key]):
  if a.text!=b.text:restored_cache.append(key);b.text=a.text
if semantic(source)!=semantic(back):
 (HERE/'rollback_expected.xml').write_bytes(E.tostring(source,pretty_print=True))
 (HERE/'rollback_actual.xml').write_bytes(E.tostring(back,pretty_print=True))
 raise AssertionError('Отмена новых правок не восстановила исходный XML: см. rollback_*.xml')

review_text='\n'.join(visible(new_byid[i]) for i in new_cids)+'\n'+'\n'.join(visible(p) for p in doc.xpath('.//w:body//w:p',namespaces=NS) if p.get('{'+W14+'}paraId') in preface)
name_hits=re.findall(r'(?i)(?<![A-Za-zА-Яа-я])(?:nik|georg|adam|yaroslav|Ник(?:а|у|ом)?|Георг(?:ий|ия|у|ом)?|Адам(?:а|у|ом)?|Ярослав(?:а|у|ом)?)(?=$|[^A-Za-zА-Яа-я])|(?i:nix_)',review_text)
assert not name_hits,('Необезличенный текст рецензии',name_hits)
assert not re.search(r'Error!|Ошибка!.*(?:закладк|источник ссылки)',visible(doc))
result={
 'source_unchanged':True,'gpt_context_unchanged':True,'original_comments_preserved':len(old_byid),
 'added_comments':len(new_cids),'new_revisions':len(new_rids),'tracked_replacements':sum(a['mode']=='tracked_replacement' for a in audit['applied']),
 'original_body_restored_after_rejecting_critique':True,'restored_field_results':len(set(restored_cache)),
 'original_paragraphs':len(source.xpath('.//w:body//w:p',namespaces=NS)),
 'media_unchanged':sum(n.startswith('word/media/') for n in old),
 'changed_package_parts':sorted(changed),'findings_by_priority':dict(Counter(f['priority'] for f in findings)),
 'output_sha256':digest(OUT),'output_bytes':OUT.stat().st_size
}
(HERE/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(result,ensure_ascii=False,indent=2))
