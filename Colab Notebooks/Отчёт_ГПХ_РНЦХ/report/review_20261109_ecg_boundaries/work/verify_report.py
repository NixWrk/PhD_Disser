from pathlib import Path
from zipfile import ZipFile
from copy import deepcopy
from collections import Counter
import json,hashlib,re
from lxml import etree as E
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'source_snapshot.docx'
OUT=HERE.parent/'Отчёт_ГПХ_РНЦХ_20261109_ЭКГ_и_рецензии.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main';M='http://schemas.openxmlformats.org/officeDocument/2006/math';W14='http://schemas.microsoft.com/office/word/2010/wordml'
NS={'w':W,'m':M};q=lambda s:'{'+W+'}'+s
def vis(p):return ''.join(p.xpath('.//w:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()|.//m:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()',namespaces=NS))
with ZipFile(SOURCE) as z:old={n:z.read(n) for n in z.namelist()}
with ZipFile(OUT) as z:new={n:z.read(n) for n in z.namelist()}
for name,data in new.items():
 if name.endswith(('.xml','.rels')):E.fromstring(data)
for n in old:
 if n.startswith(('word/comments','word/media/')):assert old[n]==new[n],n
src=E.fromstring(old['word/document.xml']);dst=E.fromstring(new['word/document.xml'])
audit=json.loads((HERE/'patch_audit.json').read_text(encoding='utf8'));own=set(audit['new_revision_ids'])
assert len(own)==len(audit['new_revision_ids'])
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==audit['source_sha256']
for tag in ['commentRangeStart','commentRangeEnd','commentReference']:
 assert Counter(src.xpath('.//w:'+tag+'/@w:id',namespaces=NS))==Counter(dst.xpath('.//w:'+tag+'/@w:id',namespaces=NS)),tag
oldrev={x.get(q('id')):x for x in src.xpath('.//*[@w:author and @w:id]',namespaces=NS)}
newrev={x.get(q('id')):x for x in dst.xpath('.//*[@w:author and @w:id]',namespaces=NS)}
for id,x in oldrev.items():
 assert id in newrev,('old revision lost',id)
 y=newrev[id]
 assert y.tag==x.tag and y.get(q('date'))==x.get(q('date')),id
 expected=x.get(q('author')) if x.get(q('author')).strip().casefold()=='alex ti' else 'nix'
 assert y.get(q('author'))==expected,(id,y.get(q('author')),expected)
authors=Counter(dst.xpath('.//*[@w:author]/@w:author',namespaces=NS));assert set(authors)<=set(['nix','Alex Ti']),authors

# Отклонение наших правок восстанавливает прежний видимый научный текст.
rollback=deepcopy(dst)
for x in list(rollback.xpath('.//w:ins[@w:id]|.//w:del[@w:id]',namespaces=NS)):
 if x.get(q('id')) not in own or x.getparent() is None:continue
 parent=x.getparent()
 if x.tag==q('ins'):parent.remove(x)
 else:
  at=parent.index(x)
  for child in list(x):
   for n in child.iter(q('delText')):n.tag=q('t')
   for n in child.iter(q('delInstrText')):n.tag=q('instrText')
   parent.insert(at,child);at+=1
  parent.remove(x)
rp={p.get('{'+W14+'}paraId'):p for p in rollback.xpath('.//w:body//w:p',namespaces=NS) if p.get('{'+W14+'}paraId')}
restored=0
for p in src.xpath('.//w:body//w:p',namespaces=NS):
 id=p.get('{'+W14+'}paraId')
 if not id:continue
 assert id in rp,('paragraph lost',id)
 assert vis(p)==vis(rp[id]),('rollback differs',id,vis(p),vis(rp[id]))
 restored+=1
text='\n'.join(vis(p) for p in dst.xpath('.//w:body//w:p',namespaces=NS))
for eq in dst.xpath('.//m:oMath[not(ancestor::w:del or ancestor::w:moveFrom)]',namespaces=NS):
 raw=''.join(eq.xpath('.//m:t/text()',namespaces=NS));assert '_' not in raw and '^' not in raw,('unbuilt equation',raw)
for token in ['113,762','199,073','564,978','940,487','−756,082','578,762275','пороговой оценки начала QRS','не выполнен']:
 assert token in text,('missing',token)
for pat in [r'\bНик\b',r'\bГеорг\b',r'\bЯрослав\b',r'\bnik\b',r'\bgeorg\b',r'\bТЕПС\b',r'Ошибка!']:
 assert not re.search(pat,text,re.I),pat
settings=E.fromstring(new['word/settings.xml']);assert settings.find(q('trackRevisions')).get(q('val')) not in ['false','0']
report={'output_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'revision_authors':dict(authors),'source_revisions_preserved':len(oldrev),'source_paragraphs_restored_when_new_changes_rejected':restored,'comments_byte_preserved':True,'comment_anchors_preserved':True,'original_media_preserved':True,'visible_volunteer_names_absent':True,'tracking':True,'xml_all_valid':True,'new_edits':len(audit['edits']),'numeric_audit_sha256':hashlib.sha256((HERE/'numeric_audit_frozen.json').read_bytes()).hexdigest()}
(HERE/'DELIVERY_CHECKS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,ensure_ascii=False,indent=2))
