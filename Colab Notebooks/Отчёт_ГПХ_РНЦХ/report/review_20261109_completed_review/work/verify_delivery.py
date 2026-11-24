"""Контроль перед передачей: рецензии, поля, обезличивание и состав файла."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from lxml import etree as E
from pypdf import PdfReader, PdfWriter
import hashlib, json, re, shutil

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
DOC=OUT/'Отчёт_ГПХ_РНЦХ_20261109_методика_УО_рецензирование.docx'
SOURCE=OUT/'author_review_snapshot.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M='http://schemas.openxmlformats.org/officeDocument/2006/math'
NS={'w':W,'m':M};q=lambda n:'{'+W+'}'+n
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with ZipFile(DOC) as z:parts={n:z.read(n) for n in z.namelist()};assert z.testzip() is None
with ZipFile(SOURCE) as z:oldparts={n:z.read(n) for n in z.namelist()}
r=E.fromstring(parts['word/document.xml']);old=E.fromstring(oldparts['word/document.xml'])
comments=E.fromstring(parts['word/comments.xml']);oldcomments=E.fromstring(oldparts['word/comments.xml'])
def semantic(x):return (x.tag,sorted(x.attrib.items()),x.text,[semantic(y) for y in x])
assert len(oldcomments)==196
assert [semantic(x) for x in comments[:196]]==[semantic(x) for x in oldcomments]
newcommentids={x.get(q('id')) for x in comments[196:]}
for tag in ['commentRangeStart','commentRangeEnd','commentReference']:
 assert [x.get(q('id')) for x in old.iter(q(tag))]==[x.get(q('id')) for x in r.iter(q(tag)) if x.get(q('id')) not in newcommentids]
original_revisions={(x.tag,x.get(q('id'))):dict(x.attrib) for x in old.xpath('.//w:ins|.//w:del',namespaces=NS)}
actual_revisions={(x.tag,x.get(q('id'))):dict(x.attrib) for x in r.xpath('.//w:ins|.//w:del',namespaces=NS)}
assert all(actual_revisions.get(k)==v for k,v in original_revisions.items())
assert E.fromstring(parts['word/settings.xml']).find(q('trackRevisions')).get(q('val'))=='true'
for n,v in oldparts.items():
 if n.startswith('word/media/'):assert parts[n]==v
visible='\n'.join(''.join(p.xpath('.//w:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()|.//m:t[not(ancestor::w:del or ancestor::w:moveFrom)]/text()',namespaces=NS)) for p in r.xpath('.//w:body//w:p',namespaces=NS))
privacy=[]
personal=re.compile(r'\b(?:Ник(?:а|у|ом)?|Георг(?:ий|ия|ию|ием|е)?|Ярослав(?:а|у|ом|е)?|nik|nix|georg|yaroslav)\b',re.I)
for name,data in parts.items():
 if name.startswith('word/') and name.endswith('.xml'):
  x=E.fromstring(data)
  text=' '.join(x.xpath('.//w:t/text()|.//w:delText/text()|.//m:t/text()',namespaces=NS))
  privacy.extend({'part':name,'match':m.group()} for m in personal.finditer(text))
assert not privacy,privacy
assert 'В главе 6 приведены параметры' in visible
assert '6 Методика расчёта ударного объёма' in visible
assert visible.index('6 Методика расчёта ударного объёма',visible.index('Введение'))<visible.rindex('7 Дополнительные проверки')
fields=json.loads((HERE/'field_cache_audit.json').read_text(encoding='utf-8'))['checked']
seq={kind:[int(f['result']) for f in fields if f['field'][0].startswith('SEQ '+kind+' ')] for kind in ['Table','Figure','Equation']}
for kind,n in [('Table',30),('Figure',19),('Equation',29)]:assert seq[kind]==list(range(1,n+1)),(kind,seq[kind])
ids=[x.get(q('id')) for x in r.iter(q('bookmarkStart'))];assert len(ids)==len(set(ids))
booknames={x.get(q('name')) for x in r.iter(q('bookmarkStart'))}
for f in fields:
 if f['field'][0].startswith(('PAGEREF ','REF ')):
  target=f['field'][0].split()[1];assert target in booknames,target
pdf=PdfReader(HERE/'integrated_clean.pdf');texts=[p.extract_text() or '' for p in pdf.pages]
assert not any(re.search(r'Ошибка!|Error!|Не определена закладка',t) for t in texts)
start=next(i for i,t in enumerate(texts) if re.search(r'6 Методика расчёта ударного объёма',t) and '6.1 Исходная' in t and 'Предварительная методика' in t)
end=next(i for i in range(start+1,len(texts)) if re.search(r'7 Дополнительные проверки определения',texts[i]) and '7.1 Определение базовых' in texts[i])
writer=PdfWriter()
for p in pdf.pages[start:end]:writer.add_page(p)
METHOD_PDF=OUT/'Методика_УО_две_боковые_сборки_20261109.pdf'
with METHOD_PDF.open('wb') as f:writer.write(f)
clean=OUT/'Отчёт_ГПХ_РНЦХ_20261109_просмотр.pdf';shutil.copyfile(HERE/'integrated_clean.pdf',clean)
edit=json.loads((HERE/'edit_audit.json').read_text(encoding='utf-8'))
report={'document':str(DOC),'sha256':sha(DOC),'source_sha256':sha(SOURCE),
 'source_comments_preserved':196,'source_revision_elements_preserved':len(original_revisions),
 'comments_total':len(comments),'tracking':True,'volunteer_names_in_text_or_comments':privacy,
 'original_media_preserved':True,'revised_figures':len(edit['image_changes']),
 'rejecting_only_editor_revisions_restores_source_before_technical_field_refresh':edit['rejecting_only_new_edits_restores_source'],
 'sequence_fields':{k:len(v) for k,v in seq.items()},'checked_reference_and_sequence_fields':len(fields),
 'pages_clean':len(pdf.pages),'pages_markup':len(PdfReader(HERE/'integrated_markup.pdf').pages),
 'method_pages_in_report':[start+1,end],'method_pdf':str(METHOD_PDF),'clean_pdf':str(clean),
 'new_method_data_sha256':'8bf7bf48b9ee549984c9c2836c3c6ad89c753f4de32254ffec2e417b451567a1'}
(OUT/'DELIVERY_CHECKS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
