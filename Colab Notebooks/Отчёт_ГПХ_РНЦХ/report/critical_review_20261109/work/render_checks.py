"""Создаёт локальные изображения для проверки вёрстки рецензии."""
from pathlib import Path
from collections import defaultdict
import json,re
import pypdfium2 as pdfium
from pypdf import PdfReader
from PIL import Image,ImageDraw,ImageFont

HERE=Path(__file__).resolve().parent
DEST=HERE/'rendered'
DEST.mkdir(exist_ok=True)
findings=json.loads((HERE.parent/'analysis/findings.json').read_text(encoding='utf8'))['findings']
audit=json.loads((HERE/'build_audit.json').read_text(encoding='utf8'))
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
texts={}
for kind in ['clean','markup']:
 reader=PdfReader(HERE/f'integrated_{kind}.pdf')
 texts[kind]=[p.extract_text() or '' for p in reader.pages]
 errors=[i+1 for i,t in enumerate(texts[kind]) if re.search(r'Error!|Ошибка!.*(?:закладк|источник ссылки)',t)]
 assert not errors,(kind,errors)
map_comments={f['id']:[] for f in findings}
for page,t in enumerate(texts['markup'],1):
 t=' '.join(t.split())
 for f in findings:
  if re.search(r'Критическая\s+рецензия\s+'+re.escape(f['id'])+r'\b',t):map_comments[f['id']].append(page)

clean=pdfium.PdfDocument(HERE/'integrated_clean.pdf')
thumbs=[]
for i,p in enumerate(clean):
 im=p.render(scale=.55).to_pil().convert('RGB')
 im.thumbnail((260,367))
 tile=Image.new('RGB',(280,397),'#d7d7d7')
 tile.paste(im,((280-im.width)//2,21));ImageDraw.Draw(tile).text((9,2),str(i+1),font=font,fill='black')
 thumbs.append(tile)
for start in range(0,len(thumbs),30):
 batch=thumbs[start:start+30]
 sheet=Image.new('RGB',(280*6,397*5),'#bdbdbd')
 for j,im in enumerate(batch):sheet.paste(im,((j%6)*280,(j//6)*397))
 sheet.save(DEST/f'overview_{start+1:03d}_{start+len(batch):03d}.jpg',quality=90)

source=PdfReader(Path(json.loads((HERE/'source_manifest.json').read_text(encoding='utf8'))['source_pdf']))
extra=len(texts['clean'])-len(source.pages)
selected=set(range(1,max(2,extra+3)))
for a in audit['applied']:
 if a['mode']!='tracked_replacement':continue
 phrase=' '.join(a['after'].split())[:80]
 for i,t in enumerate(texts['clean'],1):
  if phrase in ' '.join(t.split()):selected.add(i)
for page in sorted(selected):
 if 1<=page<=len(clean):clean[page-1].render(scale=1.5).to_pil().save(DEST/f'clean_{page:03d}.png')
markup=pdfium.PdfDocument(HERE/'integrated_markup.pdf')
markup_selected=sorted({p for pages in map_comments.values() for p in pages})
for page in markup_selected:
 markup[page-1].render(scale=1.5).to_pil().save(DEST/f'markup_{page:03d}.png')
result={'clean_pages':len(clean),'markup_pages':len(markup),'preface_page_estimate':extra,
 'comment_pdf_pages':map_comments,'comments_not_detected_in_pdf':[k for k,v in map_comments.items() if not v],
 'detail_clean_pages':sorted(selected),'detail_markup_pages':markup_selected,'field_errors':[]}
(HERE/'render_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
(HERE/'pdf_text.json').write_text(json.dumps(texts,ensure_ascii=False),encoding='utf8')
print(json.dumps(result,ensure_ascii=False,indent=2))
