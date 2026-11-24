from pathlib import Path
from PIL import Image,ImageDraw
import pypdfium2 as pdfium
from pypdf import PdfReader
import json,re
HERE=Path(__file__).resolve().parent;OUT=HERE/'qa';OUT.mkdir(exist_ok=True)
PDF=HERE/'integrated_clean.pdf';reader=PdfReader(PDF);pdf=pdfium.PdfDocument(PDF)
texts=[p.extract_text() for p in reader.pages]
thumbs=[];detail_pages=[];terms=[]
for i,text in enumerate(texts):
 if re.search(r'(?m)^6\.(?:[1-9]|10)\s',text) or re.search(r'(?m)^Введение',text):detail_pages.append(i+1)
 for term in [r'\bНик(?:а|у|ом)?\b',r'\bГеорг(?:ий|ия|ию|ием|е)?\b',r'\bЯрослав(?:а|у|ом|е)?\b',r'монтаж\w*',r'подгон\w*',r'тканев\w* поправ\w*',r'Ошибка!']:
  for m in re.finditer(term,text,re.I):terms.append({'page':i+1,'term':m.group(),'context':text[max(0,m.start()-70):m.end()+70]})
 im=pdf[i].render(scale=.36).to_pil().convert('RGB');panel=Image.new('RGB',(232,332),'#dedede');panel.paste(im,((232-im.width)//2,22));ImageDraw.Draw(panel).text((7,4),str(i+1),fill='black');thumbs.append(panel)
 if i+1 in detail_pages:pdf[i].render(scale=1.5).to_pil().convert('RGB').save(OUT/f'page_{i+1:03d}.png')
for start in range(0,len(thumbs),24):
 sheet=Image.new('RGB',(1392,1328),'#dedede')
 for i,im in enumerate(thumbs[start:start+24]):sheet.paste(im,((i%6)*232,(i//6)*332))
 sheet.save(OUT/f'overview_{start+1:03d}_{min(start+24,len(thumbs)):03d}.png')
(HERE/'pdf_text.txt').write_text('\n\n'.join(f'PAGE {i+1}\n{text}' for i,text in enumerate(texts)),encoding='utf-8')
audit={'pages':len(texts),'markup_pages':len(PdfReader(HERE/'integrated_markup.pdf').pages),'detail_pages':detail_pages,'terms':terms}
(HERE/'visual_qa_pending.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
