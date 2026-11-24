from pathlib import Path
from PIL import Image, ImageDraw
import pypdfium2 as pdfium
from pypdf import PdfReader
import json

HERE=Path(__file__).resolve().parent
out=HERE/'qa';out.mkdir(exist_ok=True)
pdf=pdfium.PdfDocument(HERE/'review_clean.pdf')
reader=PdfReader(HERE/'review_clean.pdf')
texts=[];thumbs=[]
for i in range(len(pdf)):
    page=pdf[i]
    thumb=page.render(scale=.43).to_pil().convert('RGB')
    panel=Image.new('RGB',(276,395),'#dedede');panel.paste(thumb,((276-thumb.width)//2,24))
    ImageDraw.Draw(panel).text((8,5),str(i+1),fill='black');thumbs.append(panel)
    if 5<=i<=16:page.render(scale=1.65).to_pil().convert('RGB').save(out/f'page_{i+1:03}.png')
    texts.append(reader.pages[i].extract_text())
    page.close()
for start in range(0,len(thumbs),20):
    sheet=Image.new('RGB',(1104,1975),'#dedede')
    for j,panel in enumerate(thumbs[start:start+20]):sheet.paste(panel,((j%4)*276,(j//4)*395))
    sheet.save(out/f'overview_{start+1:03}_{min(start+20,len(thumbs)):03}.png')
markup=pdfium.PdfDocument(HERE/'review_markup_front.pdf')
for i in [5,6,9,15]:
    if i<len(markup):markup[i].render(scale=1.45).to_pil().convert('RGB').save(out/f'markup_{i+1:03}.png')
(HERE/'pdf_text.txt').write_text('\n\n'.join(f'PAGE {i+1}\n{t}' for i,t in enumerate(texts)),encoding='utf-8')
print(json.dumps({'pages':len(pdf),'images':len(list(out.glob('*.png'))),'directory':str(out)},ensure_ascii=False))
