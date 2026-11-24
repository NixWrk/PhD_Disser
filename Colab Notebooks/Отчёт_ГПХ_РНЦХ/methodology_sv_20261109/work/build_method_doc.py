from pathlib import Path
import json,re
from docx import Document
from docx.shared import Cm,Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_BREAK,WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from method_content_two import BLOCKS,AUDIT_PATH,A

HERE=Path(__file__).resolve().parent
doc=Document()
s=doc.sections[0];s.page_width=Cm(21);s.page_height=Cm(29.7)
s.left_margin=Cm(3);s.right_margin=Cm(1.5);s.top_margin=s.bottom_margin=Cm(2)
for name in ['Normal','Body Text','First Paragraph','Heading 1','Heading 2','Caption']:
 if name not in doc.styles:continue
 st=doc.styles[name];st.font.name='Times New Roman';st.font.size=Pt(14);st.font.color.rgb=None
 pf=st.paragraph_format;pf.line_spacing=1.5;pf.space_after=Pt(0);pf.space_before=Pt(0)
doc.styles['Normal'].paragraph_format.first_line_indent=Cm(1.25)
doc.styles['Normal'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
doc.styles['Heading 2'].paragraph_format.first_line_indent=Cm(1.25)
doc.styles['Heading 2'].paragraph_format.space_before=Pt(12)
doc.styles['Heading 2'].paragraph_format.space_after=Pt(6)
doc.styles['Heading 2'].font.bold=True
doc.styles['Heading 1'].font.bold=True
doc.styles['Heading 1'].paragraph_format.page_break_before=True
doc.add_paragraph('6 Методика расчёта ударного объёма по двум боковым отведениям и ТТРКГ','Heading 1')
bookid=30000;eqn=0;tabn=0;headn=0
def bookmark(p,name,start=None,end=None):
 global bookid
 bookid+=1;a=OxmlElement('w:bookmarkStart');a.set(qn('w:id'),str(bookid));a.set(qn('w:name'),name)
 b=OxmlElement('w:bookmarkEnd');b.set(qn('w:id'),str(bookid))
 if start is None:p._p.insert(1 if p._p.pPr is not None else 0,a);p._p.append(b)
 else:p._p.insert(p._p.index(start),a);p._p.insert(p._p.index(end)+1,b)
def field(p,code,value):
 r=p.add_run();beg=OxmlElement('w:fldChar');beg.set(qn('w:fldCharType'),'begin');r._r.append(beg)
 r=p.add_run();ins=OxmlElement('w:instrText');ins.set(qn('xml:space'),'preserve');ins.text=' '+code+' ';r._r.append(ins)
 r=p.add_run();sep=OxmlElement('w:fldChar');sep.set(qn('w:fldCharType'),'separate');r._r.append(sep)
 p.add_run(str(value));r=p.add_run();end=OxmlElement('w:fldChar');end.set(qn('w:fldCharType'),'end');r._r.append(end)

VARIABLES={'DH':('D','H'),'DL':('D','L'),'DR':('D','R'),'Ts':('T','s'),'TRR':('T','RR'),'TPR':('T','PR'),'KV':('K','V'),'JТТ,ф':('J','ТТ,ф'),'JТТ,л':('J','ТТ,л'),'Jб,ф':('J','б,ф'),'Jб,л':('J','б,л'),'JТТ':('J','ТТ'),'Jб':('J','б'),'FТТ':('F','ТТ'),'Fб,j':('F','б,j'),'Fинт':('F','инт'),'ρф':('ρ','ф'),'ρл':('ρ','л'),'ρi0':('ρ','i0'),'ρi':('ρ','i'),'ηф':('η','ф'),'ηл':('η','л'),'УОk':('УО','k')}
vrx=re.compile('|'.join(map(re.escape,sorted(VARIABLES,key=len,reverse=True))))
def inline(p,text):
 offset=0
 for match in vrx.finditer(text):
  if match.start()>offset:p.add_run(text[offset:match.start()])
  base,index=VARIABLES[match.group()];p.add_run(base);p.add_run(index).font.subscript=True
  offset=match.end()
 if offset<len(text):p.add_run(text[offset:])

for bi,b in enumerate(BLOCKS):
 t=b['type']
 if t=='h':
  headn+=1;p=doc.add_paragraph(f'6.{headn} '+b['text'],'Heading 2');bookmark(p,f'MethodBlock{bi:03d}')
 elif t=='p':
  p=doc.add_paragraph();inline(p,b['text']);bookmark(p,f'MethodBlock{bi:03d}')
 elif t=='eq':
  eqn+=1;p=doc.add_paragraph();pf=p.paragraph_format;pf.first_line_indent=Cm(0);pf.alignment=WD_ALIGN_PARAGRAPH.LEFT
  pf.space_before=Pt(6);pf.space_after=Pt(6);pf.keep_together=True
  pf.tab_stops.add_tab_stop(Cm(8.25),WD_TAB_ALIGNMENT.CENTER)
  pf.tab_stops.add_tab_stop(Cm(16.5),WD_TAB_ALIGNMENT.RIGHT)
  p.add_run('\t')
  r=p.add_run(b['text']);r.font.name='Cambria Math';r.font.size=Pt(13)
  bookmark(p,f'MethodEq{eqn:03d}',r._r,r._r);bookmark(p,f'MethodBlock{bi:03d}')
  p.add_run('\t(');field(p,'SEQ Equation \\* ARABIC',14+eqn);p.add_run(')')
 elif t=='table':
  tabn+=1;p=doc.add_paragraph();p.paragraph_format.first_line_indent=Cm(0);p.paragraph_format.keep_with_next=True
  p.add_run('Таблица ');field(p,'SEQ Table \\* ARABIC',4+tabn);p.add_run(' — '+b['title']);bookmark(p,f'MethodBlock{bi:03d}')
  table=doc.add_table(rows=1,cols=len(b['headers']));table.style='Table Grid';table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=False
  widths=b.get('widths') or [16.5/len(b['headers'])]*len(b['headers'])
  for c,w in zip(table.columns,widths):c.width=Cm(w)
  for row,values in [(table.rows[0],b['headers'])]+[(table.add_row(),v) for v in b['rows']]:
   for c,w,txt in zip(row.cells,widths,values):
    c.width=Cm(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p=c.paragraphs[0];inline(p,str(txt));pf=p.paragraph_format;pf.first_line_indent=Cm(0);pf.line_spacing=1;pf.space_after=Pt(3);pf.space_before=Pt(3)
    for r in p.runs:r.font.name='Times New Roman';r.font.size=Pt(12)
   trpr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trpr.append(cant)
  hdr=OxmlElement('w:tblHeader');table.rows[0]._tr.get_or_add_trPr().append(hdr)
  for row in table.rows[:-1]:
   for cell in row.cells:
    for para in cell.paragraphs:para.paragraph_format.keep_with_next=True
  for c in table.rows[0].cells:
   shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'F2F2F2');c._tc.get_or_add_tcPr().append(shade)

path=HERE/'method_equations_source.docx';doc.save(path)
(HERE/'method_blocks.json').write_text(json.dumps(BLOCKS,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'source':str(path),'sections':headn,'equations':eqn,'tables':tabn,'data_status':A['status'],'data_source':str(AUDIT_PATH)},ensure_ascii=False))
