from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
from collections import Counter
import re,json,hashlib
HERE=Path(__file__).resolve().parent
PATH=HERE.parent/'Отчёт_ГПХ_РНЦХ_20261109_независимая_критическая_рецензия.docx'
CACHE=HERE/'field_cache_word.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main';q=lambda n:'{'+W+'}'+n
NS={'w':W}
def fields(root):
 stack=[];result=[];counts=Counter()
 for n in root.iter():
  if any(a.tag in [q('del'),q('moveFrom')] for a in n.iterancestors()):continue
  if n.tag==q('fldChar'):
   k=n.get(q('fldCharType'))
   if k=='begin':stack.append({'code':'','result':False,'nodes':[]})
   elif k=='separate' and stack:stack[-1]['result']=True
   elif k=='end' and stack:
    f=stack.pop();code=' '.join(f['code'].split());f['code']=code
    counts[code]+=1;f['key']=(code,counts[code]);result.append(f)
  elif n.tag==q('instrText') and stack and not stack[-1]['result']:stack[-1]['code']+=n.text or ''
  elif n.tag==q('t') and stack and stack[-1]['result']:stack[-1]['nodes'].append(n)
 return result
with ZipFile(PATH) as z:parts={n:z.read(n) for n in z.namelist()}
with ZipFile(CACHE) as z:cr=E.fromstring(z.read('word/document.xml'))
r=E.fromstring(parts['word/document.xml'])
cached={f['key']:''.join(n.text or '' for n in f['nodes']) for f in fields(cr)}
changes=[];checked=[]
for f in fields(r):
 if not f['code'].startswith(('SEQ ','PAGEREF ','REF ')):continue
 assert f['key'] in cached,('Поле отсутствует в Word-кэше',f['key'])
 new=cached[f['key']];old=''.join(n.text or '' for n in f['nodes'])
 assert f['nodes'],('Пустой исходный кэш',f['key'])
 assert not any(x in new for x in ['Ошибка','Error!','не определена']),('Ошибка поля',new)
 checked.append({'field':f['key'],'result':new})
 if new!=old:
  f['nodes'][0].text=new
  for node in f['nodes'][1:]:node.text=''
  changes.append({'field':f['key'],'old':old,'new':new})
parts['word/document.xml']=E.tostring(r,encoding='UTF-8',xml_declaration=True,standalone=True)
with ZipFile(PATH,'w',ZIP_DEFLATED) as z:
 for n,data in parts.items():z.writestr(n,data)
(HERE/'field_cache_audit.json').write_text(json.dumps({'checked':checked,'changes':changes,'sha256':hashlib.sha256(PATH.read_bytes()).hexdigest()},ensure_ascii=False,indent=2),encoding='utf-8')
print(len(checked),'полей проверено;',len(changes),'кэшей обновлено')
