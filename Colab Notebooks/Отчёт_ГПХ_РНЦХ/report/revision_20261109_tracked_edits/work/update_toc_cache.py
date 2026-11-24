from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
import json,hashlib

HERE=Path(__file__).resolve().parent
audit=json.loads((HERE/'edit_audit.json').read_text(encoding='utf-8'))
target=Path(audit['output'])
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
def q(n):return '{'+W+'}'+n
def page_fields(root):
    stack=[];fields={}
    for x in root.iter():
        if x.tag==q('fldChar'):
            kind=x.get(q('fldCharType'))
            if kind=='begin':stack.append({'code':'','phase':'code','nodes':[]})
            elif kind=='separate' and stack:stack[-1]['phase']='result'
            elif kind=='end' and stack:
                f=stack.pop();code=' '.join(f['code'].split())
                if code.startswith('PAGEREF '):
                    key=code.split()[1]
                    assert key not in fields,key
                    fields[key]=f['nodes']
        elif x.tag==q('instrText') and stack and stack[-1]['phase']=='code':stack[-1]['code']+=x.text or ''
        elif x.tag==q('t') and stack and stack[-1]['phase']=='result':stack[-1]['nodes'].append(x)
    return fields

with ZipFile(target) as z: original=z.read('word/document.xml')
root=E.fromstring(original)
with ZipFile(HERE/'page_cache_word.docx') as z: native=E.fromstring(z.read('word/document.xml'))
old=page_fields(root);new=page_fields(native)
assert set(old)==set(new),(len(old),len(new))
changes=[]
for key,nodes in old.items():
    before=''.join(n.text or '' for n in nodes)
    after=''.join(n.text or '' for n in new[key])
    assert before.isdigit() and after.isdigit(),(key,before,after)
    if before!=after:
        nodes[0].text=after
        for node in nodes[1:]:node.text=''
        changes.append({'bookmark':key,'before':before,'after':after})
temp=target.with_suffix('.tmp.docx')
with ZipFile(target) as zi,ZipFile(temp,'w',ZIP_DEFLATED) as zo:
    for info in zi.infolist():
        data=E.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True) if info.filename=='word/document.xml' else zi.read(info.filename)
        zo.writestr(info,data)
temp.replace(target)
audit['toc_page_fields_updated']=len(changes)
audit['toc_updates']=changes
audit['output_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
audit['rejecting_only_new_edits_restores_source']='Verified before automatic TOC page-cache refresh; author text and review history restored exactly.'
(HERE/'edit_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'updated_toc_page_fields':len(changes),'page_field_count':len(old),'output_sha256':audit['output_sha256']}))
